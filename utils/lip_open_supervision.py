import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


LIPOPEN_VERSION = "2026-08-25-matrixq-lipopen-v1"

LOSS_PRESETS = {
    "low":  {"lip_l1_weight": 0.40, "lambda_open": 0.05},
    "mid":  {"lip_l1_weight": 0.60, "lambda_open": 0.10},
    "high": {"lip_l1_weight": 0.80, "lambda_open": 0.20},
}

UPPER_LM = np.asarray([49, 50, 51, 52, 53, 61, 62, 63], dtype=np.int64)
LOWER_LM = np.asarray([55, 56, 57, 58, 59, 65, 66, 67], dtype=np.int64)


def resolve_loss_weights(args):
    preset = str(args.loss_preset).lower()
    if preset not in LOSS_PRESETS:
        raise ValueError(
            f"Unknown preset {preset}; choose {list(LOSS_PRESETS)}"
        )

    cfg = LOSS_PRESETS[preset]
    lip_w = (
        float(args.lip_l1_weight)
        if float(args.lip_l1_weight) >= 0
        else float(cfg["lip_l1_weight"])
    )
    open_w = (
        float(args.lambda_open)
        if float(args.lambda_open) >= 0
        else float(cfg["lambda_open"])
    )

    if lip_w < 0 or open_w < 0:
        raise ValueError("Loss weights must be >= 0")

    return preset, lip_w, open_w


def _normalize_np(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise RuntimeError(f"Cannot normalize vector: {v}")
    return v / n


def _mesh_graph(mesh_xyz, tris):
    edges = np.concatenate(
        [tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]],
        axis=0,
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    u = edges[:, 0]
    v = edges[:, 1]
    length = np.linalg.norm(mesh_xyz[u] - mesh_xyz[v], axis=1)
    good = np.isfinite(length) & (length > 0)

    return coo_matrix(
        (
            np.concatenate([length[good], length[good]]),
            (
                np.concatenate([u[good], v[good]]),
                np.concatenate([v[good], u[good]]),
            ),
        ),
        shape=(len(mesh_xyz), len(mesh_xyz)),
    ).tocsr()


def _multi_source_geodesic(graph, anchors):
    anchors = np.unique(np.asarray(anchors, dtype=np.int64))
    dist = dijkstra(
        graph,
        directed=False,
        indices=anchors,
        return_predecessors=False,
    )
    return dist if dist.ndim == 1 else np.min(dist, axis=0)


def _upper_lower_from_semantic(
    semantic_info_path,
    lip_indices_path,
    mesh_xyz,
    keyinds,
    tris,
    margin,
):
    info = np.load(semantic_info_path)

    for k in ("nearest_mesh_vertex", "gaussian_xyz"):
        if k not in info:
            raise KeyError(
                f"{semantic_info_path}: missing {k}; keys={list(info.keys())}"
            )

    nearest = np.asarray(info["nearest_mesh_vertex"], dtype=np.int64)
    xyz = np.asarray(info["gaussian_xyz"], dtype=np.float64)
    lip_idx = np.load(lip_indices_path).astype(np.int64, copy=False)

    graph = _mesh_graph(mesh_xyz, tris)
    du_all = _multi_source_geodesic(graph, keyinds[UPPER_LM])
    dl_all = _multi_source_geodesic(graph, keyinds[LOWER_LM])

    nearest_lip = nearest[lip_idx]
    du = du_all[nearest_lip]
    dl = dl_all[nearest_lip]

    finite = np.isfinite(du) & np.isfinite(dl)
    conf = np.abs(du - dl) / np.maximum(du + dl, 1e-12)

    upper_mask = finite & (du < dl) & (conf >= margin)
    lower_mask = finite & (dl < du) & (conf >= margin)
    ambiguous_mask = ~(upper_mask | lower_mask)

    upper_global = lip_idx[upper_mask]
    lower_global = lip_idx[lower_mask]
    ambiguous_global = lip_idx[ambiguous_mask]

    if len(upper_global) < 20 or len(lower_global) < 20:
        raise RuntimeError(
            f"Too few upper/lower points: upper={len(upper_global)}, "
            f"lower={len(lower_global)}, ambiguous={len(ambiguous_global)}"
        )

    return {
        "xyz": xyz,
        "lip_idx": lip_idx,
        "upper_global": upper_global,
        "lower_global": lower_global,
        "ambiguous_global": ambiguous_global,
        "confidence_median": float(np.median(conf)),
    }


def _gap_from_xyz_groups(xyz, upper_idx, lower_idx, axis):
    up = xyz[upper_idx].mean(axis=0)
    lo = xyz[lower_idx].mean(axis=0)
    return float(np.dot(lo - up, axis))


def build_opening_supervision(
    dataset,
    args,
    gaussians,
    stage2_net,
    margin=0.10,
):
    data_dir = dataset.source_path
    subject = os.path.basename(os.path.normpath(data_dir))

    model_dir = args.open_3dmm_dir
    cluster_dir = getattr(args, "lip_cluster_dir", "")
    if not cluster_dir:
        cluster_dir = os.path.join(
            "cluster_outputs",
            subject,
            "geolip_cluster_k7",
            "train",
        )

    semantic_root = args.semantic_mask_root

    track_path = os.path.join(data_dir, "track_params.pt")
    transforms_path = os.path.join(data_dir, "transforms_train.json")
    keys_path = os.path.join(model_dir, "keys_info.npy")
    topo_path = os.path.join(model_dir, "topology_info.npy")
    frame_ids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")

    for p in (
        track_path,
        transforms_path,
        keys_path,
        topo_path,
        frame_ids_path,
        labels_path,
    ):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    track = torch.load(track_path, map_location="cpu")
    vertices = track["vertices"]
    if not torch.is_tensor(vertices):
        vertices = torch.as_tensor(vertices)
    vertices = vertices.detach().cpu().to(torch.float64)

    keyinds = np.asarray(
        np.load(keys_path, allow_pickle=True).item()["keyinds"],
        dtype=np.int64,
    ).reshape(-1)

    tris = np.asarray(
        np.load(topo_path, allow_pickle=True).item()["tris"],
        dtype=np.int64,
    )

    with open(transforms_path, "r") as f:
        train_frames = json.load(f)["frames"]

    frame_ids = np.load(frame_ids_path).astype(np.int64, copy=False)
    labels = np.load(labels_path).astype(np.int64, copy=False)

    if len(frame_ids) != len(labels):
        raise RuntimeError("GeoLip frame_ids/labels length mismatch")

    # Same baseline opening axis used by earlier MatrixQ diagnostics.
    mean_mesh = vertices.mean(dim=0).numpy()
    up_anchor = mean_mesh[keyinds[UPPER_LM]].mean(axis=0)
    lo_anchor = mean_mesh[keyinds[LOWER_LM]].mean(axis=0)
    common_axis = _normalize_np(lo_anchor - up_anchor)

    # Baseline Lip upper/lower groups for differentiable prediction.
    base_dir = os.path.join(semantic_root, "baseline")
    base_groups = _upper_lower_from_semantic(
        os.path.join(base_dir, "semantic_gaussian_info.npz"),
        os.path.join(base_dir, "lip_indices.npy"),
        mean_mesh,
        keyinds,
        tris,
        margin,
    )

    current_xyz = gaussians.get_xyz.detach().cpu().numpy()
    if len(current_xyz) != len(base_groups["xyz"]):
        raise RuntimeError("G_base / semantic point-count mismatch")

    max_err = float(np.max(np.abs(current_xyz - base_groups["xyz"])))
    if max_err > 1e-4:
        raise RuntimeError(
            f"G_base semantic geometry mismatch: max_abs={max_err}"
        )

    model_lip_global = (
        stage2_net.deformation_net.base_lip_indices
        .detach().cpu().numpy().astype(np.int64)
    )

    if set(model_lip_global.tolist()) != set(base_groups["lip_idx"].tolist()):
        raise RuntimeError(
            "Model base_lip_indices != baseline semantic lip_indices"
        )

    global_to_local = {
        int(g): i for i, g in enumerate(model_lip_global.tolist())
    }

    upper_local = np.asarray(
        [global_to_local[int(g)] for g in base_groups["upper_global"]],
        dtype=np.int64,
    )
    lower_local = np.asarray(
        [global_to_local[int(g)] for g in base_groups["lower_global"]],
        dtype=np.int64,
    )

    # C0/C6 calibration endpoints:
    # fitted-3DMM opening -> Stage1 Gaussian opening.
    endpoint = {}

    for cluster_id in (0, 6):
        cluster_uids = frame_ids[labels == cluster_id]
        if len(cluster_uids) == 0:
            raise RuntimeError(f"No GeoLip frames for C{cluster_id}")

        img_ids = np.asarray(
            [int(train_frames[int(uid)]["img_id"]) for uid in cluster_uids],
            dtype=np.int64,
        )

        mesh = (
            vertices.index_select(
                0,
                torch.as_tensor(img_ids, dtype=torch.long),
            )
            .mean(dim=0)
            .numpy()
        )

        cdir = os.path.join(
            semantic_root,
            "geolip_k7",
            f"cluster_{cluster_id:02d}",
        )

        cgroups = _upper_lower_from_semantic(
            os.path.join(cdir, "semantic_gaussian_info.npz"),
            os.path.join(cdir, "lip_indices.npy"),
            mesh,
            keyinds,
            tris,
            margin,
        )

        gaussian_gap = _gap_from_xyz_groups(
            cgroups["xyz"],
            cgroups["upper_global"],
            cgroups["lower_global"],
            common_axis,
        )

        up = mesh[keyinds[UPPER_LM]].mean(axis=0)
        lo = mesh[keyinds[LOWER_LM]].mean(axis=0)
        mesh_gap = float(np.dot(lo - up, common_axis))

        endpoint[cluster_id] = {
            "gaussian_gap": gaussian_gap,
            "mesh_gap": mesh_gap,
            "frames": int(len(cluster_uids)),
        }

    G0 = endpoint[0]["gaussian_gap"]
    G6 = endpoint[6]["gaussian_gap"]
    M0 = endpoint[0]["mesh_gap"]
    M6 = endpoint[6]["mesh_gap"]

    if abs(M6 - M0) < 1e-8:
        raise RuntimeError("Degenerate C0/C6 3DMM endpoints")

    scale = (G6 - G0) / (M6 - M0)

    target_by_uid = {}

    for uid in frame_ids.tolist():
        uid = int(uid)
        img_id = int(train_frames[uid]["img_id"])
        mesh_t = vertices[img_id].numpy()

        up = mesh_t[keyinds[UPPER_LM]].mean(axis=0)
        lo = mesh_t[keyinds[LOWER_LM]].mean(axis=0)
        gt_mesh_gap = float(np.dot(lo - up, common_axis))

        target_by_uid[uid] = float(
            G0 + (gt_mesh_gap - M0) * scale
        )

    print("=" * 84)
    print("[LipOpen] supervision prepared")
    print("[LipOpen] baseline Lip points :", len(model_lip_global))
    print("[LipOpen] upper/lower         :", len(upper_local), len(lower_local))
    print("[LipOpen] common axis         :", common_axis.tolist())
    print(
        f"[LipOpen] C0 endpoint         : G={G0:.6f}, M={M0:.6f}, "
        f"frames={endpoint[0]['frames']}"
    )
    print(
        f"[LipOpen] C6 endpoint         : G={G6:.6f}, M={M6:.6f}, "
        f"frames={endpoint[6]['frames']}"
    )
    print("[LipOpen] 3DMM->Gaussian scale:", float(scale))
    print(
        "[LipOpen] target range       :",
        f"{min(target_by_uid.values()):.6f}",
        "to",
        f"{max(target_by_uid.values()):.6f}",
    )
    print("=" * 84)

    return {
        "model_lip_global": torch.as_tensor(
            model_lip_global, dtype=torch.long, device="cuda"
        ),
        "upper_local": torch.as_tensor(
            upper_local, dtype=torch.long, device="cuda"
        ),
        "lower_local": torch.as_tensor(
            lower_local, dtype=torch.long, device="cuda"
        ),
        "axis": torch.as_tensor(
            common_axis, dtype=torch.float32, device="cuda"
        ),
        "target_by_uid": target_by_uid,
        "endpoint": endpoint,
        "scale": float(scale),
        "semantic_xyz_max_abs_error": max_err,
    }


def compute_open_loss(means3D_final, viewpoint_cams, open_sup):
    if means3D_final is None:
        raise RuntimeError("means3D_final capture is None")

    if means3D_final.dim() != 3 or means3D_final.shape[-1] != 3:
        raise RuntimeError(
            f"Expected means3D_final [B,N,3], got {tuple(means3D_final.shape)}"
        )

    lip_xyz = means3D_final.index_select(
        1, open_sup["model_lip_global"]
    )

    upper = lip_xyz.index_select(
        1, open_sup["upper_local"]
    ).mean(dim=1)

    lower = lip_xyz.index_select(
        1, open_sup["lower_local"]
    ).mean(dim=1)

    axis = open_sup["axis"].to(
        device=means3D_final.device,
        dtype=means3D_final.dtype,
    )

    pred_gap = ((lower - upper) * axis.unsqueeze(0)).sum(dim=-1)

    target_gap = torch.as_tensor(
        [
            open_sup["target_by_uid"][int(cam.uid)]
            for cam in viewpoint_cams
        ],
        device=pred_gap.device,
        dtype=pred_gap.dtype,
    )

    open_raw = F.l1_loss(
        pred_gap,
        target_gap,
        reduction="mean",
    )

    return open_raw, pred_gap, target_gap
