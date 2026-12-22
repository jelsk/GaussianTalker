#!/usr/bin/env python3
"""
Build semantic Gaussian masks for Stage2 multi-canonical attention.

Purpose
-------
Stage2 uses:
  Lip branch: baseline lip Q <-> Lip-canonical lip K/V
  Eye branch: baseline eye Q <-> Eye-canonical eye K/V

This script extracts those semantic Gaussian indices independently for:
  1) baseline G_base
  2) every Lip canonical
  3) every Eye canonical

Important
---------
- It does NOT assume Gaussian index correspondence across canonicals.
- Every canonical is selected against its OWN cluster-mean fitted 3DMM mesh.
- Baseline uses the full-train mean fitted 3DMM mesh.
- Cluster frame UID -> transforms_train.json["frames"][uid]["img_id"]
  -> track_params["vertices"][img_id].
- The cluster mean is computed in chunks to avoid allocating a huge
  [num_cluster_frames, num_vertices, 3] temporary tensor.

Semantic definition
-------------------
Same selector as the previously used eye/lip Stage1 analysis:
  BFM 68-landmark anchors
    -> geodesic neighborhood on mean 3DMM mesh
    -> nearest mesh vertex for every final Gaussian
    -> reject Gaussians too far from the 3DMM face surface

Outputs always include visual audit files:
  semantic_gaussians_colored.ply
  semantic_front.png
  semantic_top.png
  semantic_side.png
  semantic_views.png
so the mask can be visually checked before Stage2 training.

Color convention
----------------
  gray  = other
  red   = lip
  green = eye
  yellow = overlap (baseline diagnostic only)
"""

import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


SCRIPT_VERSION = "2026-08-22-v4-front-grid"
MODALITY_K = {"lip": 16, "eye": 3}


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------

def load_final_gaussians(ply_path: str):
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    return xyz


def load_3dmm_assets(data_dir: str, model_dir: str):
    track_path = os.path.join(data_dir, "track_params.pt")
    keys_path = os.path.join(model_dir, "keys_info.npy")
    topo_path = os.path.join(model_dir, "topology_info.npy")
    transforms_path = os.path.join(data_dir, "transforms_train.json")

    for p in (track_path, keys_path, topo_path, transforms_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    track = torch.load(track_path, map_location="cpu")
    if "vertices" not in track:
        raise KeyError(f"{track_path} has no 'vertices'. keys={list(track.keys())}")

    vertices = track["vertices"]
    if not torch.is_tensor(vertices):
        vertices = torch.as_tensor(vertices)
    vertices = vertices.detach().cpu()

    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError(
            f"Expected track_params['vertices']=[T,V,3], got {tuple(vertices.shape)}"
        )

    keys_info = np.load(keys_path, allow_pickle=True).item()
    topo_info = np.load(topo_path, allow_pickle=True).item()
    keyinds = np.asarray(keys_info["keyinds"], dtype=np.int64).reshape(-1)
    tris = np.asarray(topo_info["tris"], dtype=np.int64)

    with open(transforms_path, "r") as f:
        train_frames = json.load(f)["frames"]

    if len(keyinds) < 68:
        raise ValueError(f"Expected >=68 keyinds, got {len(keyinds)}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"Expected tris=[F,3], got {tris.shape}")
    if int(tris.max()) >= int(vertices.shape[1]):
        raise ValueError(
            f"Topology references vertex {tris.max()}, mesh V={vertices.shape[1]}"
        )

    return vertices, keyinds, tris, train_frames


def load_cluster_assignment(cluster_dir: str, expected_k: int):
    frame_ids = np.load(os.path.join(cluster_dir, "frame_ids.npy")).astype(np.int64)
    labels = np.load(os.path.join(cluster_dir, "labels.npy")).astype(np.int64)

    if frame_ids.ndim != 1 or labels.ndim != 1:
        raise RuntimeError(
            f"Expected 1D frame_ids/labels, got {frame_ids.shape}, {labels.shape}"
        )
    if len(frame_ids) != len(labels):
        raise RuntimeError(f"frame_ids/labels mismatch: {len(frame_ids)} vs {len(labels)}")

    unique = sorted(np.unique(labels).tolist())
    expected = list(range(expected_k))
    if unique != expected:
        raise RuntimeError(f"Expected labels {expected}, got {unique}")

    return frame_ids, labels


def frame_uids_to_img_ids(train_frames, frame_uids):
    out = []
    for uid in np.asarray(frame_uids, dtype=np.int64).tolist():
        if uid < 0 or uid >= len(train_frames):
            raise IndexError(
                f"frame uid {uid} outside transforms_train [0,{len(train_frames)-1}]"
            )
        out.append(int(train_frames[uid]["img_id"]))
    return np.asarray(out, dtype=np.int64)


def chunked_vertex_mean(vertices: torch.Tensor, img_ids, chunk_size=64):
    """
    vertices: [T,V,3] CPU tensor
    Returns [V,3] float64 numpy without materializing all selected frames at once.
    """
    img_ids = np.asarray(img_ids, dtype=np.int64)
    if len(img_ids) == 0:
        raise RuntimeError("Cannot compute mean mesh from zero frames")
    if int(img_ids.min()) < 0 or int(img_ids.max()) >= vertices.shape[0]:
        raise IndexError(
            f"img_id range [{img_ids.min()},{img_ids.max()}], "
            f"vertices frames={vertices.shape[0]}"
        )

    acc = torch.zeros(
        (vertices.shape[1], 3),
        dtype=torch.float64,
        device="cpu",
    )
    count = 0

    for s in range(0, len(img_ids), chunk_size):
        ids = torch.as_tensor(
            img_ids[s:s + chunk_size], dtype=torch.long, device="cpu"
        )
        x = vertices.index_select(0, ids).to(torch.float64)
        acc += x.sum(dim=0)
        count += int(x.shape[0])
        del x

    return (acc / float(count)).numpy()


def find_latest_iteration(cluster_dir: Path):
    pc_root = cluster_dir / "point_cloud"
    if not pc_root.is_dir():
        raise FileNotFoundError(pc_root)

    found = []
    for p in pc_root.glob("coarse_iteration_*"):
        try:
            it = int(p.name.split("_")[-1])
        except Exception:
            continue
        if (p / "point_cloud.ply").is_file():
            found.append(it)

    if not found:
        raise FileNotFoundError(f"No coarse_iteration_*/point_cloud.ply under {pc_root}")
    return max(found)


def resolve_cluster_ply(stage1_root: str, modality: str, k: int, iteration: int):
    cluster_dir = Path(stage1_root) / modality / f"cluster_{k:02d}"
    use_iter = find_latest_iteration(cluster_dir) if iteration < 0 else int(iteration)
    ply = (
        cluster_dir
        / "point_cloud"
        / f"coarse_iteration_{use_iter}"
        / "point_cloud.ply"
    )
    if not ply.is_file():
        raise FileNotFoundError(ply)
    return use_iter, str(ply)


# -----------------------------------------------------------------------------
# Mesh/geodesic selector
# -----------------------------------------------------------------------------

def build_mesh_graph(vertices: np.ndarray, tris: np.ndarray):
    edges = np.concatenate(
        [tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    u = edges[:, 0]
    v = edges[:, 1]
    lengths = np.linalg.norm(vertices[u] - vertices[v], axis=1)

    good = np.isfinite(lengths) & (lengths > 0)
    u, v, lengths = u[good], v[good], lengths[good]

    row = np.concatenate([u, v])
    col = np.concatenate([v, u])
    dat = np.concatenate([lengths, lengths])
    graph = coo_matrix(
        (dat, (row, col)),
        shape=(len(vertices), len(vertices)),
    ).tocsr()

    sums = np.zeros(len(vertices), dtype=np.float64)
    counts = np.zeros(len(vertices), dtype=np.int64)
    np.add.at(sums, u, lengths)
    np.add.at(sums, v, lengths)
    np.add.at(counts, u, 1)
    np.add.at(counts, v, 1)

    global_med = float(np.median(lengths))
    local_scale = np.divide(
        sums,
        counts,
        out=np.full_like(sums, global_med),
        where=counts > 0,
    )
    return graph, local_scale, global_med


def cycle_spacing(vertices: np.ndarray, ids: np.ndarray):
    p = vertices[ids]
    q = np.roll(p, -1, axis=0)
    d = np.linalg.norm(p - q, axis=1)
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        raise RuntimeError("Could not compute landmark cycle spacing")
    return float(np.median(d))


def multi_source_geodesic(graph, anchor_vertices: np.ndarray):
    anchor_vertices = np.unique(np.asarray(anchor_vertices, dtype=np.int64))
    dist = dijkstra(
        graph,
        directed=False,
        indices=anchor_vertices,
        return_predecessors=False,
    )
    if dist.ndim == 1:
        return dist
    return np.min(dist, axis=0)


def semantic_masks(
    gauss_xyz,
    mesh_xyz,
    keyinds,
    tris,
    eye_band=1.0,
    lip_band=1.0,
    surface_gate=3.0,
    lip_mode="full",
):
    graph, local_mesh_scale, global_edge_med = build_mesh_graph(mesh_xyz, tris)

    left_eye_lm = np.arange(36, 42)
    right_eye_lm = np.arange(42, 48)
    outer_lip_lm = np.arange(48, 60)
    inner_lip_lm = np.arange(60, 68)

    eye_lm = np.concatenate([left_eye_lm, right_eye_lm])
    lip_lm = (
        outer_lip_lm
        if lip_mode == "outer"
        else np.concatenate([outer_lip_lm, inner_lip_lm])
    )

    eye_anchor_v = keyinds[eye_lm]
    lip_anchor_v = keyinds[lip_lm]

    eye_spacing = float(np.median([
        cycle_spacing(mesh_xyz, keyinds[left_eye_lm]),
        cycle_spacing(mesh_xyz, keyinds[right_eye_lm]),
    ]))
    lip_spacing = cycle_spacing(mesh_xyz, keyinds[outer_lip_lm])

    eye_geo_thresh = float(eye_band * eye_spacing)
    lip_geo_thresh = float(lip_band * lip_spacing)

    eye_geo = multi_source_geodesic(graph, eye_anchor_v)
    lip_geo = multi_source_geodesic(graph, lip_anchor_v)

    eye_mesh_mask = np.isfinite(eye_geo) & (eye_geo <= eye_geo_thresh)
    lip_mesh_mask = np.isfinite(lip_geo) & (lip_geo <= lip_geo_thresh)

    tree = cKDTree(mesh_xyz)
    g2m_dist, g2m_vertex = tree.query(gauss_xyz, k=1, workers=-1)
    g2m_vertex = g2m_vertex.astype(np.int64)

    per_gaussian_gate = surface_gate * local_mesh_scale[g2m_vertex]
    on_face_surface = np.isfinite(g2m_dist) & (g2m_dist <= per_gaussian_gate)

    eye_mask = on_face_surface & eye_mesh_mask[g2m_vertex]
    lip_mask = on_face_surface & lip_mesh_mask[g2m_vertex]

    return {
        "eye_mask": eye_mask,
        "lip_mask": lip_mask,
        "on_face_surface": on_face_surface,
        "nearest_mesh_vertex": g2m_vertex,
        "distance_to_mesh": g2m_dist,
        "surface_gate": per_gaussian_gate,
        "eye_mesh_mask": eye_mesh_mask,
        "lip_mesh_mask": lip_mesh_mask,
        "eye_anchor_vertices": eye_anchor_v,
        "lip_anchor_vertices": lip_anchor_v,
        "eye_geodesic_distance": eye_geo,
        "lip_geodesic_distance": lip_geo,
        "eye_landmark_spacing": eye_spacing,
        "lip_landmark_spacing": lip_spacing,
        "eye_geodesic_threshold": eye_geo_thresh,
        "lip_geodesic_threshold": lip_geo_thresh,
        "median_mesh_edge": global_edge_med,
    }


# -----------------------------------------------------------------------------
# Visual audit
# -----------------------------------------------------------------------------

def write_xyz_ply(path: Path, xyz: np.ndarray, rgb=None):
    xyz = np.asarray(xyz, dtype=np.float32)
    if rgb is None:
        rgb = np.full((len(xyz), 3), 160, dtype=np.uint8)
    else:
        rgb = np.asarray(rgb, dtype=np.uint8)

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    arr = np.empty(len(xyz), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def make_colors(n, lip_mask, eye_mask):
    colors = np.full((n, 3), 120, dtype=np.uint8)
    colors[lip_mask] = np.array([255, 0, 0], dtype=np.uint8)
    colors[eye_mask] = np.array([0, 220, 0], dtype=np.uint8)
    overlap = lip_mask & eye_mask
    colors[overlap] = np.array([255, 220, 0], dtype=np.uint8)
    return colors


def _scatter_projection(ax, xyz, colors, a, b, title, max_other=25000):
    semantic = np.any(colors != np.array([120, 120, 120], dtype=np.uint8), axis=1)
    other_idx = np.flatnonzero(~semantic)
    sem_idx = np.flatnonzero(semantic)

    if len(other_idx) > max_other:
        rng = np.random.RandomState(6666)
        other_idx = rng.choice(other_idx, size=max_other, replace=False)

    # Gray context first.
    if len(other_idx):
        ax.scatter(
            xyz[other_idx, a],
            xyz[other_idx, b],
            s=0.8,
            c=np.asarray(colors[other_idx], dtype=np.float32) / 255.0,
            alpha=0.18,
            linewidths=0,
            rasterized=True,
        )

    # Semantic points on top.
    if len(sem_idx):
        ax.scatter(
            xyz[sem_idx, a],
            xyz[sem_idx, b],
            s=3.0,
            c=np.asarray(colors[sem_idx], dtype=np.float32) / 255.0,
            alpha=0.95,
            linewidths=0,
            rasterized=True,
        )

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(["X", "Y", "Z"][a])
    ax.set_ylabel(["X", "Y", "Z"][b])
    ax.grid(False)


def save_visual_audit(out_dir: Path, xyz, colors, title_prefix):
    """
    We save all 3 orthogonal projections instead of assuming a dataset-specific
    camera coordinate convention. File aliases use front/top/side for quick audit:
      front = XY
      top   = XZ
      side  = YZ
    """
    projections = [
        ("semantic_front.png", 0, 1, "XY projection (front alias)"),
        ("semantic_top.png",   0, 2, "XZ projection (top alias)"),
        ("semantic_side.png",  1, 2, "YZ projection (side alias)"),
    ]

    for filename, a, b, title in projections:
        fig, ax = plt.subplots(figsize=(7, 7), dpi=180)
        _scatter_projection(ax, xyz, colors, a, b, f"{title_prefix} | {title}")
        fig.tight_layout()
        fig.savefig(out_dir / filename, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=160)
    for ax, (_, a, b, title) in zip(axes, projections):
        _scatter_projection(ax, xyz, colors, a, b, title)
    fig.suptitle(title_prefix)
    fig.tight_layout()
    fig.savefig(out_dir / "semantic_views.png", bbox_inches="tight")
    plt.close(fig)


def save_selection(
    out_dir: Path,
    gauss_xyz,
    result,
    keep_lip: bool,
    keep_eye: bool,
    metadata_extra: dict,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    lip_mask = result["lip_mask"] if keep_lip else np.zeros(len(gauss_xyz), dtype=bool)
    eye_mask = result["eye_mask"] if keep_eye else np.zeros(len(gauss_xyz), dtype=bool)

    lip_idx = np.flatnonzero(lip_mask).astype(np.int64)
    eye_idx = np.flatnonzero(eye_mask).astype(np.int64)

    if keep_lip:
        np.save(out_dir / "lip_indices.npy", lip_idx)
    if keep_eye:
        np.save(out_dir / "eye_indices.npy", eye_idx)

    colors = make_colors(len(gauss_xyz), lip_mask, eye_mask)
    write_xyz_ply(out_dir / "semantic_gaussians_colored.ply", gauss_xyz, colors)

    if keep_lip:
        write_xyz_ply(
            out_dir / "lip_only.ply",
            gauss_xyz[lip_idx],
            np.tile([255, 0, 0], (len(lip_idx), 1)),
        )
    if keep_eye:
        write_xyz_ply(
            out_dir / "eye_only.ply",
            gauss_xyz[eye_idx],
            np.tile([0, 220, 0], (len(eye_idx), 1)),
        )

    np.savez_compressed(
        out_dir / "semantic_gaussian_info.npz",
        gaussian_xyz=gauss_xyz.astype(np.float32),
        nearest_mesh_vertex=result["nearest_mesh_vertex"],
        distance_to_mesh=result["distance_to_mesh"].astype(np.float32),
        surface_gate=result["surface_gate"].astype(np.float32),
        on_face_surface=result["on_face_surface"],
        eye_mask=eye_mask,
        lip_mask=lip_mask,
        eye_mesh_mask=result["eye_mesh_mask"],
        lip_mesh_mask=result["lip_mesh_mask"],
    )

    overlap = lip_mask & eye_mask
    meta = dict(metadata_extra)
    meta.update({
        "num_gaussians": int(len(gauss_xyz)),
        "near_face_surface": int(result["on_face_surface"].sum()),
        "lip_count": int(len(lip_idx)),
        "eye_count": int(len(eye_idx)),
        "overlap_count": int(overlap.sum()),
        "eye_landmark_spacing": float(result["eye_landmark_spacing"]),
        "lip_landmark_spacing": float(result["lip_landmark_spacing"]),
        "eye_geodesic_threshold": float(result["eye_geodesic_threshold"]),
        "lip_geodesic_threshold": float(result["lip_geodesic_threshold"]),
        "median_mesh_edge": float(result["median_mesh_edge"]),
        "visualization": {
            "colors": {
                "other": "gray",
                "lip": "red",
                "eye": "green",
                "overlap": "yellow",
            },
            "front_alias": "XY",
            "top_alias": "XZ",
            "side_alias": "YZ",
            "files": [
                "semantic_gaussians_colored.ply",
                "semantic_front.png",
                "semantic_top.png",
                "semantic_side.png",
                "semantic_views.png",
            ],
        },
    })

    with open(out_dir / "semantic_gaussian_indices.json", "w") as f:
        json.dump(meta, f, indent=2)

    title_prefix = metadata_extra.get("name", out_dir.name)
    save_visual_audit(out_dir, gauss_xyz, colors, title_prefix)

    total = int(len(gauss_xyz))
    return {
        "lip_count": int(len(lip_idx)),
        "eye_count": int(len(eye_idx)),
        "lip_ratio": float(len(lip_idx) / total) if total else 0.0,
        "eye_ratio": float(len(eye_idx) / total) if total else 0.0,
        "total": total,
        "near_face": int(result["on_face_surface"].sum()),
    }



def sanity_check_selection(name, selected_count, total_count):
    if total_count <= 0:
        raise RuntimeError(f"{name}: total Gaussian count is zero")
    if selected_count <= 0:
        raise RuntimeError(
            f"{name}: semantic selector returned ZERO points. "
            "Do not use this mask for Stage2; inspect mesh/landmark alignment."
        )
    ratio = selected_count / float(total_count)
    if ratio < 0.005:
        print(
            f"[WARN] {name}: selected ratio is very small "
            f"({selected_count}/{total_count} = {100.0 * ratio:.3f}%). "
            "Inspect semantic_views.png before Stage2."
        )
    if ratio > 0.35:
        print(
            f"[WARN] {name}: selected ratio is unusually large "
            f"({selected_count}/{total_count} = {100.0 * ratio:.2f}%). "
            "Inspect semantic_views.png before Stage2."
        )


def normalize_existing_dir(path: str, label: str):
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{label}: {p}")
    return p


def make_contact_sheet(image_paths, labels, out_path, columns=4):
    """Make a compact all-cluster audit image from already-saved semantic_top PNGs."""
    image_paths = [Path(p) for p in image_paths]
    if len(image_paths) != len(labels):
        raise ValueError("image_paths/labels length mismatch")
    if not image_paths:
        return

    thumbs = []
    max_w = 0
    max_h = 0
    for p, label in zip(image_paths, labels):
        if not p.is_file():
            raise FileNotFoundError(p)
        im = Image.open(p).convert("RGB")
        im.thumbnail((520, 520))
        canvas = Image.new("RGB", (im.width, im.height + 42), "white")
        canvas.paste(im, (0, 42))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), str(label), fill="black")
        thumbs.append(canvas)
        max_w = max(max_w, canvas.width)
        max_h = max(max_h, canvas.height)

    rows = (len(thumbs) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * max_w, rows * max_h),
        "white",
    )
    for idx, im in enumerate(thumbs):
        r = idx // columns
        c = idx % columns
        x = c * max_w + (max_w - im.width) // 2
        y = r * max_h + (max_h - im.height) // 2
        sheet.paste(im, (x, y))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--data_dir", required=True)
    ap.add_argument(
        "--model_dir",
        required=True,
        help="3DMM directory containing keys_info.npy/topology_info.npy",
    )
    ap.add_argument(
        "--baseline_ply",
        required=True,
        help="Baseline G_base point_cloud.ply",
    )
    ap.add_argument(
        "--stage1_root",
        required=True,
        help=".../stage1_canonical/<subject>/frozen_geometry",
    )

    ap.add_argument("--lip_cluster_dir", default="")
    ap.add_argument("--eye_cluster_dir", default="")
    ap.add_argument(
        "--lip_name",
        default="lip",
        help="Lip canonical folder under stage1_root and out_root, e.g. geolip_k7",
    )
    ap.add_argument("--lip_num_clusters", type=int, default=MODALITY_K["lip"])
    ap.add_argument(
        "--stage1_iteration",
        type=int,
        default=7999,
        help="-1 = latest available independently for each cluster",
    )
    ap.add_argument(
        "--out_root",
        default="",
        help="Default: <stage1_root>/stage2_semantic_masks",
    )

    ap.add_argument("--eye_band", type=float, default=1.0)
    ap.add_argument("--lip_band", type=float, default=1.0)
    ap.add_argument("--surface_gate", type=float, default=3.0)
    ap.add_argument("--lip_mode", choices=["outer", "full"], default="full")
    ap.add_argument("--mean_chunk", type=int, default=64)
    ap.add_argument(
        "--baseline_mean_mode",
        choices=["all_track", "train_transforms"],
        default="all_track",
        help=(
            "all_track reproduces the previous eye/lip selector exactly: "
            "track_params['vertices'].mean(0). "
            "train_transforms uses only img_id values referenced by transforms_train.json."
        ),
    )
    args = ap.parse_args()

    data_dir = os.path.abspath(os.path.expanduser(args.data_dir))
    stage1_root = os.path.abspath(os.path.expanduser(args.stage1_root))
    baseline_ply = os.path.abspath(os.path.expanduser(args.baseline_ply))

    subject = os.path.basename(os.path.normpath(data_dir))
    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join(
            "cluster_outputs", subject, "lip_cluster", "train"
        )
    if not args.eye_cluster_dir:
        args.eye_cluster_dir = os.path.join(
            "cluster_outputs", subject, "eye_cluster", "train"
        )
    if not args.out_root:
        args.out_root = os.path.join(stage1_root, "stage2_semantic_masks")

    args.model_dir = normalize_existing_dir(args.model_dir, "model_dir")
    args.lip_cluster_dir = normalize_existing_dir(
        args.lip_cluster_dir, "lip_cluster_dir"
    )
    args.eye_cluster_dir = normalize_existing_dir(
        args.eye_cluster_dir, "eye_cluster_dir"
    )
    if not os.path.isfile(baseline_ply):
        raise FileNotFoundError(f"baseline_ply: {baseline_ply}")
    if not os.path.isdir(stage1_root):
        raise FileNotFoundError(f"stage1_root: {stage1_root}")

    out_root = Path(os.path.abspath(os.path.expanduser(args.out_root)))
    out_root.mkdir(parents=True, exist_ok=True)

    vertices, keyinds, tris, train_frames = load_3dmm_assets(
        data_dir, args.model_dir
    )
    lip_frame_ids, lip_labels = load_cluster_assignment(
        args.lip_cluster_dir, args.lip_num_clusters
    )
    eye_frame_ids, eye_labels = load_cluster_assignment(
        args.eye_cluster_dir, MODALITY_K["eye"]
    )

    summary = {
        "subject": subject,
        "baseline": {},
        "lip": {},
        "eye": {},
    }

    print("=" * 88)
    print("STAGE2 SEMANTIC POINT MASK EXTRACTION")
    print("script_version    :", SCRIPT_VERSION)
    print("=" * 88)
    print("subject          :", subject)
    print("data_dir         :", data_dir)
    print("baseline_ply     :", baseline_ply)
    print("model_dir        :", args.model_dir)
    print("stage1_root      :", stage1_root)
    print("lip_cluster_dir  :", args.lip_cluster_dir)
    print("eye_cluster_dir  :", args.eye_cluster_dir)
    print("stage1_iteration :", args.stage1_iteration)
    print("baseline_mean    :", args.baseline_mean_mode)
    print("out_root         :", out_root)
    print("=" * 88)

    # -------------------------------------------------------------------------
    # Baseline: full training-set mean mesh, save BOTH lip and eye masks.
    # -------------------------------------------------------------------------
    if args.baseline_mean_mode == "all_track":
        # EXACTLY matches the previously used selector:
        # canonical_mesh = track_params["vertices"].mean(axis=0)
        baseline_img_ids = np.arange(vertices.shape[0], dtype=np.int64)
        baseline_mean_source = "all track_params vertices (previous-selector compatible)"
    else:
        baseline_img_ids = np.unique(
            np.asarray(
                [int(frame["img_id"]) for frame in train_frames],
                dtype=np.int64,
            )
        )
        baseline_mean_source = "transforms_train img_ids only"

    baseline_mesh = chunked_vertex_mean(
        vertices, baseline_img_ids, chunk_size=args.mean_chunk
    )
    baseline_xyz = load_final_gaussians(baseline_ply)

    baseline_result = semantic_masks(
        baseline_xyz,
        baseline_mesh,
        keyinds,
        tris,
        eye_band=args.eye_band,
        lip_band=args.lip_band,
        surface_gate=args.surface_gate,
        lip_mode=args.lip_mode,
    )

    baseline_out = out_root / "baseline"
    counts = save_selection(
        baseline_out,
        baseline_xyz,
        baseline_result,
        keep_lip=True,
        keep_eye=True,
        metadata_extra={
            "name": "baseline_G_base",
            "type": "baseline",
            "ply": baseline_ply,
            "mean_mesh_source": baseline_mean_source,
            "num_mean_frames": int(len(baseline_img_ids)),
        },
    )
    sanity_check_selection("baseline lip", counts["lip_count"], counts["total"])
    sanity_check_selection("baseline eye", counts["eye_count"], counts["total"])
    summary["baseline"] = counts
    print(
        f"[BASELINE] total={counts['total']} lip={counts['lip_count']} "
        f"eye={counts['eye_count']} near_face={counts['near_face']}"
    )

    # -------------------------------------------------------------------------
    # Lip canonicals: cluster-specific mean 3DMM, keep LIP only.
    # -------------------------------------------------------------------------
    for k in range(args.lip_num_clusters):
        frame_uids = lip_frame_ids[lip_labels == k]
        img_ids = frame_uids_to_img_ids(train_frames, frame_uids)
        mesh = chunked_vertex_mean(
            vertices, img_ids, chunk_size=args.mean_chunk
        )

        used_iter, ply = resolve_cluster_ply(
            stage1_root, args.lip_name, k, args.stage1_iteration
        )
        xyz = load_final_gaussians(ply)

        result = semantic_masks(
            xyz,
            mesh,
            keyinds,
            tris,
            eye_band=args.eye_band,
            lip_band=args.lip_band,
            surface_gate=args.surface_gate,
            lip_mode=args.lip_mode,
        )

        out_dir = out_root / args.lip_name / f"cluster_{k:02d}"
        counts = save_selection(
            out_dir,
            xyz,
            result,
            keep_lip=True,
            keep_eye=False,
            metadata_extra={
                "name": f"lip_cluster_{k:02d}",
                "type": "lip_canonical",
                "cluster_id": k,
                "ply": ply,
                "stage1_iteration": int(used_iter),
                "num_cluster_frames": int(len(frame_uids)),
                "frame_uids": frame_uids.astype(int).tolist(),
                "img_ids": img_ids.astype(int).tolist(),
                "mean_mesh_source": "cluster-specific fitted 3DMM mean",
            },
        )
        sanity_check_selection(
            f"lip cluster {k:02d}", counts["lip_count"], counts["total"]
        )
        summary["lip"][str(k)] = counts
        print(
            f"[LIP {k:02d}] frames={len(frame_uids):4d} "
            f"points={counts['total']:5d} selected={counts['lip_count']:5d}"
        )

    # -------------------------------------------------------------------------
    # Eye canonicals: cluster-specific mean 3DMM, keep EYE only.
    # -------------------------------------------------------------------------
    for k in range(MODALITY_K["eye"]):
        frame_uids = eye_frame_ids[eye_labels == k]
        img_ids = frame_uids_to_img_ids(train_frames, frame_uids)
        mesh = chunked_vertex_mean(
            vertices, img_ids, chunk_size=args.mean_chunk
        )

        used_iter, ply = resolve_cluster_ply(
            stage1_root, "eye", k, args.stage1_iteration
        )
        xyz = load_final_gaussians(ply)

        result = semantic_masks(
            xyz,
            mesh,
            keyinds,
            tris,
            eye_band=args.eye_band,
            lip_band=args.lip_band,
            surface_gate=args.surface_gate,
            lip_mode=args.lip_mode,
        )

        out_dir = out_root / "eye" / f"cluster_{k:02d}"
        counts = save_selection(
            out_dir,
            xyz,
            result,
            keep_lip=False,
            keep_eye=True,
            metadata_extra={
                "name": f"eye_cluster_{k:02d}",
                "type": "eye_canonical",
                "cluster_id": k,
                "ply": ply,
                "stage1_iteration": int(used_iter),
                "num_cluster_frames": int(len(frame_uids)),
                "frame_uids": frame_uids.astype(int).tolist(),
                "img_ids": img_ids.astype(int).tolist(),
                "mean_mesh_source": "cluster-specific fitted 3DMM mean",
            },
        )
        sanity_check_selection(
            f"eye cluster {k:02d}", counts["eye_count"], counts["total"]
        )
        summary["eye"][str(k)] = counts
        print(
            f"[EYE {k:02d}] frames={len(frame_uids):4d} "
            f"points={counts['total']:5d} selected={counts['eye_count']:5d}"
        )

    # One-look audit sheets across all canonicals.
    # Frontal XY contact sheets are the primary semantic audit.
    make_contact_sheet(
        [
            out_root / args.lip_name / f"cluster_{k:02d}" / "semantic_front.png"
            for k in range(args.lip_num_clusters)
        ],
        [f"Lip {k:02d}" for k in range(args.lip_num_clusters)],
        out_root / "lip_semantic_front_grid.png",
        columns=4,
    )
    make_contact_sheet(
        [
            out_root / "eye" / f"cluster_{k:02d}" / "semantic_front.png"
            for k in range(MODALITY_K["eye"])
        ],
        [f"Eye {k:02d}" for k in range(MODALITY_K["eye"])],
        out_root / "eye_semantic_front_grid.png",
        columns=3,
    )

    # Keep XZ top projections as secondary geometric diagnostics.
    make_contact_sheet(
        [
            out_root / args.lip_name / f"cluster_{k:02d}" / "semantic_top.png"
            for k in range(args.lip_num_clusters)
        ],
        [f"Lip {k:02d}" for k in range(args.lip_num_clusters)],
        out_root / "lip_semantic_top_grid.png",
        columns=4,
    )
    make_contact_sheet(
        [
            out_root / "eye" / f"cluster_{k:02d}" / "semantic_top.png"
            for k in range(MODALITY_K["eye"])
        ],
        [f"Eye {k:02d}" for k in range(MODALITY_K["eye"])],
        out_root / "eye_semantic_top_grid.png",
        columns=3,
    )

    # Summary table / audit JSON.
    with open(out_root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 88)
    print("DONE")
    print("=" * 88)
    print("Output root:", out_root)
    print("")
    print("Visual audit files are ALWAYS saved for baseline and every canonical:")
    print("  semantic_gaussians_colored.ply")
    print("  semantic_front.png   (XY)")
    print("  semantic_top.png     (XZ)")
    print("  semantic_side.png    (YZ)")
    print("  semantic_views.png   (all three)")
    print("")
    print("All-cluster contact sheets:")
    print("  lip_semantic_front_grid.png   <-- primary frontal audit (XY)")
    print("  eye_semantic_front_grid.png   <-- primary frontal audit (XY)")
    print("  lip_semantic_top_grid.png     (secondary XZ audit)")
    print("  eye_semantic_top_grid.png     (secondary XZ audit)")
    print("")
    print("Before Stage2 training, inspect at minimum:")
    print("  baseline/semantic_views.png")
    print(f"  {args.lip_name}/cluster_00/semantic_views.png")
    print("  lip_semantic_front_grid.png")
    print("  eye/cluster_00/semantic_views.png")
    print("  eye_semantic_front_grid.png")
    print("=" * 88)


if __name__ == "__main__":
    main()
