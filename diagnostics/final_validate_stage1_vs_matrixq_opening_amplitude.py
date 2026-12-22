#!/usr/bin/env python3
"""
FINAL amplitude validation for GaussianTalker4 MatrixQuery.

Question
--------
The MatrixQuery diagnostic already showed:
  - point-specific Audio x Gaussian interaction exists,
  - Q -> Attention -> H -> dx propagates,
  - C0->C6 audio usually opens the predicted upper/lower lip geometry.

This script performs the final geometry-amplitude check:

    Predicted C0->C6 opening change
            VS
    Actual Stage1 GeoLip canonical C0->C6 opening change

Important
---------
Stage1 C0 and C6 have DIFFERENT Gaussian counts, so this script does NOT
create fake point-to-point correspondences.

Instead, for each Stage1 canonical independently:
  1) load its saved semantic Gaussian->nearest 3DMM mesh mapping,
  2) split semantic Lip Gaussians into upper/lower groups by mesh geodesic
     distance to standard 68-landmark upper/lower anchors,
  3) compute upper/lower centroid gap,
  4) project BOTH C0 and C6 gaps onto the SAME baseline opening axis used by
     the previous predicted-motion diagnostic.

It also reports native-axis and fitted-3DMM anchor gaps as sanity checks.

Expected paths (Obama):
  cluster_outputs/obama/geolip_cluster_k7/train
  stage1_canonical/obama/frozen_geometry/stage2_semantic_masks/geolip_k7/cluster_00
  stage1_canonical/obama/frozen_geometry/stage2_semantic_masks/geolip_k7/cluster_06
  output/obama_stage2_geolip_k7_keyid_resfix_matrixq/
      diagnostics_lip_motion_iter10000/matrixq_lip_motion_field.json
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


VERSION = "2026-08-25-final-stage1-vs-pred-opening-amplitude-v1"

UPPER_LM = np.asarray([49, 50, 51, 52, 53, 61, 62, 63], dtype=np.int64)
LOWER_LM = np.asarray([55, 56, 57, 58, 59, 65, 66, 67], dtype=np.int64)
CORNER_LM = [48, 54, 60, 64]


def load_json(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        return json.load(f)


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise RuntimeError(f"Cannot normalize vector {v}")
    return v / n


def load_cluster_assignments(cluster_dir):
    fids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labs_path = os.path.join(cluster_dir, "labels.npy")
    if not os.path.isfile(fids_path):
        raise FileNotFoundError(fids_path)
    if not os.path.isfile(labs_path):
        raise FileNotFoundError(labs_path)

    frame_ids = np.load(fids_path).astype(np.int64, copy=False)
    labels = np.load(labs_path).astype(np.int64, copy=False)

    if frame_ids.ndim != 1 or labels.ndim != 1:
        raise RuntimeError(
            f"Expected 1D frame_ids/labels, got {frame_ids.shape}, {labels.shape}"
        )
    if len(frame_ids) != len(labels):
        raise RuntimeError(
            f"frame_ids/labels mismatch: {len(frame_ids)} vs {len(labels)}"
        )

    unique = sorted(np.unique(labels).tolist())
    if unique != list(range(7)):
        raise RuntimeError(f"Expected GeoLip K7 labels 0..6, got {unique}")

    return frame_ids, labels


def load_3dmm_assets(data_dir, model_dir):
    track_path = os.path.join(data_dir, "track_params.pt")
    keys_path = os.path.join(model_dir, "keys_info.npy")
    topo_path = os.path.join(model_dir, "topology_info.npy")
    transforms_path = os.path.join(data_dir, "transforms_train.json")

    for p in (track_path, keys_path, topo_path, transforms_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    track = torch.load(track_path, map_location="cpu")
    if "vertices" not in track:
        raise KeyError(f"{track_path}: missing vertices")

    vertices = track["vertices"]
    if not torch.is_tensor(vertices):
        vertices = torch.as_tensor(vertices)
    vertices = vertices.detach().cpu()

    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise RuntimeError(
            f"Expected track vertices [T,V,3], got {tuple(vertices.shape)}"
        )

    keyinds = np.asarray(
        np.load(keys_path, allow_pickle=True).item()["keyinds"],
        dtype=np.int64,
    ).reshape(-1)
    tris = np.asarray(
        np.load(topo_path, allow_pickle=True).item()["tris"],
        dtype=np.int64,
    )

    if len(keyinds) < 68:
        raise RuntimeError(f"Expected >=68 keyinds, got {len(keyinds)}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise RuntimeError(f"Expected tris [F,3], got {tris.shape}")

    transforms = load_json(transforms_path)
    train_frames = transforms["frames"]

    return vertices, keyinds, tris, train_frames


def frame_uids_to_img_ids(train_frames, frame_uids):
    out = []
    for uid in np.asarray(frame_uids, dtype=np.int64).tolist():
        if uid < 0 or uid >= len(train_frames):
            raise IndexError(
                f"frame uid {uid} outside transforms_train [0,{len(train_frames)-1}]"
            )
        out.append(int(train_frames[uid]["img_id"]))
    return np.asarray(out, dtype=np.int64)


def chunked_vertex_mean(vertices, img_ids, chunk=64):
    img_ids = np.asarray(img_ids, dtype=np.int64)
    if len(img_ids) == 0:
        raise RuntimeError("Cannot compute mean mesh from zero frames")

    acc = torch.zeros(
        (vertices.shape[1], 3),
        dtype=torch.float64,
        device="cpu",
    )
    count = 0

    for s in range(0, len(img_ids), chunk):
        ids = torch.as_tensor(
            img_ids[s:s + chunk], dtype=torch.long, device="cpu"
        )
        x = vertices.index_select(0, ids).to(torch.float64)
        acc += x.sum(dim=0)
        count += int(x.shape[0])

    return (acc / float(count)).numpy()


def build_mesh_graph(mesh_xyz, tris):
    edges = np.concatenate(
        [
            tris[:, [0, 1]],
            tris[:, [1, 2]],
            tris[:, [2, 0]],
        ],
        axis=0,
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    u = edges[:, 0]
    v = edges[:, 1]
    length = np.linalg.norm(mesh_xyz[u] - mesh_xyz[v], axis=1)
    good = np.isfinite(length) & (length > 0)

    u = u[good]
    v = v[good]
    length = length[good]

    graph = coo_matrix(
        (
            np.concatenate([length, length]),
            (
                np.concatenate([u, v]),
                np.concatenate([v, u]),
            ),
        ),
        shape=(len(mesh_xyz), len(mesh_xyz)),
    ).tocsr()
    return graph


def multi_source_geodesic(graph, anchor_vertices):
    anchors = np.unique(np.asarray(anchor_vertices, dtype=np.int64))
    dist = dijkstra(
        graph,
        directed=False,
        indices=anchors,
        return_predecessors=False,
    )
    if dist.ndim == 1:
        return dist
    return np.min(dist, axis=0)


def load_semantic_canonical(semantic_root, cluster_id):
    d = os.path.join(
        semantic_root,
        "geolip_k7",
        f"cluster_{cluster_id:02d}",
    )
    info_path = os.path.join(d, "semantic_gaussian_info.npz")
    lip_path = os.path.join(d, "lip_indices.npy")
    meta_path = os.path.join(d, "semantic_gaussian_indices.json")

    if not os.path.isfile(info_path):
        raise FileNotFoundError(info_path)
    if not os.path.isfile(lip_path):
        raise FileNotFoundError(lip_path)

    info = np.load(info_path)
    required = ["gaussian_xyz", "nearest_mesh_vertex"]
    for k in required:
        if k not in info:
            raise KeyError(f"{info_path}: missing {k}")

    xyz = np.asarray(info["gaussian_xyz"], dtype=np.float64)
    nearest = np.asarray(info["nearest_mesh_vertex"], dtype=np.int64)
    lip_idx = np.load(lip_path).astype(np.int64, copy=False)

    if len(xyz) != len(nearest):
        raise RuntimeError(
            f"C{cluster_id}: xyz N={len(xyz)} nearest N={len(nearest)}"
        )
    if lip_idx.min() < 0 or lip_idx.max() >= len(xyz):
        raise RuntimeError(
            f"C{cluster_id}: lip indices outside canonical point range"
        )

    meta = load_json(meta_path) if os.path.isfile(meta_path) else {}

    return {
        "dir": d,
        "xyz": xyz,
        "nearest": nearest,
        "lip_idx": lip_idx,
        "meta": meta,
    }


def split_upper_lower(
    canonical,
    cluster_mesh,
    keyinds,
    tris,
    margin,
):
    """
    Assign each SEMANTIC Lip Gaussian independently.

    Gaussian -> saved nearest mesh vertex
    mesh vertex -> distance to upper/lower landmark-anchor sets.
    """
    graph = build_mesh_graph(cluster_mesh, tris)

    upper_anchor_v = keyinds[UPPER_LM]
    lower_anchor_v = keyinds[LOWER_LM]

    du_all = multi_source_geodesic(graph, upper_anchor_v)
    dl_all = multi_source_geodesic(graph, lower_anchor_v)

    lip_idx = canonical["lip_idx"]
    mesh_v = canonical["nearest"][lip_idx]

    du = du_all[mesh_v]
    dl = dl_all[mesh_v]

    finite = np.isfinite(du) & np.isfinite(dl)
    conf = np.abs(du - dl) / np.maximum(du + dl, 1e-12)

    upper_mask = finite & (du < dl) & (conf >= margin)
    lower_mask = finite & (dl < du) & (conf >= margin)
    amb_mask = ~(upper_mask | lower_mask)

    upper_idx = lip_idx[upper_mask]
    lower_idx = lip_idx[lower_mask]
    ambiguous_idx = lip_idx[amb_mask]

    if len(upper_idx) < 20 or len(lower_idx) < 20:
        raise RuntimeError(
            f"Too few groups: upper={len(upper_idx)} "
            f"lower={len(lower_idx)} ambiguous={len(ambiguous_idx)}"
        )

    upper_anchor_center = cluster_mesh[upper_anchor_v].mean(axis=0)
    lower_anchor_center = cluster_mesh[lower_anchor_v].mean(axis=0)
    native_axis = normalize(lower_anchor_center - upper_anchor_center)

    return {
        "upper_idx": upper_idx,
        "lower_idx": lower_idx,
        "ambiguous_idx": ambiguous_idx,
        "confidence": conf,
        "native_axis": native_axis,
        "upper_anchor_center": upper_anchor_center,
        "lower_anchor_center": lower_anchor_center,
    }


def canonical_gap_metrics(canonical, groups, common_axis):
    xyz = canonical["xyz"]
    up = xyz[groups["upper_idx"]].mean(axis=0)
    lo = xyz[groups["lower_idx"]].mean(axis=0)

    sep = lo - up

    common_axis = normalize(common_axis)
    native_axis = normalize(groups["native_axis"])

    return {
        "n_total": int(len(xyz)),
        "n_semantic_lip": int(len(canonical["lip_idx"])),
        "n_upper": int(len(groups["upper_idx"])),
        "n_lower": int(len(groups["lower_idx"])),
        "n_ambiguous": int(len(groups["ambiguous_idx"])),
        "upper_centroid": up.tolist(),
        "lower_centroid": lo.tolist(),
        "separation_vector": sep.tolist(),
        "euclid_gap": float(np.linalg.norm(sep)),
        "common_axis_gap": float(np.dot(sep, common_axis)),
        "native_axis_gap": float(np.dot(sep, native_axis)),
        "native_axis": native_axis.tolist(),
        "native_vs_common_axis_cos": float(np.dot(native_axis, common_axis)),
        "group_confidence_median": float(np.median(groups["confidence"])),
    }


def mesh_anchor_gap_metrics(mesh, keyinds, common_axis):
    up = mesh[keyinds[UPPER_LM]].mean(axis=0)
    lo = mesh[keyinds[LOWER_LM]].mean(axis=0)
    sep = lo - up
    native = normalize(sep)
    common = normalize(common_axis)

    return {
        "upper_anchor_center": up.tolist(),
        "lower_anchor_center": lo.tolist(),
        "euclid_gap": float(np.linalg.norm(sep)),
        "common_axis_gap": float(np.dot(sep, common)),
        "native_axis_gap": float(np.dot(sep, native)),
        "native_axis": native.tolist(),
        "native_vs_common_axis_cos": float(np.dot(native, common)),
    }


def summarize_prediction(pred_json):
    agg = pred_json.get("aggregate", {})

    def mean_of(key):
        v = agg.get(key)
        if v is None:
            raise KeyError(
                f"Prediction JSON aggregate missing key: {key}"
            )
        if isinstance(v, dict):
            return float(v["mean"])
        return float(v)

    rows = pred_json.get("rows", [])
    pair_deltas = [
        float(r["metrics"]["delta_opening_axis_gap"])
        for r in rows
        if "metrics" in r and "delta_opening_axis_gap" in r["metrics"]
    ]

    return {
        "mean_delta_opening_axis_gap": mean_of(
            "delta_opening_axis_gap"
        ),
        "std_delta_opening_axis_gap": float(
            np.std(pair_deltas) if pair_deltas else np.nan
        ),
        "min_delta_opening_axis_gap": float(
            np.min(pair_deltas) if pair_deltas else np.nan
        ),
        "max_delta_opening_axis_gap": float(
            np.max(pair_deltas) if pair_deltas else np.nan
        ),
        "pair_deltas": pair_deltas,
        "mean_relative_delta_vs_c0": mean_of(
            "delta_opening_axis_gap_rel_c0"
        ),
        "mean_translation_energy_fraction": mean_of(
            "translation_energy_fraction"
        ),
        "mean_nonrigid_energy_fraction": mean_of(
            "nonrigid_energy_fraction"
        ),
    }


def safe_ratio(a, b):
    if abs(float(b)) < 1e-12:
        return float("nan")
    return float(a / b)


def verdict(stage1_delta, pred_delta):
    if stage1_delta <= 0:
        return {
            "label": "STAGE1_CANONICAL_ORDER_NOT_OPENING",
            "message": (
                "Stage1 C6 is not more open than C0 under the same common-axis "
                "Gaussian metric. Do not blame MatrixQ amplitude yet; validate "
                "the Stage1 canonical geometry / semantic selection itself."
            ),
        }

    ratio = pred_delta / stage1_delta

    if ratio < 0:
        label = "WRONG_DIRECTION"
        msg = (
            "Predicted C0->C6 motion is opposite to the Stage1 canonical "
            "opening direction."
        )
    elif ratio < 0.25:
        label = "SEVERE_UNDERSHOOT"
        msg = (
            "The model learned the correct general opening mode, but recovers "
            "less than 25% of the Stage1 canonical opening amplitude."
        )
    elif ratio < 0.50:
        label = "STRONG_UNDERSHOOT"
        msg = (
            "The model recovers only 25-50% of the Stage1 canonical opening "
            "amplitude. Magnitude suppression is a strong explanation."
        )
    elif ratio < 0.80:
        label = "MODERATE_UNDERSHOOT"
        msg = (
            "The model recovers 50-80% of Stage1 canonical opening amplitude. "
            "Magnitude still contributes, but is unlikely to be the only issue."
        )
    elif ratio <= 1.25:
        label = "AMPLITUDE_ROUGHLY_MATCHED"
        msg = (
            "Predicted opening amplitude is broadly comparable to the Stage1 "
            "canonical difference. If render still fails, inspect other Gaussian "
            "attributes / visibility / appearance rather than Query amplitude."
        )
    else:
        label = "PREDICTED_OVERSHOOT"
        msg = (
            "Predicted opening exceeds the Stage1 canonical C0->C6 amplitude; "
            "simple xyz magnitude undershoot is not the explanation."
        )

    return {
        "label": label,
        "message": msg,
        "prediction_over_stage1_ratio": float(ratio),
        "prediction_recovery_percent": float(100.0 * ratio),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Final Stage1 canonical vs MatrixQ predicted opening amplitude validation"
    )

    ap.add_argument("--data_dir", default="data/obama")
    ap.add_argument(
        "--model_dir",
        default="data_utils/face_tracking/3DMM",
    )
    ap.add_argument(
        "--lip_cluster_dir",
        default="cluster_outputs/obama/geolip_cluster_k7/train",
    )
    ap.add_argument(
        "--semantic_root",
        default=(
            "stage1_canonical/obama/frozen_geometry/"
            "stage2_semantic_masks"
        ),
    )
    ap.add_argument(
        "--prediction_json",
        default=(
            "output/obama_stage2_geolip_k7_keyid_resfix_matrixq/"
            "diagnostics_lip_motion_iter10000/"
            "matrixq_lip_motion_field.json"
        ),
    )
    ap.add_argument("--c0", type=int, default=0)
    ap.add_argument("--c6", type=int, default=6)
    ap.add_argument("--ul_margin", type=float, default=0.10)
    ap.add_argument("--mean_chunk", type=int, default=64)
    ap.add_argument("--out_json", default="")

    args = ap.parse_args()

    for d in (
        args.data_dir,
        args.model_dir,
        args.lip_cluster_dir,
        args.semantic_root,
    ):
        if not os.path.isdir(d):
            raise FileNotFoundError(d)

    pred_json = load_json(args.prediction_json)

    upper_lower_def = pred_json.get("upper_lower_definition", {})
    if "opening_axis_upper_to_lower" not in upper_lower_def:
        raise KeyError(
            "Prediction JSON missing upper_lower_definition."
            "opening_axis_upper_to_lower"
        )

    # EXACT same common axis used by previous predicted-motion diagnostic.
    common_axis = normalize(
        upper_lower_def["opening_axis_upper_to_lower"]
    )

    frame_ids, labels = load_cluster_assignments(
        args.lip_cluster_dir
    )

    vertices, keyinds, tris, train_frames = load_3dmm_assets(
        args.data_dir,
        args.model_dir,
    )

    print("=" * 100)
    print("FINAL STAGE1 CANONICAL vs PREDICTED OPENING AMPLITUDE")
    print("version          :", VERSION)
    print("prediction_json  :", args.prediction_json)
    print("semantic_root    :", args.semantic_root)
    print("cluster_dir      :", args.lip_cluster_dir)
    print("C0/C6            :", args.c0, args.c6)
    print("common axis      :", common_axis.tolist())
    print("ul_margin        :", args.ul_margin)
    print("=" * 100)

    cluster_results = {}

    for cluster_id in [args.c0, args.c6]:
        cluster_uids = frame_ids[labels == cluster_id]
        img_ids = frame_uids_to_img_ids(
            train_frames,
            cluster_uids,
        )
        cluster_mesh = chunked_vertex_mean(
            vertices,
            img_ids,
            chunk=args.mean_chunk,
        )

        canonical = load_semantic_canonical(
            args.semantic_root,
            cluster_id,
        )
        groups = split_upper_lower(
            canonical,
            cluster_mesh,
            keyinds,
            tris,
            margin=args.ul_margin,
        )

        gmetrics = canonical_gap_metrics(
            canonical,
            groups,
            common_axis,
        )
        mmetrics = mesh_anchor_gap_metrics(
            cluster_mesh,
            keyinds,
            common_axis,
        )

        cluster_results[str(cluster_id)] = {
            "num_cluster_frames": int(len(cluster_uids)),
            "semantic_dir": canonical["dir"],
            "recorded_ply": canonical["meta"].get("ply", ""),
            "gaussian": gmetrics,
            "fitted_3dmm_anchors": mmetrics,
        }

        print("\n" + "-" * 100)
        print(f"[C{cluster_id}]")
        print("frames                 :", len(cluster_uids))
        print("canonical total points :", gmetrics["n_total"])
        print("semantic lip points    :", gmetrics["n_semantic_lip"])
        print(
            "upper/lower/ambiguous  :",
            gmetrics["n_upper"],
            gmetrics["n_lower"],
            gmetrics["n_ambiguous"],
        )
        print(
            "Gaussian common-axis gap:",
            f"{gmetrics['common_axis_gap']:.6f}",
        )
        print(
            "Gaussian native-axis gap:",
            f"{gmetrics['native_axis_gap']:.6f}",
        )
        print(
            "Native/common axis cos  :",
            f"{gmetrics['native_vs_common_axis_cos']:.6f}",
        )
        print(
            "3DMM common-axis gap    :",
            f"{mmetrics['common_axis_gap']:.6f}",
        )

    c0 = cluster_results[str(args.c0)]
    c6 = cluster_results[str(args.c6)]

    stage1_gauss_delta = (
        c6["gaussian"]["common_axis_gap"]
        - c0["gaussian"]["common_axis_gap"]
    )
    stage1_gauss_rel = safe_ratio(
        stage1_gauss_delta,
        c0["gaussian"]["common_axis_gap"],
    )

    stage1_mesh_delta = (
        c6["fitted_3dmm_anchors"]["common_axis_gap"]
        - c0["fitted_3dmm_anchors"]["common_axis_gap"]
    )
    stage1_mesh_rel = safe_ratio(
        stage1_mesh_delta,
        c0["fitted_3dmm_anchors"]["common_axis_gap"],
    )

    pred = summarize_prediction(pred_json)
    pred_delta = pred["mean_delta_opening_axis_gap"]

    recovery = safe_ratio(
        pred_delta,
        stage1_gauss_delta,
    )
    mesh_recovery = safe_ratio(
        pred_delta,
        stage1_mesh_delta,
    )

    final_verdict = verdict(
        stage1_gauss_delta,
        pred_delta,
    )

    comparison = {
        "stage1_gaussian": {
            "c0_gap": c0["gaussian"]["common_axis_gap"],
            "c6_gap": c6["gaussian"]["common_axis_gap"],
            "delta": float(stage1_gauss_delta),
            "delta_rel_c0": float(stage1_gauss_rel),
        },
        "stage1_fitted_3dmm_anchor": {
            "c0_gap": c0["fitted_3dmm_anchors"]["common_axis_gap"],
            "c6_gap": c6["fitted_3dmm_anchors"]["common_axis_gap"],
            "delta": float(stage1_mesh_delta),
            "delta_rel_c0": float(stage1_mesh_rel),
        },
        "matrixq_prediction": pred,
        "prediction_over_stage1_gaussian_ratio": float(recovery),
        "prediction_over_stage1_gaussian_percent": float(
            100.0 * recovery
        ) if np.isfinite(recovery) else float("nan"),
        "prediction_over_fitted_3dmm_ratio": float(mesh_recovery),
        "prediction_over_fitted_3dmm_percent": float(
            100.0 * mesh_recovery
        ) if np.isfinite(mesh_recovery) else float("nan"),
        "verdict": final_verdict,
    }

    result = {
        "version": VERSION,
        "method": {
            "common_opening_axis": common_axis.tolist(),
            "common_axis_source": (
                "previous MatrixQuery lip-motion diagnostic baseline "
                "upper->lower opening axis"
            ),
            "stage1_point_correspondence_assumed": False,
            "stage1_upper_lower_assignment": (
                "independent per canonical via saved Gaussian->nearest mesh "
                "vertex + geodesic distance to upper/lower 68-landmark anchors"
            ),
            "upper_landmarks_0based": UPPER_LM.tolist(),
            "lower_landmarks_0based": LOWER_LM.tolist(),
            "corner_landmarks_excluded": CORNER_LM,
            "ul_margin": float(args.ul_margin),
        },
        "clusters": cluster_results,
        "comparison": comparison,
    }

    if not args.out_json:
        out_dir = os.path.dirname(args.prediction_json)
        args.out_json = os.path.join(
            out_dir,
            "FINAL_stage1_vs_pred_opening_amplitude.json",
        )

    os.makedirs(
        os.path.dirname(args.out_json) or ".",
        exist_ok=True,
    )
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 100)
    print("FINAL COMPARISON")
    print(
        "Stage1 Gaussian C0 gap     :",
        f"{c0['gaussian']['common_axis_gap']:.6f}",
    )
    print(
        "Stage1 Gaussian C6 gap     :",
        f"{c6['gaussian']['common_axis_gap']:.6f}",
    )
    print(
        "Stage1 Gaussian C0->C6 Δ   :",
        f"{stage1_gauss_delta:+.6f}",
        f"({stage1_gauss_rel*100:+.2f}% of C0)",
    )
    print("")
    print(
        "Stage1 fitted-3DMM C0->C6 Δ:",
        f"{stage1_mesh_delta:+.6f}",
        f"({stage1_mesh_rel*100:+.2f}% of C0)",
    )
    print("")
    print(
        "MatrixQ predicted mean Δ   :",
        f"{pred_delta:+.6f}",
        f"({pred['mean_relative_delta_vs_c0']*100:+.2f}% of predicted C0)",
    )
    print(
        "Pred / Stage1 Gaussian     :",
        f"{recovery:.4f}x",
        f"= {recovery*100:.2f}%",
    )
    print(
        "Pred / fitted-3DMM anchor  :",
        f"{mesh_recovery:.4f}x",
        f"= {mesh_recovery*100:.2f}%",
    )
    print("")
    print("VERDICT:", final_verdict["label"])
    print(final_verdict["message"])
    print("")
    print("saved:", args.out_json)
    print("=" * 100)


if __name__ == "__main__":
    main()
