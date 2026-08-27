#!/usr/bin/env python3
"""
Geometry-based lip clustering for GaussianTalker4.

Goal
----
Replace RGB lip-crop KMeans with clustering based on fitted 3DMM mouth geometry.

Pipeline
--------
transforms_train frame UID
    -> frame["img_id"]
    -> track_params.pt["vertices"][img_id]
    -> rigid-region similarity alignment to a common canonical coordinate
    -> mouth-region 3DMM vertices
    -> flatten
    -> PCA
    -> KMeans

Important GaussianTalker detail
-------------------------------
track_params.pt["vertices"] is saved from Face_3DMM.forward_geo(), i.e. the
unposed facial geometry. Head euler/trans are stored separately. Therefore
the large head-pose transform is already absent from these vertices.

We still apply a small similarity alignment using keys_info["rigid_ids"]
when available. This removes any residual global translation/scale/rotation
while preserving the mouth expression.

Default:
  K = 8
  PCA = 16D
  full lip landmarks 48..67 define a geodesic mouth region
  up to 256 spatially distributed mouth-region vertices are used

Outputs
-------
<out_root>/train/frame_ids.npy
<out_root>/train/labels.npy
<out_root>/train/img_ids.npy
<out_root>/train/features_pca.npy
<out_root>/train/kmeans_centers_pca.npy
<out_root>/train/cluster_sizes.npy
<out_root>/train/representative_frame_ids.npy
<out_root>/train/representative_img_ids.npy
<out_root>/train/cluster_mean_lip_landmarks.npy
<out_root>/train/cluster_mean_region_xyz.npy
<out_root>/train/mouth_region_vertex_ids.npy
<out_root>/train/selected_region_vertex_ids.npy
<out_root>/train/pca_components.npy
<out_root>/train/pca_mean.npy
<out_root>/train/summary.json
<out_root>/previews/cluster_XX_mean_lip.ply
<out_root>/previews/cluster_XX_representatives.txt

The frame_ids.npy / labels.npy format is compatible with the current Stage1
cluster loader.

Example
-------
cd /home/ubuntu/code/ihjung/GaussianTalker4

PYTHONPATH=. python debugging/cluster_geolip_3dmm.py \
  --data_dir data/obama \
  --model_dir data_utils/face_tracking/3DMM \
  --out_root cluster_outputs/obama/geolip_cluster \
  --num_clusters 8 \
  --pca_dim 16
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


SEED = 6666
EPS = 1e-12

# 68-landmark convention
LIP_START = 48
LIP_END = 68  # full outer + inner lip
OUTER_LIP_START = 48
OUTER_LIP_END = 60
INNER_LIP_START = 60
INNER_LIP_END = 68


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_assets(data_dir: str, model_dir: str):
    data_dir = os.path.abspath(os.path.expanduser(data_dir))
    model_dir = os.path.abspath(os.path.expanduser(model_dir))

    track_path = os.path.join(data_dir, "track_params.pt")
    transforms_path = os.path.join(data_dir, "transforms_train.json")
    keys_path = os.path.join(model_dir, "keys_info.npy")
    topo_path = os.path.join(model_dir, "topology_info.npy")

    for p in (track_path, transforms_path, keys_path, topo_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    track = torch.load(track_path, map_location="cpu")
    if "vertices" not in track:
        raise KeyError(
            f"{track_path} has no 'vertices'. keys={list(track.keys())}"
        )

    vertices = track["vertices"]
    if torch.is_tensor(vertices):
        vertices = vertices.detach().cpu().numpy()
    vertices = np.asarray(vertices, dtype=np.float64)

    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise RuntimeError(
            f"Expected track_params['vertices']=[T,V,3], got {vertices.shape}"
        )

    with open(transforms_path, "r") as f:
        train_frames = json.load(f)["frames"]

    if len(train_frames) == 0:
        raise RuntimeError("transforms_train.json has no frames")

    img_ids = np.asarray(
        [int(frame["img_id"]) for frame in train_frames],
        dtype=np.int64,
    )
    frame_ids = np.arange(len(train_frames), dtype=np.int64)

    if img_ids.min() < 0 or img_ids.max() >= vertices.shape[0]:
        raise RuntimeError(
            f"train img_id range [{img_ids.min()},{img_ids.max()}] "
            f"outside vertices T={vertices.shape[0]}"
        )

    keys_info = np.load(keys_path, allow_pickle=True).item()
    topo_info = np.load(topo_path, allow_pickle=True).item()

    if "keyinds" not in keys_info:
        raise KeyError(f"{keys_path}: missing keyinds")
    if "tris" not in topo_info:
        raise KeyError(f"{topo_path}: missing tris")

    keyinds = np.asarray(keys_info["keyinds"], dtype=np.int64).reshape(-1)
    if len(keyinds) < 68:
        raise RuntimeError(f"Expected >=68 keyinds, got {len(keyinds)}")

    rigid_ids = None
    if "rigid_ids" in keys_info:
        rigid_ids = np.asarray(keys_info["rigid_ids"], dtype=np.int64).reshape(-1)
        rigid_ids = np.unique(rigid_ids)
        rigid_ids = rigid_ids[
            (rigid_ids >= 0) & (rigid_ids < vertices.shape[1])
        ]
        if len(rigid_ids) < 3:
            rigid_ids = None

    tris = np.asarray(topo_info["tris"], dtype=np.int64)
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise RuntimeError(f"Expected tris=[F,3], got {tris.shape}")

    if tris.min() < 0 or tris.max() >= vertices.shape[1]:
        raise RuntimeError(
            f"Topology vertex range [{tris.min()},{tris.max()}], "
            f"mesh V={vertices.shape[1]}"
        )

    return {
        "vertices_all": vertices,
        "vertices_train": vertices[img_ids],
        "frame_ids": frame_ids,
        "img_ids": img_ids,
        "train_frames": train_frames,
        "keyinds": keyinds,
        "rigid_ids": rigid_ids,
        "tris": tris,
        "track_keys": sorted(track.keys()),
        "track_path": track_path,
        "transforms_path": transforms_path,
        "keys_path": keys_path,
        "topo_path": topo_path,
    }


def similarity_align_points(src_anchor, dst_anchor, all_points):
    """
    Row-vector similarity transform:
        aligned = scale * src @ R + t
    estimated on src_anchor -> dst_anchor.
    """
    x = np.asarray(src_anchor, dtype=np.float64)
    y = np.asarray(dst_anchor, dtype=np.float64)
    p = np.asarray(all_points, dtype=np.float64)

    cx = x.mean(axis=0)
    cy = y.mean(axis=0)
    x0 = x - cx
    y0 = y - cy

    h = x0.T @ y0
    u, svals, vt = np.linalg.svd(h)

    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        svals[-1] *= -1.0
        r = u @ vt

    denom = float(np.sum(x0 * x0))
    scale = float(np.sum(svals) / max(denom, EPS))
    t = cy - scale * (cx @ r)

    aligned = scale * (p @ r) + t
    return aligned, scale, r, t


def align_train_vertices(vertices_train, rigid_ids, keyinds):
    """
    Align every frame into a common canonical coordinate.

    Preferred anchors: keys_info['rigid_ids'].
    Fallback: non-mouth 68-landmark vertices 0..47.
    """
    reference = vertices_train.mean(axis=0)

    lip_ids = set(int(x) for x in keyinds[LIP_START:LIP_END])
    if rigid_ids is not None and len(rigid_ids) >= 3:
        anchor_ids = rigid_ids
        anchor_source = "keys_info.rigid_ids"
    else:
        anchor_ids = np.asarray(
            [int(x) for x in keyinds[:48] if int(x) not in lip_ids],
            dtype=np.int64,
        )
        anchor_ids = np.unique(anchor_ids)
        if len(anchor_ids) < 3:
            raise RuntimeError("Not enough rigid/non-mouth anchors for alignment")
        anchor_source = "68-landmark non-mouth fallback"

    dst = reference[anchor_ids]
    aligned = np.empty_like(vertices_train, dtype=np.float32)
    scales = np.empty(len(vertices_train), dtype=np.float32)
    rot_degrees = np.empty(len(vertices_train), dtype=np.float32)
    trans_norms = np.empty(len(vertices_train), dtype=np.float32)

    for i in range(len(vertices_train)):
        pts, scale, r, t = similarity_align_points(
            vertices_train[i, anchor_ids],
            dst,
            vertices_train[i],
        )
        aligned[i] = pts.astype(np.float32)
        scales[i] = scale

        trace = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
        rot_degrees[i] = np.degrees(np.arccos(trace))
        trans_norms[i] = np.linalg.norm(t)

    diag = {
        "anchor_source": anchor_source,
        "num_anchor_vertices": int(len(anchor_ids)),
        "scale_mean": float(scales.mean()),
        "scale_std": float(scales.std()),
        "rotation_deg_mean": float(rot_degrees.mean()),
        "rotation_deg_p95": float(np.percentile(rot_degrees, 95)),
        "translation_norm_mean": float(trans_norms.mean()),
        "translation_norm_p95": float(np.percentile(trans_norms, 95)),
    }
    return aligned, anchor_ids, diag


def build_mesh_graph(reference_vertices, tris):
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
    length = np.linalg.norm(
        reference_vertices[u] - reference_vertices[v],
        axis=1,
    )
    good = np.isfinite(length) & (length > 0)

    u = u[good]
    v = v[good]
    length = length[good]

    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    vals = np.concatenate([length, length])

    return coo_matrix(
        (vals, (rows, cols)),
        shape=(len(reference_vertices), len(reference_vertices)),
    ).tocsr()


def landmark_cycle_spacing(reference_vertices, landmark_vertex_ids):
    ids = np.asarray(landmark_vertex_ids, dtype=np.int64)
    p = reference_vertices[ids]
    q = np.roll(p, -1, axis=0)
    d = np.linalg.norm(p - q, axis=1)
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        raise RuntimeError("Could not estimate lip landmark spacing")
    return float(np.median(d))


def geodesic_mouth_region(reference_vertices, tris, lip_ids, lip_band):
    graph = build_mesh_graph(reference_vertices, tris)

    dist = dijkstra(
        graph,
        directed=False,
        indices=np.unique(lip_ids),
        return_predecessors=False,
    )
    if dist.ndim == 2:
        dist = np.min(dist, axis=0)

    # Use OUTER lip spacing as a physically meaningful local scale.
    spacing = landmark_cycle_spacing(
        reference_vertices,
        lip_ids[:12],
    )
    threshold = float(lip_band) * spacing
    region = np.flatnonzero(dist <= threshold).astype(np.int64)

    if len(region) == 0:
        raise RuntimeError("Geodesic mouth region is empty")

    return region, spacing, threshold, dist


def farthest_point_subset(points, max_points, required_ids_local=None):
    """
    Deterministic farthest-point subset in 3D.

    points: [R,3]
    returns local indices into points.
    """
    n = len(points)
    if max_points <= 0 or n <= max_points:
        return np.arange(n, dtype=np.int64)

    pts = np.asarray(points, dtype=np.float64)
    selected = []

    if required_ids_local is not None:
        for x in np.unique(np.asarray(required_ids_local, dtype=np.int64)):
            if 0 <= x < n and int(x) not in selected:
                selected.append(int(x))

    if len(selected) == 0:
        centroid = pts.mean(axis=0)
        first = int(np.argmax(np.linalg.norm(pts - centroid, axis=1)))
        selected.append(first)

    if len(selected) >= max_points:
        return np.asarray(selected[:max_points], dtype=np.int64)

    min_dist2 = np.full(n, np.inf, dtype=np.float64)
    for idx in selected:
        d2 = np.sum((pts - pts[idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)

    chosen = np.zeros(n, dtype=bool)
    chosen[selected] = True

    while len(selected) < max_points:
        score = min_dist2.copy()
        score[chosen] = -1.0
        nxt = int(np.argmax(score))
        if score[nxt] < 0:
            break
        selected.append(nxt)
        chosen[nxt] = True
        d2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)

    return np.asarray(selected, dtype=np.int64)


def build_geometry_features(
    aligned_vertices,
    keyinds,
    tris,
    lip_band,
    max_region_vertices,
):
    reference = aligned_vertices.mean(axis=0).astype(np.float64)
    lip_ids = np.asarray(keyinds[LIP_START:LIP_END], dtype=np.int64)

    region_ids, spacing, threshold, dist = geodesic_mouth_region(
        reference, tris, lip_ids, lip_band
    )

    # Ensure all 20 lip landmark vertices survive the subset.
    id_to_local = {int(v): i for i, v in enumerate(region_ids.tolist())}
    required_local = [
        id_to_local[int(v)]
        for v in lip_ids
        if int(v) in id_to_local
    ]

    subset_local = farthest_point_subset(
        reference[region_ids],
        int(max_region_vertices),
        required_ids_local=required_local,
    )
    selected_ids = region_ids[subset_local]

    # [T,R,3] -> [T, 3R]
    region_xyz = aligned_vertices[:, selected_ids, :].astype(np.float32)
    flat = region_xyz.reshape(len(region_xyz), -1)

    return {
        "reference": reference,
        "lip_ids": lip_ids,
        "mouth_region_ids": region_ids,
        "selected_region_ids": selected_ids,
        "region_xyz": region_xyz,
        "flat_features": flat,
        "lip_spacing": spacing,
        "geodesic_threshold": threshold,
        "geodesic_distance": dist,
    }


def lip_shape_metrics(aligned_vertices, keyinds):
    """
    Simple interpretable mouth-state diagnostics per frame.
    Uses 68-landmark indices in the standard order.
    """
    lm = aligned_vertices[:, keyinds[:68], :]  # [T,68,3]

    def d(a, b):
        return np.linalg.norm(lm[:, a] - lm[:, b], axis=-1)

    mouth_width = d(48, 54)
    outer_open = (d(50, 58) + d(51, 57) + d(52, 56)) / 3.0
    inner_open = (d(61, 67) + d(62, 66) + d(63, 65)) / 3.0

    return {
        "mouth_width": mouth_width.astype(np.float32),
        "outer_opening": outer_open.astype(np.float32),
        "inner_opening": inner_open.astype(np.float32),
    }


def relabel_by_opening(labels, n_clusters, opening):
    means = []
    for k in range(n_clusters):
        vals = opening[labels == k]
        if len(vals) == 0:
            raise RuntimeError(f"Empty cluster {k}")
        means.append((float(vals.mean()), k))

    means.sort()
    old_to_new = {old: new for new, (_, old) in enumerate(means)}
    new_labels = np.asarray(
        [old_to_new[int(x)] for x in labels],
        dtype=np.int64,
    )
    return new_labels, old_to_new


def cluster_features(flat, pca_dim, n_clusters, seed):
    n, d = flat.shape
    pca_dim = min(int(pca_dim), d, n - 1)
    if pca_dim < 1:
        raise RuntimeError(f"Invalid PCA dim: {pca_dim}")

    pca = PCA(
        n_components=pca_dim,
        svd_solver="randomized",
        random_state=seed,
    )
    z = pca.fit_transform(flat).astype(np.float32)

    km = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=50,
        max_iter=500,
    )
    labels = km.fit_predict(z).astype(np.int64)

    return pca, z, km, labels


def representative_ids(z, labels, centers, n_clusters, topn):
    reps = np.full((n_clusters, topn), -1, dtype=np.int64)
    for k in range(n_clusters):
        idx = np.flatnonzero(labels == k)
        dist = np.linalg.norm(z[idx] - centers[k][None, :], axis=1)
        order = idx[np.argsort(dist)]
        m = min(topn, len(order))
        reps[k, :m] = order[:m]
    return reps


def write_ply_points(path, xyz, rgb=(220, 60, 60)):
    xyz = np.asarray(xyz, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p in xyz:
            f.write(
                f"{float(p[0])} {float(p[1])} {float(p[2])} "
                f"{rgb[0]} {rgb[1]} {rgb[2]}\n"
            )


def safe_metric(fn, x, labels):
    try:
        return float(fn(x, labels))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/obama")
    ap.add_argument(
        "--model_dir",
        default="data_utils/face_tracking/3DMM",
    )
    ap.add_argument(
        "--out_root",
        default="cluster_outputs/obama/geolip_cluster",
    )
    ap.add_argument("--num_clusters", type=int, default=8)
    ap.add_argument("--pca_dim", type=int, default=16)
    ap.add_argument(
        "--lip_band",
        type=float,
        default=1.5,
        help="Geodesic mouth-region width in outer-lip landmark spacings",
    )
    ap.add_argument(
        "--max_region_vertices",
        type=int,
        default=256,
        help="Spatially distributed mouth-region vertices used for clustering",
    )
    ap.add_argument("--representatives", type=int, default=12)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--no_similarity_alignment",
        action="store_true",
        help="Use unposed track vertices directly without residual rigid alignment",
    )
    ap.add_argument(
        "--no_sort_by_opening",
        action="store_true",
        help="Keep raw KMeans label numbering",
    )
    args = ap.parse_args()

    seed_all(args.seed)

    out_root = Path(os.path.abspath(os.path.expanduser(args.out_root)))
    train_out = out_root / "train"
    preview_out = out_root / "previews"
    train_out.mkdir(parents=True, exist_ok=True)
    preview_out.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("3DMM GEOMETRY LIP CLUSTERING")
    print("=" * 88)
    print("data_dir             :", os.path.abspath(args.data_dir))
    print("model_dir            :", os.path.abspath(args.model_dir))
    print("out_root             :", out_root)
    print("K                    :", args.num_clusters)
    print("PCA dim              :", args.pca_dim)
    print("lip geodesic band    :", args.lip_band)
    print("max region vertices  :", args.max_region_vertices)
    print("=" * 88)

    a = load_assets(args.data_dir, args.model_dir)
    v_train = a["vertices_train"]

    print("track keys           :", a["track_keys"])
    print("track vertices       :", a["vertices_all"].shape)
    print("train frames         :", len(a["frame_ids"]))
    print(
        "train img_id range   :",
        int(a["img_ids"].min()),
        "..",
        int(a["img_ids"].max()),
    )

    if args.no_similarity_alignment:
        aligned = v_train.astype(np.float32)
        align_ids = np.asarray([], dtype=np.int64)
        alignment_diag = {
            "enabled": False,
            "note": (
                "track_params['vertices'] is already unposed forward_geo geometry; "
                "no residual similarity alignment requested"
            ),
        }
    else:
        aligned, align_ids, alignment_diag = align_train_vertices(
            v_train,
            a["rigid_ids"],
            a["keyinds"],
        )
        alignment_diag["enabled"] = True

    print("alignment            :", alignment_diag)

    g = build_geometry_features(
        aligned,
        a["keyinds"],
        a["tris"],
        args.lip_band,
        args.max_region_vertices,
    )

    print("full mouth region    :", len(g["mouth_region_ids"]), "vertices")
    print("selected region      :", len(g["selected_region_ids"]), "vertices")
    print("flat geometry dim    :", g["flat_features"].shape[1])
    print("lip spacing          :", g["lip_spacing"])
    print("geodesic threshold   :", g["geodesic_threshold"])

    metrics = lip_shape_metrics(aligned, a["keyinds"])

    pca, z, km, labels_raw = cluster_features(
        g["flat_features"],
        args.pca_dim,
        args.num_clusters,
        args.seed,
    )

    # Optionally relabel cluster IDs by increasing inner-mouth opening.
    if args.no_sort_by_opening:
        labels = labels_raw
        old_to_new = {k: k for k in range(args.num_clusters)}
    else:
        labels, old_to_new = relabel_by_opening(
            labels_raw,
            args.num_clusters,
            metrics["inner_opening"],
        )

    # Reorder centers into the final label order.
    centers = np.zeros_like(km.cluster_centers_, dtype=np.float32)
    for old, new in old_to_new.items():
        centers[new] = km.cluster_centers_[old]

    sizes = np.bincount(labels, minlength=args.num_clusters)

    reps_local = representative_ids(
        z,
        labels,
        centers,
        args.num_clusters,
        args.representatives,
    )

    rep_frame_ids = np.full_like(reps_local, -1)
    rep_img_ids = np.full_like(reps_local, -1)
    valid = reps_local >= 0
    rep_frame_ids[valid] = a["frame_ids"][reps_local[valid]]
    rep_img_ids[valid] = a["img_ids"][reps_local[valid]]

    lip_ids = a["keyinds"][LIP_START:LIP_END]
    mean_lip = np.stack(
        [
            aligned[labels == k][:, lip_ids, :].mean(axis=0)
            for k in range(args.num_clusters)
        ],
        axis=0,
    ).astype(np.float32)

    mean_region = np.stack(
        [
            aligned[labels == k][:, g["selected_region_ids"], :].mean(axis=0)
            for k in range(args.num_clusters)
        ],
        axis=0,
    ).astype(np.float32)

    cluster_stats = []
    for k in range(args.num_clusters):
        mask = labels == k
        item = {
            "cluster": int(k),
            "count": int(mask.sum()),
            "ratio": float(mask.mean()),
            "mouth_width_mean": float(metrics["mouth_width"][mask].mean()),
            "mouth_width_std": float(metrics["mouth_width"][mask].std()),
            "outer_opening_mean": float(metrics["outer_opening"][mask].mean()),
            "outer_opening_std": float(metrics["outer_opening"][mask].std()),
            "inner_opening_mean": float(metrics["inner_opening"][mask].mean()),
            "inner_opening_std": float(metrics["inner_opening"][mask].std()),
            "representative_frame_ids": [
                int(x) for x in rep_frame_ids[k] if int(x) >= 0
            ],
            "representative_img_ids": [
                int(x) for x in rep_img_ids[k] if int(x) >= 0
            ],
        }
        cluster_stats.append(item)

    # Cluster quality in PCA geometry space.
    quality = {
        "silhouette": safe_metric(silhouette_score, z, labels),
        "davies_bouldin": safe_metric(davies_bouldin_score, z, labels),
        "calinski_harabasz": safe_metric(calinski_harabasz_score, z, labels),
    }

    # Save Stage1-compatible assignments.
    np.save(train_out / "frame_ids.npy", a["frame_ids"])
    np.save(train_out / "img_ids.npy", a["img_ids"])
    np.save(train_out / "labels.npy", labels)
    np.save(train_out / "labels_raw_kmeans.npy", labels_raw)
    np.save(train_out / "cluster_sizes.npy", sizes)

    # Save geometry/PCA diagnostics.
    np.save(train_out / "features_pca.npy", z)
    np.save(train_out / "kmeans_centers_pca.npy", centers)
    np.save(train_out / "pca_components.npy", pca.components_.astype(np.float32))
    np.save(train_out / "pca_mean.npy", pca.mean_.astype(np.float32))
    np.save(
        train_out / "pca_explained_variance_ratio.npy",
        pca.explained_variance_ratio_.astype(np.float32),
    )
    np.save(train_out / "mouth_region_vertex_ids.npy", g["mouth_region_ids"])
    np.save(
        train_out / "selected_region_vertex_ids.npy",
        g["selected_region_ids"],
    )
    np.save(train_out / "alignment_vertex_ids.npy", align_ids)
    np.save(train_out / "representative_frame_ids.npy", rep_frame_ids)
    np.save(train_out / "representative_img_ids.npy", rep_img_ids)
    np.save(train_out / "cluster_mean_lip_landmarks.npy", mean_lip)
    np.save(train_out / "cluster_mean_region_xyz.npy", mean_region)
    np.save(
        train_out / "lip_shape_metrics.npy",
        np.stack(
            [
                metrics["mouth_width"],
                metrics["outer_opening"],
                metrics["inner_opening"],
            ],
            axis=1,
        ).astype(np.float32),
    )

    # Small PLY previews of the cluster mean lip landmarks.
    for k in range(args.num_clusters):
        write_ply_points(
            preview_out / f"cluster_{k:02d}_mean_lip.ply",
            mean_lip[k],
        )
        with open(
            preview_out / f"cluster_{k:02d}_representatives.txt",
            "w",
        ) as f:
            f.write(f"cluster {k}\n")
            f.write(f"count {int(sizes[k])}\n")
            f.write(
                "frame_ids "
                + " ".join(
                    str(int(x))
                    for x in rep_frame_ids[k]
                    if int(x) >= 0
                )
                + "\n"
            )
            f.write(
                "img_ids "
                + " ".join(
                    str(int(x))
                    for x in rep_img_ids[k]
                    if int(x) >= 0
                )
                + "\n"
            )

    summary = {
        "method": "3DMM mouth geometry -> rigid similarity align -> PCA -> KMeans",
        "num_clusters": int(args.num_clusters),
        "pca_dim": int(z.shape[1]),
        "seed": int(args.seed),
        "train_frames": int(len(a["frame_ids"])),
        "track_vertices_shape": list(a["vertices_all"].shape),
        "frame_indexing": (
            "cluster frame_id = transforms_train local UID; "
            "geometry indexed by transforms_train[frame_id]['img_id']"
        ),
        "geometry_source": (
            "track_params['vertices']; GaussianTalker face fitting saves "
            "unposed Face_3DMM.forward_geo geometry and stores euler/trans separately"
        ),
        "alignment": alignment_diag,
        "lip_landmarks": {
            "range_68_landmark": [LIP_START, LIP_END - 1],
            "count": int(len(lip_ids)),
        },
        "mouth_region": {
            "lip_band": float(args.lip_band),
            "lip_landmark_spacing": float(g["lip_spacing"]),
            "geodesic_threshold": float(g["geodesic_threshold"]),
            "full_region_vertices": int(len(g["mouth_region_ids"])),
            "selected_vertices": int(len(g["selected_region_ids"])),
            "max_region_vertices": int(args.max_region_vertices),
        },
        "pca": {
            "input_dim": int(g["flat_features"].shape[1]),
            "output_dim": int(z.shape[1]),
            "explained_variance_ratio": [
                float(x) for x in pca.explained_variance_ratio_
            ],
            "explained_variance_cumulative": float(
                pca.explained_variance_ratio_.sum()
            ),
        },
        "kmeans": {
            "n_init": 50,
            "max_iter": 500,
            "sorted_by_inner_opening": bool(
                not args.no_sort_by_opening
            ),
            "raw_to_final_label": {
                str(int(old)): int(new)
                for old, new in old_to_new.items()
            },
            "cluster_sizes": [int(x) for x in sizes],
        },
        "quality": quality,
        "clusters": cluster_stats,
        "outputs": {
            "stage1_cluster_dir": str(train_out),
            "preview_dir": str(preview_out),
        },
    }

    with open(train_out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 88)
    print("RESULT")
    print("=" * 88)
    print("cluster sizes:", sizes.tolist())
    print(
        "PCA explained variance cumulative:",
        f"{100.0 * pca.explained_variance_ratio_.sum():.2f}%",
    )
    print("silhouette:", quality["silhouette"])
    print("davies_bouldin:", quality["davies_bouldin"])
    print("\nCluster mouth geometry (sorted by inner opening):")
    for c in cluster_stats:
        print(
            f"  C{c['cluster']:02d} "
            f"n={c['count']:4d}  "
            f"width={c['mouth_width_mean']:.5f}  "
            f"outer_open={c['outer_opening_mean']:.5f}  "
            f"inner_open={c['inner_opening_mean']:.5f}"
        )

    print("\nSaved Stage1-compatible assignments:")
    print(" ", train_out / "frame_ids.npy")
    print(" ", train_out / "labels.npy")
    print("Summary:")
    print(" ", train_out / "summary.json")
    print("=" * 88)


if __name__ == "__main__":
    main()
