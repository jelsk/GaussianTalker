#!/usr/bin/env python3
"""
GaussianTalker4 MatrixQuery Lip Motion-Field Diagnostic
======================================================

Goal
----
The previous MatrixQuery diagnostic showed:

    Audio -> Q -> Attention -> H -> dx

does respond strongly, but rendered mouth opening is still weak.

This script asks the next causal question:

    Does C0 -> C6 audio produce a true NON-RIGID upper/lower lip opening,
    or mostly move the whole lip region together?

It measures:

1) Raw C0->C6 lip displacement
       D_i = dx_C6(i) - dx_C0(i)

2) Whole-lip translation component
       t = mean_i D_i

3) Translation-removed non-rigid motion
       D_centered_i = D_i - t

4) Upper/lower lip separation
   Upper/lower Gaussian groups are NOT split by world Y.
   They are assigned using the existing baseline semantic
   Gaussian -> nearest 3DMM mesh vertex mapping plus geodesic distance
   to standard 68-landmark upper/lower lip anchors.

5) Mouth-opening axis
   Defined from mean 3DMM upper-anchor centroid -> lower-anchor centroid.

6) Multiple C0/C6 audio pairs
   Uses several evenly-spaced C0 and C6 frames as diagnostic probes.
   GeoLip labels are used only to choose diagnostic audio examples.
   They are NOT fed to the model and are NOT supervision.

Dependencies
------------
Place this file under:
    /home/ubuntu/code/ihjung/GaussianTalker4/debugging/

It imports the previously created:
    debugging/diagnose_stage2_geolip_k7_keyid_resfix_matrixq.py

Expected MatrixQuery checkpoint:
    output/obama_stage2_geolip_k7_keyid_resfix_matrixq/
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent if _THIS.parent.name == "debugging" else _THIS.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from arguments import ModelParams, ModelHiddenParams
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams

from debugging.diagnose_stage2_geolip_k7_keyid_resfix_matrixq import (
    load_assignments,
    representative_frame,
    load_model,
    fixed_context,
    run_variant,
)

from debugging.diagnose_stage2_geolip_k7_keyid_audio_response import (
    camera_conditions,
)

VERSION = "2026-08-25-matrixq-lip-motion-field-v1"


# -----------------------------------------------------------------------------
# 3DMM / semantic mapping
# -----------------------------------------------------------------------------

def load_3dmm_mean_mesh(data_dir: str, model_dir: str):
    track_path = os.path.join(data_dir, "track_params.pt")
    keys_path = os.path.join(model_dir, "keys_info.npy")
    topo_path = os.path.join(model_dir, "topology_info.npy")

    for p in (track_path, keys_path, topo_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    track = torch.load(track_path, map_location="cpu")
    if "vertices" not in track:
        raise KeyError(f"{track_path}: missing 'vertices'")

    vertices = track["vertices"]
    if torch.is_tensor(vertices):
        vertices = vertices.detach().cpu().numpy()
    vertices = np.asarray(vertices, dtype=np.float64)

    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise RuntimeError(
            f"Expected track vertices [T,V,3], got {vertices.shape}"
        )

    # Match the baseline semantic-mask construction:
    # canonical mesh = mean over all track_params vertices.
    mean_mesh = vertices.mean(axis=0)

    keys_info = np.load(keys_path, allow_pickle=True).item()
    topo_info = np.load(topo_path, allow_pickle=True).item()

    if "keyinds" not in keys_info:
        raise KeyError(f"{keys_path}: missing keyinds")
    if "tris" not in topo_info:
        raise KeyError(f"{topo_path}: missing tris")

    keyinds = np.asarray(keys_info["keyinds"], dtype=np.int64)
    tris = np.asarray(topo_info["tris"], dtype=np.int64)

    if keyinds.shape[0] < 68:
        raise RuntimeError(f"Expected >=68 keyinds, got {keyinds.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise RuntimeError(f"Expected tris [T,3], got {tris.shape}")

    if tris.min() < 0 or tris.max() >= mean_mesh.shape[0]:
        raise RuntimeError(
            f"Triangle indices [{tris.min()},{tris.max()}] "
            f"outside mesh V={mean_mesh.shape[0]}"
        )

    return mean_mesh, keyinds, tris


def build_mesh_graph(mesh_xyz: np.ndarray, tris: np.ndarray):
    # EXACTLY match the semantic-mask graph construction: deduplicate
    # undirected triangle edges BEFORE building the sparse graph.
    tris = np.asarray(tris, dtype=np.int64)

    edges = np.concatenate(
        [tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]],
        axis=0,
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    u = edges[:, 0]
    v = edges[:, 1]
    lengths = np.linalg.norm(mesh_xyz[u] - mesh_xyz[v], axis=1)

    good = np.isfinite(lengths) & (lengths > 0)
    u, v, lengths = u[good], v[good], lengths[good]

    row = np.concatenate([u, v])
    col = np.concatenate([v, u])
    dat = np.concatenate([lengths, lengths])

    graph = coo_matrix(
        (dat, (row, col)),
        shape=(len(mesh_xyz), len(mesh_xyz)),
    ).tocsr()

    return graph


def multi_source_geodesic(graph, anchors):
    anchors = np.unique(np.asarray(anchors, dtype=np.int64))
    dist = dijkstra(
        graph,
        directed=False,
        indices=anchors,
        return_predecessors=False,
    )

    if dist.ndim == 1:
        return dist
    return np.min(dist, axis=0)


def load_baseline_semantic_mapping(semantic_mask_root: str, expected_n: int):
    baseline_dir = os.path.join(semantic_mask_root, "baseline")
    info_path = os.path.join(baseline_dir, "semantic_gaussian_info.npz")
    lip_idx_path = os.path.join(baseline_dir, "lip_indices.npy")

    if not os.path.isfile(info_path):
        raise FileNotFoundError(info_path)
    if not os.path.isfile(lip_idx_path):
        raise FileNotFoundError(lip_idx_path)

    info = np.load(info_path)
    if "nearest_mesh_vertex" not in info:
        raise KeyError(
            f"{info_path}: missing nearest_mesh_vertex. "
            f"keys={list(info.keys())}"
        )
    if "gaussian_xyz" not in info:
        raise KeyError(
            f"{info_path}: missing gaussian_xyz. keys={list(info.keys())}"
        )

    nearest_mesh_vertex = np.asarray(
        info["nearest_mesh_vertex"], dtype=np.int64
    )
    semantic_xyz = np.asarray(info["gaussian_xyz"], dtype=np.float32)
    lip_indices = np.load(lip_idx_path).astype(np.int64, copy=False)

    if len(nearest_mesh_vertex) != expected_n:
        raise RuntimeError(
            f"semantic nearest_mesh_vertex N={len(nearest_mesh_vertex)} "
            f"!= current G_base N={expected_n}"
        )
    if len(semantic_xyz) != expected_n:
        raise RuntimeError(
            f"semantic gaussian_xyz N={len(semantic_xyz)} "
            f"!= current G_base N={expected_n}"
        )

    return {
        "baseline_dir": baseline_dir,
        "nearest_mesh_vertex": nearest_mesh_vertex,
        "semantic_xyz": semantic_xyz,
        "lip_indices": lip_indices,
    }


def make_upper_lower_groups(
    model,
    gaussians,
    semantic,
    mesh_xyz,
    keyinds,
    tris,
    margin=0.10,
):
    """
    Standard 68-landmark convention:

      outer upper: 49,50,51,52,53
      outer lower: 55,56,57,58,59
      inner upper: 61,62,63
      inner lower: 65,66,67

    Corner landmarks 48,54,60,64 are intentionally excluded because
    they are ambiguous between upper/lower lips.

    For each baseline Lip Gaussian:
      Gaussian -> nearest mesh vertex (already saved by semantic selector)
      compare geodesic distance to upper vs lower anchor sets.

    confidence:
      |d_upper - d_lower| / (d_upper + d_lower)

    Points below --ul_margin are marked ambiguous and excluded from the
    upper/lower separation statistic.
    """
    upper_lm = np.asarray(
        [49, 50, 51, 52, 53, 61, 62, 63],
        dtype=np.int64,
    )
    lower_lm = np.asarray(
        [55, 56, 57, 58, 59, 65, 66, 67],
        dtype=np.int64,
    )

    upper_anchor_v = keyinds[upper_lm]
    lower_anchor_v = keyinds[lower_lm]

    graph = build_mesh_graph(mesh_xyz, tris)
    upper_geo = multi_source_geodesic(graph, upper_anchor_v)
    lower_geo = multi_source_geodesic(graph, lower_anchor_v)

    model_lip_global = (
        model.base_lip_indices.detach().cpu().numpy().astype(np.int64)
    )
    semantic_lip_global = semantic["lip_indices"]

    # The model and semantic selector should point to the same set.
    if set(model_lip_global.tolist()) != set(semantic_lip_global.tolist()):
        only_model = sorted(
            set(model_lip_global.tolist()) - set(semantic_lip_global.tolist())
        )
        only_sem = sorted(
            set(semantic_lip_global.tolist()) - set(model_lip_global.tolist())
        )
        raise RuntimeError(
            "Model base_lip_indices and semantic baseline lip_indices differ.\n"
            f"only_model[:10]={only_model[:10]}\n"
            f"only_sem[:10]={only_sem[:10]}"
        )

    # run_variant returns dx in model.base_lip_indices order.
    nearest = semantic["nearest_mesh_vertex"][model_lip_global]

    du = upper_geo[nearest]
    dl = lower_geo[nearest]

    finite = np.isfinite(du) & np.isfinite(dl)
    denom = np.maximum(du + dl, 1e-12)
    conf = np.abs(du - dl) / denom

    upper_mask = finite & (du < dl) & (conf >= margin)
    lower_mask = finite & (dl < du) & (conf >= margin)
    ambiguous_mask = ~(upper_mask | lower_mask)

    upper_local = np.flatnonzero(upper_mask).astype(np.int64)
    lower_local = np.flatnonzero(lower_mask).astype(np.int64)
    ambiguous_local = np.flatnonzero(ambiguous_mask).astype(np.int64)

    if len(upper_local) < 20 or len(lower_local) < 20:
        raise RuntimeError(
            "Too few confident upper/lower Lip Gaussians. "
            f"upper={len(upper_local)} lower={len(lower_local)} "
            f"ambiguous={len(ambiguous_local)} margin={margin}. "
            "Try --ul_margin 0.05."
        )

    upper_anchor_center = mesh_xyz[upper_anchor_v].mean(axis=0)
    lower_anchor_center = mesh_xyz[lower_anchor_v].mean(axis=0)

    opening_axis = lower_anchor_center - upper_anchor_center
    axis_norm = np.linalg.norm(opening_axis)
    if not np.isfinite(axis_norm) or axis_norm < 1e-12:
        raise RuntimeError("Could not construct upper->lower opening axis")
    opening_axis = opening_axis / axis_norm

    return {
        "upper_lm": upper_lm,
        "lower_lm": lower_lm,
        "upper_anchor_v": upper_anchor_v,
        "lower_anchor_v": lower_anchor_v,
        "upper_local": upper_local,
        "lower_local": lower_local,
        "ambiguous_local": ambiguous_local,
        "confidence": conf,
        "du": du,
        "dl": dl,
        "opening_axis": opening_axis.astype(np.float64),
        "upper_anchor_center": upper_anchor_center.astype(np.float64),
        "lower_anchor_center": lower_anchor_center.astype(np.float64),
        "model_lip_global": model_lip_global,
    }


# -----------------------------------------------------------------------------
# Audio probe selection
# -----------------------------------------------------------------------------

def evenly_spaced_cluster_frames(assignments, cluster_id, n):
    ids = np.asarray(
        sorted(uid for uid, c in assignments.items() if c == cluster_id),
        dtype=np.int64,
    )
    if len(ids) == 0:
        raise RuntimeError(f"No frames for cluster C{cluster_id}")

    n = max(1, min(int(n), len(ids)))
    pos = np.linspace(0, len(ids) - 1, num=n)
    pos = np.round(pos).astype(np.int64)

    # np.linspace/round can duplicate in tiny sets.
    out = []
    seen = set()
    for p in pos.tolist():
        uid = int(ids[p])
        if uid not in seen:
            out.append(uid)
            seen.add(uid)

    return out


def parse_int_list(text):
    if not text:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


# -----------------------------------------------------------------------------
# Motion metrics
# -----------------------------------------------------------------------------

def vnorm_np(x):
    return float(np.linalg.norm(np.asarray(x, dtype=np.float64)))


def safe_ratio(a, b, eps=1e-12):
    return float(a / max(abs(float(b)), eps))


def motion_field_metrics(
    base_xyz_t,
    dx_c0_t,
    dx_c6_t,
    upper_local,
    lower_local,
    opening_axis_np,
):
    """
    base_xyz_t : [Nlip,3]
    dx_c0_t    : [1,Nlip,3]
    dx_c6_t    : [1,Nlip,3]
    """
    base = base_xyz_t.detach().float()
    dx0 = dx_c0_t[0].detach().float()
    dx6 = dx_c6_t[0].detach().float()

    if base.shape != dx0.shape or dx0.shape != dx6.shape:
        raise RuntimeError(
            f"shape mismatch base={tuple(base.shape)} "
            f"dx0={tuple(dx0.shape)} dx6={tuple(dx6.shape)}"
        )

    device = base.device
    axis = torch.as_tensor(
        opening_axis_np,
        device=device,
        dtype=base.dtype,
    )
    axis = axis / torch.linalg.vector_norm(axis).clamp_min(1e-12)

    upper = torch.as_tensor(
        upper_local, device=device, dtype=torch.long
    )
    lower = torch.as_tensor(
        lower_local, device=device, dtype=torch.long
    )

    # C0 -> C6 audio-induced deformation-field difference.
    D = dx6 - dx0
    translation = D.mean(dim=0)
    D_centered = D - translation.unsqueeze(0)

    raw_sq = torch.sum(D.float() ** 2)
    centered_sq = torch.sum(D_centered.float() ** 2)
    trans_sq = D.shape[0] * torch.sum(translation.float() ** 2)

    raw_energy = float(raw_sq.item())
    nonrigid_energy = float(centered_sq.item())
    translation_energy = float(trans_sq.item())

    # Exact decomposition should hold:
    # sum ||D||^2 = sum ||D-mean(D)||^2 + N||mean(D)||^2
    decomposition_error = abs(
        raw_energy - (nonrigid_energy + translation_energy)
    ) / max(raw_energy, 1e-12)

    raw_l2 = torch.linalg.vector_norm(D, dim=-1)
    centered_l2 = torch.linalg.vector_norm(D_centered, dim=-1)

    # Directional coherence with the whole-lip translation.
    trans_norm = torch.linalg.vector_norm(translation)
    if float(trans_norm.item()) > 1e-12:
        t_hat = translation / trans_norm
        D_norm = torch.linalg.vector_norm(D, dim=-1)
        valid = D_norm > 1e-10
        if valid.any():
            cos_to_translation = (
                D[valid] @ t_hat
            ) / D_norm[valid].clamp_min(1e-12)
            cos_mean = float(cos_to_translation.mean().item())
            cos_abs_mean = float(cos_to_translation.abs().mean().item())
        else:
            cos_mean = float("nan")
            cos_abs_mean = float("nan")
    else:
        cos_mean = float("nan")
        cos_abs_mean = float("nan")

    # Deformed positions for actual geometric separation.
    p0 = base + dx0
    p6 = base + dx6

    up0 = p0.index_select(0, upper).mean(dim=0)
    lo0 = p0.index_select(0, lower).mean(dim=0)
    up6 = p6.index_select(0, upper).mean(dim=0)
    lo6 = p6.index_select(0, lower).mean(dim=0)

    sep0 = lo0 - up0
    sep6 = lo6 - up6

    sep0_euclid = torch.linalg.vector_norm(sep0)
    sep6_euclid = torch.linalg.vector_norm(sep6)

    gap0_axis = torch.dot(sep0, axis)
    gap6_axis = torch.dot(sep6, axis)

    delta_gap_axis = gap6_axis - gap0_axis
    delta_gap_euclid = sep6_euclid - sep0_euclid

    # Group-level motion: translation cancels in lower - upper.
    D_upper = D.index_select(0, upper)
    D_lower = D.index_select(0, lower)
    Du_mean = D_upper.mean(dim=0)
    Dl_mean = D_lower.mean(dim=0)

    upper_axis_motion = torch.dot(Du_mean, axis)
    lower_axis_motion = torch.dot(Dl_mean, axis)
    relative_axis_opening = lower_axis_motion - upper_axis_motion

    # Numerical identity check:
    # relative_axis_opening == delta_gap_axis.
    opening_identity_err = abs(
        float(relative_axis_opening.item())
        - float(delta_gap_axis.item())
    )

    # Per-point projected C0->C6 displacement.
    proj = D @ axis
    proj_centered = D_centered @ axis

    upper_proj = proj.index_select(0, upper)
    lower_proj = proj.index_select(0, lower)
    upper_proj_centered = proj_centered.index_select(0, upper)
    lower_proj_centered = proj_centered.index_select(0, lower)

    # For axis upper -> lower:
    #   opening tendency: upper moves negative, lower moves positive.
    upper_open_fraction = float((upper_proj_centered < 0).float().mean().item())
    lower_open_fraction = float((lower_proj_centered > 0).float().mean().item())

    # Separation of group-mean motion vectors independent of chosen axis.
    group_relative_vec = Dl_mean - Du_mean
    group_relative_norm = torch.linalg.vector_norm(group_relative_vec)

    # Translation motion projected on mouth-opening axis.
    translation_axis = torch.dot(translation, axis)

    result = {
        "n_lip": int(D.shape[0]),
        "n_upper": int(upper.numel()),
        "n_lower": int(lower.numel()),

        "raw_motion_l2_mean": float(raw_l2.mean().item()),
        "raw_motion_l2_rms": float(
            torch.sqrt(torch.mean(raw_l2 ** 2)).item()
        ),
        "translation_vector": [
            float(x) for x in translation.detach().cpu().tolist()
        ],
        "translation_norm": float(trans_norm.item()),
        "translation_axis_component": float(translation_axis.item()),

        "centered_motion_l2_mean": float(centered_l2.mean().item()),
        "centered_motion_l2_rms": float(
            torch.sqrt(torch.mean(centered_l2 ** 2)).item()
        ),

        "raw_energy": raw_energy,
        "translation_energy": translation_energy,
        "nonrigid_energy": nonrigid_energy,
        "translation_energy_fraction": safe_ratio(
            translation_energy, raw_energy
        ),
        "nonrigid_energy_fraction": safe_ratio(
            nonrigid_energy, raw_energy
        ),
        "energy_decomposition_relative_error": float(decomposition_error),

        "motion_cos_to_translation_mean": cos_mean,
        "motion_abs_cos_to_translation_mean": cos_abs_mean,

        "c0_upper_centroid": [
            float(x) for x in up0.detach().cpu().tolist()
        ],
        "c0_lower_centroid": [
            float(x) for x in lo0.detach().cpu().tolist()
        ],
        "c6_upper_centroid": [
            float(x) for x in up6.detach().cpu().tolist()
        ],
        "c6_lower_centroid": [
            float(x) for x in lo6.detach().cpu().tolist()
        ],

        "c0_upper_lower_euclid_gap": float(sep0_euclid.item()),
        "c6_upper_lower_euclid_gap": float(sep6_euclid.item()),
        "delta_upper_lower_euclid_gap": float(delta_gap_euclid.item()),

        "c0_opening_axis_gap": float(gap0_axis.item()),
        "c6_opening_axis_gap": float(gap6_axis.item()),
        "delta_opening_axis_gap": float(delta_gap_axis.item()),
        "delta_opening_axis_gap_rel_c0": safe_ratio(
            float(delta_gap_axis.item()),
            float(gap0_axis.item()),
        ),

        "upper_mean_motion_vector": [
            float(x) for x in Du_mean.detach().cpu().tolist()
        ],
        "lower_mean_motion_vector": [
            float(x) for x in Dl_mean.detach().cpu().tolist()
        ],
        "upper_axis_motion": float(upper_axis_motion.item()),
        "lower_axis_motion": float(lower_axis_motion.item()),
        "relative_axis_opening_motion": float(
            relative_axis_opening.item()
        ),
        "relative_group_motion_norm": float(group_relative_norm.item()),
        "opening_identity_error": float(opening_identity_err),

        "upper_centered_open_direction_fraction": upper_open_fraction,
        "lower_centered_open_direction_fraction": lower_open_fraction,

        "upper_centered_axis_mean": float(
            upper_proj_centered.mean().item()
        ),
        "lower_centered_axis_mean": float(
            lower_proj_centered.mean().item()
        ),
        "upper_centered_axis_abs_mean": float(
            upper_proj_centered.abs().mean().item()
        ),
        "lower_centered_axis_abs_mean": float(
            lower_proj_centered.abs().mean().item()
        ),
    }

    return result, {
        "D": D,
        "D_centered": D_centered,
        "p0": p0,
        "p6": p6,
        "axis": axis,
    }


# -----------------------------------------------------------------------------
# Simple PLY audit
# -----------------------------------------------------------------------------

def write_ascii_ply(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.uint8)

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise RuntimeError(f"bad xyz shape {xyz.shape}")
    if rgb.shape != xyz.shape:
        raise RuntimeError(f"bad rgb shape {rgb.shape}")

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

        for p, c in zip(xyz, rgb):
            f.write(
                f"{p[0]:.8f} {p[1]:.8f} {p[2]:.8f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def save_representative_audit(
    out_dir,
    base_xyz,
    aux,
    groups,
    c0_uid,
    c6_uid,
):
    n = len(base_xyz)
    rgb = np.full((n, 3), 150, dtype=np.uint8)

    # upper = red, lower = blue, ambiguous = gray
    rgb[groups["upper_local"]] = np.asarray([230, 70, 70], dtype=np.uint8)
    rgb[groups["lower_local"]] = np.asarray([70, 100, 230], dtype=np.uint8)
    rgb[groups["ambiguous_local"]] = np.asarray([150, 150, 150], dtype=np.uint8)

    p0 = aux["p0"].detach().cpu().numpy()
    p6 = aux["p6"].detach().cpu().numpy()

    write_ascii_ply(
        os.path.join(out_dir, f"probe_C0_{c0_uid}_lip.ply"),
        p0,
        rgb,
    )
    write_ascii_ply(
        os.path.join(out_dir, f"probe_C6_{c6_uid}_lip.ply"),
        p6,
        rgb,
    )

    np.savez_compressed(
        os.path.join(out_dir, "representative_motion_field.npz"),
        base_xyz=np.asarray(base_xyz, dtype=np.float32),
        c0_xyz=p0.astype(np.float32),
        c6_xyz=p6.astype(np.float32),
        displacement=aux["D"].detach().cpu().numpy().astype(np.float32),
        centered_displacement=aux["D_centered"].detach().cpu().numpy().astype(np.float32),
        upper_local=groups["upper_local"],
        lower_local=groups["lower_local"],
        ambiguous_local=groups["ambiguous_local"],
        opening_axis=groups["opening_axis"].astype(np.float32),
    )


# -----------------------------------------------------------------------------
# Aggregation
# -----------------------------------------------------------------------------

def aggregate_numeric(rows):
    keys = sorted(
        {
            k
            for row in rows
            for k, v in row["metrics"].items()
            if isinstance(v, (float, int))
            and not isinstance(v, bool)
        }
    )

    out = {}
    for key in keys:
        vals = np.asarray(
            [
                float(row["metrics"][key])
                for row in rows
                if key in row["metrics"]
                and np.isfinite(float(row["metrics"][key]))
            ],
            dtype=np.float64,
        )
        if len(vals):
            out[key] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "min": float(vals.min()),
                "max": float(vals.max()),
                "n": int(len(vals)),
            }
    return out


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="MatrixQuery C0/C6 non-rigid Lip motion diagnostic"
    )

    lp = ModelParams(ap)
    hp = ModelHiddenParams(ap)

    ap.add_argument("--configs", default="")
    ap.add_argument("--baseline_canonical_dir", default="")
    ap.add_argument("--stage1_root", default="")
    ap.add_argument("--semantic_mask_root", default="")
    ap.add_argument("--stage1_iteration", type=int, default=7999)
    ap.add_argument("--global_q_chunk_size", type=int, default=256)
    ap.add_argument("--view_q_chunk_size", type=int, default=8192)
    ap.add_argument("--knn_k", type=int, default=8)
    ap.add_argument("--knn_build_chunk", type=int, default=1024)
    ap.add_argument("--no_checkpoint_attention", action="store_true")

    ap.add_argument("--iteration", type=int, default=10000)

    ap.add_argument(
        "--model_dir",
        default="data_utils/face_tracking/3DMM",
        help="3DMM dir containing keys_info.npy/topology_info.npy",
    )
    ap.add_argument("--lip_cluster_dir", default="")

    ap.add_argument(
        "--probe_pairs",
        type=int,
        default=5,
        help="Number of evenly-spaced C0/C6 audio pairs",
    )
    ap.add_argument(
        "--context_frame_ids",
        default="",
        help=(
            "Comma-separated target frames whose eye/view context is held fixed. "
            "Default: representative C3 frame."
        ),
    )
    ap.add_argument(
        "--ul_margin",
        type=float,
        default=0.10,
        help=(
            "Upper/lower geodesic confidence margin. "
            "Corner/ambiguous points below this are excluded."
        ),
    )
    ap.add_argument("--diagnostic_dir", default="")
    ap.add_argument("--quiet", action="store_true")

    args = ap.parse_args()

    if args.configs:
        import mmcv
        args = merge_hparams(
            args,
            mmcv.Config.fromfile(args.configs),
        )

    safe_state(args.quiet)
    dataset = lp.extract(args)
    hyper = hp.extract(args)

    subject = os.path.basename(
        os.path.normpath(dataset.source_path)
    )

    if not dataset.model_path:
        raise RuntimeError(
            "Pass -m/--model_path for MatrixQuery Stage2 output"
        )

    if not args.stage1_root:
        args.stage1_root = os.path.join(
            "stage1_canonical",
            subject,
            "frozen_geometry",
        )
    if not args.semantic_mask_root:
        args.semantic_mask_root = os.path.join(
            args.stage1_root,
            "stage2_semantic_masks",
        )
    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join(
            "cluster_outputs",
            subject,
            "geolip_cluster_k7",
            "train",
        )

    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(
            dataset.model_path,
            f"diagnostics_lip_motion_iter{args.iteration}",
        )
    os.makedirs(args.diagnostic_dir, exist_ok=True)

    print("=" * 100)
    print("MATRIXQUERY LIP MOTION-FIELD DIAGNOSTIC")
    print("version            :", VERSION)
    print("model              :", dataset.model_path)
    print("iteration          :", args.iteration)
    print("subject            :", subject)
    print("semantic_mask_root :", args.semantic_mask_root)
    print("lip_cluster_dir    :", args.lip_cluster_dir)
    print("model_dir          :", args.model_dir)
    print("probe_pairs        :", args.probe_pairs)
    print("ul_margin          :", args.ul_margin)
    print("out                :", args.diagnostic_dir)
    print("=" * 100)

    assignments = load_assignments(args.lip_cluster_dir)

    gaussians, scene = load_model(dataset, hyper, args)
    model = gaussians._deformation.deformation_net
    train_set = scene.getTrainCameras()

    # ------------------------------------------------------------------
    # Load exact semantic mapping and build anatomically-defined
    # upper/lower groups.
    # ------------------------------------------------------------------
    mesh_xyz, keyinds, tris = load_3dmm_mean_mesh(
        dataset.source_path,
        args.model_dir,
    )

    semantic = load_baseline_semantic_mapping(
        args.semantic_mask_root,
        expected_n=int(gaussians.get_xyz.shape[0]),
    )

    current_xyz = gaussians.get_xyz.detach().cpu().numpy()
    semantic_xyz = semantic["semantic_xyz"]
    max_xyz_err = float(
        np.max(np.abs(current_xyz - semantic_xyz))
    )
    print("[AUDIT] current G_base vs semantic gaussian_xyz max_abs:", max_xyz_err)

    # PLY may round floats slightly; fail only on clear order/content mismatch.
    if max_xyz_err > 1e-4:
        raise RuntimeError(
            "Semantic Gaussian ordering/geometry does not match current G_base: "
            f"max_abs={max_xyz_err}"
        )

    groups = make_upper_lower_groups(
        model,
        gaussians,
        semantic,
        mesh_xyz,
        keyinds,
        tris,
        margin=args.ul_margin,
    )

    print("\n[UPPER/LOWER GROUP AUDIT]")
    print("  Lip total :", len(groups["model_lip_global"]))
    print("  Upper     :", len(groups["upper_local"]))
    print("  Lower     :", len(groups["lower_local"]))
    print("  Ambiguous :", len(groups["ambiguous_local"]))
    print("  axis upper->lower:", groups["opening_axis"].tolist())
    print(
        "  confidence median:",
        float(np.median(groups["confidence"])),
    )

    # Base positions in EXACT row order returned by run_variant dx.
    base_lip_xyz = gaussians.get_xyz.index_select(
        0,
        model.base_lip_indices,
    ).detach()

    # ------------------------------------------------------------------
    # Probe audio pairs.
    # ------------------------------------------------------------------
    c0_ids = evenly_spaced_cluster_frames(
        assignments, 0, args.probe_pairs
    )
    c6_ids = evenly_spaced_cluster_frames(
        assignments, 6, args.probe_pairs
    )

    n_pairs = min(len(c0_ids), len(c6_ids))
    c0_ids = c0_ids[:n_pairs]
    c6_ids = c6_ids[:n_pairs]

    context_ids = parse_int_list(args.context_frame_ids)
    if not context_ids:
        context_ids = [representative_frame(assignments, 3)]

    context_ids = [
        uid for uid in context_ids
        if 0 <= uid < len(train_set)
    ]
    if not context_ids:
        raise RuntimeError("No valid context_frame_ids")

    print("\n[PROBES]")
    print("  C0 audio frames:", c0_ids)
    print("  C6 audio frames:", c6_ids)
    print("  fixed contexts :", context_ids)
    print(
        "  NOTE: cluster labels only select probe audios; "
        "they are not model inputs."
    )

    rows = []
    representative_saved = False

    for context_uid in context_ids:
        ctx = fixed_context(
            model,
            gaussians,
            train_set[context_uid],
        )

        for pair_i, (c0_uid, c6_uid) in enumerate(
            zip(c0_ids, c6_ids)
        ):
            c0_aud, _, _ = camera_conditions(
                train_set[c0_uid]
            )
            c6_aud, _, _ = camera_conditions(
                train_set[c6_uid]
            )

            pred0 = run_variant(model, ctx, c0_aud)
            pred6 = run_variant(model, ctx, c6_aud)

            metrics, aux = motion_field_metrics(
                base_lip_xyz,
                pred0["dx"],
                pred6["dx"],
                groups["upper_local"],
                groups["lower_local"],
                groups["opening_axis"],
            )

            row = {
                "context_frame": int(context_uid),
                "pair_index": int(pair_i),
                "c0_frame": int(c0_uid),
                "c6_frame": int(c6_uid),
                "metrics": metrics,
            }
            rows.append(row)

            print("\n" + "-" * 100)
            print(
                f"[context={context_uid} pair={pair_i}] "
                f"C0={c0_uid} -> C6={c6_uid}"
            )
            print(
                "[RAW vs CENTERED] "
                f"raw_l2={metrics['raw_motion_l2_mean']:.6f} "
                f"translation_norm={metrics['translation_norm']:.6f} "
                f"centered_l2={metrics['centered_motion_l2_mean']:.6f}"
            )
            print(
                "[ENERGY] "
                f"translation={metrics['translation_energy_fraction']:.4f} "
                f"nonrigid={metrics['nonrigid_energy_fraction']:.4f} "
                f"cos_to_translation={metrics['motion_cos_to_translation_mean']:.4f}"
            )
            print(
                "[UPPER/LOWER GAP] "
                f"C0_axis={metrics['c0_opening_axis_gap']:.6f} "
                f"C6_axis={metrics['c6_opening_axis_gap']:.6f} "
                f"delta={metrics['delta_opening_axis_gap']:+.6f} "
                f"rel={metrics['delta_opening_axis_gap_rel_c0']:+.4f}"
            )
            print(
                "[GROUP MOTION ALONG OPEN AXIS] "
                f"upper={metrics['upper_axis_motion']:+.6f} "
                f"lower={metrics['lower_axis_motion']:+.6f} "
                f"lower-upper={metrics['relative_axis_opening_motion']:+.6f}"
            )
            print(
                "[CENTERED OPEN-DIRECTION FRACTION] "
                f"upper_negative={metrics['upper_centered_open_direction_fraction']:.3f} "
                f"lower_positive={metrics['lower_centered_open_direction_fraction']:.3f}"
            )

            if not representative_saved:
                save_representative_audit(
                    args.diagnostic_dir,
                    base_lip_xyz.detach().cpu().numpy(),
                    aux,
                    groups,
                    c0_uid,
                    c6_uid,
                )
                representative_saved = True

    aggregate = aggregate_numeric(rows)

    result = {
        "version": VERSION,
        "checkpoint": {
            "model_path": dataset.model_path,
            "iteration": int(args.iteration),
        },
        "probe_definition": {
            "c0_frames": c0_ids,
            "c6_frames": c6_ids,
            "context_frames": context_ids,
            "geoLip_labels_are_model_inputs": False,
        },
        "upper_lower_definition": {
            "method": (
                "baseline semantic Gaussian->nearest 3DMM vertex; "
                "geodesic distance to upper/lower 68-landmark anchors"
            ),
            "upper_landmarks_0based": groups["upper_lm"].tolist(),
            "lower_landmarks_0based": groups["lower_lm"].tolist(),
            "corner_landmarks_excluded": [48, 54, 60, 64],
            "confidence_margin": float(args.ul_margin),
            "n_lip": int(len(groups["model_lip_global"])),
            "n_upper": int(len(groups["upper_local"])),
            "n_lower": int(len(groups["lower_local"])),
            "n_ambiguous": int(len(groups["ambiguous_local"])),
            "opening_axis_upper_to_lower": groups["opening_axis"].tolist(),
            "semantic_current_xyz_max_abs_error": max_xyz_err,
        },
        "rows": rows,
        "aggregate": aggregate,
    }

    out_json = os.path.join(
        args.diagnostic_dir,
        "matrixq_lip_motion_field.json",
    )
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    def agg_mean(k):
        d = aggregate.get(k)
        return float("nan") if d is None else d["mean"]

    print("\n" + "=" * 100)
    print("FINAL AGGREGATE")
    print(
        "translation_energy_fraction : "
        f"{agg_mean('translation_energy_fraction'):.6f}"
    )
    print(
        "nonrigid_energy_fraction    : "
        f"{agg_mean('nonrigid_energy_fraction'):.6f}"
    )
    print(
        "raw_motion_l2_mean          : "
        f"{agg_mean('raw_motion_l2_mean'):.6f}"
    )
    print(
        "centered_motion_l2_mean     : "
        f"{agg_mean('centered_motion_l2_mean'):.6f}"
    )
    print(
        "delta_opening_axis_gap      : "
        f"{agg_mean('delta_opening_axis_gap'):+.6f}"
    )
    print(
        "delta_opening_axis_gap_rel  : "
        f"{agg_mean('delta_opening_axis_gap_rel_c0'):+.6f}"
    )
    print(
        "upper axis motion           : "
        f"{agg_mean('upper_axis_motion'):+.6f}"
    )
    print(
        "lower axis motion           : "
        f"{agg_mean('lower_axis_motion'):+.6f}"
    )
    print(
        "upper correct dir fraction  : "
        f"{agg_mean('upper_centered_open_direction_fraction'):.6f}"
    )
    print(
        "lower correct dir fraction  : "
        f"{agg_mean('lower_centered_open_direction_fraction'):.6f}"
    )

    print("\nINTERPRETATION")
    print(
        "A) translation fraction high + nonrigid fraction low "
        "=> C0/C6 mostly shifts the whole lip together."
    )
    print(
        "B) nonrigid fraction high but delta_opening_axis_gap ~ 0 "
        "=> non-rigid motion exists, but it is not organized as mouth opening."
    )
    print(
        "C) delta_opening_axis_gap > 0 consistently and upper/lower direction "
        "fractions are high, yet render still fails "
        "=> inspect scale/rotation/opacity, rasterization visibility, "
        "or magnitude versus GT geometry."
    )
    print(
        "D) delta_opening_axis_gap <= 0 or unstable across probe pairs "
        "=> Audio->dx is strong but learned deformation mode is wrong; "
        "this strengthens the case that V=F / retrieval representation "
        "does not encode a useful motion basis."
    )
    print("\nsaved:", out_json)
    print(
        "PLY audit:",
        os.path.join(args.diagnostic_dir, "probe_C0_*_lip.ply"),
        "and probe_C6_*_lip.ply",
    )
    print(
        "NPZ audit:",
        os.path.join(
            args.diagnostic_dir,
            "representative_motion_field.npz",
        ),
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
