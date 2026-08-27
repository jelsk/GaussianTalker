#!/usr/bin/env python3
"""
GaussianTalker4 Stage2 Semantic-V2 diagnostic suite.

This script does NOT modify the trained model. It loads the final Stage2 checkpoint
and measures the main failure hypotheses for:
  - static / weak lip motion,
  - missing blink,
  - mouth corruption during transitions.

Diagnostics
-----------
A. Input/condition sanity
   - raw AU45 variation
   - Audio/Eye/View embedding norms and temporal variation
   - F_base norm vs condition-embedding norm

B. Branch sensitivity
   - Lip branch response to normal / zero / swapped audio
   - Eye branch response to normal / forced-open / forced-blink AU45

C. Canonical-selection behavior
   - attention mass aggregated by canonical cluster
   - top-1 canonical accuracy against known Stage0 train labels
   - target canonical mass and normalized entropy

D. Point-level spatial behavior
   - for sampled Lip/Eye queries, distance to the highest-attention memory point
   - compare that distance with the nearest available semantic memory point

E. Fusion shortcut probe
   - fusion first-layer weight norm by Lip/Eye/View block
   - actual Lip-vs-View contribution at lip points
   - actual Eye-vs-View contribution at eye points

F. Canonical geometry separation
   - symmetric sampled Chamfer matrices between Lip canonicals
   - symmetric sampled Chamfer matrices between Eye canonicals
   - baseline-to-canonical semantic geometry distances

G. Deformation-sequence spike probe
   - frame-wise delta xyz / scale / rotation / opacity statistics
   - robust spike ranking for the selected test/train sequence

H. Counterfactual render audit
   - normal
   - audio zero
   - audio swapped
   - eye forced open
   - eye forced blink

Outputs
-------
<model_path>/diagnostics_stage2_v2/
  diagnostic_summary.json
  condition_embeddings.csv
  cluster_attention_probe.csv
  branch_sensitivity.csv
  spatial_attention_probe.csv
  fusion_probe.json
  canonical_geometry.json
  lip_chamfer_matrix.npy
  eye_chamfer_matrix.npy
  lip_chamfer_matrix.png
  eye_chamfer_matrix.png
  deformation_sequence.csv
  deformation_spikes.png
  top_deformation_spikes.json
  counterfactual/
      frame_XXXXX.png
"""

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

# Allow this file to live either in the repo root or in <repo>/debugging/.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent if _THIS_DIR.name == "debugging" else _THIS_DIR
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from arguments import (
    ModelParams,
    PipelineParams,
    ModelHiddenParams,
    get_combined_args,
)
from gaussian_renderer import render_from_batch
from scene import Scene, GaussianModel
from utils.general_utils import safe_state

# Reuse the exact renderer-side Stage2 checkpoint installation logic that was
# already used to render the trained semantic model.
from render_stage2_semantic_multicanonical import load_semantic_stage2


DIAG_VERSION = "2026-08-22-stage2-semantic-v2-diagnostic-v2"


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def ensure_tensor(x, device="cuda", dtype=torch.float32):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def camera_conditions(camera, device="cuda"):
    aud = camera.aud_f
    if not torch.is_tensor(aud):
        aud = torch.as_tensor(aud)
    aud = aud.to(device=device, dtype=torch.float32)
    if aud.dim() == 4 and aud.shape[0] == 1:
        aud = aud[0]
    if aud.dim() != 3:
        raise RuntimeError(
            f"Expected camera.aud_f=[8,29,16] (or [1,8,29,16]), got {tuple(aud.shape)}"
        )
    aud = aud.unsqueeze(0)  # [1,8,29,16]

    eye = camera.eye_f
    if torch.is_tensor(eye):
        eye_t = eye.detach().to(device=device, dtype=torch.float32).reshape(-1)
        if eye_t.numel() == 0:
            raise RuntimeError("camera.eye_f is empty")
        eye_value = eye_t[0]
    else:
        eye_value = torch.tensor(float(eye), device=device, dtype=torch.float32)
    eye = eye_value.reshape(1, 1)

    R = ensure_tensor(camera.R, device=device).reshape(-1)
    T = ensure_tensor(camera.T, device=device).reshape(-1)
    if R.numel() != 9 or T.numel() != 3:
        raise RuntimeError(
            f"Expected R=9 and T=3 values, got R={R.numel()} T={T.numel()}"
        )
    cam = torch.cat([R, T], dim=0).reshape(1, 12)

    return aud, eye, cam


def dataset_from_split(scene, split):
    if split == "train":
        return scene.getTrainCameras()
    if split == "test":
        return scene.getTestCameras()
    raise ValueError(f"Unsupported split: {split}")


def evenly_spaced_indices(n, count):
    if n <= 0:
        return []
    count = max(1, min(int(count), n))
    if count == 1:
        return [0]
    return np.linspace(0, n - 1, count).round().astype(np.int64).tolist()


def mean_l2(x):
    if x.numel() == 0:
        return 0.0
    return float(torch.linalg.vector_norm(x, dim=-1).mean().item())


def max_l2(x):
    if x.numel() == 0:
        return 0.0
    return float(torch.linalg.vector_norm(x, dim=-1).max().item())


def relative_tensor_difference(a, b):
    diff = torch.linalg.vector_norm(a - b, dim=-1).mean()
    denom = torch.linalg.vector_norm(a, dim=-1).mean().clamp_min(1e-8)
    return float((diff / denom).item()), float(diff.item())


def cosine_similarity_rows(a, b):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    return F.cosine_similarity(a, b, dim=-1)


def normalize_xyz(xyz, xyz_min, xyz_max):
    denom = (xyz_max - xyz_min).clamp_min(1e-8)
    return 2.0 * (xyz - xyz_min) / denom - 1.0


def tensor_to_pil(img):
    # img [3,H,W]
    x = img.detach().float().cpu().clamp(0, 1)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def save_labeled_grid(images, labels, out_path):
    if len(images) != len(labels):
        raise ValueError("images/labels mismatch")
    pil_images = [tensor_to_pil(x) for x in images]
    label_h = 34
    w = max(im.width for im in pil_images)
    h = max(im.height for im in pil_images)
    canvas = Image.new("RGB", (w * len(pil_images), h + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(zip(pil_images, labels)):
        x = i * w + (w - im.width) // 2
        canvas.paste(im, (x, label_h))
        draw.text((i * w + 8, 8), str(label), fill="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


# -----------------------------------------------------------------------------
# Assignment helpers
# -----------------------------------------------------------------------------

def load_assignment(cluster_dir):
    frame_ids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")
    if not os.path.isfile(frame_ids_path):
        raise FileNotFoundError(frame_ids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)
    frame_ids = np.load(frame_ids_path).astype(np.int64)
    labels = np.load(labels_path).astype(np.int64)
    if frame_ids.ndim != 1 or labels.ndim != 1 or len(frame_ids) != len(labels):
        raise RuntimeError(
            f"Bad assignment arrays in {cluster_dir}: {frame_ids.shape}, {labels.shape}"
        )
    mapping = {int(f): int(l) for f, l in zip(frame_ids, labels)}
    return frame_ids, labels, mapping


def pick_stratified_probe_uids(assignments):
    """
    Union of one representative train frame from every Lip, Eye, and View cluster.
    This guarantees that canonical-selection diagnostics see every class at least once.
    """
    chosen = set()
    for modality, (frame_ids, labels, _) in assignments.items():
        for k in sorted(np.unique(labels).tolist()):
            candidates = frame_ids[labels == k]
            if len(candidates) == 0:
                continue
            chosen.add(int(candidates[len(candidates) // 2]))
    return sorted(chosen)


# -----------------------------------------------------------------------------
# Model setup
# -----------------------------------------------------------------------------

def load_model(dataset, hyper, pipeline, args):
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=None,
        shuffle=False,
        custom_aud=None,
    )

    load_semantic_stage2(
        dataset,
        hyper,
        args,
        scene,
        gaussians,
    )
    gaussians.eval()
    gaussians._deformation.eval()
    return gaussians, scene


def get_base_tensors(gaussians):
    return (
        gaussians.get_xyz.unsqueeze(0),
        gaussians._scaling.unsqueeze(0),
        gaussians._rotation.unsqueeze(0),
        gaussians._opacity.unsqueeze(0),
        gaussians.get_features.unsqueeze(0),
    )


# -----------------------------------------------------------------------------
# A. Condition/input diagnostics
# -----------------------------------------------------------------------------

@torch.no_grad()
def diagnose_condition_embeddings(model, gaussians, scene, split, sample_count):
    dataset = dataset_from_split(scene, split)
    indices = evenly_spaced_indices(len(dataset), sample_count)

    points, _, _, _, _ = get_base_tensors(gaussians)
    base_f = model._get_base_feature(points)
    base_lip_f = base_f.index_select(1, model.base_lip_indices)
    base_eye_f = base_f.index_select(1, model.base_eye_indices)

    rows = []
    audio_embs = []
    eye_embs = []
    cam_embs = []
    raw_eyes = []

    for idx in indices:
        camera = dataset[idx]
        aud, eye, cam = camera_conditions(camera)
        enc_a, enc_eye, enc_cam = model._encode_conditions(
            aud, eye, cam, dtype=base_f.dtype
        )

        audio_embs.append(enc_a.squeeze(0).squeeze(0).float().cpu())
        eye_embs.append(enc_eye.squeeze(0).squeeze(0).float().cpu())
        cam_embs.append(enc_cam.squeeze(0).squeeze(0).float().cpu())
        raw_eyes.append(float(eye.item()))

        rows.append(
            {
                "split": split,
                "frame_index": int(idx),
                "eye_raw": float(eye.item()),
                "audio_emb_norm": float(torch.linalg.vector_norm(enc_a).item()),
                "eye_emb_norm": float(torch.linalg.vector_norm(enc_eye).item()),
                "view_emb_norm": float(torch.linalg.vector_norm(enc_cam).item()),
            }
        )

    audio_embs = torch.stack(audio_embs, dim=0)
    eye_embs = torch.stack(eye_embs, dim=0)
    cam_embs = torch.stack(cam_embs, dim=0)

    def embedding_summary(x):
        norms = torch.linalg.vector_norm(x, dim=-1)
        if len(x) > 1:
            adjacent_cos = F.cosine_similarity(x[:-1], x[1:], dim=-1)
        else:
            adjacent_cos = torch.ones(1)
        return {
            "norm_mean": float(norms.mean().item()),
            "norm_std": float(norms.std(unbiased=False).item()),
            "feature_std_mean": float(x.std(dim=0, unbiased=False).mean().item()),
            "adjacent_cosine_mean": float(adjacent_cos.mean().item()),
            "adjacent_cosine_min": float(adjacent_cos.min().item()),
        }

    summary = {
        "split": split,
        "samples": len(indices),
        "F_base": {
            "all_point_norm_mean": mean_l2(base_f),
            "lip_point_norm_mean": mean_l2(base_lip_f),
            "eye_point_norm_mean": mean_l2(base_eye_f),
        },
        "audio_embedding": embedding_summary(audio_embs),
        "eye_embedding": embedding_summary(eye_embs),
        "view_embedding": embedding_summary(cam_embs),
        "eye_raw": {
            "min": float(np.min(raw_eyes)),
            "max": float(np.max(raw_eyes)),
            "mean": float(np.mean(raw_eyes)),
            "std": float(np.std(raw_eyes)),
        },
    }

    summary["condition_to_feature_norm_ratio"] = {
        "audio_over_lip_F": summary["audio_embedding"]["norm_mean"]
        / max(summary["F_base"]["lip_point_norm_mean"], 1e-8),
        "eye_over_eye_F": summary["eye_embedding"]["norm_mean"]
        / max(summary["F_base"]["eye_point_norm_mean"], 1e-8),
        "view_over_all_F": summary["view_embedding"]["norm_mean"]
        / max(summary["F_base"]["all_point_norm_mean"], 1e-8),
    }

    return summary, rows


# -----------------------------------------------------------------------------
# B. Branch sensitivity
# -----------------------------------------------------------------------------

@torch.no_grad()
def diagnose_branch_sensitivity(model, gaussians, scene, frame_uids, max_frames=6):
    train_set = scene.getTrainCameras()
    points, _, _, _, _ = get_base_tensors(gaussians)
    base_f = model._get_base_feature(points)

    rows = []
    use_uids = frame_uids[:max_frames]

    if len(use_uids) < 2:
        return rows

    for j, uid in enumerate(use_uids):
        camera = train_set[uid]
        swap_camera = train_set[use_uids[(j + 1) % len(use_uids)]]

        aud, eye, cam = camera_conditions(camera)
        aud_swap, _, _ = camera_conditions(swap_camera)

        enc_a, enc_eye, _ = model._encode_conditions(aud, eye, cam, base_f.dtype)
        enc_a_zero, _, _ = model._encode_conditions(
            torch.zeros_like(aud), eye, cam, base_f.dtype
        )
        enc_a_swap, _, _ = model._encode_conditions(
            aud_swap, eye, cam, base_f.dtype
        )

        lip_f = base_f.index_select(1, model.base_lip_indices)
        q_lip = lip_f + enc_a
        q_lip_zero = lip_f + enc_a_zero
        q_lip_swap = lip_f + enc_a_swap

        h_lip = model.lip_branch(q_lip)
        h_lip_zero = model.lip_branch(q_lip_zero)
        h_lip_swap = model.lip_branch(q_lip_swap)

        rel_zero, abs_zero = relative_tensor_difference(h_lip, h_lip_zero)
        rel_swap, abs_swap = relative_tensor_difference(h_lip, h_lip_swap)

        # Forced eye states use the exact current eye encoder path.
        forced_open = torch.zeros_like(eye)
        forced_blink = torch.ones_like(eye)

        enc_eye_open = model.eye_mlp(
            model.eye_encoding(forced_open).unsqueeze(1)
        )
        enc_eye_blink = model.eye_mlp(
            model.eye_encoding(forced_blink).unsqueeze(1)
        )

        eye_f = base_f.index_select(1, model.base_eye_indices)
        h_eye = model.eye_branch(eye_f + enc_eye)
        h_eye_open = model.eye_branch(eye_f + enc_eye_open)
        h_eye_blink = model.eye_branch(eye_f + enc_eye_blink)

        rel_open, abs_open = relative_tensor_difference(h_eye, h_eye_open)
        rel_blink, abs_blink = relative_tensor_difference(h_eye, h_eye_blink)
        rel_open_blink, abs_open_blink = relative_tensor_difference(
            h_eye_open, h_eye_blink
        )

        rows.append(
            {
                "frame_uid": int(uid),
                "eye_raw": float(eye.item()),
                "lip_normal_norm": mean_l2(h_lip),
                "lip_zero_audio_abs_diff": abs_zero,
                "lip_zero_audio_rel_diff": rel_zero,
                "lip_swapped_audio_abs_diff": abs_swap,
                "lip_swapped_audio_rel_diff": rel_swap,
                "eye_normal_norm": mean_l2(h_eye),
                "eye_forced_open_abs_diff": abs_open,
                "eye_forced_open_rel_diff": rel_open,
                "eye_forced_blink_abs_diff": abs_blink,
                "eye_forced_blink_rel_diff": rel_blink,
                "eye_open_vs_blink_abs_diff": abs_open_blink,
                "eye_open_vs_blink_rel_diff": rel_open_blink,
            }
        )

    return rows


# -----------------------------------------------------------------------------
# C/D. Attention cluster selection + spatial point behavior
# -----------------------------------------------------------------------------

@torch.no_grad()
def prepare_attention_cache(branch):
    if len(branch.transformer.layers) != 1:
        print(
            f"[WARN] {branch.modality}: diagnostic cluster mass uses first layer only; "
            f"n_layer={len(branch.transformer.layers)}"
        )
    key_source, _ = branch.build_key_value_sources()
    layer = branch.transformer.layers[0]
    mha = layer.enc_dec_attention
    k_proj = mha.split(mha.w_k(key_source.unsqueeze(0)))
    return {
        "key_source": key_source,
        "k_proj": k_proj,
        "mha": mha,
        "cluster_ids": branch.cluster_ids,
    }


@torch.no_grad()
def probe_attention(
    branch,
    q,
    query_xyz_norm,
    cache,
    num_query_samples,
    gt_cluster=None,
):
    q_count = q.shape[1]
    num_query_samples = min(int(num_query_samples), q_count)
    if num_query_samples <= 0:
        raise RuntimeError("num_query_samples must be > 0")

    # Deterministic spread across the semantic/full query set.
    q_idx = torch.linspace(
        0,
        q_count - 1,
        num_query_samples,
        device=q.device,
    ).round().long()
    q_small = q.index_select(1, q_idx)
    q_xyz_small = query_xyz_norm.index_select(0, q_idx)

    mha = cache["mha"]
    q_proj = mha.split(mha.w_q(q_small))
    k_proj = cache["k_proj"]

    score = torch.matmul(q_proj, k_proj.transpose(2, 3)) / math.sqrt(mha.d_head)
    prob = torch.softmax(score, dim=-1)  # [1,H,Q,M]

    K = int(branch.num_clusters)
    cluster_mass_per_query = []
    cluster_ids = cache["cluster_ids"]

    for k in range(K):
        mask = cluster_ids == k
        mass = prob[..., mask].sum(dim=-1)  # [1,H,Q]
        cluster_mass_per_query.append(mass)
    cluster_mass_per_query = torch.stack(cluster_mass_per_query, dim=-1)
    mean_cluster_mass = cluster_mass_per_query.mean(dim=(0, 1, 2))
    mean_cluster_mass = mean_cluster_mass / mean_cluster_mass.sum().clamp_min(1e-12)

    top_cluster = int(mean_cluster_mass.argmax().item())
    entropy = -(
        mean_cluster_mass.clamp_min(1e-12)
        * mean_cluster_mass.clamp_min(1e-12).log()
    ).sum()
    normalized_entropy = float(
        (entropy / math.log(K)).item()
    ) if K > 1 else 0.0

    target_mass = None
    correct = None
    if gt_cluster is not None:
        target_mass = float(mean_cluster_mass[int(gt_cluster)].item())
        correct = int(top_cluster == int(gt_cluster))

    # Spatial point behavior: average heads, then inspect top-memory point.
    prob_mean = prob.mean(dim=1).squeeze(0)  # [Q,M]
    top_memory_idx = prob_mean.argmax(dim=-1)
    top_xyz = branch.xyz_norm.index_select(0, top_memory_idx)
    top_dist = torch.linalg.vector_norm(top_xyz - q_xyz_small, dim=-1)

    # Nearest available memory point distance is the best possible spatial match.
    # Compute in manageable query chunks.
    nearest_dist = []
    mem_xyz = branch.xyz_norm
    for s in range(0, len(q_xyz_small), 32):
        d = torch.cdist(q_xyz_small[s:s + 32], mem_xyz)
        nearest_dist.append(d.min(dim=1).values)
    nearest_dist = torch.cat(nearest_dist, dim=0)

    ratio = top_dist / nearest_dist.clamp_min(1e-8)

    return {
        "top_cluster": top_cluster,
        "target_mass": target_mass,
        "correct": correct,
        "normalized_entropy": normalized_entropy,
        "cluster_mass": mean_cluster_mass.detach().cpu().tolist(),
        "spatial_top1_dist_mean_norm_xyz": float(top_dist.mean().item()),
        "spatial_top1_dist_p95_norm_xyz": float(
            torch.quantile(top_dist, 0.95).item()
        ),
        "spatial_nearest_available_dist_mean_norm_xyz": float(
            nearest_dist.mean().item()
        ),
        "spatial_top1_to_nearest_ratio_mean": float(ratio.mean().item()),
        "spatial_top1_to_nearest_ratio_median": float(ratio.median().item()),
        "sampled_queries": int(num_query_samples),
    }


@torch.no_grad()
def diagnose_attention(
    model,
    gaussians,
    scene,
    probe_uids,
    assignments,
    lip_query_samples,
    eye_query_samples,
    view_query_samples,
):
    train_set = scene.getTrainCameras()
    points, _, _, _, _ = get_base_tensors(gaussians)
    base_f = model._get_base_feature(points)
    base_xyz_norm = normalize_xyz(
        gaussians.get_xyz,
        model.xyz_min,
        model.xyz_max,
    )
    lip_xyz = base_xyz_norm.index_select(0, model.base_lip_indices)
    eye_xyz = base_xyz_norm.index_select(0, model.base_eye_indices)

    caches = {
        "lip": prepare_attention_cache(model.lip_branch),
        "eye": prepare_attention_cache(model.eye_branch),
        "view": prepare_attention_cache(model.view_branch),
    }

    rows = []
    spatial_rows = []

    for uid in tqdm(probe_uids, desc="Attention probes"):
        if uid < 0 or uid >= len(train_set):
            print(f"[WARN] train frame uid {uid} outside train set; skip")
            continue

        camera = train_set[uid]
        aud, eye, cam = camera_conditions(camera)
        enc_a, enc_eye, enc_cam = model._encode_conditions(
            aud, eye, cam, dtype=base_f.dtype
        )

        queries = {
            "lip": base_f.index_select(1, model.base_lip_indices) + enc_a,
            "eye": base_f.index_select(1, model.base_eye_indices) + enc_eye,
            "view": base_f + enc_cam,
        }
        query_xyz = {
            "lip": lip_xyz,
            "eye": eye_xyz,
            "view": base_xyz_norm,
        }
        sample_counts = {
            "lip": lip_query_samples,
            "eye": eye_query_samples,
            "view": view_query_samples,
        }

        for modality in ("lip", "eye", "view"):
            gt = assignments[modality][2].get(int(uid), None)
            branch = getattr(model, f"{modality}_branch")
            result = probe_attention(
                branch,
                queries[modality],
                query_xyz[modality],
                caches[modality],
                sample_counts[modality],
                gt_cluster=gt,
            )

            row = {
                "frame_uid": int(uid),
                "modality": modality,
                "gt_cluster": -1 if gt is None else int(gt),
                "top_cluster": result["top_cluster"],
                "correct": -1 if result["correct"] is None else result["correct"],
                "target_mass": (
                    "" if result["target_mass"] is None else result["target_mass"]
                ),
                "normalized_entropy": result["normalized_entropy"],
                "sampled_queries": result["sampled_queries"],
            }
            for k, mass in enumerate(result["cluster_mass"]):
                row[f"mass_cluster_{k:02d}"] = mass
            rows.append(row)

            if modality in ("lip", "eye"):
                spatial_rows.append(
                    {
                        "frame_uid": int(uid),
                        "modality": modality,
                        "gt_cluster": -1 if gt is None else int(gt),
                        "top_cluster": result["top_cluster"],
                        "top1_dist_mean_norm_xyz": result[
                            "spatial_top1_dist_mean_norm_xyz"
                        ],
                        "top1_dist_p95_norm_xyz": result[
                            "spatial_top1_dist_p95_norm_xyz"
                        ],
                        "nearest_available_dist_mean_norm_xyz": result[
                            "spatial_nearest_available_dist_mean_norm_xyz"
                        ],
                        "top1_to_nearest_ratio_mean": result[
                            "spatial_top1_to_nearest_ratio_mean"
                        ],
                        "top1_to_nearest_ratio_median": result[
                            "spatial_top1_to_nearest_ratio_median"
                        ],
                    }
                )

    summary = {}
    for modality in ("lip", "eye", "view"):
        mrows = [r for r in rows if r["modality"] == modality and r["correct"] != -1]
        if mrows:
            summary[modality] = {
                "frames": len(mrows),
                "top1_accuracy": float(np.mean([r["correct"] for r in mrows])),
                "target_mass_mean": float(
                    np.mean([float(r["target_mass"]) for r in mrows])
                ),
                "normalized_entropy_mean": float(
                    np.mean([r["normalized_entropy"] for r in mrows])
                ),
            }

    return summary, rows, spatial_rows


# -----------------------------------------------------------------------------
# E. Fusion shortcut probe
# -----------------------------------------------------------------------------

@torch.no_grad()
def diagnose_fusion(model, gaussians, scene, probe_uid):
    train_set = scene.getTrainCameras()
    camera = train_set[probe_uid]

    points, _, _, _, _ = get_base_tensors(gaussians)
    base_f = model._get_base_feature(points)
    aud, eye, cam = camera_conditions(camera)
    enc_a, enc_eye, enc_cam = model._encode_conditions(
        aud, eye, cam, dtype=base_f.dtype
    )

    q_lip = base_f.index_select(1, model.base_lip_indices) + enc_a
    q_eye = base_f.index_select(1, model.base_eye_indices) + enc_eye
    q_view = base_f + enc_cam

    h_lip_local = model.lip_branch(q_lip)
    h_eye_local = model.eye_branch(q_eye)
    h_view = model.view_branch(q_view)

    h_lip = torch.zeros_like(base_f).index_copy(
        1, model.base_lip_indices, h_lip_local
    )
    h_eye = torch.zeros_like(base_f).index_copy(
        1, model.base_eye_indices, h_eye_local
    )

    first = model.fusion[0]
    W = first.weight
    W_lip = W[:, 0:64]
    W_eye = W[:, 64:128]
    W_view = W[:, 128:192]

    lip_idx = model.base_lip_indices
    eye_idx = model.base_eye_indices

    def contribution(h, W_block, idx):
        x = h.index_select(1, idx)
        y = F.linear(x, W_block, bias=None)
        return mean_l2(y)

    lip_from_lip = contribution(h_lip, W_lip, lip_idx)
    lip_from_view = contribution(h_view, W_view, lip_idx)
    eye_from_eye = contribution(h_eye, W_eye, eye_idx)
    eye_from_view = contribution(h_view, W_view, eye_idx)

    return {
        "probe_frame_uid": int(probe_uid),
        "fusion_weight_frobenius": {
            "lip_block": float(torch.linalg.vector_norm(W_lip).item()),
            "eye_block": float(torch.linalg.vector_norm(W_eye).item()),
            "view_block": float(torch.linalg.vector_norm(W_view).item()),
        },
        "activation_contribution_pre_relu": {
            "at_lip_points": {
                "lip_branch": lip_from_lip,
                "view_branch": lip_from_view,
                "view_over_lip_ratio": lip_from_view / max(lip_from_lip, 1e-8),
            },
            "at_eye_points": {
                "eye_branch": eye_from_eye,
                "view_branch": eye_from_view,
                "view_over_eye_ratio": eye_from_view / max(eye_from_eye, 1e-8),
            },
        },
        "branch_hidden_norms": {
            "lip_local": mean_l2(h_lip_local),
            "eye_local": mean_l2(h_eye_local),
            "view_all": mean_l2(h_view),
            "view_at_lip": mean_l2(h_view.index_select(1, lip_idx)),
            "view_at_eye": mean_l2(h_view.index_select(1, eye_idx)),
        },
    }


# -----------------------------------------------------------------------------
# F. Canonical geometry separation
# -----------------------------------------------------------------------------

def split_branch_xyz(branch):
    chunks = []
    start = 0
    for n in branch.point_counts:
        end = start + int(n)
        chunks.append(branch.xyz_norm[start:end])
        start = end
    if start != branch.xyz_norm.shape[0]:
        raise RuntimeError(
            f"{branch.modality}: point_counts do not sum to xyz memory"
        )
    return chunks


def deterministic_sample(x, max_points):
    if len(x) <= max_points:
        return x
    idx = torch.linspace(
        0,
        len(x) - 1,
        max_points,
        device=x.device,
    ).round().long()
    return x.index_select(0, idx)


@torch.no_grad()
def symmetric_sampled_chamfer(a, b, max_points=512):
    a = deterministic_sample(a, max_points)
    b = deterministic_sample(b, max_points)
    # Keep memory low even if max_points is changed upward.
    a_to_b = []
    for s in range(0, len(a), 256):
        d = torch.cdist(a[s:s + 256], b)
        a_to_b.append(d.min(dim=1).values)
    a_to_b = torch.cat(a_to_b)

    b_to_a = []
    for s in range(0, len(b), 256):
        d = torch.cdist(b[s:s + 256], a)
        b_to_a.append(d.min(dim=1).values)
    b_to_a = torch.cat(b_to_a)

    return float(0.5 * (a_to_b.mean() + b_to_a.mean()).item())


@torch.no_grad()
def canonical_geometry_diagnostics(model, gaussians, sample_points):
    base_xyz_norm = normalize_xyz(
        gaussians.get_xyz,
        model.xyz_min,
        model.xyz_max,
    )
    base_semantic = {
        "lip": base_xyz_norm.index_select(0, model.base_lip_indices),
        "eye": base_xyz_norm.index_select(0, model.base_eye_indices),
    }

    result = {}

    matrices = {}
    for modality in ("lip", "eye"):
        branch = getattr(model, f"{modality}_branch")
        clusters = split_branch_xyz(branch)
        K = len(clusters)
        matrix = np.zeros((K, K), dtype=np.float32)

        for i in tqdm(range(K), desc=f"{modality} geometry"):
            for j in range(i + 1, K):
                d = symmetric_sampled_chamfer(
                    clusters[i],
                    clusters[j],
                    max_points=sample_points,
                )
                matrix[i, j] = matrix[j, i] = d

        baseline_dist = [
            symmetric_sampled_chamfer(
                base_semantic[modality],
                x,
                max_points=sample_points,
            )
            for x in clusters
        ]

        centroids = [
            x.mean(dim=0).detach().cpu().tolist()
            for x in clusters
        ]
        extents = [
            (x.max(dim=0).values - x.min(dim=0).values).detach().cpu().tolist()
            for x in clusters
        ]

        off_diag = matrix[np.triu_indices(K, k=1)]
        result[modality] = {
            "num_clusters": K,
            "baseline_to_cluster_chamfer_norm_xyz": baseline_dist,
            "pairwise_chamfer_offdiag_mean_norm_xyz": (
                float(off_diag.mean()) if len(off_diag) else 0.0
            ),
            "pairwise_chamfer_offdiag_min_norm_xyz": (
                float(off_diag.min()) if len(off_diag) else 0.0
            ),
            "pairwise_chamfer_offdiag_max_norm_xyz": (
                float(off_diag.max()) if len(off_diag) else 0.0
            ),
            "centroid_norm_xyz": centroids,
            "extent_norm_xyz": extents,
        }
        matrices[modality] = matrix

    return result, matrices


def save_matrix_plot(matrix, title, path):
    fig, ax = plt.subplots(figsize=(8, 7), dpi=160)
    im = ax.imshow(matrix)
    ax.set_title(title)
    ax.set_xlabel("Canonical cluster")
    ax.set_ylabel("Canonical cluster")
    fig.colorbar(im, ax=ax, label="Symmetric sampled Chamfer (normalized xyz)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# G. Deformation sequence spike probe
# -----------------------------------------------------------------------------

def robust_zscore(values):
    x = np.asarray(values, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad
    if scale < 1e-12:
        std = np.std(x)
        scale = std if std > 1e-12 else 1.0
    return (x - med) / scale


@torch.no_grad()
def deformation_sequence_diagnostics(
    model,
    gaussians,
    scene,
    split,
    start,
    frame_count,
    stride,
):
    dataset = dataset_from_split(scene, split)
    all_indices = list(
        range(
            max(0, int(start)),
            min(len(dataset), int(start) + int(frame_count) * int(stride)),
            int(stride),
        )
    )

    points, scales, rotations, opacity, shs = get_base_tensors(gaussians)
    lip_idx = model.base_lip_indices
    eye_idx = model.base_eye_indices

    rows = []
    for idx in tqdm(all_indices, desc=f"Deformation sequence ({split})"):
        camera = dataset[idx]
        aud, eye, cam = camera_conditions(camera)
        pts_o, scales_o, rot_o, op_o, sh_o, _ = gaussians._deformation(
            points,
            scales,
            rotations,
            opacity,
            shs,
            aud,
            eye,
            cam,
        )

        dx = pts_o - points[:, :, :3]
        ds = scales_o - scales[:, :, :3]
        dr = rot_o - rotations[:, :, :4]
        do = op_o - opacity[:, :, :1]

        def region_stats(idx_tensor, prefix):
            dx_r = dx.index_select(1, idx_tensor)
            ds_r = ds.index_select(1, idx_tensor)
            dr_r = dr.index_select(1, idx_tensor)
            do_r = do.index_select(1, idx_tensor)
            return {
                f"{prefix}_dx_mean": mean_l2(dx_r),
                f"{prefix}_dx_max": max_l2(dx_r),
                f"{prefix}_ds_mean": mean_l2(ds_r),
                f"{prefix}_ds_max": max_l2(ds_r),
                f"{prefix}_dr_mean": mean_l2(dr_r),
                f"{prefix}_dr_max": max_l2(dr_r),
                f"{prefix}_do_abs_mean": float(do_r.abs().mean().item()),
                f"{prefix}_do_abs_max": float(do_r.abs().max().item()),
            }

        row = {
            "split": split,
            "frame_index": int(idx),
            "eye_raw": float(eye.item()),
        }
        row.update(region_stats(lip_idx, "lip"))
        row.update(region_stats(eye_idx, "eye"))
        rows.append(row)

    spike_columns = [
        "lip_dx_max",
        "lip_ds_max",
        "lip_dr_max",
        "lip_do_abs_max",
        "eye_dx_max",
        "eye_ds_max",
        "eye_dr_max",
        "eye_do_abs_max",
    ]

    if rows:
        z_stack = np.stack(
            [
                robust_zscore([float(r[c]) for r in rows])
                for c in spike_columns
            ],
            axis=1,
        )
        spike_score = np.max(z_stack, axis=1)
        for r, s in zip(rows, spike_score):
            r["robust_spike_score"] = float(s)

        ranked = sorted(
            rows,
            key=lambda x: x["robust_spike_score"],
            reverse=True,
        )
        top = ranked[: min(10, len(ranked))]
    else:
        top = []

    return rows, top


def save_deformation_plot(rows, path):
    if not rows:
        return
    x = [r["frame_index"] for r in rows]

    fig, ax = plt.subplots(figsize=(12, 6), dpi=160)
    ax.plot(x, [r["lip_dx_max"] for r in rows], label="lip dx max")
    ax.plot(x, [r["lip_ds_max"] for r in rows], label="lip ds max")
    ax.plot(x, [r["eye_dx_max"] for r in rows], label="eye dx max")
    ax.plot(x, [r["eye_ds_max"] for r in rows], label="eye ds max")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Delta magnitude")
    ax.set_title("Stage2 deformation spike probe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# H. Counterfactual render audit
# -----------------------------------------------------------------------------

def clone_with_audio(camera, audio):
    c = copy.copy(camera)
    if torch.is_tensor(camera.aud_f):
        c.aud_f = audio.detach().clone().to(
            device=camera.aud_f.device,
            dtype=camera.aud_f.dtype,
        )
    else:
        c.aud_f = to_numpy(audio).copy()
    return c


def clone_with_eye(camera, value):
    c = copy.copy(camera)
    if torch.is_tensor(camera.eye_f):
        c.eye_f = torch.full_like(camera.eye_f, float(value))
    else:
        c.eye_f = float(value)
    return c


@torch.no_grad()
def render_counterfactuals(
    gaussians,
    pipeline,
    scene,
    split,
    frame_indices,
    out_dir,
):
    dataset = dataset_from_split(scene, split)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for frame_idx in tqdm(frame_indices, desc="Counterfactual renders"):
        if frame_idx < 0 or frame_idx >= len(dataset):
            continue

        cam = dataset[frame_idx]
        swap_idx = min(len(dataset) - 1, frame_idx + max(1, len(dataset) // 7))
        swap_cam = dataset[swap_idx]

        zero_audio = torch.zeros_like(
            cam.aud_f if torch.is_tensor(cam.aud_f)
            else torch.as_tensor(cam.aud_f)
        )
        swap_audio = (
            swap_cam.aud_f.detach().clone()
            if torch.is_tensor(swap_cam.aud_f)
            else torch.as_tensor(swap_cam.aud_f)
        )

        variants = [
            ("normal", cam),
            ("audio_zero", clone_with_audio(cam, zero_audio)),
            ("audio_swap", clone_with_audio(cam, swap_audio)),
            ("eye_open_0", clone_with_eye(cam, 0.0)),
            ("eye_blink_1", clone_with_eye(cam, 1.0)),
        ]

        images = []
        labels = []
        for label, vcam in variants:
            output = render_from_batch(
                [vcam],
                gaussians,
                pipeline,
                random_color=False,
                stage="fine",
                batch_size=1,
                visualize_attention=False,
                only_infer=True,
            )
            images.append(output["rendered_image_tensor"][0].detach().cpu())
            labels.append(label)

        save_labeled_grid(
            images,
            labels,
            out_dir / f"frame_{frame_idx:05d}.png",
        )


# -----------------------------------------------------------------------------
# Summary heuristics (diagnostic hints, not hard conclusions)
# -----------------------------------------------------------------------------

def build_hints(summary):
    hints = []

    cond = summary.get("condition_embedding_summary", {})
    ratios = cond.get("condition_to_feature_norm_ratio", {})
    if ratios:
        if ratios.get("audio_over_lip_F", 1.0) < 0.05:
            hints.append(
                "Audio embedding norm is much smaller than lip F_base; Q=F+A may suppress audio."
            )
        if ratios.get("eye_over_eye_F", 1.0) < 0.05:
            hints.append(
                "Eye embedding norm is much smaller than eye F_base; Q=F+E may suppress AU45."
            )

    att = summary.get("attention_cluster_summary", {})
    for modality, random_acc in [("lip", 1 / 16), ("eye", 1 / 3), ("view", 1 / 4)]:
        if modality in att:
            acc = att[modality].get("top1_accuracy", 1.0)
            ent = att[modality].get("normalized_entropy_mean", 0.0)
            if acc <= random_acc + 0.08 and ent > 0.75:
                hints.append(
                    f"{modality}: canonical attention is close to diffuse/random selection "
                    f"(acc={acc:.3f}, entropy={ent:.3f})."
                )

    fusion = summary.get("fusion_probe", {})
    act = fusion.get("activation_contribution_pre_relu", {})
    lip_ratio = act.get("at_lip_points", {}).get("view_over_lip_ratio", 0.0)
    eye_ratio = act.get("at_eye_points", {}).get("view_over_eye_ratio", 0.0)
    if lip_ratio > 2.0:
        hints.append(
            f"Fusion probe: View contribution dominates Lip at lip points "
            f"(ratio={lip_ratio:.2f})."
        )
    if eye_ratio > 2.0:
        hints.append(
            f"Fusion probe: View contribution dominates Eye at eye points "
            f"(ratio={eye_ratio:.2f})."
        )

    spatial = summary.get("spatial_attention_summary", {})
    for modality in ("lip", "eye"):
        r = spatial.get(modality, {}).get("top1_to_nearest_ratio_mean", 0.0)
        if r > 5.0:
            hints.append(
                f"{modality}: highest-attention point is spatially far from the query "
                f"relative to the nearest available point (mean ratio={r:.2f})."
            )

    sens = summary.get("branch_sensitivity_summary", {})
    if sens:
        if sens.get("lip_zero_audio_rel_diff_mean", 1.0) < 0.01:
            hints.append(
                "Lip branch changes very little when audio is zeroed; audio-conditioning collapse is possible."
            )
        if sens.get("eye_open_blink_rel_diff_mean", 1.0) < 0.01:
            hints.append(
                "Eye branch changes very little between forced open/blink AU45; eye-conditioning collapse is possible."
            )

    return hints


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Diagnose GaussianTalker4 Stage2 Semantic-V2"
    )
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyper = ModelHiddenParams(parser)

    parser.add_argument("--iteration", type=int, default=10000)
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument("--semantic_mask_root", type=str, default="")
    parser.add_argument("--stage1_iteration", type=int, default=7999)
    parser.add_argument("--q_chunk_size", type=int, default=8192)
    parser.add_argument("--cluster_embed_dim", type=int, default=16)
    parser.add_argument("--lip_cluster_dir", type=str, default="")
    parser.add_argument("--eye_cluster_dir", type=str, default="")
    parser.add_argument("--view_cluster_dir", type=str, default="")

    parser.add_argument(
        "--condition_split",
        choices=["train", "test"],
        default="test",
    )
    parser.add_argument("--condition_samples", type=int, default=64)

    parser.add_argument("--lip_query_samples", type=int, default=128)
    parser.add_argument("--eye_query_samples", type=int, default=128)
    parser.add_argument("--view_query_samples", type=int, default=64)

    parser.add_argument("--branch_sensitivity_frames", type=int, default=6)
    parser.add_argument("--geometry_sample_points", type=int, default=512)

    parser.add_argument(
        "--sequence_split",
        choices=["train", "test"],
        default="test",
    )
    parser.add_argument("--sequence_start", type=int, default=0)
    parser.add_argument("--sequence_frames", type=int, default=80)
    parser.add_argument("--sequence_stride", type=int, default=1)

    parser.add_argument(
        "--counterfactual_count",
        type=int,
        default=3,
        help="Render this many of the highest deformation-spike frames.",
    )
    parser.add_argument(
        "--skip_counterfactual_renders",
        action="store_true",
    )

    parser.add_argument(
        "--diagnostic_dir",
        type=str,
        default="",
    )
    parser.add_argument("--seed", type=int, default=6666)

    args = get_combined_args(parser)

    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams

        cfg = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, cfg)

    safe_state(args.quiet)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset = model.extract(args)
    hyper_args = hyper.extract(args)
    pipeline_args = pipeline.extract(args)

    subject = os.path.basename(os.path.normpath(dataset.source_path))

    if not args.baseline_canonical_dir:
        args.baseline_canonical_dir = os.path.join(
            "stage1_canonical",
            subject,
            "baseline",
            "point_cloud",
            "coarse_iteration_7500",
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

    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(
            dataset.model_path,
            "diagnostics_stage2_v2",
        )
    out_dir = Path(args.diagnostic_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage0 cluster labels for direct canonical-selection evaluation.
    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join(
            "cluster_outputs", subject, "lip_cluster", "train"
        )
    if not args.eye_cluster_dir:
        args.eye_cluster_dir = os.path.join(
            "cluster_outputs", subject, "eye_cluster", "train"
        )
    if not args.view_cluster_dir:
        args.view_cluster_dir = os.path.join(
            "cluster_outputs", subject, "view_cluster", "train"
        )

    assignments = {
        "lip": load_assignment(args.lip_cluster_dir),
        "eye": load_assignment(args.eye_cluster_dir),
        "view": load_assignment(args.view_cluster_dir),
    }
    probe_uids = pick_stratified_probe_uids(assignments)

    print("=" * 88)
    print("STAGE2 SEMANTIC-V2 DIAGNOSTICS")
    print("diagnostic version :", DIAG_VERSION)
    print("model              :", dataset.model_path)
    print("iteration          :", args.iteration)
    print("probe train frames :", len(probe_uids))
    print("output             :", out_dir)
    print("=" * 88)

    gaussians, scene = load_model(dataset, hyper_args, pipeline_args, args)
    stage2 = gaussians._deformation.deformation_net

    summary = {
        "diagnostic_version": DIAG_VERSION,
        "model_path": os.path.abspath(dataset.model_path),
        "iteration": int(args.iteration),
        "bank_summary": stage2.bank_summary(),
        "probe_train_frame_uids": [int(x) for x in probe_uids],
    }

    # A
    print("\n[A] Condition / embedding diagnostics")
    cond_summary, cond_rows = diagnose_condition_embeddings(
        stage2,
        gaussians,
        scene,
        args.condition_split,
        args.condition_samples,
    )
    summary["condition_embedding_summary"] = cond_summary
    write_csv(out_dir / "condition_embeddings.csv", cond_rows)

    # B
    print("\n[B] Branch counterfactual sensitivity")
    sensitivity_rows = diagnose_branch_sensitivity(
        stage2,
        gaussians,
        scene,
        probe_uids,
        max_frames=args.branch_sensitivity_frames,
    )
    write_csv(out_dir / "branch_sensitivity.csv", sensitivity_rows)

    if sensitivity_rows:
        summary["branch_sensitivity_summary"] = {
            "frames": len(sensitivity_rows),
            "lip_zero_audio_rel_diff_mean": float(
                np.mean([r["lip_zero_audio_rel_diff"] for r in sensitivity_rows])
            ),
            "lip_swapped_audio_rel_diff_mean": float(
                np.mean([r["lip_swapped_audio_rel_diff"] for r in sensitivity_rows])
            ),
            "eye_forced_open_rel_diff_mean": float(
                np.mean([r["eye_forced_open_rel_diff"] for r in sensitivity_rows])
            ),
            "eye_forced_blink_rel_diff_mean": float(
                np.mean([r["eye_forced_blink_rel_diff"] for r in sensitivity_rows])
            ),
            "eye_open_blink_rel_diff_mean": float(
                np.mean(
                    [r["eye_open_vs_blink_rel_diff"] for r in sensitivity_rows]
                )
            ),
        }

    # C/D
    print("\n[C/D] Canonical selection + spatial attention diagnostics")
    attention_summary, attention_rows, spatial_rows = diagnose_attention(
        stage2,
        gaussians,
        scene,
        probe_uids,
        assignments,
        args.lip_query_samples,
        args.eye_query_samples,
        args.view_query_samples,
    )
    summary["attention_cluster_summary"] = attention_summary
    write_csv(out_dir / "cluster_attention_probe.csv", attention_rows)
    write_csv(out_dir / "spatial_attention_probe.csv", spatial_rows)

    spatial_summary = {}
    for modality in ("lip", "eye"):
        rows_m = [r for r in spatial_rows if r["modality"] == modality]
        if rows_m:
            spatial_summary[modality] = {
                "frames": len(rows_m),
                "top1_dist_mean_norm_xyz": float(
                    np.mean([r["top1_dist_mean_norm_xyz"] for r in rows_m])
                ),
                "nearest_available_dist_mean_norm_xyz": float(
                    np.mean(
                        [
                            r["nearest_available_dist_mean_norm_xyz"]
                            for r in rows_m
                        ]
                    )
                ),
                "top1_to_nearest_ratio_mean": float(
                    np.mean([r["top1_to_nearest_ratio_mean"] for r in rows_m])
                ),
                "top1_to_nearest_ratio_median": float(
                    np.median(
                        [r["top1_to_nearest_ratio_median"] for r in rows_m]
                    )
                ),
            }
    summary["spatial_attention_summary"] = spatial_summary

    # E
    print("\n[E] Fusion shortcut probe")
    fusion_probe_uid = probe_uids[0] if probe_uids else 0
    fusion_probe = diagnose_fusion(
        stage2,
        gaussians,
        scene,
        fusion_probe_uid,
    )
    summary["fusion_probe"] = fusion_probe
    with open(out_dir / "fusion_probe.json", "w") as f:
        json.dump(fusion_probe, f, indent=2)

    # F
    print("\n[F] Canonical geometry separation")
    geometry_result, matrices = canonical_geometry_diagnostics(
        stage2,
        gaussians,
        args.geometry_sample_points,
    )
    summary["canonical_geometry"] = geometry_result
    with open(out_dir / "canonical_geometry.json", "w") as f:
        json.dump(geometry_result, f, indent=2)

    for modality, matrix in matrices.items():
        np.save(out_dir / f"{modality}_chamfer_matrix.npy", matrix)
        save_matrix_plot(
            matrix,
            f"{modality.capitalize()} canonical geometry separation",
            out_dir / f"{modality}_chamfer_matrix.png",
        )

    # G
    print("\n[G] Deformation sequence spike probe")
    deformation_rows, top_spikes = deformation_sequence_diagnostics(
        stage2,
        gaussians,
        scene,
        args.sequence_split,
        args.sequence_start,
        args.sequence_frames,
        args.sequence_stride,
    )
    write_csv(out_dir / "deformation_sequence.csv", deformation_rows)
    save_deformation_plot(
        deformation_rows,
        out_dir / "deformation_spikes.png",
    )
    with open(out_dir / "top_deformation_spikes.json", "w") as f:
        json.dump(top_spikes, f, indent=2)
    summary["top_deformation_spikes"] = top_spikes[:5]

    # H
    if not args.skip_counterfactual_renders and top_spikes:
        print("\n[H] Counterfactual render audit")
        cf_indices = [
            int(r["frame_index"])
            for r in top_spikes[: max(0, args.counterfactual_count)]
        ]
        render_counterfactuals(
            gaussians,
            pipeline_args,
            scene,
            args.sequence_split,
            cf_indices,
            out_dir / "counterfactual",
        )
        summary["counterfactual_frames"] = cf_indices

    summary["diagnostic_hints"] = build_hints(summary)

    with open(out_dir / "diagnostic_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 88)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 88)
    print("Output:", out_dir)
    print("\nMost important files to inspect/send:")
    print("  diagnostic_summary.json")
    print("  cluster_attention_probe.csv")
    print("  spatial_attention_probe.csv")
    print("  fusion_probe.json")
    print("  lip_chamfer_matrix.png")
    print("  eye_chamfer_matrix.png")
    print("  deformation_spikes.png")
    print("  counterfactual/frame_*.png")
    print("\nAutomatic hints:")
    if summary["diagnostic_hints"]:
        for h in summary["diagnostic_hints"]:
            print(" -", h)
    else:
        print(" - No conservative heuristic flag fired; inspect the numeric outputs.")
    print("=" * 88)


if __name__ == "__main__":
    main()
