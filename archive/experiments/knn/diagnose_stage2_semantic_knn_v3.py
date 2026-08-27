#!/usr/bin/env python3
"""
GaussianTalker4 Stage2 Semantic KNN-V3 diagnostics.

Purpose
-------
Diagnose the current V3 symptoms:
  1) Eye blinks, but appears to blink more than GT.
  2) Lip artifacts are gone, but mouth motion is very small.

This script is for the V3 architecture:
  - per-query / per-canonical KNN local attention
  - query LayerNorm + learnable alpha
  - auxiliary Lip/Eye/View cluster supervision

It intentionally does NOT use the old V2 global-attention probe logic.

Outputs
-------
<model_path>/diagnostics_stage2_knn_v3/
  summary.json
  train_cluster_probe.csv
  test_temporal_probe.csv
  branch_sensitivity.csv
  deformation_sequence.csv
  top_deformation_spikes.json
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent if _THIS_DIR.name == "debugging" else _THIS_DIR
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arguments import ModelParams, PipelineParams, ModelHiddenParams, get_combined_args
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from render_stage2_semantic_knn_v3 import load_semantic_stage2


DIAG_VERSION = "2026-08-22-stage2-semantic-knn-v3-diagnostic-v1"


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_assignment(cluster_dir):
    frame_ids = np.load(os.path.join(cluster_dir, "frame_ids.npy")).astype(np.int64)
    labels = np.load(os.path.join(cluster_dir, "labels.npy")).astype(np.int64)
    if frame_ids.ndim != 1 or labels.ndim != 1 or len(frame_ids) != len(labels):
        raise RuntimeError(f"Bad assignments in {cluster_dir}")
    return frame_ids, labels, {int(i): int(y) for i, y in zip(frame_ids, labels)}


def camera_conditions(camera, device="cuda"):
    aud = camera.aud_f
    if not torch.is_tensor(aud):
        aud = torch.as_tensor(aud)
    aud = aud.to(device=device, dtype=torch.float32)
    if aud.dim() == 4 and aud.shape[0] == 1:
        aud = aud[0]
    if aud.dim() != 3:
        raise RuntimeError(f"Expected aud_f [8,29,16], got {tuple(aud.shape)}")
    aud = aud.unsqueeze(0)

    eye = camera.eye_f
    if torch.is_tensor(eye):
        eye = eye.detach().to(device=device, dtype=torch.float32).reshape(-1)[0]
    else:
        eye = torch.tensor(float(eye), device=device, dtype=torch.float32)
    eye = eye.reshape(1, 1)

    R = camera.R
    T = camera.T
    if not torch.is_tensor(R):
        R = torch.as_tensor(R)
    if not torch.is_tensor(T):
        T = torch.as_tensor(T)
    cam = torch.cat(
        [
            R.to(device=device, dtype=torch.float32).reshape(-1),
            T.to(device=device, dtype=torch.float32).reshape(-1),
        ],
        dim=0,
    ).reshape(1, 12)
    return aud, eye, cam


def entropy_normalized(p):
    p = p.clamp_min(1e-12)
    e = -(p * p.log()).sum(dim=-1)
    if p.shape[-1] <= 1:
        return torch.zeros_like(e)
    return e / math.log(p.shape[-1])


def mean_l2(x):
    return float(torch.linalg.vector_norm(x, dim=-1).mean().item())


def relative_diff(a, b):
    diff = torch.linalg.vector_norm(a - b, dim=-1).mean()
    denom = torch.linalg.vector_norm(a, dim=-1).mean().clamp_min(1e-8)
    return float(diff.item()), float((diff / denom).item())


@torch.no_grad()
def load_model(dataset, hyper, args):
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=None,
        shuffle=False,
        custom_aud=None,
    )
    load_semantic_stage2(dataset, hyper, args, scene, gaussians)
    gaussians.eval()
    gaussians._deformation.eval()
    return gaussians, scene


@torch.no_grad()
def branch_forward(model, gaussians, camera):
    points = gaussians.get_xyz.unsqueeze(0)
    base_f = model._get_base_feature(points)

    aud, eye, cam = camera_conditions(camera)
    enc_a, enc_eye, enc_cam = model._encode_conditions(
        aud, eye, cam, dtype=base_f.dtype
    )

    lip_f = base_f.index_select(1, model.base_lip_indices)
    eye_f = base_f.index_select(1, model.base_eye_indices)

    q_lip = model._make_query("lip", lip_f, enc_a)
    q_eye = model._make_query("eye", eye_f, enc_eye)
    q_view = model._make_query("view", base_f, enc_cam)

    h_lip, p_lip = model.lip_branch(q_lip)
    h_eye, p_eye = model.eye_branch(q_eye)
    h_view, p_view = model.view_branch(q_view)

    return {
        "aud": aud,
        "eye": eye,
        "cam": cam,
        "base_f": base_f,
        "lip_f": lip_f,
        "eye_f": eye_f,
        "enc_a": enc_a,
        "enc_eye": enc_eye,
        "enc_cam": enc_cam,
        "h_lip": h_lip,
        "h_eye": h_eye,
        "h_view": h_view,
        "p_lip": p_lip,
        "p_eye": p_eye,
        "p_view": p_view,
    }


@torch.no_grad()
def train_cluster_probe(model, gaussians, scene, assignments, sample_count):
    train_set = scene.getTrainCameras()

    # Evenly sample only from frame IDs that definitely have all three labels.
    common = sorted(
        set(assignments["lip"][2].keys())
        & set(assignments["eye"][2].keys())
        & set(assignments["view"][2].keys())
    )
    count = min(int(sample_count), len(common))
    probe_uids = [common[i] for i in np.linspace(0, len(common) - 1, count).round().astype(int)]

    rows = []
    for uid in tqdm(probe_uids, desc="Train cluster probe"):
        cam = train_set[int(uid)]
        out = branch_forward(model, gaussians, cam)

        row = {"uid": int(uid)}
        for modality in ("lip", "eye", "view"):
            p = out[f"p_{modality}"][0]
            gt = assignments[modality][2][int(uid)]
            pred = int(p.argmax().item())
            row[f"{modality}_gt"] = int(gt)
            row[f"{modality}_pred"] = pred
            row[f"{modality}_correct"] = int(pred == gt)
            row[f"{modality}_target_mass"] = float(p[gt].item())
            row[f"{modality}_entropy"] = float(entropy_normalized(p).item())
            row[f"{modality}_top_mass"] = float(p.max().item())
        rows.append(row)

    summary = {}
    for m in ("lip", "eye", "view"):
        summary[m] = {
            "samples": len(rows),
            "top1_accuracy": float(np.mean([r[f"{m}_correct"] for r in rows])),
            "target_mass_mean": float(np.mean([r[f"{m}_target_mass"] for r in rows])),
            "top_mass_mean": float(np.mean([r[f"{m}_top_mass"] for r in rows])),
            "normalized_entropy_mean": float(np.mean([r[f"{m}_entropy"] for r in rows])),
        }
    return summary, rows


@torch.no_grad()
def test_temporal_probe(model, gaussians, scene, frame_count):
    test_set = scene.getTestCameras()
    n = min(int(frame_count), len(test_set))
    rows = []
    prev_lip_pred = None
    prev_eye_pred = None

    for idx in tqdm(range(n), desc="Test temporal probe"):
        cam = test_set[idx]
        out = branch_forward(model, gaussians, cam)

        p_lip = out["p_lip"][0]
        p_eye = out["p_eye"][0]
        p_view = out["p_view"][0]
        lip_pred = int(p_lip.argmax().item())
        eye_pred = int(p_eye.argmax().item())

        row = {
            "frame": idx,
            "eye_raw": float(out["eye"].item()),
            "lip_pred": lip_pred,
            "lip_top_mass": float(p_lip.max().item()),
            "lip_entropy": float(entropy_normalized(p_lip).item()),
            "eye_pred": eye_pred,
            "eye_top_mass": float(p_eye.max().item()),
            "eye_entropy": float(entropy_normalized(p_eye).item()),
            "eye_p_open": float(p_eye[0].item()),
            "eye_p_transition": float(p_eye[1].item()),
            "eye_p_blink": float(p_eye[2].item()),
            "view_pred": int(p_view.argmax().item()),
            "view_top_mass": float(p_view.max().item()),
            "view_entropy": float(entropy_normalized(p_view).item()),
            "lip_switch": 0 if prev_lip_pred is None else int(lip_pred != prev_lip_pred),
            "eye_switch": 0 if prev_eye_pred is None else int(eye_pred != prev_eye_pred),
        }
        rows.append(row)
        prev_lip_pred = lip_pred
        prev_eye_pred = eye_pred

    # Eye cluster definitions: 0=open, 1=transition, 2=blink.
    eye_raw = np.asarray([r["eye_raw"] for r in rows], dtype=np.float64)
    p_blink = np.asarray([r["eye_p_blink"] for r in rows], dtype=np.float64)
    pred_blink = np.asarray([r["eye_pred"] == 2 for r in rows], dtype=np.float64)

    if len(rows) > 1 and np.std(eye_raw) > 1e-12 and np.std(p_blink) > 1e-12:
        corr = float(np.corrcoef(eye_raw, p_blink)[0, 1])
    else:
        corr = None

    summary = {
        "frames": len(rows),
        "lip_switch_rate": float(np.mean([r["lip_switch"] for r in rows[1:]])) if len(rows) > 1 else 0.0,
        "eye_switch_rate": float(np.mean([r["eye_switch"] for r in rows[1:]])) if len(rows) > 1 else 0.0,
        "lip_entropy_mean": float(np.mean([r["lip_entropy"] for r in rows])),
        "eye_entropy_mean": float(np.mean([r["eye_entropy"] for r in rows])),
        "eye_pred_blink_fraction": float(pred_blink.mean()) if len(rows) else 0.0,
        "eye_raw_ge_099_fraction": float((eye_raw >= 0.99).mean()) if len(rows) else 0.0,
        "eye_raw_ge_08_fraction": float((eye_raw >= 0.8).mean()) if len(rows) else 0.0,
        "eye_raw_vs_pblink_correlation": corr,
    }
    return summary, rows


@torch.no_grad()
def branch_sensitivity(model, gaussians, scene, sample_count):
    test_set = scene.getTestCameras()
    n = min(int(sample_count), len(test_set))
    if n <= 0:
        return {}, []

    ids = np.linspace(0, len(test_set) - 1, n).round().astype(int).tolist()
    rows = []

    points = gaussians.get_xyz.unsqueeze(0)
    base_f = model._get_base_feature(points)
    lip_f = base_f.index_select(1, model.base_lip_indices)
    eye_f = base_f.index_select(1, model.base_eye_indices)

    for j, idx in enumerate(ids):
        cam = test_set[idx]
        swap_cam = test_set[ids[(j + 1) % len(ids)]]
        aud, eye, camera_vec = camera_conditions(cam)
        aud_swap, _, _ = camera_conditions(swap_cam)

        enc_a, enc_eye, enc_cam = model._encode_conditions(
            aud, eye, camera_vec, dtype=base_f.dtype
        )
        enc_zero, _, _ = model._encode_conditions(
            torch.zeros_like(aud), eye, camera_vec, dtype=base_f.dtype
        )
        enc_swap, _, _ = model._encode_conditions(
            aud_swap, eye, camera_vec, dtype=base_f.dtype
        )

        q = model._make_query("lip", lip_f, enc_a)
        q0 = model._make_query("lip", lip_f, enc_zero)
        qs = model._make_query("lip", lip_f, enc_swap)
        h, p = model.lip_branch(q)
        h0, p0 = model.lip_branch(q0)
        hs, ps = model.lip_branch(qs)

        open_eye = torch.zeros_like(eye)
        blink_eye = torch.ones_like(eye)
        enc_open = model.eye_mlp(model.eye_encoding(open_eye).unsqueeze(1))
        enc_blink = model.eye_mlp(model.eye_encoding(blink_eye).unsqueeze(1))
        qe = model._make_query("eye", eye_f, enc_eye)
        qeo = model._make_query("eye", eye_f, enc_open)
        qeb = model._make_query("eye", eye_f, enc_blink)
        he, pe = model.eye_branch(qe)
        heo, peo = model.eye_branch(qeo)
        heb, peb = model.eye_branch(qeb)

        lip_zero_abs, lip_zero_rel = relative_diff(h, h0)
        lip_swap_abs, lip_swap_rel = relative_diff(h, hs)
        eye_open_abs, eye_open_rel = relative_diff(he, heo)
        eye_blink_abs, eye_blink_rel = relative_diff(he, heb)
        eye_ob_abs, eye_ob_rel = relative_diff(heo, heb)

        rows.append(
            {
                "frame": idx,
                "eye_raw": float(eye.item()),
                "lip_hidden_norm": mean_l2(h),
                "lip_zero_audio_rel_diff": lip_zero_rel,
                "lip_swap_audio_rel_diff": lip_swap_rel,
                "lip_cluster_prob_zero_L1": float((p - p0).abs().sum().item()),
                "lip_cluster_prob_swap_L1": float((p - ps).abs().sum().item()),
                "eye_hidden_norm": mean_l2(he),
                "eye_forced_open_rel_diff": eye_open_rel,
                "eye_forced_blink_rel_diff": eye_blink_rel,
                "eye_open_vs_blink_rel_diff": eye_ob_rel,
                "eye_cluster_prob_open_vs_blink_L1": float((peo - peb).abs().sum().item()),
            }
        )

    summary = {
        "samples": len(rows),
        "lip_zero_audio_rel_diff_mean": float(np.mean([r["lip_zero_audio_rel_diff"] for r in rows])),
        "lip_swap_audio_rel_diff_mean": float(np.mean([r["lip_swap_audio_rel_diff"] for r in rows])),
        "lip_cluster_prob_zero_L1_mean": float(np.mean([r["lip_cluster_prob_zero_L1"] for r in rows])),
        "lip_cluster_prob_swap_L1_mean": float(np.mean([r["lip_cluster_prob_swap_L1"] for r in rows])),
        "eye_open_vs_blink_rel_diff_mean": float(np.mean([r["eye_open_vs_blink_rel_diff"] for r in rows])),
        "eye_cluster_prob_open_vs_blink_L1_mean": float(np.mean([r["eye_cluster_prob_open_vs_blink_L1"] for r in rows])),
    }
    return summary, rows


def robust_zscore(x):
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad
    if scale < 1e-12:
        scale = np.std(x)
    if scale < 1e-12:
        scale = 1.0
    return (x - med) / scale


@torch.no_grad()
def deformation_sequence(model_wrapper, model, gaussians, scene, frame_count):
    test_set = scene.getTestCameras()
    n = min(int(frame_count), len(test_set))

    points = gaussians.get_xyz.unsqueeze(0)
    scales = gaussians._scaling.unsqueeze(0)
    rotations = gaussians._rotation.unsqueeze(0)
    opacity = gaussians._opacity.unsqueeze(0)
    shs = gaussians.get_features.unsqueeze(0)

    lip_idx = model.base_lip_indices
    eye_idx = model.base_eye_indices
    rows = []

    for idx in tqdm(range(n), desc="Deformation sequence"):
        cam = test_set[idx]
        aud, eye, camera_vec = camera_conditions(cam)

        pts_o, scales_o, rot_o, op_o, sh_o, _ = model_wrapper(
            points, scales, rotations, opacity, shs, aud, eye, camera_vec
        )

        dx = pts_o - points[:, :, :3]
        ds = scales_o - scales[:, :, :3]
        dr = rot_o - rotations[:, :, :4]
        do = op_o - opacity[:, :, :1]

        def stats(index, prefix):
            dxr = dx.index_select(1, index)
            dsr = ds.index_select(1, index)
            drr = dr.index_select(1, index)
            dor = do.index_select(1, index)
            return {
                f"{prefix}_dx_mean": mean_l2(dxr),
                f"{prefix}_dx_max": float(torch.linalg.vector_norm(dxr, dim=-1).max().item()),
                f"{prefix}_ds_mean": mean_l2(dsr),
                f"{prefix}_ds_max": float(torch.linalg.vector_norm(dsr, dim=-1).max().item()),
                f"{prefix}_dr_mean": mean_l2(drr),
                f"{prefix}_dr_max": float(torch.linalg.vector_norm(drr, dim=-1).max().item()),
                f"{prefix}_do_abs_mean": float(dor.abs().mean().item()),
                f"{prefix}_do_abs_max": float(dor.abs().max().item()),
            }

        row = {"frame": idx, "eye_raw": float(eye.item())}
        row.update(stats(lip_idx, "lip"))
        row.update(stats(eye_idx, "eye"))
        rows.append(row)

    spike_cols = [
        "lip_dx_max", "lip_ds_max", "lip_dr_max", "lip_do_abs_max",
        "eye_dx_max", "eye_ds_max", "eye_dr_max", "eye_do_abs_max",
    ]
    if rows:
        z = np.stack([robust_zscore([r[c] for r in rows]) for c in spike_cols], axis=1)
        score = np.max(z, axis=1)
        for r, s in zip(rows, score):
            r["robust_spike_score"] = float(s)
        top = sorted(rows, key=lambda r: r["robust_spike_score"], reverse=True)[:10]
    else:
        top = []

    summary = {}
    for region in ("lip", "eye"):
        for metric in ("dx_mean", "dx_max", "ds_mean", "ds_max", "dr_mean", "dr_max", "do_abs_mean", "do_abs_max"):
            vals = [r[f"{region}_{metric}"] for r in rows]
            summary[f"{region}_{metric}_mean_over_frames"] = float(np.mean(vals)) if vals else 0.0
            summary[f"{region}_{metric}_max_over_frames"] = float(np.max(vals)) if vals else 0.0
    return summary, rows, top


def main():
    parser = argparse.ArgumentParser(
        description="GaussianTalker4 Stage2 Semantic KNN-V3 diagnostics"
    )
    model_p = ModelParams(parser, sentinel=True)
    pipeline_p = PipelineParams(parser)
    hyper_p = ModelHiddenParams(parser)

    parser.add_argument("--iteration", type=int, default=10000)
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument("--semantic_mask_root", type=str, default="")
    parser.add_argument("--stage1_iteration", type=int, default=7999)
    parser.add_argument("--q_chunk_size", type=int, default=8192)
    parser.add_argument("--cluster_embed_dim", type=int, default=16)
    parser.add_argument("--knn_k", type=int, default=8)
    parser.add_argument("--knn_build_chunk", type=int, default=1024)

    parser.add_argument("--lip_cluster_dir", type=str, default="")
    parser.add_argument("--eye_cluster_dir", type=str, default="")
    parser.add_argument("--view_cluster_dir", type=str, default="")

    parser.add_argument("--train_cluster_samples", type=int, default=256)
    parser.add_argument("--test_frames", type=int, default=160)
    parser.add_argument("--sensitivity_samples", type=int, default=8)
    parser.add_argument("--deformation_frames", type=int, default=160)
    parser.add_argument("--diagnostic_dir", type=str, default="")

    args = get_combined_args(parser)

    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        cfg = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, cfg)

    safe_state(args.quiet)
    args.only_infer = True

    dataset = model_p.extract(args)
    hyper = hyper_p.extract(args)

    subject = os.path.basename(os.path.normpath(dataset.source_path))
    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join("cluster_outputs", subject, "lip_cluster", "train")
    if not args.eye_cluster_dir:
        args.eye_cluster_dir = os.path.join("cluster_outputs", subject, "eye_cluster", "train")
    if not args.view_cluster_dir:
        args.view_cluster_dir = os.path.join("cluster_outputs", subject, "view_cluster", "train")
    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(dataset.model_path, "diagnostics_stage2_knn_v3")

    out_dir = Path(args.diagnostic_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assignments = {
        "lip": load_assignment(args.lip_cluster_dir),
        "eye": load_assignment(args.eye_cluster_dir),
        "view": load_assignment(args.view_cluster_dir),
    }

    print("=" * 88)
    print("STAGE2 SEMANTIC KNN-V3 DIAGNOSTIC")
    print("version :", DIAG_VERSION)
    print("model   :", dataset.model_path)
    print("output  :", out_dir)
    print("=" * 88)

    gaussians, scene = load_model(dataset, hyper, args)
    wrapper = gaussians._deformation
    model = wrapper.deformation_net

    summary = {
        "diagnostic_version": DIAG_VERSION,
        "model_path": os.path.abspath(dataset.model_path),
        "iteration": int(args.iteration),
        "query_alphas": model.query_alpha_values(),
        "bank_summary": model.bank_summary(),
    }

    print("\n[A] Train canonical selection")
    cluster_summary, cluster_rows = train_cluster_probe(
        model, gaussians, scene, assignments, args.train_cluster_samples
    )
    summary["train_cluster_selection"] = cluster_summary
    write_csv(out_dir / "train_cluster_probe.csv", cluster_rows)

    print("\n[B] Test temporal selection / blink audit")
    temporal_summary, temporal_rows = test_temporal_probe(
        model, gaussians, scene, args.test_frames
    )
    summary["test_temporal"] = temporal_summary
    write_csv(out_dir / "test_temporal_probe.csv", temporal_rows)

    print("\n[C] Branch condition sensitivity")
    sensitivity_summary, sensitivity_rows = branch_sensitivity(
        model, gaussians, scene, args.sensitivity_samples
    )
    summary["branch_sensitivity"] = sensitivity_summary
    write_csv(out_dir / "branch_sensitivity.csv", sensitivity_rows)

    print("\n[D] Deformation magnitude / spike audit")
    deform_summary, deform_rows, top_spikes = deformation_sequence(
        wrapper, model, gaussians, scene, args.deformation_frames
    )
    summary["deformation"] = deform_summary
    summary["top_deformation_spikes"] = top_spikes
    write_csv(out_dir / "deformation_sequence.csv", deform_rows)
    with open(out_dir / "top_deformation_spikes.json", "w") as f:
        json.dump(top_spikes, f, indent=2)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 88)
    print("DIAGNOSTIC COMPLETE")
    print("Output:", out_dir)
    print("\nKey numbers:")
    print(json.dumps({
        "query_alphas": summary["query_alphas"],
        "train_cluster_selection": summary["train_cluster_selection"],
        "test_temporal": summary["test_temporal"],
        "branch_sensitivity": summary["branch_sensitivity"],
        "deformation": summary["deformation"],
    }, indent=2))
    print("=" * 88)


if __name__ == "__main__":
    main()
