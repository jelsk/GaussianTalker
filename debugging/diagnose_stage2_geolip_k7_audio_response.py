#!/usr/bin/env python3
"""
Diagnose whether the completed GeoLip-K7 Stage2 actually responds to audio.

For selected training frames, compare ORIGINAL audio against:
  1) ZERO audio
  2) a FAR-AUDIO swap chosen from a candidate pool

The script measures information flow at:
  audio token -> Q_lip -> Lip attention output -> Lip+View fusion -> final lip deformation
and also probes first-layer Lip attention mass aggregated over the 7 GeoLip canonicals.

Designed for:
  train_stage2_geolip_k7.py
  scene/deformation_stage2_geolip_k7.py
(no cluster embedding / no cluster CE version)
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

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent if _THIS_DIR.name == "debugging" else _THIS_DIR
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arguments import ModelParams, ModelHiddenParams
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams
from train_stage2_geolip_k7_nokeyid_diag import load_baseline_and_install_stage2

DIAG_VERSION = "2026-08-24-geolip-k7-audio-response-v1"


def parse_ids(text):
    if not text:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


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


def mean_l2(x):
    return float(torch.linalg.vector_norm(x, dim=-1).mean().item())


def relative_diff(a, b):
    d = torch.linalg.vector_norm(a - b, dim=-1).mean()
    denom = torch.linalg.vector_norm(a, dim=-1).mean().clamp_min(1e-8)
    return float(d.item()), float((d / denom).item())


def cosine_mean(a, b):
    a2 = a.reshape(-1, a.shape[-1])
    b2 = b.reshape(-1, b.shape[-1])
    return float(F.cosine_similarity(a2, b2, dim=-1).mean().item())


def normalized_entropy(p):
    p = p.clamp_min(1e-12)
    e = -(p * p.log()).sum()
    if p.numel() <= 1:
        return 0.0
    return float((e / math.log(p.numel())).item())


@torch.no_grad()
def load_trained_model(dataset, hyper, args):
    gaussians, scene, *_ = load_baseline_and_install_stage2(dataset, hyper, args)

    ckpt = os.path.join(
        dataset.model_path,
        "point_cloud",
        f"iteration_{args.iteration}",
        "deformation.pth",
    )
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    print("[DIAG] loading trained deformation:", ckpt)
    state = torch.load(ckpt, map_location="cuda")
    incompatible = gaussians._deformation.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint strict load failed: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    gaussians._deformation.eval()
    gaussians._deformation.deformation_net.eval()
    return gaussians, scene


@torch.no_grad()
def encode_audio_token(model, aud, eye, cam, dtype):
    enc_a, _, _ = model._encode_conditions(aud, eye, cam, dtype=dtype)
    return enc_a


@torch.no_grad()
def choose_far_audio(model, train_set, target_uid, base_f_dtype, candidate_count=32):
    target_cam = train_set[int(target_uid)]
    target_aud, target_eye, target_camvec = camera_conditions(target_cam)
    target_token = encode_audio_token(
        model, target_aud, target_eye, target_camvec, base_f_dtype
    )

    n = len(train_set)
    candidate_count = min(max(2, int(candidate_count)), n)
    ids = np.linspace(0, n - 1, candidate_count).round().astype(int).tolist()
    ids = [i for i in ids if i != int(target_uid)]
    if not ids:
        raise RuntimeError("No swap candidates")

    best_uid = None
    best_dist = -1.0
    best_aud = None
    best_token = None
    for uid in ids:
        cam = train_set[int(uid)]
        aud, _, _ = camera_conditions(cam)
        tok = encode_audio_token(model, aud, target_eye, target_camvec, base_f_dtype)
        dist = float(torch.linalg.vector_norm(tok - target_token).item())
        if dist > best_dist:
            best_dist = dist
            best_uid = int(uid)
            best_aud = aud
            best_token = tok

    return {
        "uid": best_uid,
        "audio": best_aud,
        "token": best_token,
        "token_l2_from_target": best_dist,
    }


@torch.no_grad()
def fixed_context(model, gaussians, camera):
    points = gaussians.get_xyz.unsqueeze(0)
    scales = gaussians._scaling.unsqueeze(0)
    rotations = gaussians._rotation.unsqueeze(0)
    opacity = gaussians._opacity.unsqueeze(0)
    shs = gaussians.get_features.unsqueeze(0)

    base_f = model._get_base_feature(points)
    aud, eye, cam = camera_conditions(camera)
    enc_a, enc_eye, enc_cam = model._encode_conditions(
        aud, eye, cam, dtype=base_f.dtype
    )

    lip_f = base_f.index_select(1, model.base_lip_indices)
    eye_f = base_f.index_select(1, model.base_eye_indices)

    q_eye = model._make_query(eye_f, enc_eye)
    q_view = model._make_query(base_f, enc_cam)
    o_eye = model.eye_branch(q_eye)
    o_view = model.view_branch(q_view)
    o_view_lip = o_view.index_select(1, model.base_lip_indices)
    o_view_eye = o_view.index_select(1, model.base_eye_indices)
    h_eye = model.eye_fusion(torch.cat([o_eye, o_view_eye], dim=-1))

    return {
        "points": points,
        "scales": scales,
        "rotations": rotations,
        "opacity": opacity,
        "shs": shs,
        "base_f": base_f,
        "lip_f": lip_f,
        "aud": aud,
        "eye": eye,
        "cam": cam,
        "enc_a": enc_a,
        "o_view": o_view,
        "o_view_lip": o_view_lip,
        "h_eye": h_eye,
    }


@torch.no_grad()
def forward_audio_variant(model, ctx, aud):
    enc_a, _, _ = model._encode_conditions(
        aud, ctx["eye"], ctx["cam"], dtype=ctx["base_f"].dtype
    )
    q_lip = model._make_query(ctx["lip_f"], enc_a)
    o_lip = model.lip_branch(q_lip)
    h_lip = model.lip_fusion(torch.cat([o_lip, ctx["o_view_lip"]], dim=-1))

    hidden = ctx["o_view"].index_copy(1, model.base_lip_indices, h_lip)
    hidden = hidden.index_copy(1, model.base_eye_indices, ctx["h_eye"])

    dx = model.pos_deform(hidden)
    ds = model.scales_deform(hidden)
    dr = model.rotations_deform(hidden)
    do = model.opacity_deform(hidden)

    lip_idx = model.base_lip_indices
    return {
        "enc_a": enc_a,
        "q_lip": q_lip,
        "o_lip": o_lip,
        "h_lip": h_lip,
        "dx_lip": dx.index_select(1, lip_idx),
        "ds_lip": ds.index_select(1, lip_idx),
        "dr_lip": dr.index_select(1, lip_idx),
        "do_lip": do.index_select(1, lip_idx),
    }


@torch.no_grad()
def lip_cluster_attention_mass(model, q_lip, max_queries=256, score_q_chunk=32):
    """
    Probe first/only Lip attention layer and aggregate softmax mass by GeoLip cluster.
    This is diagnostic only; it does not alter the model.
    """
    branch = model.lip_branch
    if len(branch.transformer.layers) < 1:
        raise RuntimeError("Lip transformer has no layers")
    attn = branch.transformer.layers[0].enc_dec_attention

    n_q = q_lip.shape[1]
    take = min(int(max_queries), n_q)
    q_idx = torch.linspace(
        0, n_q - 1, steps=take, device=q_lip.device
    ).round().long().unique()
    q = q_lip.index_select(1, q_idx)

    # Same projections as the actual attention layer.
    q_proj = attn._split_q(attn.w_q(q))              # [B,H,Q,Dh]
    k_proj = attn._split_kv(attn.w_k(branch.raw_feature))  # [H,M,Dh]
    scale = 1.0 / math.sqrt(attn.d_head)

    offsets = [0]
    for n in branch.point_counts:
        offsets.append(offsets[-1] + int(n))

    mass_sum = torch.zeros(branch.num_clusters, device=q.device, dtype=torch.float64)
    sample_rows = 0

    for q0 in range(0, q_proj.shape[2], int(score_q_chunk)):
        q1 = min(q0 + int(score_q_chunk), q_proj.shape[2])
        qq = q_proj[:, :, q0:q1, :]  # [1,H,Qc,Dh]
        scores = torch.einsum("bhqd,hmd->bhqm", qq, k_proj) * scale
        probs = torch.softmax(scores, dim=-1)
        # Sum over batch/head/query; later normalize globally.
        for k in range(branch.num_clusters):
            c0, c1 = offsets[k], offsets[k + 1]
            mass_sum[k] += probs[..., c0:c1].sum().double()
        sample_rows += probs.shape[0] * probs.shape[1] * probs.shape[2]
        del scores, probs

    mass = mass_sum / mass_sum.sum().clamp_min(1e-12)
    counts = torch.as_tensor(branch.point_counts, device=q.device, dtype=torch.float64)
    density = mass / counts.clamp_min(1.0)
    density_norm = density / density.sum().clamp_min(1e-12)

    return {
        "query_samples": int(q_idx.numel()),
        "cluster_mass": [float(x) for x in mass.cpu().tolist()],
        "cluster_mass_entropy": normalized_entropy(mass.float()),
        "mass_per_point_renorm": [float(x) for x in density_norm.cpu().tolist()],
        "point_counts": [int(x) for x in branch.point_counts],
    }


def pair_metrics(name, a, b):
    row = {}
    for key in ("enc_a", "q_lip", "o_lip", "h_lip", "dx_lip", "ds_lip", "dr_lip", "do_lip"):
        abs_d, rel_d = relative_diff(a[key], b[key])
        row[f"{name}_{key}_abs_diff"] = abs_d
        row[f"{name}_{key}_rel_diff"] = rel_d
        if a[key].shape[-1] > 1:
            row[f"{name}_{key}_cos"] = cosine_mean(a[key], b[key])
    return row


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="GeoLip-K7 Stage2 audio-response diagnostic"
    )
    lp = ModelParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument("--semantic_mask_root", type=str, default="")
    parser.add_argument("--stage1_iteration", type=int, default=7999)
    parser.add_argument("--global_q_chunk_size", type=int, default=256)
    parser.add_argument("--view_q_chunk_size", type=int, default=8192)
    parser.add_argument("--knn_k", type=int, default=8)
    parser.add_argument("--knn_build_chunk", type=int, default=1024)
    parser.add_argument("--no_checkpoint_attention", action="store_true")
    parser.add_argument("--iteration", type=int, default=10000)
    parser.add_argument("--frame_ids", type=str, default="2595,2103")
    parser.add_argument("--extra_even_frames", type=int, default=6)
    parser.add_argument("--swap_candidates", type=int, default=32)
    parser.add_argument("--attention_probe_queries", type=int, default=256)
    parser.add_argument("--attention_score_q_chunk", type=int, default=32)
    parser.add_argument("--diagnostic_dir", type=str, default="")
    parser.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    if args.configs:
        import mmcv
        cfg = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, cfg)

    safe_state(args.quiet)
    dataset = lp.extract(args)
    hyper = hp.extract(args)

    if not args.model_path:
        raise RuntimeError("Pass -m/--model_path pointing to the completed Stage2 output")
    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(
            args.model_path, f"diagnostics_audio_iter{args.iteration}"
        )
    out_dir = Path(args.diagnostic_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("GEOLIP-K7 STAGE2 AUDIO RESPONSE DIAGNOSTIC")
    print("version   :", DIAG_VERSION)
    print("model     :", args.model_path)
    print("iteration :", args.iteration)
    print("output    :", out_dir)
    print("=" * 92)

    gaussians, scene = load_trained_model(dataset, hyper, args)
    wrapper = gaussians._deformation
    model = wrapper.deformation_net
    train_set = scene.getTrainCameras()

    ids = parse_ids(args.frame_ids)
    if args.extra_even_frames > 0:
        even = np.linspace(
            0, len(train_set) - 1, int(args.extra_even_frames)
        ).round().astype(int).tolist()
        ids += even
    ids = list(dict.fromkeys(i for i in ids if 0 <= i < len(train_set)))
    if not ids:
        raise RuntimeError("No valid frame ids")

    rows = []
    details = {}

    for uid in ids:
        print(f"\n[FRAME {uid}] preparing context")
        cam = train_set[int(uid)]
        ctx = fixed_context(model, gaussians, cam)

        far = choose_far_audio(
            model,
            train_set,
            uid,
            ctx["base_f"].dtype,
            candidate_count=args.swap_candidates,
        )
        aud_orig = ctx["aud"]
        aud_zero = torch.zeros_like(aud_orig)
        aud_swap = far["audio"]

        orig = forward_audio_variant(model, ctx, aud_orig)
        zero = forward_audio_variant(model, ctx, aud_zero)
        swap = forward_audio_variant(model, ctx, aud_swap)

        row = {
            "frame": int(uid),
            "swap_frame": int(far["uid"]),
            "swap_token_l2_from_target": float(far["token_l2_from_target"]),
            "audio_token_norm": mean_l2(orig["enc_a"]),
            "q_lip_norm": mean_l2(orig["q_lip"]),
            "o_lip_norm": mean_l2(orig["o_lip"]),
            "h_lip_norm": mean_l2(orig["h_lip"]),
            "dx_lip_norm": mean_l2(orig["dx_lip"]),
        }
        row.update(pair_metrics("zero", orig, zero))
        row.update(pair_metrics("swap", orig, swap))

        print(
            "  swap uid=", far["uid"],
            "token_dist=", f"{far['token_l2_from_target']:.4f}"
        )
        print(
            "  rel diff orig-vs-zero: ",
            f"Q={row['zero_q_lip_rel_diff']:.4f} ",
            f"O_lip={row['zero_o_lip_rel_diff']:.4f} ",
            f"H_lip={row['zero_h_lip_rel_diff']:.4f} ",
            f"dx={row['zero_dx_lip_rel_diff']:.4f}"
        )
        print(
            "  rel diff orig-vs-swap: ",
            f"Q={row['swap_q_lip_rel_diff']:.4f} ",
            f"O_lip={row['swap_o_lip_rel_diff']:.4f} ",
            f"H_lip={row['swap_h_lip_rel_diff']:.4f} ",
            f"dx={row['swap_dx_lip_rel_diff']:.4f}"
        )

        attn_orig = lip_cluster_attention_mass(
            model,
            orig["q_lip"],
            max_queries=args.attention_probe_queries,
            score_q_chunk=args.attention_score_q_chunk,
        )
        attn_zero = lip_cluster_attention_mass(
            model,
            zero["q_lip"],
            max_queries=args.attention_probe_queries,
            score_q_chunk=args.attention_score_q_chunk,
        )
        attn_swap = lip_cluster_attention_mass(
            model,
            swap["q_lip"],
            max_queries=args.attention_probe_queries,
            score_q_chunk=args.attention_score_q_chunk,
        )

        mass_o = np.asarray(attn_orig["cluster_mass"], dtype=np.float64)
        mass_z = np.asarray(attn_zero["cluster_mass"], dtype=np.float64)
        mass_s = np.asarray(attn_swap["cluster_mass"], dtype=np.float64)
        row["attn_mass_zero_L1"] = float(np.abs(mass_o - mass_z).sum())
        row["attn_mass_swap_L1"] = float(np.abs(mass_o - mass_s).sum())
        row["attn_entropy_orig"] = attn_orig["cluster_mass_entropy"]
        row["attn_entropy_zero"] = attn_zero["cluster_mass_entropy"]
        row["attn_entropy_swap"] = attn_swap["cluster_mass_entropy"]

        print("  Lip cluster mass orig:", [round(x, 4) for x in mass_o.tolist()])
        print("  Lip cluster mass zero:", [round(x, 4) for x in mass_z.tolist()])
        print("  Lip cluster mass swap:", [round(x, 4) for x in mass_s.tolist()])
        print(
            "  cluster-mass L1: zero=",
            f"{row['attn_mass_zero_L1']:.4f}",
            "swap=",
            f"{row['attn_mass_swap_L1']:.4f}",
        )

        rows.append(row)
        details[str(uid)] = {
            "swap_frame": int(far["uid"]),
            "attention_original": attn_orig,
            "attention_zero": attn_zero,
            "attention_swap": attn_swap,
        }

    summary = {
        "diagnostic_version": DIAG_VERSION,
        "model_path": os.path.abspath(args.model_path),
        "iteration": int(args.iteration),
        "frames": ids,
        "bank_summary": model.bank_summary(),
        "means": {},
        "details": details,
    }

    metric_keys = [
        "zero_q_lip_rel_diff",
        "zero_o_lip_rel_diff",
        "zero_h_lip_rel_diff",
        "zero_dx_lip_rel_diff",
        "swap_q_lip_rel_diff",
        "swap_o_lip_rel_diff",
        "swap_h_lip_rel_diff",
        "swap_dx_lip_rel_diff",
        "attn_mass_zero_L1",
        "attn_mass_swap_L1",
        "attn_entropy_orig",
    ]
    for k in metric_keys:
        summary["means"][k] = float(np.mean([r[k] for r in rows]))

    write_csv(out_dir / "audio_response.csv", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 92)
    print("DIAGNOSTIC COMPLETE")
    print("Output:", out_dir)
    print("Mean metrics:")
    print(json.dumps(summary["means"], indent=2))
    print("=" * 92)


if __name__ == "__main__":
    main()
