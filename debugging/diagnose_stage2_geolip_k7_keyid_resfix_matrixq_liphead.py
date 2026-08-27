#!/usr/bin/env python3
"""
GaussianTalker4 / GeoLip-K7 / KeyID + ResFix + MatrixQuery diagnostic.

No weights are changed.

Checks:
1) Matrix diversity: does F_i create point-dependent M_i?
2) Point-specific audio effect:
      dQ_i = Q_i(swap) - Q_i(orig)
   and how much of dQ energy is point-specific vs global.
3) Signal flow:
      Q -> pure attention A -> O -> fused H -> dx
4) Controlled C0-vs-C6 audio:
   keep target spatial/eye/view fixed and replace audio only.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent if _THIS.parent.name == "debugging" else _THIS.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from arguments import ModelParams, ModelHiddenParams
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams

from train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen_liphead import (
    load_baseline_and_install_stage2,
)

from debugging.diagnose_stage2_geolip_k7_keyid_audio_response import (
    camera_conditions,
    choose_far_audio,
    mean_l2,
    parse_ids,
    relative_diff,
)

VERSION = "2026-08-26-matrixq-liphead-point-specific-diagnostic-v1"
EXPECTED_PARAMS = 552387
D_MODEL = 64


def abs_rel(a, b):
    return relative_diff(a, b)


def load_assignments(cluster_dir):
    frame_ids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")

    if not os.path.isfile(frame_ids_path):
        raise FileNotFoundError(frame_ids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    frame_ids = np.load(frame_ids_path)
    labels = np.load(labels_path)

    if frame_ids.ndim != 1 or labels.ndim != 1:
        raise RuntimeError(
            f"Expected 1D arrays, got frame_ids={frame_ids.shape}, labels={labels.shape}"
        )
    if len(frame_ids) != len(labels):
        raise RuntimeError(
            f"Length mismatch: frame_ids={len(frame_ids)}, labels={len(labels)}"
        )

    frame_ids = frame_ids.astype(np.int64, copy=False)
    labels = labels.astype(np.int64, copy=False)

    if len(np.unique(frame_ids)) != len(frame_ids):
        raise RuntimeError("Duplicate frame ids in GeoLip assignments")
    if len(labels) == 0 or int(labels.min()) < 0 or int(labels.max()) > 6:
        raise RuntimeError(
            f"Expected K7 labels 0..6, got [{int(labels.min())},{int(labels.max())}]"
        )

    assignments = {
        int(uid): int(label)
        for uid, label in zip(frame_ids.tolist(), labels.tolist())
    }

    counts = np.bincount(labels, minlength=7)
    print("[DIAG] GeoLip cluster dir:", cluster_dir)
    print("[DIAG] frames:", len(frame_ids))
    print("[DIAG] counts:", counts.tolist())
    return assignments


def representative_frame(assignments, cluster_id):
    ids = sorted(uid for uid, c in assignments.items() if c == int(cluster_id))
    if not ids:
        raise RuntimeError(f"No frame found for C{cluster_id}")
    return int(ids[len(ids) // 2])


def auto_frames(assignments):
    return [representative_frame(assignments, c) for c in range(7)]


@torch.no_grad()
def load_model(dataset, hyper, args):
    gaussians, scene, *_ = load_baseline_and_install_stage2(dataset, hyper, args)

    ckpt = os.path.join(
        dataset.model_path,
        "point_cloud",
        f"iteration_{args.iteration}",
        "deformation.pth",
    )
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    print("[DIAG] loading:", ckpt)
    state = torch.load(ckpt, map_location="cuda")
    if isinstance(state, dict) and "deformation" in state:
        state = state["deformation"]

    incompatible = gaussians._deformation.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Strict-load mismatch: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    gaussians._deformation.to("cuda").eval()
    model = gaussians._deformation.deformation_net
    model.eval()

    n_trainable = sum(
        p.numel()
        for p in gaussians._deformation.parameters()
        if p.requires_grad
    )
    print("[DIAG] strict load PASS | trainable params:", n_trainable)

    if n_trainable != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Wrong MatrixQuery architecture: {n_trainable} != {EXPECTED_PARAMS}"
        )

    if not hasattr(model, "lip_query_matrix"):
        raise RuntimeError("model.lip_query_matrix is missing")
    if not hasattr(model, "_make_lip_matrix_query"):
        raise RuntimeError("model._make_lip_matrix_query is missing")
    if not hasattr(model, "lip_pos_deform"):
        raise RuntimeError("model.lip_pos_deform is missing")

    wshape = tuple(model.lip_query_matrix.weight.shape)
    bshape = (
        None
        if model.lip_query_matrix.bias is None
        else tuple(model.lip_query_matrix.bias.shape)
    )
    print("[DIAG] MatrixQ weight:", wshape, "bias:", bshape)
    if wshape != (4096, 64):
        raise RuntimeError(f"Expected MatrixQ weight (4096,64), got {wshape}")

    return gaussians, scene


@torch.no_grad()
def fixed_context(model, gaussians, camera):
    points = gaussians.get_xyz.unsqueeze(0)
    base_f = model._get_base_feature(points)

    aud, eye, cam = camera_conditions(camera)
    _, enc_eye, enc_cam = model._encode_conditions(
        aud, eye, cam, dtype=base_f.dtype
    )

    lip_f = base_f.index_select(1, model.base_lip_indices)
    eye_f = base_f.index_select(1, model.base_eye_indices)

    # Eye/View are unchanged in MatrixQuery experiment.
    q_eye = model._make_query(eye_f, enc_eye)
    q_view = model._make_query(base_f, enc_cam)

    o_eye = model.eye_branch(q_eye, residual_input=eye_f)
    o_view = model.view_branch(q_view, residual_input=base_f)

    o_view_lip = o_view.index_select(1, model.base_lip_indices)
    o_view_eye = o_view.index_select(1, model.base_eye_indices)
    h_eye = model.eye_fusion(torch.cat([o_eye, o_view_eye], dim=-1))

    return {
        "base_f": base_f,
        "lip_f": lip_f,
        "aud": aud,
        "eye": eye,
        "cam": cam,
        "o_view": o_view,
        "o_view_lip": o_view_lip,
        "h_eye": h_eye,
    }


@torch.no_grad()
def matrix_diagnostics(model, lip_f, sample_points=256):
    """
    M_i = reshape(W F_i + b, 64, 64)

    Key metrics:
      matrix_point_variance_ratio:
        E||M_i-M_mean||^2 / E||M_i||^2

      matrix_cos_to_mean:
        cosine(flat(M_i), flat(M_mean))

      spatial_to_bias_ratio:
        mean||W F_i|| / ||b||

      bias_to_full_ratio:
        ||b|| / mean||W F_i+b||
    """
    if lip_f.dim() != 3 or lip_f.shape[0] != 1:
        raise RuntimeError(f"Expected lip_f [1,N,64], got {tuple(lip_f.shape)}")

    n = lip_f.shape[1]
    take = min(int(sample_points), n)
    idx = torch.linspace(
        0, n - 1, steps=take, device=lip_f.device
    ).round().long().unique()

    f = lip_f.index_select(1, idx)[0]
    layer = model.lip_query_matrix

    full_flat = layer(f)
    spatial_flat = F.linear(f, layer.weight, bias=None)

    if layer.bias is None:
        bias = torch.zeros(
            layer.out_features, device=f.device, dtype=f.dtype
        )
    else:
        bias = layer.bias

    recon = spatial_flat + bias.unsqueeze(0)
    decomp_err = float((full_flat - recon).abs().max().item())

    full = full_flat.reshape(-1, D_MODEL, D_MODEL)
    mean_full = full.mean(dim=0, keepdim=True)

    centered_energy = torch.mean((full - mean_full) ** 2)
    full_energy = torch.mean(full ** 2).clamp_min(1e-12)
    variance_ratio = float((centered_energy / full_energy).item())

    fflat = full.reshape(full.shape[0], -1)
    mflat = mean_full.expand_as(full).reshape(full.shape[0], -1)
    cos = F.cosine_similarity(fflat, mflat, dim=-1)

    spatial_norm = torch.linalg.vector_norm(spatial_flat, dim=-1).mean()
    bias_norm = torch.linalg.vector_norm(bias)
    full_norm = torch.linalg.vector_norm(full_flat, dim=-1).mean()

    fro = torch.linalg.matrix_norm(full, ord="fro", dim=(-2, -1))

    return {
        "matrix_samples": int(idx.numel()),
        "matrix_decomposition_maxerr": decomp_err,
        "matrix_point_variance_ratio": variance_ratio,
        "matrix_cos_to_mean": float(cos.mean().item()),
        "matrix_cos_to_mean_min": float(cos.min().item()),
        "matrix_cos_to_mean_max": float(cos.max().item()),
        "matrix_fro_norm_mean": float(fro.mean().item()),
        "matrix_fro_norm_std": float(fro.std(unbiased=False).item()),
        "matrix_spatial_norm": float(spatial_norm.item()),
        "matrix_bias_norm": float(bias_norm.item()),
        "matrix_full_norm": float(full_norm.item()),
        "spatial_to_bias_ratio": float(
            (spatial_norm / bias_norm.clamp_min(1e-12)).item()
        ),
        "bias_to_full_ratio": float(
            (bias_norm / full_norm.clamp_min(1e-12)).item()
        ),
    }


def delta_point_specific_metrics(q_orig, q_other, eps=1e-12):
    """
    dQ_i = Q_other_i - Q_orig_i

    dQ_i = mean_point(dQ) + point_specific_i

    point_specific_ratio =
        sum ||point_specific_i||^2 / sum ||dQ_i||^2

    For additive Q=F+a:
      dQ_i is identical across i
      => point_specific_ratio ~= 0
      => cos(dQ_i, mean_dQ) ~= 1
    """
    if q_orig.shape != q_other.shape:
        raise RuntimeError(
            f"Q shape mismatch {tuple(q_orig.shape)} vs {tuple(q_other.shape)}"
        )

    dq = q_other - q_orig
    mean_dq = dq.mean(dim=1, keepdim=True)
    point = dq - mean_dq

    total_energy = torch.sum(dq.float() ** 2)
    point_energy = torch.sum(point.float() ** 2)
    ratio = float((point_energy / total_energy.clamp_min(eps)).item())
    global_ratio = max(0.0, 1.0 - ratio)

    dq2 = dq.reshape(-1, dq.shape[-1])
    mean2 = mean_dq.expand_as(dq).reshape(-1, dq.shape[-1])
    dq_norm = torch.linalg.vector_norm(dq2, dim=-1)
    valid = dq_norm > 1e-8

    if valid.any():
        cos = F.cosine_similarity(dq2[valid], mean2[valid], dim=-1)
        cos_mean = float(cos.mean().item())
        cos_std = float(cos.std(unbiased=False).item())
    else:
        cos_mean = float("nan")
        cos_std = float("nan")

    delta_l2 = torch.linalg.vector_norm(dq, dim=-1)
    point_l2 = torch.linalg.vector_norm(point, dim=-1)

    return {
        "point_specific_ratio": ratio,
        "global_ratio": global_ratio,
        "delta_point_cos_to_mean": cos_mean,
        "delta_point_cos_to_mean_std": cos_std,
        "delta_l2_mean": float(delta_l2.mean().item()),
        "delta_l2_std": float(delta_l2.std(unbiased=False).item()),
        "point_specific_l2_mean": float(point_l2.mean().item()),
    }


@torch.no_grad()
def lip_probe(model, q_lip, lip_f):
    """
    Capture exact pure Lip attention A and K/V.
    Verify first residual is still ResFix: A + F_lip.
    """
    branch = model.lip_branch
    if len(branch.transformer.layers) != 1:
        raise RuntimeError(
            f"Expected n_layer=1, got {len(branch.transformer.layers)}"
        )

    layer = branch.transformer.layers[0]
    attn = layer.enc_dec_attention
    cap = {}

    def pre_hook(_m, inputs):
        if len(inputs) != 3:
            raise RuntimeError(
                f"Expected attention(q,k,v), got {len(inputs)} inputs"
            )
        cap["K"] = inputs[1].detach()
        cap["V"] = inputs[2].detach()

    def out_hook(_m, _inputs, output):
        cap["A"] = output.detach()

    h1 = attn.register_forward_pre_hook(pre_hook)
    h2 = attn.register_forward_hook(out_hook)
    try:
        O = branch(q_lip, residual_input=lip_f)
    finally:
        h1.remove()
        h2.remove()

    if "A" not in cap or "K" not in cap or "V" not in cap:
        raise RuntimeError("Failed to capture Lip attention internals")

    A = cap["A"]
    r1 = layer.norm1(layer.dropout1(A) + lip_f)
    ff = layer.dropout2(layer.ffn(r1))
    rebuilt = layer.norm2(ff + r1)

    err = float((rebuilt - O).abs().max().item())
    if err > 1e-5:
        raise RuntimeError(f"ResFix rebuild mismatch: {err:.3e}")

    return O, A, cap["K"], cap["V"], err


@torch.no_grad()
def run_variant(model, ctx, aud):
    enc_a, _, _ = model._encode_conditions(
        aud,
        ctx["eye"],
        ctx["cam"],
        dtype=ctx["base_f"].dtype,
    )

    # MatrixQuery -- not the old additive _make_query.
    Q = model._make_lip_matrix_query(ctx["lip_f"], enc_a)

    O, A, K, V, rebuild_err = lip_probe(
        model, Q, ctx["lip_f"]
    )

    H = model.lip_fusion(
        torch.cat([O, ctx["o_view_lip"]], dim=-1)
    )

    hidden = ctx["o_view"].index_copy(
        1, model.base_lip_indices, H
    )
    hidden = hidden.index_copy(
        1, model.base_eye_indices, ctx["h_eye"]
    )

    lip_idx = model.base_lip_indices

    return {
        "enc_a": enc_a,
        "Q": Q,
        "A": A,
        "O": O,
        "H": H,
        "dx": model.lip_pos_deform(H),
        "ds": model.scales_deform(hidden).index_select(1, lip_idx),
        "dr": model.rotations_deform(hidden).index_select(1, lip_idx),
        "do": model.opacity_deform(hidden).index_select(1, lip_idx),
        "K": K,
        "V": V,
        "rebuild_err": rebuild_err,
    }


def pair_flow(prefix, a, b):
    out = {}
    for key in ("enc_a", "Q", "A", "O", "H", "dx", "ds", "dr", "do"):
        abs_d, rel_d = abs_rel(a[key], b[key])
        out[f"{prefix}_{key}_abs"] = float(abs_d)
        out[f"{prefix}_{key}_rel"] = float(rel_d)
    return out


def dx_axis_metrics(dx_a, dx_b):
    d = dx_b - dx_a
    mean_abs_axis = d.abs().mean(dim=(0, 1))
    rms_axis = torch.sqrt(torch.mean(d.float() ** 2, dim=(0, 1)))
    l2 = torch.linalg.vector_norm(d, dim=-1)

    return {
        "dx_diff_l2_mean": float(l2.mean().item()),
        "dx_diff_l2_std": float(l2.std(unbiased=False).item()),
        "dx_diff_mean_abs_x": float(mean_abs_axis[0].item()),
        "dx_diff_mean_abs_y": float(mean_abs_axis[1].item()),
        "dx_diff_mean_abs_z": float(mean_abs_axis[2].item()),
        "dx_diff_rms_x": float(rms_axis[0].item()),
        "dx_diff_rms_y": float(rms_axis[1].item()),
        "dx_diff_rms_z": float(rms_axis[2].item()),
        "dx_diff_vector_mean_x": float(d[..., 0].mean().item()),
        "dx_diff_vector_mean_y": float(d[..., 1].mean().item()),
        "dx_diff_vector_mean_z": float(d[..., 2].mean().item()),
    }


def mean_rows(rows, keys):
    result = {}
    for k in keys:
        vals = []
        for r in rows:
            if k in r:
                v = float(r[k])
                if np.isfinite(v):
                    vals.append(v)
        if vals:
            result[k] = float(np.mean(vals))
    return result


def main():
    ap = argparse.ArgumentParser()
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
        "--frame_ids",
        default="2595,2103,0,1454,2908,4363,5817,7271",
    )
    ap.add_argument("--lip_cluster_dir", default="")
    ap.add_argument("--swap_candidates", type=int, default=32)
    ap.add_argument("--matrix_sample_points", type=int, default=256)
    ap.add_argument("--diagnostic_dir", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.configs:
        import mmcv
        args = merge_hparams(
            args, mmcv.Config.fromfile(args.configs)
        )

    safe_state(args.quiet)
    dataset = lp.extract(args)
    hyper = hp.extract(args)
    subject = os.path.basename(os.path.normpath(dataset.source_path))

    if not dataset.model_path:
        raise RuntimeError(
            "Pass -m/--model_path for the MatrixQuery Stage2 output"
        )

    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join(
            "cluster_outputs",
            subject,
            "geolip_cluster_k7",
            "train",
        )
    assignments = load_assignments(args.lip_cluster_dir)

    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(
            dataset.model_path,
            f"diagnostics_matrixq_iter{args.iteration}",
        )
    os.makedirs(args.diagnostic_dir, exist_ok=True)

    print("=" * 100)
    print("MATRIXQUERY POINT-SPECIFIC / AUDIO-FLOW DIAGNOSTIC")
    print("version         :", VERSION)
    print("model           :", dataset.model_path)
    print("iteration       :", args.iteration)
    print("lip_cluster_dir :", args.lip_cluster_dir)
    print("diagnostic_dir  :", args.diagnostic_dir)
    print("=" * 100)

    gaussians, scene = load_model(dataset, hyper, args)
    model = gaussians._deformation.deformation_net
    train_set = scene.getTrainCameras()

    ids = parse_ids(args.frame_ids) + auto_frames(assignments)
    ids = list(
        dict.fromkeys(
            uid
            for uid in ids
            if 0 <= uid < len(train_set) and uid in assignments
        )
    )
    if not ids:
        raise RuntimeError("No valid diagnostic frame ids")

    # Diagnostic probe labels only: no supervision, no inference input.
    c0_uid = representative_frame(assignments, 0)
    c6_uid = representative_frame(assignments, 6)
    c0_aud, _, _ = camera_conditions(train_set[c0_uid])
    c6_aud, _, _ = camera_conditions(train_set[c6_uid])

    print("[CONTROL] representative C0 frame:", c0_uid)
    print("[CONTROL] representative C6 frame:", c6_uid)

    rows = []
    details = {}
    matrix_once = None

    for uid in ids:
        gt = assignments[uid]
        print("\n" + "-" * 100)
        print(f"[FRAME {uid}] GT=C{gt}")

        ctx = fixed_context(model, gaussians, train_set[uid])

        if matrix_once is None:
            matrix_once = matrix_diagnostics(
                model,
                ctx["lip_f"],
                sample_points=args.matrix_sample_points,
            )
            print("[MATRIX]")
            for k, v in matrix_once.items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")

        far = choose_far_audio(
            model,
            train_set,
            uid,
            ctx["base_f"].dtype,
            candidate_count=args.swap_candidates,
        )

        orig = run_variant(model, ctx, ctx["aud"])
        zero = run_variant(model, ctx, torch.zeros_like(ctx["aud"]))
        swap = run_variant(model, ctx, far["audio"])

        # Same target spatial / eye / view. Audio only changes.
        c0 = run_variant(model, ctx, c0_aud)
        c6 = run_variant(model, ctx, c6_aud)

        row = {
            "frame": int(uid),
            "gt_cluster": int(gt),
            "swap_frame": int(far["uid"]),
            "swap_gt_cluster": int(assignments.get(int(far["uid"]), -1)),
            "swap_audio_token_dist": float(far["token_l2_from_target"]),
            "Q_norm": mean_l2(orig["Q"]),
            "A_norm": mean_l2(orig["A"]),
            "O_norm": mean_l2(orig["O"]),
            "H_norm": mean_l2(orig["H"]),
            "dx_norm": mean_l2(orig["dx"]),
            "rebuild_err": float(orig["rebuild_err"]),
        }

        row.update(pair_flow("zero", orig, zero))
        row.update(pair_flow("swap", orig, swap))
        row.update(pair_flow("openclose", c0, c6))

        qps_swap = delta_point_specific_metrics(orig["Q"], swap["Q"])
        qps_zero = delta_point_specific_metrics(orig["Q"], zero["Q"])

        for k, v in qps_swap.items():
            row[f"Q_swap_{k}"] = v
        for k, v in qps_zero.items():
            row[f"Q_zero_{k}"] = v

        oc_dx = dx_axis_metrics(c0["dx"], c6["dx"])
        for k, v in oc_dx.items():
            row[f"openclose_{k}"] = v

        rows.append(row)
        details[str(uid)] = {
            "gt_cluster": int(gt),
            "swap_frame": int(far["uid"]),
            "swap_gt_cluster": int(assignments.get(int(far["uid"]), -1)),
            "q_point_specific_swap": qps_swap,
            "q_point_specific_zero": qps_zero,
            "openclose_dx": oc_dx,
        }

        print(
            "[FLOW SWAP] "
            f"Q={row['swap_Q_rel']:.4f} "
            f"A={row['swap_A_rel']:.4f} "
            f"O={row['swap_O_rel']:.4f} "
            f"H={row['swap_H_rel']:.4f} "
            f"dx={row['swap_dx_rel']:.4f}"
        )
        print(
            "[POINT-SPECIFIC SWAP] "
            f"ratio={row['Q_swap_point_specific_ratio']:.4f} "
            f"global={row['Q_swap_global_ratio']:.4f} "
            f"cos_to_mean={row['Q_swap_delta_point_cos_to_mean']:.4f}"
        )
        print(
            "[FLOW ZERO] "
            f"Q={row['zero_Q_rel']:.4f} "
            f"A={row['zero_A_rel']:.4f} "
            f"O={row['zero_O_rel']:.4f} "
            f"H={row['zero_H_rel']:.4f} "
            f"dx={row['zero_dx_rel']:.4f}"
        )
        print(
            "[C0 vs C6 | SAME spatial/eye/view] "
            f"Q={row['openclose_Q_rel']:.4f} "
            f"A={row['openclose_A_rel']:.4f} "
            f"H={row['openclose_H_rel']:.4f} "
            f"dx={row['openclose_dx_rel']:.4f} "
            f"dx_abs={row['openclose_dx_diff_l2_mean']:.6f}"
        )
        print(
            "[C0 vs C6 dx axis mean_abs] "
            f"x={row['openclose_dx_diff_mean_abs_x']:.6f} "
            f"y={row['openclose_dx_diff_mean_abs_y']:.6f} "
            f"z={row['openclose_dx_diff_mean_abs_z']:.6f}"
        )

    mean_keys = [
        "swap_Q_rel", "swap_A_rel", "swap_O_rel", "swap_H_rel", "swap_dx_rel",
        "zero_Q_rel", "zero_A_rel", "zero_O_rel", "zero_H_rel", "zero_dx_rel",
        "Q_swap_point_specific_ratio",
        "Q_swap_global_ratio",
        "Q_swap_delta_point_cos_to_mean",
        "Q_zero_point_specific_ratio",
        "Q_zero_global_ratio",
        "Q_zero_delta_point_cos_to_mean",
        "openclose_Q_rel",
        "openclose_A_rel",
        "openclose_O_rel",
        "openclose_H_rel",
        "openclose_dx_rel",
        "openclose_dx_diff_l2_mean",
        "openclose_dx_diff_mean_abs_x",
        "openclose_dx_diff_mean_abs_y",
        "openclose_dx_diff_mean_abs_z",
    ]
    means = mean_rows(rows, mean_keys)

    by_cluster = {}
    for c in range(7):
        rr = [r for r in rows if r["gt_cluster"] == c]
        if rr:
            by_cluster[str(c)] = mean_rows(rr, mean_keys)
            by_cluster[str(c)]["n"] = len(rr)

    result = {
        "version": VERSION,
        "architecture": {
            "expected_trainable_params": EXPECTED_PARAMS,
            "lip_query": "Q_i = reshape(Linear(F_i),64,64) @ Audio",
            "residual": "A + F_lip",
            "K": "KeyEncoder([F, cluster_id])",
            "V": "F",
        },
        "control_frames": {
            "C0_frame": c0_uid,
            "C6_frame": c6_uid,
        },
        "matrix": matrix_once,
        "means": means,
        "by_cluster": by_cluster,
        "rows": rows,
        "details": details,
    }

    out_json = os.path.join(
        args.diagnostic_dir,
        "matrixq_point_specific_diagnostic.json",
    )
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 100)
    print("FINAL MATRIX DIAGNOSTIC")
    print(json.dumps(matrix_once, indent=2))
    print("\nMEANS")
    print(json.dumps(means, indent=2))
    print("\nINTERPRETATION GUIDE")
    print(
        "1) Q_swap_point_specific_ratio near 0 + cos_to_mean near 1 "
        "=> MatrixQ collapsed toward global audio conditioning."
    )
    print(
        "2) point-specific ratio substantial, but swap_Q_rel >> swap_A_rel "
        "=> Q changes point-specifically but K/attention does not use it well."
    )
    print(
        "3) Q/A/H/dx all change, but C0-vs-C6 dx weak "
        "=> audio affects deformation, but not a useful mouth-opening mode."
    )
    print(
        "4) spatial_to_bias_ratio very small / bias_to_full_ratio large "
        "=> M(F_i) is dominated by shared bias."
    )
    print(
        "5) flow + C0-vs-C6 dx both strong but rendered mouth still fails "
        "=> inspect deformation direction, V representation, or anatomical "
        "correspondence next."
    )
    print("saved:", out_json)
    print("=" * 100)


if __name__ == "__main__":
    main()
