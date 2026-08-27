#!/usr/bin/env python3
"""
GeoLip-K7 KeyID residual-shortcut diagnostic.

Checks two things on the completed Stage2 checkpoint:
  1) REAL Lip cross-attention response BEFORE residual/LN/FFN.
  2) Effect of the current residual A + Q versus the proposed residual A + F_base.

It captures the exact K/V source tensors passed into the trained Lip attention,
so KeyID/KeyEncoder is included automatically. Therefore cluster-mass diagnostics
use the real trained KeyID keys rather than raw_feature by mistake.

No model parameter is changed. The A+F_base path is only a counterfactual
forward diagnostic using the already-trained weights.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent if _THIS.parent.name == "debugging" else _THIS.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from arguments import ModelParams, ModelHiddenParams
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams

# IMPORTANT: this must be the KeyID diagnostic loader, not the legacy no-KeyID loader.
from debugging.diagnose_stage2_geolip_k7_keyid_audio_response import (
    camera_conditions,
    choose_far_audio,
    fixed_context,
    load_trained_model,
    mean_l2,
    parse_ids,
    relative_diff,
)

VERSION = "2026-08-24-keyid-residual-shortcut-probe-v1"


def normalized_entropy(p):
    p = p.clamp_min(1e-12)
    e = -(p * p.log()).sum()
    if p.numel() <= 1:
        return 0.0
    return float((e / math.log(p.numel())).item())


@torch.no_grad()
def run_lip_branch_probe(model, q_lip, f_base_lip):
    """
    Capture exact first/only cross-attention output A and exact K/V source.

    Current model:
        Q = F_base + Audio
        r1_current = LN(A + Q)

    Proposed residual:
        r1_fixed = LN(A + F_base)

    Then the SAME trained FFN/LN is applied to both paths.
    """
    branch = model.lip_branch
    if len(branch.transformer.layers) != 1:
        raise RuntimeError(
            f"This probe expects n_layer=1, got {len(branch.transformer.layers)}"
        )

    layer = branch.transformer.layers[0]
    attn = layer.enc_dec_attention
    cap = {}

    def pre_hook(_module, inputs):
        if len(inputs) != 3:
            raise RuntimeError(f"Expected attention(q,k,v), got {len(inputs)} args")
        cap["key_source"] = inputs[1].detach()
        cap["value_source"] = inputs[2].detach()

    def out_hook(_module, _inputs, output):
        cap["pure_attn"] = output.detach()

    h_pre = attn.register_forward_pre_hook(pre_hook)
    h_out = attn.register_forward_hook(out_hook)
    try:
        o_actual = branch(q_lip)
    finally:
        h_pre.remove()
        h_out.remove()

    if "pure_attn" not in cap or "key_source" not in cap:
        raise RuntimeError("Failed to capture real Lip attention internals")

    A = cap["pure_attn"]

    # model is eval(), so dropout is identity; keep calls for exact topology.
    r1_current = layer.norm1(layer.dropout1(A) + q_lip)
    r1_fixed = layer.norm1(layer.dropout1(A) + f_base_lip)

    def finish(r1):
        x = layer.ffn(r1)
        x = layer.dropout2(x)
        return layer.norm2(x + r1)

    o_current_rebuilt = finish(r1_current)
    o_fixed = finish(r1_fixed)

    rebuild_err = float((o_current_rebuilt - o_actual).abs().max().item())
    if rebuild_err > 1e-5:
        raise RuntimeError(
            "Residual reconstruction audit failed: "
            f"max|rebuilt-current - actual|={rebuild_err:.3e}"
        )

    return {
        "A": A,
        "r1_current": r1_current,
        "r1_fixed": r1_fixed,
        "o_current": o_actual,
        "o_fixed": o_fixed,
        "key_source": cap["key_source"],
        "value_source": cap["value_source"],
        "rebuild_err": rebuild_err,
    }


@torch.no_grad()
def run_audio_variant(model, ctx, aud):
    enc_a, _, _ = model._encode_conditions(
        aud, ctx["eye"], ctx["cam"], dtype=ctx["base_f"].dtype
    )
    q_lip = model._make_query(ctx["lip_f"], enc_a)
    p = run_lip_branch_probe(model, q_lip, ctx["lip_f"])

    # Current trained path.
    h_current = model.lip_fusion(
        torch.cat([p["o_current"], ctx["o_view_lip"]], dim=-1)
    )
    hidden_current = ctx["o_view"].index_copy(
        1, model.base_lip_indices, h_current
    )
    hidden_current = hidden_current.index_copy(
        1, model.base_eye_indices, ctx["h_eye"]
    )
    dx_current = model.pos_deform(hidden_current).index_select(
        1, model.base_lip_indices
    )

    # Counterfactual fixed first residual, same trained downstream weights.
    h_fixed = model.lip_fusion(
        torch.cat([p["o_fixed"], ctx["o_view_lip"]], dim=-1)
    )
    hidden_fixed = ctx["o_view"].index_copy(
        1, model.base_lip_indices, h_fixed
    )
    hidden_fixed = hidden_fixed.index_copy(
        1, model.base_eye_indices, ctx["h_eye"]
    )
    dx_fixed = model.pos_deform(hidden_fixed).index_select(
        1, model.base_lip_indices
    )

    return {
        "enc_a": enc_a,
        "q": q_lip,
        "A": p["A"],
        "r1_current": p["r1_current"],
        "r1_fixed": p["r1_fixed"],
        "o_current": p["o_current"],
        "o_fixed": p["o_fixed"],
        "h_current": h_current,
        "h_fixed": h_fixed,
        "dx_current": dx_current,
        "dx_fixed": dx_fixed,
        "key_source": p["key_source"],
        "rebuild_err": p["rebuild_err"],
    }


@torch.no_grad()
def real_cluster_mass(model, q_lip, key_source, max_queries=256, q_chunk=32):
    """Cluster attention mass using the EXACT key_source passed by the trained branch."""
    branch = model.lip_branch
    attn = branch.transformer.layers[0].enc_dec_attention

    n_q = q_lip.shape[1]
    take = min(int(max_queries), n_q)
    q_idx = torch.linspace(0, n_q - 1, steps=take, device=q_lip.device).round().long().unique()
    q = q_lip.index_select(1, q_idx)

    q_proj = attn._split_q(attn.w_q(q))
    k_proj = attn._split_kv(attn.w_k(key_source))
    scale = 1.0 / math.sqrt(attn.d_head)

    offsets = [0]
    for n in branch.point_counts:
        offsets.append(offsets[-1] + int(n))

    mass_sum = torch.zeros(
        branch.num_clusters, device=q.device, dtype=torch.float64
    )

    for q0 in range(0, q_proj.shape[2], int(q_chunk)):
        q1 = min(q0 + int(q_chunk), q_proj.shape[2])
        qq = q_proj[:, :, q0:q1, :]
        scores = torch.einsum("bhqd,hmd->bhqm", qq, k_proj) * scale
        probs = torch.softmax(scores, dim=-1)
        for k in range(branch.num_clusters):
            c0, c1 = offsets[k], offsets[k + 1]
            mass_sum[k] += probs[..., c0:c1].sum().double()

    mass = mass_sum / mass_sum.sum().clamp_min(1e-12)
    return {
        "mass": [float(v) for v in mass.cpu().tolist()],
        "entropy": normalized_entropy(mass.float()),
    }


def rel(a, b):
    return relative_diff(a, b)[1]


def main():
    ap = argparse.ArgumentParser(description="KeyID residual-shortcut diagnostic")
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
    ap.add_argument("--frame_ids", default="2595,2103")
    ap.add_argument("--extra_even_frames", type=int, default=6)
    ap.add_argument("--swap_candidates", type=int, default=32)
    ap.add_argument("--attention_probe_queries", type=int, default=256)
    ap.add_argument("--attention_score_q_chunk", type=int, default=32)
    ap.add_argument("--diagnostic_dir", default="")
    ap.add_argument("--quiet", action="store_true")

    args = ap.parse_args()
    if args.configs:
        import mmcv
        cfg = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, cfg)

    safe_state(args.quiet)
    dataset = lp.extract(args)
    hyper = hp.extract(args)

    if not args.model_path:
        raise RuntimeError("Pass -m/--model_path")
    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(
            args.model_path, f"diagnostics_residual_probe_iter{args.iteration}"
        )
    out_dir = Path(args.diagnostic_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print("GEOLIP K7 KEYID: PURE ATTENTION + RESIDUAL SHORTCUT PROBE")
    print("version   :", VERSION)
    print("model     :", args.model_path)
    print("iteration :", args.iteration)
    print("=" * 94)

    gaussians, scene = load_trained_model(dataset, hyper, args)
    model = gaussians._deformation.deformation_net
    train_set = scene.getTrainCameras()

    ids = parse_ids(args.frame_ids)
    if args.extra_even_frames > 0:
        ids += np.linspace(
            0, len(train_set) - 1, int(args.extra_even_frames)
        ).round().astype(int).tolist()
    ids = list(dict.fromkeys(i for i in ids if 0 <= i < len(train_set)))

    rows = []
    details = {}

    for uid in ids:
        print(f"\n[FRAME {uid}]")
        cam = train_set[int(uid)]
        ctx = fixed_context(model, gaussians, cam)

        far = choose_far_audio(
            model,
            train_set,
            uid,
            ctx["base_f"].dtype,
            candidate_count=args.swap_candidates,
        )

        orig = run_audio_variant(model, ctx, ctx["aud"])
        zero = run_audio_variant(model, ctx, torch.zeros_like(ctx["aud"]))
        swap = run_audio_variant(model, ctx, far["audio"])

        row = {
            "frame": int(uid),
            "swap_frame": int(far["uid"]),
            "audio_norm": mean_l2(orig["enc_a"]),
            "f_base_lip_norm": mean_l2(ctx["lip_f"]),
            "q_norm": mean_l2(orig["q"]),
            "rebuild_err": float(orig["rebuild_err"]),
            # Direct difference caused ONLY by replacing +Q with +F_base.
            "shortcut_r1_rel": rel(orig["r1_current"], orig["r1_fixed"]),
            "shortcut_o_rel": rel(orig["o_current"], orig["o_fixed"]),
            "shortcut_h_rel": rel(orig["h_current"], orig["h_fixed"]),
            "shortcut_dx_rel": rel(orig["dx_current"], orig["dx_fixed"]),
        }

        for name, other in (("zero", zero), ("swap", swap)):
            row[f"{name}_q_rel"] = rel(orig["q"], other["q"])
            row[f"{name}_A_pure_rel"] = rel(orig["A"], other["A"])
            row[f"{name}_o_current_rel"] = rel(orig["o_current"], other["o_current"])
            row[f"{name}_o_fixed_rel"] = rel(orig["o_fixed"], other["o_fixed"])
            row[f"{name}_dx_current_rel"] = rel(orig["dx_current"], other["dx_current"])
            row[f"{name}_dx_fixed_rel"] = rel(orig["dx_fixed"], other["dx_fixed"])

        mo = real_cluster_mass(
            model, orig["q"], orig["key_source"],
            args.attention_probe_queries, args.attention_score_q_chunk,
        )
        mz = real_cluster_mass(
            model, zero["q"], zero["key_source"],
            args.attention_probe_queries, args.attention_score_q_chunk,
        )
        ms = real_cluster_mass(
            model, swap["q"], swap["key_source"],
            args.attention_probe_queries, args.attention_score_q_chunk,
        )

        mass_o = np.asarray(mo["mass"])
        mass_z = np.asarray(mz["mass"])
        mass_s = np.asarray(ms["mass"])
        row["mass_zero_L1"] = float(np.abs(mass_o - mass_z).sum())
        row["mass_swap_L1"] = float(np.abs(mass_o - mass_s).sum())
        row["mass_entropy_orig"] = float(mo["entropy"])

        print("  norms: Audio=%.4f  F_base_lip=%.4f  Q=%.4f" % (
            row["audio_norm"], row["f_base_lip_norm"], row["q_norm"]
        ))
        print(
            "  ZERO : Q=%.4f  A_pure=%.4f  O_current=%.4f  O_fixed=%.4f  "
            "dx_current=%.4f  dx_fixed=%.4f"
            % (
                row["zero_q_rel"], row["zero_A_pure_rel"],
                row["zero_o_current_rel"], row["zero_o_fixed_rel"],
                row["zero_dx_current_rel"], row["zero_dx_fixed_rel"],
            )
        )
        print(
            "  SWAP : Q=%.4f  A_pure=%.4f  O_current=%.4f  O_fixed=%.4f  "
            "dx_current=%.4f  dx_fixed=%.4f"
            % (
                row["swap_q_rel"], row["swap_A_pure_rel"],
                row["swap_o_current_rel"], row["swap_o_fixed_rel"],
                row["swap_dx_current_rel"], row["swap_dx_fixed_rel"],
            )
        )
        print(
            "  SHORTCUT contribution on ORIGINAL: "
            "r1=%.4f  O=%.4f  H=%.4f  dx=%.4f"
            % (
                row["shortcut_r1_rel"], row["shortcut_o_rel"],
                row["shortcut_h_rel"], row["shortcut_dx_rel"],
            )
        )
        print("  REAL KeyID cluster mass orig:", [round(x, 4) for x in mass_o.tolist()])
        print("  REAL KeyID cluster mass zero:", [round(x, 4) for x in mass_z.tolist()])
        print("  REAL KeyID cluster mass swap:", [round(x, 4) for x in mass_s.tolist()])
        print(
            "  mass L1: zero=%.6f swap=%.6f entropy=%.6f"
            % (row["mass_zero_L1"], row["mass_swap_L1"], row["mass_entropy_orig"])
        )

        rows.append(row)
        details[str(uid)] = {
            "mass_orig": mo,
            "mass_zero": mz,
            "mass_swap": ms,
        }

    mean_keys = [
        "audio_norm", "f_base_lip_norm", "q_norm",
        "zero_q_rel", "zero_A_pure_rel", "zero_o_current_rel", "zero_o_fixed_rel",
        "zero_dx_current_rel", "zero_dx_fixed_rel",
        "swap_q_rel", "swap_A_pure_rel", "swap_o_current_rel", "swap_o_fixed_rel",
        "swap_dx_current_rel", "swap_dx_fixed_rel",
        "shortcut_r1_rel", "shortcut_o_rel", "shortcut_h_rel", "shortcut_dx_rel",
        "mass_zero_L1", "mass_swap_L1", "mass_entropy_orig", "rebuild_err",
    ]
    means = {k: float(np.mean([r[k] for r in rows])) for k in mean_keys}

    result = {
        "version": VERSION,
        "model": os.path.abspath(args.model_path),
        "iteration": int(args.iteration),
        "frames": ids,
        "means": means,
        "rows": rows,
        "details": details,
    }
    with open(out_dir / "residual_probe.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 94)
    print("MEAN METRICS")
    print(json.dumps(means, indent=2))
    print("Saved:", out_dir / "residual_probe.json")
    print("=" * 94)


if __name__ == "__main__":
    main()
