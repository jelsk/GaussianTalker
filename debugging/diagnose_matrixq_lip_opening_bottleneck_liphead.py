#!/usr/bin/env python3
"""
GaussianTalker4 MatrixQ Lip Opening Bottleneck Diagnostic
========================================================

No model weights are changed.

Question:
    Where does frame-dependent mouth-opening amplitude disappear?

For stratified train frames, collect:
    Audio token -> Q -> pure attention A -> post-transformer O
                -> Lip+View fused H -> trained pos_deform -> predicted gap pg

Target:
    tg = the exact calibrated per-frame 3DMM -> Stage1 Gaussian opening
         used by LipOpen training.

Measurements:
1) Actual trained output:
       corr(pg, tg)
       std(pg) / std(tg)
       slope pg ~ tg
       MAE
       per-cluster pg/tg means

2) Frozen-stage linear decodability:
       Audio, Q, A, O, H -> tg
   Q/A/O/H are pooled anatomically:
       [mean(upper), mean(lower), lower-upper] = 192D.
   A ridge probe is fit ONLY after freezing the model.

Interpretation:
- Audio good, Q good, A drops        => attention/KV bottleneck.
- A/O good, H drops                  => Lip+View fusion bottleneck.
- H good, actual pg poor             => trained pos_deform bottleneck.
- H poor already                     => representation before head lacks
                                        usable opening-amplitude information.
- Audio itself poor                  => exact per-frame opening target is only
                                        weakly predictable from audio; stronger
                                        downstream supervision alone cannot fix it.
"""

import argparse
import json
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

from debugging.diagnose_stage2_geolip_k7_keyid_resfix_matrixq_liphead import (
    load_assignments,
    load_model,
    fixed_context,
    run_variant,
)

from utils.lip_open_supervision import build_opening_supervision


VERSION = "2026-08-26-matrixq-liphead-opening-bottleneck-v1"


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def scalar_metrics(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    err = pred - target
    var_t = float(np.var(target))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = float("nan") if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot

    if var_t < 1e-12:
        slope = float("nan")
    else:
        slope = float(
            np.mean((target - target.mean()) * (pred - pred.mean())) / var_t
        )

    return {
        "n": int(len(target)),
        "target_mean": float(target.mean()),
        "target_std": float(target.std()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "pred_mean": float(pred.mean()),
        "pred_std": float(pred.std()),
        "pred_min": float(pred.min()),
        "pred_max": float(pred.max()),
        "pred_over_target_std_ratio": float(
            pred.std() / max(target.std(), 1e-12)
        ),
        "pearson": pearson(pred, target),
        "slope_pred_vs_target": slope,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": r2,
    }


def stratified_uids(assignments, per_cluster):
    out = []
    by_cluster = {}

    for c in range(7):
        ids = np.asarray(
            sorted(uid for uid, label in assignments.items() if label == c),
            dtype=np.int64,
        )
        if len(ids) == 0:
            raise RuntimeError(f"No frames in C{c}")

        n = min(int(per_cluster), len(ids))
        pos = np.linspace(0, len(ids) - 1, num=n)
        pos = np.round(pos).astype(np.int64)

        selected = []
        seen = set()
        for p in pos.tolist():
            uid = int(ids[p])
            if uid not in seen:
                selected.append(uid)
                seen.add(uid)

        by_cluster[str(c)] = selected
        out.extend(selected)

    return out, by_cluster


def pool_ul(t, upper, lower):
    """
    t: [1, Nlip, D]
    returns 3D pooled feature:
      [upper_mean, lower_mean, lower_mean-upper_mean]
    """
    if t.dim() != 3 or t.shape[0] != 1:
        raise RuntimeError(f"Expected [1,N,D], got {tuple(t.shape)}")

    up = t.index_select(1, upper).mean(dim=1)[0]
    lo = t.index_select(1, lower).mean(dim=1)[0]
    diff = lo - up
    return torch.cat([up, lo, diff], dim=-1)


def predicted_gap(base_lip_xyz, dx, upper, lower, axis):
    """
    base_lip_xyz: [Nlip,3]
    dx: [1,Nlip,3]
    """
    p = base_lip_xyz + dx[0]
    up = p.index_select(0, upper).mean(dim=0)
    lo = p.index_select(0, lower).mean(dim=0)
    return float(torch.dot(lo - up, axis).item())


def deformation_open_component(dx, upper, lower, axis):
    d = dx[0]
    up = d.index_select(0, upper).mean(dim=0)
    lo = d.index_select(0, lower).mean(dim=0)
    return float(torch.dot(lo - up, axis).item())


def make_stratified_split(labels, train_fraction, seed):
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(int(seed))

    train_idx = []
    test_idx = []

    for c in sorted(np.unique(labels).tolist()):
        idx = np.flatnonzero(labels == c)
        idx = idx.copy()
        rng.shuffle(idx)

        n_train = int(round(len(idx) * float(train_fraction)))
        n_train = max(1, min(n_train, len(idx) - 1))

        train_idx.extend(idx[:n_train].tolist())
        test_idx.extend(idx[n_train:].tolist())

    return (
        np.asarray(sorted(train_idx), dtype=np.int64),
        np.asarray(sorted(test_idx), dtype=np.int64),
    )


def ridge_fit_predict(X_train, y_train, X_eval, alpha):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_eval = np.asarray(X_eval, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd < 1e-8] = 1.0

    Xs = (X_train - mu) / sd
    Xe = (X_eval - mu) / sd

    ym = float(y_train.mean())
    yc = y_train - ym

    d = Xs.shape[1]
    gram = Xs.T @ Xs
    rhs = Xs.T @ yc
    w = np.linalg.solve(
        gram + float(alpha) * np.eye(d, dtype=np.float64),
        rhs,
    )

    return Xe @ w + ym


def ridge_probe(X, y, labels, seed=6666):
    """
    Nested stratified split:
      outer 70/30 train/test
      inner 80/20 on outer-train chooses alpha
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    outer_train, outer_test = make_stratified_split(
        labels, train_fraction=0.70, seed=seed
    )

    inner_rel_train, inner_rel_val = make_stratified_split(
        labels[outer_train], train_fraction=0.80, seed=seed + 1
    )
    inner_train = outer_train[inner_rel_train]
    inner_val = outer_train[inner_rel_val]

    alphas = [
        1e-4, 1e-3, 1e-2, 1e-1,
        1.0, 10.0, 100.0, 1000.0,
    ]

    best = None
    for alpha in alphas:
        pred_val = ridge_fit_predict(
            X[inner_train],
            y[inner_train],
            X[inner_val],
            alpha,
        )
        mae = float(np.mean(np.abs(pred_val - y[inner_val])))
        item = (mae, alpha)
        if best is None or item < best:
            best = item

    best_alpha = float(best[1])
    pred_test = ridge_fit_predict(
        X[outer_train],
        y[outer_train],
        X[outer_test],
        best_alpha,
    )

    m = scalar_metrics(pred_test, y[outer_test])
    m.update({
        "best_alpha": best_alpha,
        "train_n": int(len(outer_train)),
        "test_n": int(len(outer_test)),
        "feature_dim": int(X.shape[1]),
    })
    return m


def temporal_ridge_probe(X, y):
    """
    Chronological 70/30 split. This is harder than random/stratified and
    checks that probe performance is not just temporal memorization.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    n = len(y)
    cut = max(2, min(n - 1, int(round(0.70 * n))))
    train = np.arange(0, cut, dtype=np.int64)
    test = np.arange(cut, n, dtype=np.int64)

    # Conservative fixed ridge for the temporal audit.
    alpha = 10.0
    pred = ridge_fit_predict(
        X[train], y[train], X[test], alpha
    )
    m = scalar_metrics(pred, y[test])
    m.update({
        "alpha": alpha,
        "train_n": int(len(train)),
        "test_n": int(len(test)),
        "feature_dim": int(X.shape[1]),
    })
    return m


def summarize_by_cluster(rows):
    out = {}
    for c in range(7):
        rr = [r for r in rows if int(r["cluster"]) == c]
        if not rr:
            continue

        tg = np.asarray([r["tg"] for r in rr], dtype=np.float64)
        pg = np.asarray([r["pg"] for r in rr], dtype=np.float64)

        out[str(c)] = {
            "n": int(len(rr)),
            "tg_mean": float(tg.mean()),
            "tg_std": float(tg.std()),
            "pg_mean": float(pg.mean()),
            "pg_std": float(pg.std()),
            "pg_minus_tg_mean": float((pg - tg).mean()),
        }
    return out


def verdict(actual, probes):
    audio = probes["Audio"]["stratified_test"]
    q = probes["Q"]["stratified_test"]
    a = probes["A"]["stratified_test"]
    o = probes["O"]["stratified_test"]
    h = probes["H"]["stratified_test"]

    ac = actual["pearson"]
    ar = actual["pred_over_target_std_ratio"]

    def corr(m):
        v = m.get("pearson", float("nan"))
        return -999.0 if not np.isfinite(v) else float(v)

    # The thresholds are deliberately broad; print raw metrics as primary evidence.
    if corr(audio) < 0.25:
        return {
            "label": "AUDIO_TARGET_WEAK",
            "message": (
                "The frozen audio token itself weakly predicts exact per-frame opening. "
                "Frame-level L_open may be asking the audio path to explain geometry "
                "that is only weakly determined by audio."
            ),
        }

    if corr(q) >= 0.35 and corr(a) < corr(q) - 0.15:
        return {
            "label": "ATTENTION_KV_BOTTLENECK",
            "message": (
                "Opening is decodable from MatrixQ but drops materially after pure "
                "cross-attention. Inspect V=F, diffuse global Lip attention, and K/V retrieval."
            ),
        }

    if corr(a) >= 0.35 and corr(h) < corr(a) - 0.15:
        return {
            "label": "POST_ATTENTION_OR_FUSION_BOTTLENECK",
            "message": (
                "Opening survives pure attention but is reduced before/at fused H. "
                "Compare A->O and O->H to localize transformer vs Lip+View fusion."
            ),
        }

    if corr(h) >= 0.35 and (ac < corr(h) - 0.15 or ar < 0.50):
        return {
            "label": "POS_DEFORM_BOTTLENECK",
            "message": (
                "Fused H contains decodable opening information, but the trained xyz "
                "head produces weak/compressed frame-dependent opening."
            ),
        }

    if corr(h) < 0.30:
        return {
            "label": "REPRESENTATION_BOTTLENECK_BEFORE_HEAD",
            "message": (
                "Fused H itself does not retain strong linearly decodable opening "
                "amplitude. Increasing the xyz-head loss alone is unlikely to solve it."
            ),
        }

    return {
        "label": "MIXED_OR_NONLINEAR",
        "message": (
            "No single stage dominates under the broad thresholds. Use the reported "
            "Audio/Q/A/O/H probe correlations and actual pg/tg compression directly."
        ),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Locate MatrixQ Lip opening-amplitude bottleneck"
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
    ap.add_argument("--lip_cluster_dir", default="")
    ap.add_argument(
        "--open_3dmm_dir",
        default="data_utils/face_tracking/3DMM",
    )
    ap.add_argument("--open_ul_margin", type=float, default=0.10)

    ap.add_argument(
        "--samples_per_cluster",
        type=int,
        default=40,
        help="Evenly spaced frames per GeoLip cluster. Default total ~= 280.",
    )
    ap.add_argument("--seed", type=int, default=6666)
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

    if not dataset.model_path:
        raise RuntimeError("Pass -m/--model_path")
    if not dataset.source_path:
        raise RuntimeError("Pass -s/--source_path")

    subject = os.path.basename(
        os.path.normpath(dataset.source_path)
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
            f"diagnostics_opening_bottleneck_iter{args.iteration}",
        )
    os.makedirs(args.diagnostic_dir, exist_ok=True)

    print("=" * 100)
    print("MATRIXQ LIP OPENING BOTTLENECK DIAGNOSTIC")
    print("version    :", VERSION)
    print("model      :", dataset.model_path)
    print("iteration  :", args.iteration)
    print("samples/C  :", args.samples_per_cluster)
    print("output     :", args.diagnostic_dir)
    print("=" * 100)

    assignments = load_assignments(args.lip_cluster_dir)
    uids, selected_by_cluster = stratified_uids(
        assignments,
        args.samples_per_cluster,
    )

    gaussians, scene = load_model(dataset, hyper, args)
    wrapper = gaussians._deformation
    model = wrapper.deformation_net
    train_set = scene.getTrainCameras()

    # Reuse the exact target definition from LipOpen training.
    open_sup = build_opening_supervision(
        dataset,
        args,
        gaussians,
        wrapper,
        margin=float(args.open_ul_margin),
    )

    upper = open_sup["upper_local"]
    lower = open_sup["lower_local"]
    axis = open_sup["axis"].to(
        device="cuda",
        dtype=gaussians.get_xyz.dtype,
    )
    lip_global = open_sup["model_lip_global"]
    base_lip_xyz = gaussians.get_xyz.index_select(
        0, lip_global
    ).detach()

    print("[DIAG] selected frames:", len(uids))
    print(
        "[DIAG] upper/lower:",
        int(upper.numel()),
        int(lower.numel()),
    )

    features = {
        "Audio": [],
        "Q": [],
        "A": [],
        "O": [],
        "H": [],
    }
    targets = []
    labels = []
    rows = []

    with torch.no_grad():
        for n, uid in enumerate(uids, start=1):
            if uid >= len(train_set):
                raise RuntimeError(
                    f"uid={uid} outside train_set len={len(train_set)}"
                )
            if uid not in open_sup["target_by_uid"]:
                raise KeyError(
                    f"uid={uid} missing LipOpen target"
                )

            ctx = fixed_context(
                model,
                gaussians,
                train_set[uid],
            )
            out = run_variant(
                model,
                ctx,
                ctx["aud"],
            )

            tg = float(open_sup["target_by_uid"][uid])
            pg = predicted_gap(
                base_lip_xyz,
                out["dx"],
                upper,
                lower,
                axis,
            )
            dx_open = deformation_open_component(
                out["dx"],
                upper,
                lower,
                axis,
            )

            # Audio token has no point axis.
            audio_vec = out["enc_a"].detach().reshape(-1)

            features["Audio"].append(
                audio_vec.float().cpu().numpy()
            )
            for stage in ("Q", "A", "O", "H"):
                features[stage].append(
                    pool_ul(
                        out[stage],
                        upper,
                        lower,
                    )
                    .float()
                    .cpu()
                    .numpy()
                )

            targets.append(tg)
            labels.append(int(assignments[uid]))
            rows.append({
                "uid": int(uid),
                "cluster": int(assignments[uid]),
                "tg": tg,
                "pg": pg,
                "pg_minus_tg": pg - tg,
                "dx_open_component": dx_open,
            })

            if n == 1 or n % 20 == 0 or n == len(uids):
                print(
                    f"[{n:4d}/{len(uids)}] "
                    f"uid={uid:4d} C{assignments[uid]} "
                    f"tg={tg:.6f} pg={pg:.6f}"
                )

    y = np.asarray(targets, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int64)
    pg_all = np.asarray(
        [r["pg"] for r in rows],
        dtype=np.float64,
    )

    actual = scalar_metrics(pg_all, y)

    probes = {}
    for stage, vals in features.items():
        X = np.stack(vals, axis=0)
        probes[stage] = {
            "stratified_test": ridge_probe(
                X, y, lab, seed=args.seed
            ),
            # Sort by UID before temporal split.
            "temporal_test": None,
        }

        uid_arr = np.asarray(
            [r["uid"] for r in rows],
            dtype=np.int64,
        )
        order = np.argsort(uid_arr)
        probes[stage]["temporal_test"] = temporal_ridge_probe(
            X[order], y[order]
        )

    by_cluster = summarize_by_cluster(rows)
    final_verdict = verdict(actual, probes)

    result = {
        "version": VERSION,
        "checkpoint": {
            "model_path": dataset.model_path,
            "iteration": int(args.iteration),
        },
        "sampling": {
            "samples_per_cluster": int(args.samples_per_cluster),
            "total": int(len(uids)),
            "selected_by_cluster": selected_by_cluster,
            "seed": int(args.seed),
        },
        "target": {
            "definition": (
                "same calibrated per-frame 3DMM -> Stage1 Gaussian "
                "opening used by LipOpen training"
            ),
            "C0_endpoint": open_sup["endpoint"]["0"]
            if "0" in open_sup["endpoint"]
            else open_sup["endpoint"].get(0),
            "C6_endpoint": open_sup["endpoint"]["6"]
            if "6" in open_sup["endpoint"]
            else open_sup["endpoint"].get(6),
        },
        "actual_pg_vs_tg": actual,
        "linear_decodability": probes,
        "by_cluster": by_cluster,
        "verdict": final_verdict,
        "rows": rows,
    }

    out_json = os.path.join(
        args.diagnostic_dir,
        "opening_bottleneck_diagnostic.json",
    )
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 100)
    print("FINAL OPENING BOTTLENECK DIAGNOSTIC")
    print("\n[ACTUAL TRAINED OUTPUT: pg vs tg]")
    print(
        f"corr={actual['pearson']:.4f} "
        f"std_ratio={actual['pred_over_target_std_ratio']:.4f} "
        f"slope={actual['slope_pred_vs_target']:.4f} "
        f"MAE={actual['mae']:.6f}"
    )

    print("\n[LINEAR DECODABILITY -> tg | stratified held-out test]")
    for stage in ("Audio", "Q", "A", "O", "H"):
        m = probes[stage]["stratified_test"]
        print(
            f"{stage:5s}: "
            f"corr={m['pearson']:+.4f} "
            f"R2={m['r2']:+.4f} "
            f"MAE={m['mae']:.6f} "
            f"alpha={m['best_alpha']:.4g}"
        )

    print("\n[TEMPORAL HELD-OUT AUDIT]")
    for stage in ("Audio", "Q", "A", "O", "H"):
        m = probes[stage]["temporal_test"]
        print(
            f"{stage:5s}: "
            f"corr={m['pearson']:+.4f} "
            f"R2={m['r2']:+.4f} "
            f"MAE={m['mae']:.6f}"
        )

    print("\n[PER CLUSTER]")
    for c in range(7):
        m = by_cluster[str(c)]
        print(
            f"C{c}: n={m['n']:3d} "
            f"tg={m['tg_mean']:.6f}±{m['tg_std']:.6f} "
            f"pg={m['pg_mean']:.6f}±{m['pg_std']:.6f} "
            f"bias={m['pg_minus_tg_mean']:+.6f}"
        )

    print("\n[VERDICT]")
    print(final_verdict["label"])
    print(final_verdict["message"])
    print("\nsaved:", out_json)
    print("=" * 100)


if __name__ == "__main__":
    main()
