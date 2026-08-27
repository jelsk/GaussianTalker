#!/usr/bin/env python3
"""
Audio -> GeoLip K7 consistency diagnostic.

Question
--------
How consistently can the frozen GaussianTalker audio token predict the
frame-level GeoLip K7 visual mouth-geometry label?

Audio path (frozen):
  aud_ds.npy
    -> exact GaussianTalker temporal context
    -> AudioNet
    -> AudioAttNet
    -> audio_mlp
    -> 64D audio token

Only a small diagnostic selector is trained.

Reports for both stratified-random and temporal-last20 splits:
  - Exact Top1 / Top2 / Top4
  - Adjacent +/-1 and +/-2 accuracy
  - Mean absolute cluster-index error
  - Severe error rate |pred-gt| >= 3
  - Balanced Top1
  - 7x7 confusion matrix
  - per-class recall
  - expected-index MAE from softmax probabilities
  - mouth-opening MAE / Pearson correlation

The default opening values are the measured GeoLip K7 mean inner-mouth
openings used in the current Obama experiment:
  C0..C6 = [0.03930, 0.05148, 0.07284, 0.08930,
            0.09428, 0.12302, 0.16994]
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent if _THIS.parent.name == "debugging" else _THIS.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scene.networks import AudioNet, AudioAttNet, MLP
from scene.utils import get_audio_features

NUM_CLASSES = 7
DEFAULT_OPENINGS = [
    0.03930, 0.05148, 0.07284, 0.08930,
    0.09428, 0.12302, 0.16994,
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_exact_audio_contexts(data_dir):
    aud_path = os.path.join(data_dir, "aud_ds.npy")
    tf_path = os.path.join(data_dir, "transforms_train.json")

    if not os.path.isfile(aud_path):
        raise FileNotFoundError(aud_path)
    if not os.path.isfile(tf_path):
        raise FileNotFoundError(tf_path)

    aud = torch.from_numpy(np.load(aud_path))
    if aud.ndim != 3:
        raise RuntimeError(f"Expected aud_ds.npy 3D, got {tuple(aud.shape)}")

    # Same dataset convention:
    # aud_ds.npy [N,16,29] -> [N,29,16]
    aud = aud.float().permute(0, 2, 1)

    with open(tf_path, "r") as f:
        frames = json.load(f)["frames"]

    auds = torch.stack(
        [aud[min(int(fr["aud_id"]), aud.shape[0] - 1)] for fr in frames],
        dim=0,
    )

    contexts = []
    for idx in range(len(frames)):
        x = get_audio_features(auds, att_mode=2, index=idx)
        contexts.append(x.float().cpu())

    contexts = torch.stack(contexts, dim=0)
    return contexts, frames


def load_k7_labels(cluster_dir, n_frames):
    fids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")

    if not os.path.isfile(fids_path):
        raise FileNotFoundError(fids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    fids = np.asarray(np.load(fids_path)).astype(np.int64)
    labs = np.asarray(np.load(labels_path)).astype(np.int64)

    if fids.ndim != 1 or labs.ndim != 1 or len(fids) != len(labs):
        raise RuntimeError(
            f"Bad label arrays: frame_ids={fids.shape}, labels={labs.shape}"
        )
    if len(np.unique(fids)) != len(fids):
        raise RuntimeError("Duplicate frame IDs")
    if labs.min() < 0 or labs.max() >= NUM_CLASSES:
        raise RuntimeError(
            f"Expected K7 labels 0..6, got [{labs.min()}, {labs.max()}]"
        )

    y = np.full(n_frames, -1, dtype=np.int64)
    for fid, lab in zip(fids, labs):
        if fid < 0 or fid >= n_frames:
            raise RuntimeError(f"frame id {fid} outside [0,{n_frames})")
        y[fid] = lab

    missing = np.where(y < 0)[0]
    if len(missing):
        raise RuntimeError(
            f"{len(missing)} train frames have no GeoLip label; "
            f"first={missing[:10].tolist()}"
        )

    return torch.from_numpy(y)


def substate(full_state, prefix):
    out = {}
    for k, v in full_state.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = v
    if not out:
        raise RuntimeError(f"No checkpoint keys found with prefix: {prefix}")
    return out


class FrozenAudioEncoder(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()

        self.audio_net = AudioNet(29, 32)
        self.audio_att_net = AudioAttNet(32)
        self.audio_mlp = MLP(32, 64, 64, 2)

        state = torch.load(checkpoint, map_location="cpu")
        if not isinstance(state, dict):
            raise RuntimeError(f"Expected state_dict in {checkpoint}")

        self.audio_net.load_state_dict(
            substate(state, "deformation_net.audio_net."),
            strict=True,
        )
        self.audio_att_net.load_state_dict(
            substate(state, "deformation_net.audio_att_net."),
            strict=True,
        )
        self.audio_mlp.load_state_dict(
            substate(state, "deformation_net.audio_mlp."),
            strict=True,
        )

        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        # x [B,8,29,16]
        z = []
        for i in range(x.shape[0]):
            zi = self.audio_net(x[i])
            zi = self.audio_att_net(zi.unsqueeze(0))
            z.append(zi)

        z = torch.cat(z, dim=0)
        z = self.audio_mlp(z.unsqueeze(1)).squeeze(1)
        return z


class Selector(nn.Module):
    def __init__(self, kind="mlp"):
        super().__init__()
        if kind == "linear":
            self.net = nn.Linear(64, NUM_CLASSES)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, NUM_CLASSES),
            )
        else:
            raise ValueError(kind)

    def forward(self, x):
        return self.net(x)


def stratified_split(y, val_ratio, seed):
    rng = np.random.default_rng(seed)
    train, val = [], []
    yn = y.cpu().numpy()

    for c in range(NUM_CLASSES):
        idx = np.where(yn == c)[0]
        if len(idx) < 2:
            raise RuntimeError(f"Class C{c} has too few samples: {len(idx)}")

        rng.shuffle(idx)
        nv = max(1, int(round(len(idx) * val_ratio)))
        nv = min(nv, len(idx) - 1)

        val.extend(idx[:nv].tolist())
        train.extend(idx[nv:].tolist())

    rng.shuffle(train)
    rng.shuffle(val)

    return np.asarray(train), np.asarray(val)


def temporal_split(n, val_ratio):
    cut = int(round(n * (1.0 - val_ratio)))
    return np.arange(0, cut), np.arange(cut, n)


def pearson_corr(a, b):
    a = a.float()
    b = b.float()
    a = a - a.mean()
    b = b - b.mean()

    denom = (
        torch.sqrt((a * a).sum())
        * torch.sqrt((b * b).sum())
    ).clamp_min(1e-12)

    return float(((a * b).sum() / denom).item())


@torch.no_grad()
def evaluate(model, x, y, idx, openings):
    device = next(model.parameters()).device

    ii = torch.as_tensor(idx, dtype=torch.long)
    logits = model(x.index_select(0, ii).to(device))
    yy = y.index_select(0, ii).to(device)

    prob = torch.softmax(logits, dim=-1)
    pred = logits.argmax(dim=-1)

    err = (pred - yy).abs()

    top1 = (pred == yy).float().mean().item()

    vals = {}
    for k in (2, 4):
        topk = logits.topk(k, dim=-1).indices
        vals[f"top{k}"] = (
            (topk == yy[:, None])
            .any(dim=1)
            .float()
            .mean()
            .item()
        )

    adjacent1 = (err <= 1).float().mean().item()
    adjacent2 = (err <= 2).float().mean().item()
    cluster_mae = err.float().mean().item()
    severe_ge3 = (err >= 3).float().mean().item()

    class_idx = torch.arange(
        NUM_CLASSES,
        device=device,
        dtype=prob.dtype,
    )
    expected_idx = (prob * class_idx[None, :]).sum(dim=-1)
    expected_idx_mae = (
        expected_idx - yy.float()
    ).abs().mean().item()

    opening_tensor = torch.tensor(
        openings,
        device=device,
        dtype=prob.dtype,
    )
    gt_opening = opening_tensor.index_select(0, yy)
    pred_opening_expect = (
        prob * opening_tensor[None, :]
    ).sum(dim=-1)
    pred_opening_argmax = opening_tensor.index_select(0, pred)

    opening_mae_expect = (
        pred_opening_expect - gt_opening
    ).abs().mean().item()

    opening_mae_argmax = (
        pred_opening_argmax - gt_opening
    ).abs().mean().item()

    opening_corr_expect = pearson_corr(
        pred_opening_expect,
        gt_opening,
    )

    opening_corr_argmax = pearson_corr(
        pred_opening_argmax,
        gt_opening,
    )

    conf = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.long,
        device=device,
    )
    flat = yy * NUM_CLASSES + pred
    conf.view(-1).scatter_add_(
        0,
        flat,
        torch.ones_like(flat, dtype=torch.long),
    )

    per_class_recall = []
    for c in range(NUM_CLASSES):
        den = conf[c].sum().item()
        per_class_recall.append(
            None if den == 0
            else float(conf[c, c].item() / den)
        )

    valid_recall = [
        x for x in per_class_recall
        if x is not None
    ]
    balanced_top1 = float(
        sum(valid_recall) / len(valid_recall)
    )

    return {
        "top1": float(top1),
        "top2": float(vals["top2"]),
        "top4": float(vals["top4"]),
        "adjacent_pm1": float(adjacent1),
        "adjacent_pm2": float(adjacent2),
        "cluster_mae": float(cluster_mae),
        "severe_ge3": float(severe_ge3),
        "expected_index_mae": float(expected_idx_mae),
        "balanced_top1": balanced_top1,
        "opening_mae_expect": float(opening_mae_expect),
        "opening_mae_argmax": float(opening_mae_argmax),
        "opening_corr_expect": float(opening_corr_expect),
        "opening_corr_argmax": float(opening_corr_argmax),
        "confusion": conf.cpu().tolist(),
        "per_class_recall": per_class_recall,
        "n": int(len(idx)),
    }


def train_selector(
    x,
    y,
    tr_idx,
    va_idx,
    kind,
    epochs,
    lr,
    seed,
    openings,
):
    seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = Selector(kind).to(device)

    tr = torch.as_tensor(tr_idx, dtype=torch.long)
    xtr = x.index_select(0, tr)
    ytr = y.index_select(0, tr)

    # Balanced CE: K7 frame counts are strongly unequal.
    counts = torch.bincount(
        ytr,
        minlength=NUM_CLASSES,
    ).float()

    weights = counts.sum() / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    weights = weights.to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    batch = 256
    best = None
    best_top1 = -1.0
    gen = torch.Generator().manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(
            len(tr),
            generator=gen,
        )

        for st in range(0, len(tr), batch):
            loc = order[st:st + batch]

            xb = xtr.index_select(0, loc).to(device)
            yb = ytr.index_select(0, loc).to(device)

            logits = model(xb)
            loss = F.cross_entropy(
                logits,
                yb,
                weight=weights,
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            m = evaluate(
                model,
                x,
                y,
                va_idx,
                openings,
            )

            if m["top1"] > best_top1:
                best_top1 = m["top1"]
                best = {
                    "epoch": ep,
                    "metrics": m,
                    "state": {
                        k: v.detach().cpu().clone()
                        for k, v
                        in model.state_dict().items()
                    },
                }

    model.load_state_dict(best["state"])

    return model, best["epoch"], best["metrics"]


def print_confusion(conf):
    print("  confusion (rows=GT, cols=Pred)")
    print("       " + " ".join(f"P{c:>4d}" for c in range(NUM_CLASSES)))

    for r in range(NUM_CLASSES):
        vals = " ".join(
            f"{int(v):5d}"
            for v in conf[r]
        )
        print(f"  G{r}: {vals}")


def pretty(name, m):
    print(
        f"{name:26s} "
        f"Exact={m['top1']:.4f}  "
        f"±1={m['adjacent_pm1']:.4f}  "
        f"±2={m['adjacent_pm2']:.4f}  "
        f"MAEidx={m['cluster_mae']:.3f}  "
        f"Severe>=3={m['severe_ge3']:.4f}"
    )

    print(
        f"{'':26s} "
        f"Top2={m['top2']:.4f}  "
        f"Top4={m['top4']:.4f}  "
        f"BalTop1={m['balanced_top1']:.4f}  "
        f"E[idx]MAE={m['expected_index_mae']:.3f}"
    )

    print(
        f"{'':26s} "
        f"OpenMAE(E[p])={m['opening_mae_expect']:.5f}  "
        f"OpenCorr(E[p])={m['opening_corr_expect']:.4f}  "
        f"OpenCorr(argmax)={m['opening_corr_argmax']:.4f}  "
        f"N={m['n']}"
    )


def parse_openings(text):
    if not text:
        return DEFAULT_OPENINGS

    vals = [
        float(x.strip())
        for x in text.split(",")
        if x.strip()
    ]

    if len(vals) != NUM_CLASSES:
        raise ValueError(
            f"--cluster_openings requires 7 comma-separated values, got {len(vals)}"
        )

    return vals


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data_dir",
        default="data/obama",
    )
    ap.add_argument(
        "--cluster_dir",
        default="cluster_outputs/obama/geolip_cluster_k7/train",
    )
    ap.add_argument(
        "--checkpoint",
        default=(
            "output/obama_stage2_geolip_k7_keyid_resfix/"
            "point_cloud/iteration_10000/deformation.pth"
        ),
    )
    ap.add_argument(
        "--selector",
        choices=["linear", "mlp"],
        default="mlp",
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=120,
    )
    ap.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )
    ap.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=6666,
    )
    ap.add_argument(
        "--output",
        default="debugging/audio_to_geolip_k7_consistency",
    )
    ap.add_argument(
        "--cluster_openings",
        default="",
        help=(
            "Optional comma-separated C0..C6 mean inner-mouth openings. "
            "Defaults to the measured Obama GeoLip K7 values."
        ),
    )

    args = ap.parse_args()
    openings = parse_openings(args.cluster_openings)

    seed_all(args.seed)

    print("=" * 92)
    print("AUDIO -> GEOLIP K7 CONSISTENCY")
    print("checkpoint :", args.checkpoint)
    print("selector   :", args.selector)
    print("openings   :", openings)
    print("=" * 92)

    contexts, frames = load_exact_audio_contexts(
        args.data_dir
    )
    y = load_k7_labels(
        args.cluster_dir,
        len(frames),
    )

    class_counts = torch.bincount(
        y,
        minlength=NUM_CLASSES,
    ).tolist()

    print("audio contexts :", tuple(contexts.shape))
    print("labels         :", tuple(y.shape))
    print("class counts   :", class_counts)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    enc = FrozenAudioEncoder(
        args.checkpoint
    ).to(device)

    tokens = []
    bs = 256

    with torch.no_grad():
        for st in range(0, len(contexts), bs):
            xb = contexts[st:st + bs].to(device)
            tokens.append(enc(xb).cpu())

    x = torch.cat(tokens, dim=0)

    print("audio tokens   :", tuple(x.shape))
    print(
        "token norm     : mean=%.4f std=%.4f"
        % (
            torch.linalg.vector_norm(
                x,
                dim=-1,
            ).mean().item(),
            torch.linalg.vector_norm(
                x,
                dim=-1,
            ).std().item(),
        )
    )

    splits = {}

    tr, va = stratified_split(
        y,
        args.val_ratio,
        args.seed,
    )
    splits["stratified_random"] = (tr, va)

    tr, va = temporal_split(
        len(y),
        args.val_ratio,
    )
    splits["temporal_last20"] = (tr, va)

    print("\nChance references (K7):")
    print(f"  Exact random = 1/7 = {1.0 / 7.0:.4f}")
    print(f"  Top2 random  = 2/7 = {2.0 / 7.0:.4f}")
    print(f"  Top4 random  = 4/7 = {4.0 / 7.0:.4f}")
    print(
        "  ±1 has no single uniform baseline because edge classes "
        "have 2 acceptable labels and middle classes have 3."
    )

    results = {}

    for split_name, (tr_idx, va_idx) in splits.items():
        print("\n" + "-" * 92)
        print(split_name)
        print("train/val:", len(tr_idx), len(va_idx))

        va_tensor = torch.as_tensor(
            va_idx,
            dtype=torch.long,
        )
        val_counts = torch.bincount(
            y.index_select(0, va_tensor),
            minlength=NUM_CLASSES,
        ).tolist()

        print("val class counts:", val_counts)

        model, best_ep, val_m = train_selector(
            x,
            y,
            tr_idx,
            va_idx,
            kind=args.selector,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            openings=openings,
        )

        train_m = evaluate(
            model,
            x,
            y,
            tr_idx,
            openings,
        )

        pretty("train", train_m)
        pretty(
            f"val(best ep {best_ep})",
            val_m,
        )

        print(
            "  per-class recall:",
            [
                None if v is None else round(v, 4)
                for v in val_m["per_class_recall"]
            ],
        )

        print_confusion(val_m["confusion"])

        results[split_name] = {
            "best_epoch": best_ep,
            "train": train_m,
            "val": val_m,
        }

    out_dir = Path(args.output)
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_json = out_dir / "results_k7_consistency.json"

    serial = {
        "version": "2026-08-25-audio-geolip-k7-consistency-v1",
        "checkpoint": args.checkpoint,
        "selector": args.selector,
        "cluster_openings": openings,
        "audio_context_shape": list(contexts.shape),
        "audio_token_shape": list(x.shape),
        "class_counts": class_counts,
        "chance": {
            "top1": 1.0 / 7.0,
            "top2": 2.0 / 7.0,
            "top4": 4.0 / 7.0,
        },
        "results": results,
    }

    out_json.write_text(
        json.dumps(
            serial,
            indent=2,
        )
    )

    print("\nSaved:", out_json)

    t = results["temporal_last20"]["val"]

    print("\n" + "=" * 92)
    print("TEMPORAL LAST20 SUMMARY")
    print(
        f"Exact={t['top1']:.4f} | "
        f"±1={t['adjacent_pm1']:.4f} | "
        f"±2={t['adjacent_pm2']:.4f} | "
        f"idxMAE={t['cluster_mae']:.3f} | "
        f"severe>=3={t['severe_ge3']:.4f}"
    )
    print(
        f"Opening corr (soft expectation)="
        f"{t['opening_corr_expect']:.4f} | "
        f"Opening MAE={t['opening_mae_expect']:.5f}"
    )
    print("=" * 92)


if __name__ == "__main__":
    main()
