#!/usr/bin/env python3
"""
Audio -> K-way Lip canonical selection diagnostic.

Purpose
-------
Test the assumption:
    "Can the current-frame audio context token select the target Lip cluster?"

This script intentionally uses ONLY the audio path:
    aud_ds.npy
      -> exact GaussianTalker temporal context (get_audio_features, att_mode=2)
      -> AudioNet
      -> AudioAttNet
      -> audio_mlp
      -> 64D audio token
      -> small 16-way selector

No Gaussian spatial feature, no KNN, no canonical feature, no rendering.

By default the audio encoder weights are loaded from the trained SimpleKV Stage2
checkpoint and frozen. Only the diagnostic selector is trained.

It reports:
  - stratified random 80/20 split
  - temporal last-20% split
  - Top-1 / Top-2 / Top-4 (when K >= those values)
  - per-class recall
  - confusion matrix

Interpretation:
  If held-out Top-k are clearly above the corresponding random baseline,
  audio contains useful information for canonical selection.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scene.networks import AudioNet, AudioAttNet, MLP
from scene.utils import get_audio_features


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

    # Dataset code:
    # [N,16,29] -> [N,29,16]
    aud = aud.float().permute(0, 2, 1)

    with open(tf_path, "r") as f:
        frames = json.load(f)["frames"]

    # Exact dataset-reader mapping from frame -> aud_id.
    auds = torch.stack(
        [aud[min(int(fr["aud_id"]), aud.shape[0] - 1)] for fr in frames],
        dim=0,
    )

    contexts = []
    for idx in range(len(frames)):
        x = get_audio_features(auds, att_mode=2, index=idx)
        contexts.append(x.float().cpu())

    # Usually [7272, 8, 29, 16].
    contexts = torch.stack(contexts, dim=0)
    return contexts, frames


def load_labels(cluster_dir, n_frames):
    fids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")
    if not os.path.isfile(fids_path):
        raise FileNotFoundError(fids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    fids = np.asarray(np.load(fids_path)).astype(np.int64)
    labs = np.asarray(np.load(labels_path)).astype(np.int64)

    if fids.ndim != 1 or labs.ndim != 1 or len(fids) != len(labs):
        raise RuntimeError(f"Bad label arrays: frame_ids={fids.shape}, labels={labs.shape}")
    if len(np.unique(fids)) != len(fids):
        raise RuntimeError("Duplicate frame IDs")
    if labs.min() < 0:
        raise RuntimeError(f"Expected non-negative labels, got min={labs.min()}")

    y = np.full(n_frames, -1, dtype=np.int64)
    for fid, lab in zip(fids, labs):
        if fid < 0 or fid >= n_frames:
            raise RuntimeError(f"frame id {fid} outside [0,{n_frames})")
        y[fid] = lab

    missing = np.where(y < 0)[0]
    if len(missing):
        raise RuntimeError(
            f"{len(missing)} train frames have no lip cluster label; first={missing[:10].tolist()}"
        )
    return torch.from_numpy(y), int(labs.max()) + 1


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
            substate(state, "deformation_net.audio_net."), strict=True
        )
        self.audio_att_net.load_state_dict(
            substate(state, "deformation_net.audio_att_net."), strict=True
        )
        self.audio_mlp.load_state_dict(
            substate(state, "deformation_net.audio_mlp."), strict=True
        )

        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        # x [B,8,29,16]
        z = []
        for i in range(x.shape[0]):
            zi = self.audio_net(x[i])               # [8,32]
            zi = self.audio_att_net(zi.unsqueeze(0))# [1,32]
            z.append(zi)
        z = torch.cat(z, dim=0)                     # [B,32]
        z = self.audio_mlp(z.unsqueeze(1)).squeeze(1)  # [B,64]
        return z


class Selector(nn.Module):
    def __init__(self, n_classes, kind="mlp"):
        super().__init__()
        if kind == "linear":
            self.net = nn.Linear(64, n_classes)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, n_classes),
            )
        else:
            raise ValueError(kind)

    def forward(self, x):
        return self.net(x)


def stratified_split(y, val_ratio, seed, n_classes):
    rng = np.random.default_rng(seed)
    train, val = [], []
    yn = y.cpu().numpy()

    for c in range(n_classes):
        idx = np.where(yn == c)[0]
        rng.shuffle(idx)
        nv = max(1, int(round(len(idx) * val_ratio)))
        val.extend(idx[:nv].tolist())
        train.extend(idx[nv:].tolist())

    rng.shuffle(train)
    rng.shuffle(val)
    return np.asarray(train), np.asarray(val)


def temporal_split(n, val_ratio):
    cut = int(round(n * (1.0 - val_ratio)))
    return np.arange(0, cut), np.arange(cut, n)


@torch.no_grad()
def evaluate(model, x, y, idx, n_classes):
    device = next(model.parameters()).device
    ii = torch.as_tensor(idx, dtype=torch.long)
    logits = model(x.index_select(0, ii).to(device))
    yy = y.index_select(0, ii).to(device)

    pred = logits.argmax(dim=-1)
    top1 = (pred == yy).float().mean().item()

    vals = {}
    for k in (2, 4):
        if n_classes >= k:
            topk = logits.topk(k, dim=-1).indices
            vals[f"top{k}"] = (topk == yy[:, None]).any(dim=1).float().mean().item()
        else:
            vals[f"top{k}"] = None

    conf = torch.zeros(n_classes, n_classes, dtype=torch.long, device=device)
    flat = yy * n_classes + pred
    conf.view(-1).scatter_add_(
        0, flat, torch.ones_like(flat, dtype=torch.long)
    )
    per_class = []
    for c in range(n_classes):
        den = conf[c].sum().item()
        per_class.append(
            None if den == 0 else float(conf[c, c].item() / den)
        )

    return {
        "top1": float(top1),
        **vals,
        "confusion": conf.cpu().tolist(),
        "per_class_recall": per_class,
        "n": int(len(idx)),
    }


def train_selector(x, y, tr_idx, va_idx, kind, epochs, lr, seed, n_classes):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Selector(n_classes, kind).to(device)

    tr = torch.as_tensor(tr_idx, dtype=torch.long)
    xtr = x.index_select(0, tr)
    ytr = y.index_select(0, tr)

    # Class-balanced CE because lip KMeans cluster sizes are unequal.
    counts = torch.bincount(ytr, minlength=n_classes).float()
    weights = counts.sum() / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    weights = weights.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    batch = 256
    best = None
    best_top1 = -1.0
    gen = torch.Generator().manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tr), generator=gen)
        for st in range(0, len(tr), batch):
            loc = order[st:st + batch]
            xb = xtr.index_select(0, loc).to(device)
            yb = ytr.index_select(0, loc).to(device)

            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            m = evaluate(model, x, y, va_idx, n_classes)
            if m["top1"] > best_top1:
                best_top1 = m["top1"]
                best = {
                    "epoch": ep,
                    "metrics": m,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()},
                }

    model.load_state_dict(best["state"])
    return model, best["epoch"], best["metrics"]


def pretty(name, m):
    t2 = "NA" if m["top2"] is None else f"{m['top2']:.4f}"
    t4 = "NA" if m["top4"] is None else f"{m['top4']:.4f}"
    print(
        f"{name:28s} "
        f"Top1={m['top1']:.4f}  "
        f"Top2={t2}  "
        f"Top4={t4}  "
        f"N={m['n']}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/obama")
    ap.add_argument(
        "--cluster_dir",
        default="cluster_outputs/obama/lip_cluster/train",
    )
    ap.add_argument(
        "--checkpoint",
        default=(
            "output/obama_stage2_exp3_simplekv_knn_k8/"
            "point_cloud/iteration_10000/deformation.pth"
        ),
    )
    ap.add_argument("--selector", choices=["linear", "mlp"], default="mlp")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=6666)
    ap.add_argument(
        "--output",
        default="diagnostics/results/audio_to_lip_cluster_selector",
    )
    args = ap.parse_args()

    seed_all(args.seed)

    print("=" * 78)
    print("AUDIO -> K-WAY LIP CLUSTER SELECTION")
    print("checkpoint :", args.checkpoint)
    print("selector   :", args.selector)
    print("=" * 78)

    contexts, frames = load_exact_audio_contexts(args.data_dir)
    y, n_classes = load_labels(args.cluster_dir, len(frames))

    print("audio contexts :", tuple(contexts.shape))
    print("labels         :", tuple(y.shape))
    print("num classes    :", n_classes)
    print("class counts   :", torch.bincount(y, minlength=n_classes).tolist())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = FrozenAudioEncoder(args.checkpoint).to(device)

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
            torch.linalg.vector_norm(x, dim=-1).mean().item(),
            torch.linalg.vector_norm(x, dim=-1).std().item(),
        )
    )

    splits = {}
    tr, va = stratified_split(y, args.val_ratio, args.seed, n_classes)
    splits["stratified_random"] = (tr, va)

    tr, va = temporal_split(len(y), args.val_ratio)
    splits["temporal_last20"] = (tr, va)

    results = {}
    print("\nRandom references:")
    print(f"  Top1 random = 1/{n_classes} = {1.0/n_classes:.4f}")
    print(f"  Top2 random = 2/{n_classes} = {min(2,n_classes)/n_classes:.4f}")
    print(f"  Top4 random = 4/{n_classes} = {min(4,n_classes)/n_classes:.4f}\n")

    for split_name, (tr_idx, va_idx) in splits.items():
        print("-" * 78)
        print(split_name)
        print("train/val:", len(tr_idx), len(va_idx))
        print(
            "val class counts:",
            torch.bincount(
                y.index_select(0, torch.as_tensor(va_idx)),
                minlength=n_classes,
            ).tolist(),
        )

        model, best_ep, val_m = train_selector(
            x, y, tr_idx, va_idx,
            kind=args.selector,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            n_classes=n_classes,
        )
        train_m = evaluate(model, x, y, tr_idx, n_classes)

        pretty("train", train_m)
        pretty(f"val(best epoch {best_ep})", val_m)

        results[split_name] = {
            "best_epoch": best_ep,
            "train": train_m,
            "val": val_m,
        }

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "results.json"

    serial = {
        "checkpoint": args.checkpoint,
        "selector": args.selector,
        "audio_context_shape": list(contexts.shape),
        "audio_token_shape": list(x.shape),
        "num_classes": n_classes,
        "class_counts": torch.bincount(y, minlength=n_classes).tolist(),
        "random_top1": 1.0 / n_classes,
        "random_top2": min(2, n_classes) / n_classes,
        "random_top4": min(4, n_classes) / n_classes,
        "results": results,
    }
    out_json.write_text(json.dumps(serial, indent=2))
    print("\nSaved:", out_json)


if __name__ == "__main__":
    main()
