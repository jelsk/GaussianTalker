#!/usr/bin/env python3
"""
FINAL 3-state eye assignment + preview for GaussianTalker3.

Rule
----
AU45_r < 0.5              -> cluster 0 = OPEN
0.5 <= AU45_r < 0.99      -> cluster 1 = TRANSITION
AU45_r >= 0.99            -> cluster 2 = BLINK

No KMeans.
Every train frame is assigned to exactly one of the three states.

RGB eye crops are used ONLY for previews.

Output
------
output_dir/
├── assignments.json
├── assignments_by_frame_id.json
├── cluster_sizes.json
├── cluster_stats.json
├── config.json
├── labels.npy
├── frame_ids.npy
├── img_ids.npy
├── au45_raw.npy
└── previews/
    ├── cluster_00_open.jpg
    ├── cluster_01_transition.jpg
    └── cluster_02_blink.jpg
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


LEFT_EYE = slice(36, 42)
RIGHT_EYE = slice(42, 48)


def find_au45_column(df):
    for c in df.columns:
        if c.strip() == "AU45_r":
            return c
    raise RuntimeError(f"AU45_r not found. columns={list(df.columns)}")


def find_image(source, img_id):
    for ext in [".jpg", ".png"]:
        p = source / "ori_imgs" / f"{img_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Image not found for img_id={img_id}")


def square_eye_box(lms, sl, pad=1.8):
    pts = lms[sl]

    xmin = float(pts[:, 0].min())
    ymin = float(pts[:, 1].min())
    xmax = float(pts[:, 0].max())
    ymax = float(pts[:, 1].max())

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    side = max(xmax - xmin, ymax - ymin) * pad
    side = max(side, 4.0)

    return cx, cy, side


def crop_square(img, cx, cy, side, out_side=96):
    w, h = img.size
    half = side / 2.0

    left = int(round(cx - half))
    top = int(round(cy - half))
    right = int(round(cx + half))
    bottom = int(round(cy + half))

    crop_w = max(1, right - left)
    crop_h = max(1, bottom - top)

    canvas = Image.new("RGB", (crop_w, crop_h), "black")

    src_l = max(0, left)
    src_t = max(0, top)
    src_r = min(w, right)
    src_b = min(h, bottom)

    if src_r > src_l and src_b > src_t:
        patch = img.crop((src_l, src_t, src_r, src_b))
        canvas.paste(patch, (src_l - left, src_t - top))

    return canvas.resize((out_side, out_side), Image.BILINEAR)


def make_eye_pair(source, img_id, out_side=96):
    img = Image.open(find_image(source, img_id)).convert("RGB")

    lms_path = source / "ori_imgs" / f"{img_id}.lms"
    if not lms_path.exists():
        raise FileNotFoundError(lms_path)

    lms = np.loadtxt(lms_path).astype(np.float32)

    if lms.shape != (68, 2):
        raise RuntimeError(
            f"{lms_path}: expected landmark shape (68,2), got {lms.shape}"
        )

    left = crop_square(
        img,
        *square_eye_box(lms, LEFT_EYE),
        out_side=out_side,
    )

    right = crop_square(
        img,
        *square_eye_box(lms, RIGHT_EYE),
        out_side=out_side,
    )

    pair = Image.new("RGB", (out_side * 2, out_side), "black")
    pair.paste(left, (0, 0))
    pair.paste(right, (out_side, 0))

    return pair


def choose_preview_indices(cluster_indices, au45, count):
    """
    Spread preview samples across the cluster's AU45 range.
    """
    cluster_indices = np.asarray(cluster_indices, dtype=np.int64)

    if len(cluster_indices) <= count:
        return cluster_indices[np.argsort(au45[cluster_indices])]

    ordered = cluster_indices[np.argsort(au45[cluster_indices])]
    picks = np.linspace(0, len(ordered) - 1, count).round().astype(int)

    return ordered[picks]


def save_preview(
    source,
    img_ids,
    au45,
    indices,
    title,
    out_path,
    preview_count,
):
    if len(indices) == 0:
        return

    chosen = choose_preview_indices(indices, au45, preview_count)

    cols = 4
    tile_w = 220
    tile_h = 130
    rows = math.ceil(len(chosen) / cols)

    sheet = Image.new(
        "RGB",
        (cols * tile_w, 30 + rows * tile_h),
        "white",
    )

    draw = ImageDraw.Draw(sheet)
    draw.text((6, 7), title, fill="black")

    for j, idx in enumerate(chosen):
        img_id = int(img_ids[idx])

        pair = make_eye_pair(
            source,
            img_id,
            out_side=96,
        )

        tile = Image.new(
            "RGB",
            (tile_w, tile_h),
            "white",
        )

        tile.paste(pair, (14, 0))

        td = ImageDraw.Draw(tile)

        td.text(
            (4, 100),
            f"img={img_id}",
            fill="black",
        )

        td.text(
            (108, 100),
            f"AU45={float(au45[idx]):.3f}",
            fill="black",
        )

        x = (j % cols) * tile_w
        y = 30 + (j // cols) * tile_h

        sheet.paste(tile, (x, y))

    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "-s",
        "--source_path",
        required=True,
    )

    ap.add_argument(
        "--open_threshold",
        type=float,
        default=0.5,
    )

    ap.add_argument(
        "--blink_threshold",
        type=float,
        default=0.99,
    )

    ap.add_argument(
        "--preview_count",
        type=int,
        default=20,
    )

    ap.add_argument(
        "--output_dir",
        required=True,
    )

    args = ap.parse_args()

    if args.open_threshold >= args.blink_threshold:
        raise ValueError(
            "open_threshold must be smaller than blink_threshold."
        )

    source = Path(args.source_path).resolve()
    output = Path(args.output_dir)
    previews = output / "previews"

    output.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Train frames
    # ---------------------------------------------------------
    with open(source / "transforms_train.json", "r") as f:
        frames = json.load(f)["frames"]

    frame_ids = np.arange(
        len(frames),
        dtype=np.int64,
    )

    img_ids = np.asarray(
        [int(frame["img_id"]) for frame in frames],
        dtype=np.int64,
    )

    # ---------------------------------------------------------
    # AU45
    # ---------------------------------------------------------
    df = pd.read_csv(source / "au.csv")
    au_col = find_au45_column(df)

    all_au45 = df[au_col].to_numpy(dtype=np.float32)

    if img_ids.max() >= len(all_au45):
        raise RuntimeError(
            f"max img_id={img_ids.max()} "
            f"but au.csv length={len(all_au45)}"
        )

    au45 = all_au45[img_ids]

    open_t = float(args.open_threshold)
    blink_t = float(args.blink_threshold)

    # ---------------------------------------------------------
    # FINAL 3-STATE RULE
    #
    # 0 = OPEN
    # 1 = TRANSITION
    # 2 = BLINK
    # ---------------------------------------------------------
    labels = np.full(len(au45), -1, dtype=np.int64)

    labels[au45 < open_t] = 0

    labels[
        (au45 >= open_t) &
        (au45 < blink_t)
    ] = 1

    labels[au45 >= blink_t] = 2

    if np.any(labels < 0):
        raise RuntimeError("Some train frames were not assigned.")

    names = {
        0: "open",
        1: "transition",
        2: "blink",
    }

    print("========================================")
    print("FINAL EYE 3-STATE ASSIGNMENT")
    print("========================================")
    print(f"train frames     : {len(labels)}")
    print(f"open threshold   : {open_t:.4f}")
    print(f"blink threshold  : {blink_t:.4f}")
    print()
    print(f"C00 OPEN       : AU45 < {open_t:.4f}")
    print(
        f"C01 TRANSITION : "
        f"{open_t:.4f} <= AU45 < {blink_t:.4f}"
    )
    print(f"C02 BLINK      : AU45 >= {blink_t:.4f}")
    print()

    assignments = {}
    assignments_by_frame = {}
    sizes = {}
    stats = {}

    # ---------------------------------------------------------
    # Per-cluster diagnostics + previews
    # ---------------------------------------------------------
    for c in [0, 1, 2]:
        idx = np.where(labels == c)[0]

        sizes[str(c)] = int(len(idx))

        stats[str(c)] = {
            "state": names[c],
            "n": int(len(idx)),
            "pct": float(
                100.0 * len(idx) / len(labels)
            ),
        }

        if len(idx) > 0:
            stats[str(c)].update({
                "au45_mean": float(au45[idx].mean()),
                "au45_median": float(np.median(au45[idx])),
                "au45_std": float(au45[idx].std()),
                "au45_min": float(au45[idx].min()),
                "au45_max": float(au45[idx].max()),
            })

        print(
            f"C{c:02d} {names[c].upper():10s}: "
            f"n={len(idx):4d} "
            f"({100.0 * len(idx) / len(labels):6.2f}%)"
        )

        if len(idx) > 0:
            print(
                f"      mean={au45[idx].mean():.4f} "
                f"med={np.median(au45[idx]):.4f} "
                f"min={au45[idx].min():.4f} "
                f"max={au45[idx].max():.4f}"
            )

        save_preview(
            source=source,
            img_ids=img_ids,
            au45=au45,
            indices=idx,
            title=(
                f"C{c:02d} {names[c].upper()} | "
                f"n={len(idx)}"
            ),
            out_path=(
                previews /
                f"cluster_{c:02d}_{names[c]}.jpg"
            ),
            preview_count=args.preview_count,
        )

    if (
        sizes["0"] +
        sizes["1"] +
        sizes["2"]
    ) != len(labels):
        raise RuntimeError("Assignment count mismatch.")

    # ---------------------------------------------------------
    # Save assignments
    # ---------------------------------------------------------
    for i, (frame_id, img_id) in enumerate(
        zip(frame_ids, img_ids)
    ):
        c = int(labels[i])

        item = {
            "cluster": c,
            "state": names[c],
            "au45_raw": float(au45[i]),
        }

        assignments[str(int(img_id))] = item

        assignments_by_frame[str(int(frame_id))] = {
            "img_id": int(img_id),
            **item,
        }

    with open(output / "assignments.json", "w") as f:
        json.dump(
            assignments,
            f,
            indent=2,
        )

    with open(
        output / "assignments_by_frame_id.json",
        "w"
    ) as f:
        json.dump(
            assignments_by_frame,
            f,
            indent=2,
        )

    with open(output / "cluster_sizes.json", "w") as f:
        json.dump(
            sizes,
            f,
            indent=2,
        )

    with open(output / "cluster_stats.json", "w") as f:
        json.dump(
            stats,
            f,
            indent=2,
        )

    with open(output / "config.json", "w") as f:
        json.dump({
            "method": "fixed_au45_three_state_threshold",
            "open_threshold": open_t,
            "blink_threshold": blink_t,
            "cluster_0": "OPEN",
            "cluster_1": "TRANSITION",
            "cluster_2": "BLINK",
            "rules": {
                "open": f"AU45_r < {open_t}",
                "transition": (
                    f"{open_t} <= AU45_r < {blink_t}"
                ),
                "blink": f"AU45_r >= {blink_t}",
            },
            "preview_count": int(
                args.preview_count
            ),
            "num_train_frames": int(
                len(labels)
            ),
        }, f, indent=2)

    np.save(
        output / "labels.npy",
        labels,
    )

    np.save(
        output / "frame_ids.npy",
        frame_ids,
    )

    np.save(
        output / "img_ids.npy",
        img_ids,
    )

    np.save(
        output / "au45_raw.npy",
        au45,
    )

    print()
    print("========================================")
    print("DONE")
    print("========================================")
    print("output      :", output)
    print(
        "assignments :",
        output / "assignments.json"
    )
    print("previews    :", previews)
    print(
        "  OPEN      :",
        previews / "cluster_00_open.jpg"
    )
    print(
        "  TRANSITION:",
        previews / "cluster_01_transition.jpg"
    )
    print(
        "  BLINK     :",
        previews / "cluster_02_blink.jpg"
    )


if __name__ == "__main__":
    main()
