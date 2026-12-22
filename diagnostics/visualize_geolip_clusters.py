#!/usr/bin/env python3
"""
Visualize GeoLip clustering with ordinary PNG/JPG previews.

Creates:
  <cluster_root>/visualization/
    overview_representatives.jpg
    cluster_00_representatives.jpg
    ...
    cluster_07_representatives.jpg
    cluster_00_mean_shape.png
    ...
    cluster_07_mean_shape.png

Representative contact sheets use the actual Obama training frames.
Mean-shape PNGs visualize the mean 3D lip landmarks in XY/XZ/YZ views.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def resolve_image(data_dir: Path, frame: dict, img_id: int):
    candidates = []

    fp = frame.get("file_path", None)
    if fp:
        p = Path(fp)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(data_dir / p)

        # transforms often store path without extension
        if p.suffix == "":
            for ext in (".jpg", ".png", ".jpeg"):
                if p.is_absolute():
                    candidates.append(Path(str(p) + ext))
                else:
                    candidates.append(data_dir / (str(p) + ext))

    # Common GaussianTalker / NeRF dataset layouts
    stems = [
        str(img_id),
        f"{img_id:05d}",
        f"{img_id:06d}",
    ]
    dirs = [
        data_dir / "gt_imgs",
        data_dir / "ori_imgs",
        data_dir / "images",
        data_dir / "head_imgs",
        data_dir,
    ]
    for d in dirs:
        for stem in stems:
            for ext in (".jpg", ".png", ".jpeg"):
                candidates.append(d / f"{stem}{ext}")

    for p in candidates:
        if p.is_file():
            return p

    return None


def fit_thumbnail(img: Image.Image, size=(320, 320)):
    img = img.convert("RGB")
    w, h = img.size
    tw, th = size
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def make_contact_sheet(items, out_path, title, cols=4, thumb=(320, 320)):
    """
    items: list[(image_path_or_None, caption)]
    """
    rows = math.ceil(len(items) / cols)
    title_h = 54
    caption_h = 42
    cell_w = thumb[0]
    cell_h = thumb[1] + caption_h

    canvas = Image.new(
        "RGB",
        (cols * cell_w, title_h + rows * cell_h),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    draw.text((12, 14), title, fill="black")

    for i, (p, caption) in enumerate(items):
        r, c = divmod(i, cols)
        x = c * cell_w
        y = title_h + r * cell_h

        if p is not None:
            try:
                im = Image.open(p)
                thumb_im = fit_thumbnail(im, thumb)
            except Exception:
                thumb_im = Image.new("RGB", thumb, (230, 230, 230))
        else:
            thumb_im = Image.new("RGB", thumb, (230, 230, 230))
            d = ImageDraw.Draw(thumb_im)
            d.text((20, 20), "IMAGE NOT FOUND", fill="black")

        canvas.paste(thumb_im, (x, y))
        draw.text((x + 8, y + thumb[1] + 10), caption, fill="black")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def save_mean_shape_png(points, out_path, cluster_id, stats=None):
    pts = np.asarray(points)
    fig = plt.figure(figsize=(12, 4))

    axes = [
        (0, 1, "XY"),
        (0, 2, "XZ"),
        (1, 2, "YZ"),
    ]

    for i, (a, b, name) in enumerate(axes, start=1):
        ax = fig.add_subplot(1, 3, i)
        ax.scatter(pts[:, a], pts[:, b], s=28)
        ax.plot(pts[:12, a], pts[:12, b], linewidth=1)
        ax.plot(
            np.r_[pts[:12, a], pts[0, a]],
            np.r_[pts[:12, b], pts[0, b]],
            linewidth=1,
        )
        inner = pts[12:20]
        ax.plot(
            np.r_[inner[:, a], inner[0, a]],
            np.r_[inner[:, b], inner[0, b]],
            linewidth=1,
        )
        ax.set_title(name)
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()

    title = f"GeoLip cluster {cluster_id:02d} mean 3D lip shape"
    if stats:
        title += (
            f" | n={stats.get('count','?')}"
            f" | inner_open={stats.get('inner_opening_mean', float('nan')):.5f}"
        )
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/obama")
    ap.add_argument(
        "--cluster_root",
        default="cluster_outputs/obama/geolip_cluster",
    )
    ap.add_argument("--per_cluster", type=int, default=12)
    ap.add_argument("--overview_per_cluster", type=int, default=4)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    cluster_root = Path(args.cluster_root).resolve()
    train_dir = cluster_root / "train"
    out_dir = cluster_root / "visualization"
    out_dir.mkdir(parents=True, exist_ok=True)

    tf = load_json(data_dir / "transforms_train.json")
    frames = tf["frames"]

    frame_ids = np.load(train_dir / "frame_ids.npy").astype(np.int64)
    labels = np.load(train_dir / "labels.npy").astype(np.int64)
    img_ids = np.load(train_dir / "img_ids.npy").astype(np.int64)
    reps = np.load(train_dir / "representative_frame_ids.npy").astype(np.int64)
    mean_lip = np.load(train_dir / "cluster_mean_lip_landmarks.npy")

    summary_path = train_dir / "summary.json"
    summary = load_json(summary_path) if summary_path.is_file() else {}
    cluster_stats = {
        int(x["cluster"]): x for x in summary.get("clusters", [])
    }

    num_clusters = int(labels.max()) + 1
    print("clusters:", num_clusters)
    print("output  :", out_dir)

    overview_items = []

    for k in range(num_clusters):
        rep_fids = [int(x) for x in reps[k] if int(x) >= 0][:args.per_cluster]
        items = []

        for rank, fid in enumerate(rep_fids):
            # frame_id is train-local UID
            idx = int(np.where(frame_ids == fid)[0][0])
            img_id = int(img_ids[idx])
            frame = frames[fid]
            p = resolve_image(data_dir, frame, img_id)
            caption = f"C{k:02d} #{rank+1} frame={fid} img={img_id}"
            items.append((p, caption))

            if rank < args.overview_per_cluster:
                overview_items.append((p, caption))

        make_contact_sheet(
            items,
            out_dir / f"cluster_{k:02d}_representatives.jpg",
            f"GeoLip Cluster {k:02d} representatives",
            cols=4,
        )

        save_mean_shape_png(
            mean_lip[k],
            out_dir / f"cluster_{k:02d}_mean_shape.png",
            k,
            cluster_stats.get(k),
        )

    make_contact_sheet(
        overview_items,
        out_dir / "overview_representatives.jpg",
        "GeoLip KMeans representative frames",
        cols=args.overview_per_cluster,
    )

    print("\nCreated:")
    print(" ", out_dir / "overview_representatives.jpg")
    print(" ", out_dir / "cluster_00_representatives.jpg")
    print(" ", out_dir / "cluster_00_mean_shape.png")
    print(" ...")
    print("\nIf some panels say IMAGE NOT FOUND, run:")
    print("  python - <<'PY'")
    print("  import json")
    print("  x=json.load(open('data/obama/transforms_train.json'))")
    print("  print(x['frames'][0])")
    print("  PY")
    print("and inspect the frame image path convention.")


if __name__ == "__main__":
    main()
