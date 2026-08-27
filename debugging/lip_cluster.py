#!/usr/bin/env python3
"""
Train-only lip K-means clustering for GaussianTalker3.

Final Stage-0 protocol
----------------------
- K = 16 by default.
- MUST use GaussianTalker's eval=True split behavior:
    transforms_train.json -> train only
    transforms_val.json   -> held out
- Uses GaussianTalker's existing landmark-derived lips_rect.
- NO head-roll alignment.
- NO resize / scale normalization.
- One fixed crop side is used for all train frames:
    max(max(lips_rect_height, lips_rect_width)) over the train split.
- RGB float32 [0,1] pixels are flattened directly for K-means.
- KMeans: k-means++, n_init=10, fixed seed=6666 by default.
- PCA is NOT performed here.
- Outputs assignments.json mapping:
    Camera.uid/frame index -> cluster id
- Val/test must NOT fit a new KMeans. They can later be assigned to these
  train centroids only for analysis/evaluation.

Example
-------
cd /home/ubuntu/code/ihjung/GaussianTalker3

nohup env PYTHONPATH=. python data_utils/lip_cluster.py \
    -s data/obama \
    --eval \
    --num_clusters 16 \
    --seed 6666 \
    --output_dir cluster_outputs/obama/lip_cluster/train \
    > lip_cluster_obama_k64_train.log 2>&1 &
"""

import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from scene.dataset import FourDGSdataset
from scene.talking_dataset_readers import readTalkingPortraitDatasetInfo


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def crop_fixed_center(
    image: torch.Tensor,
    lips_rect,
    target_side: int,
) -> torch.Tensor:
    """
    image:
        [3, H, W], RGB float32 in [0,1]

    lips_rect:
        [xmin, xmax, ymin, ymax]

    GaussianTalker convention:
        xmin/xmax -> row / height
        ymin/ymax -> column / width

    Returns:
        [3, target_side, target_side]

    No resize/interpolation is performed.
    If the crop crosses an image boundary, zero padding is used only for the
    missing boundary pixels.
    """
    xmin, xmax, ymin, ymax = [int(v) for v in lips_rect]

    h, w = image.shape[-2:]
    center_row = (xmin + xmax) // 2
    center_col = (ymin + ymax) // 2

    half_lo = target_side // 2
    half_hi = target_side - half_lo

    row0 = center_row - half_lo
    row1 = center_row + half_hi
    col0 = center_col - half_lo
    col1 = center_col + half_hi

    src_row0 = max(0, row0)
    src_row1 = min(h, row1)
    src_col0 = max(0, col0)
    src_col1 = min(w, col1)

    dst_row0 = src_row0 - row0
    dst_col0 = src_col0 - col0
    dst_row1 = dst_row0 + (src_row1 - src_row0)
    dst_col1 = dst_col0 + (src_col1 - src_col0)

    crop = torch.zeros(
        (3, target_side, target_side),
        dtype=image.dtype,
        device=image.device,
    )

    crop[:, dst_row0:dst_row1, dst_col0:dst_col1] = (
        image[:, src_row0:src_row1, src_col0:src_col1]
    )

    return crop


def load_train_dataset(source_path: str):
    """
    Use exactly the same GaussianTalker reader path as Scene, with eval=True.

    This means validation frames are NOT merged into train.
    """
    scene_info = readTalkingPortraitDatasetInfo(
        source_path,
        white_background=False,
        eval=True,
        extension=".jpg",
        custom_aud=None,
    )

    dataset_args = SimpleNamespace(
        source_path=source_path,
        data_device="cuda",
    )

    return FourDGSdataset(
        scene_info.train_cameras,
        dataset_args,
        "ER-NeRF",
    )


def save_preview(
    out_path: Path,
    centroid: np.ndarray,
    cluster_indices: np.ndarray,
    features: np.ndarray,
    crops: torch.Tensor,
    target_side: int,
    nearest_count: int,
) -> None:
    """
    Save:
      tile 0     = KMeans centroid image
      tile 1..N  = nearest real train crops in this cluster
    """
    centroid_img = torch.from_numpy(
        centroid.reshape(3, target_side, target_side)
    ).float().clamp(0, 1)

    if len(cluster_indices) == 0:
        save_image(centroid_img, out_path)
        return

    cluster_features = features[cluster_indices]
    dists = np.sum(
        (cluster_features - centroid[None, :]) ** 2,
        axis=1,
    )

    order = np.argsort(dists)[:nearest_count]
    nearest_global_indices = cluster_indices[order]

    imgs = [centroid_img]
    imgs.extend(
        [crops[i].cpu() for i in nearest_global_indices]
    )

    grid = make_grid(
        torch.stack(imgs, dim=0),
        nrow=4,
        padding=2,
    )

    save_image(grid, out_path)


def main():
    parser = argparse.ArgumentParser(
        "GaussianTalker train-only lip K-means clustering"
    )

    parser.add_argument(
        "-s",
        "--source_path",
        required=True,
        help="GaussianTalker subject directory, e.g. data/obama",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help=(
            "Required for the final protocol. Keeps GaussianTalker train and "
            "validation splits separate."
        ),
    )
    parser.add_argument(
        "--num_clusters",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=6666,
    )
    parser.add_argument(
        "--n_init",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--nearest_preview",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help=(
            "Recommended: cluster_outputs/<subject>/lip_cluster/train"
        ),
    )

    args = parser.parse_args()

    # Hard safety guard: this fit script is TRAIN-ONLY.
    if not args.eval:
        raise RuntimeError(
            "Final Stage-0 protocol requires --eval. "
            "Without --eval, GaussianTalker merges validation frames into "
            "train. Re-run with --eval."
        )

    setup_seed(args.seed)

    source_path = os.path.abspath(args.source_path)
    output_dir = Path(args.output_dir)
    preview_dir = output_dir / "previews"

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] source_path : {source_path}")
    print(f"[INFO] output_dir  : {output_dir}")
    print(f"[INFO] seed        : {args.seed}")
    print(f"[INFO] K           : {args.num_clusters}")
    print("[INFO] eval        : True (train split only)")
    print("[INFO] roll align  : False")
    print("[INFO] resize      : False")
    print("[INFO] feature     : raw RGB flatten")

    train_dataset = load_train_dataset(source_path)
    num_frames = len(train_dataset)

    if num_frames < args.num_clusters:
        raise RuntimeError(
            f"Training frames ({num_frames}) < K ({args.num_clusters})."
        )

    # ------------------------------------------------------------------
    # Pass 1: determine one common crop side, train split only.
    # ------------------------------------------------------------------
    rect_sides = []

    print("[1/4] Scanning train lips_rect sizes...")

    for idx in tqdm(range(num_frames)):
        cam = train_dataset[idx]

        xmin, xmax, ymin, ymax = [
            int(v) for v in cam.lips_rect
        ]

        side_h = xmax - xmin
        side_w = ymax - ymin

        if side_h <= 0 or side_w <= 0:
            raise RuntimeError(
                f"Invalid lips_rect at dataset index {idx}: "
                f"{cam.lips_rect}"
            )

        rect_sides.append(max(side_h, side_w))

    target_side = int(max(rect_sides))

    print(
        "[INFO] lips_rect side statistics: "
        f"min={min(rect_sides)}, "
        f"median={np.median(rect_sides):.1f}, "
        f"max={max(rect_sides)}"
    )
    print(
        f"[INFO] fixed crop side = {target_side} "
        "(maximum train lips_rect side; NO resize)"
    )

    # ------------------------------------------------------------------
    # Pass 2: original RGB -> fixed crop -> raw flatten.
    # ------------------------------------------------------------------
    feature_dim = 3 * target_side * target_side

    features = np.empty(
        (num_frames, feature_dim),
        dtype=np.float32,
    )
    frame_ids = np.empty(
        (num_frames,),
        dtype=np.int64,
    )
    crops = torch.empty(
        (num_frames, 3, target_side, target_side),
        dtype=torch.float32,
    )

    print("[2/4] Extracting original raw RGB lip crops...")

    for idx in tqdm(range(num_frames)):
        cam = train_dataset[idx]

        # No roll correction. No resize.
        image = (
            cam.original_image
            .detach()
            .cpu()
            .float()
        )

        crop = crop_fixed_center(
            image=image,
            lips_rect=cam.lips_rect,
            target_side=target_side,
        )

        crops[idx] = crop
        features[idx] = crop.reshape(-1).numpy()
        frame_ids[idx] = int(cam.uid)

    # For the current GaussianTalker reader, Camera.uid should be the train
    # dataset index. Enforce this because canonical training reuses these UIDs.
    expected_ids = np.arange(
        num_frames,
        dtype=np.int64,
    )

    if not np.array_equal(frame_ids, expected_ids):
        mismatch = np.where(
            frame_ids != expected_ids
        )[0]

        first = mismatch[:20].tolist()

        raise RuntimeError(
            "Camera.uid is not contiguous train dataset index 0..N-1. "
            f"First mismatch positions: {first}. "
            "Do not create canonical assignments until indexing is resolved."
        )

    # ------------------------------------------------------------------
    # KMeans fit: TRAIN ONLY.
    # ------------------------------------------------------------------
    print("[3/4] Running train-only K-means...")

    kmeans = KMeans(
        n_clusters=args.num_clusters,
        init="k-means++",
        n_init=args.n_init,
        random_state=args.seed,
        verbose=1,
    )

    labels = kmeans.fit_predict(features)

    centroids = (
        kmeans.cluster_centers_
        .astype(np.float32)
    )

    cluster_sizes = np.bincount(
        labels,
        minlength=args.num_clusters,
    ).astype(np.int64)

    print("\n[K-means cluster sizes]")

    for cid, size in enumerate(cluster_sizes):
        print(
            f"  cluster {cid:02d}: "
            f"{int(size):5d}"
        )

    print(
        "\n[cluster size summary] "
        f"min={int(cluster_sizes.min())}, "
        f"max={int(cluster_sizes.max())}, "
        f"mean={float(cluster_sizes.mean()):.2f}, "
        f"median={float(np.median(cluster_sizes)):.2f}"
    )

    total_clustered = int(cluster_sizes.sum())

    print(
        "[cluster count check] "
        f"sum={total_clustered}, "
        f"total_frames={num_frames}, "
        f"match={total_clustered == num_frames}"
    )

    assert total_clustered == num_frames

    if np.any(cluster_sizes == 0):
        empty = np.where(
            cluster_sizes == 0
        )[0].tolist()

        raise RuntimeError(
            f"KMeans produced empty clusters: {empty}"
        )

    # ------------------------------------------------------------------
    # Save.
    # ------------------------------------------------------------------
    print("[4/4] Saving train clustering outputs...")

    assignments = {
        str(int(frame_id)): int(cluster_id)
        for frame_id, cluster_id
        in zip(frame_ids, labels)
    }

    with open(
        output_dir / "assignments.json",
        "w",
    ) as f:
        json.dump(
            assignments,
            f,
            indent=2,
        )

    with open(
        output_dir / "cluster_sizes.json",
        "w",
    ) as f:
        json.dump(
            {
                str(cid): int(size)
                for cid, size
                in enumerate(cluster_sizes)
            },
            f,
            indent=2,
        )

    np.save(
        output_dir / "centroids.npy",
        centroids,
    )
    np.save(
        output_dir / "frame_ids.npy",
        frame_ids,
    )
    np.save(
        output_dir / "labels.npy",
        labels.astype(np.int64),
    )

    config = {
        "source_path": source_path,
        "split": "train",
        "eval": True,
        "num_frames": int(num_frames),
        "num_clusters": int(args.num_clusters),
        "seed": int(args.seed),
        "representation": "rgb_raw_flatten",
        "resize": False,
        "head_roll_alignment": False,
        "crop_strategy": (
            "fixed_center_crop_using_"
            "max_train_lips_rect_side"
        ),
        "target_side": int(target_side),
        "feature_dim": int(feature_dim),
        "kmeans_init": "k-means++",
        "n_init": int(args.n_init),
        "pca_before_kmeans": False,
        "fit_split": "train_only",
        "val_test_policy": (
            "do_not_refit_kmeans; "
            "use saved train centroids only if GT cluster "
            "assignment is needed for analysis"
        ),
    }

    with open(
        output_dir / "config.json",
        "w",
    ) as f:
        json.dump(
            config,
            f,
            indent=2,
        )

    for cid in tqdm(
        range(args.num_clusters),
        desc="Saving previews",
    ):
        cluster_indices = np.where(
            labels == cid
        )[0]

        preview_path = (
            preview_dir
            / f"cluster_{cid:02d}_n{len(cluster_indices):04d}.png"
        )

        save_preview(
            out_path=preview_path,
            centroid=centroids[cid],
            cluster_indices=cluster_indices,
            features=features,
            crops=crops,
            target_side=target_side,
            nearest_count=args.nearest_preview,
        )

    print("\n[DONE]")
    print(
        f"assignments : "
        f"{output_dir / 'assignments.json'}"
    )
    print(
        f"centroids   : "
        f"{output_dir / 'centroids.npy'}"
    )
    print(
        f"sizes       : "
        f"{output_dir / 'cluster_sizes.json'}"
    )
    print(
        f"previews    : "
        f"{preview_dir}"
    )
    print(f"crop side   : {target_side}")
    print(f"feature dim : {feature_dim}")
    print(f"frames      : {num_frames}")
    print(
        f"cluster sum : "
        f"{int(cluster_sizes.sum())}"
    )
    print(
        f"count match : "
        f"{int(cluster_sizes.sum()) == num_frames}"
    )
    print("roll align  : False")
    print("fit split   : train only")


if __name__ == "__main__":
    main()
