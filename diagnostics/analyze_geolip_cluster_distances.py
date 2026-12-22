#!/usr/bin/env python3
"""
GeoLip cluster distance diagnostic.

Reads:
  cluster_outputs/obama/geolip_cluster/train/
    kmeans_centers_pca.npy
    cluster_mean_lip_landmarks.npy
    cluster_mean_region_xyz.npy
    cluster_sizes.npy

Prints:
  1) PCA centroid Euclidean distance matrix
  2) Sorted closest/farthest PCA cluster pairs
  3) Mean 3D lip-landmark RMS distance matrix
  4) Mean mouth-region RMS distance matrix

Also saves CSV files under:
  <cluster_root>/distance_analysis/
"""

import argparse
from pathlib import Path
import numpy as np


def pairwise_euclidean(x):
    # x: [K,D]
    diff = x[:, None, :] - x[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def pairwise_rms_xyz(x):
    # x: [K,P,3]
    diff = x[:, None, :, :] - x[None, :, :, :]
    # RMS Euclidean displacement over points
    d2 = np.sum(diff * diff, axis=-1)  # [K,K,P]
    return np.sqrt(np.mean(d2, axis=-1))


def print_matrix(name, m):
    k = m.shape[0]
    print("\n" + "=" * 100)
    print(name)
    print("=" * 100)
    header = "      " + " ".join([f"C{i:02d}".rjust(10) for i in range(k)])
    print(header)
    for i in range(k):
        row = " ".join([f"{m[i,j]:10.5f}" for j in range(k)])
        print(f"C{i:02d}  {row}")


def sorted_pairs(m):
    k = m.shape[0]
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            pairs.append((float(m[i, j]), i, j))
    return sorted(pairs)


def print_pairs(title, pairs, topn=20, reverse=False):
    pp = list(reversed(pairs)) if reverse else pairs
    print("\n" + title)
    for rank, (d, i, j) in enumerate(pp[:topn], 1):
        print(f"{rank:02d}. C{i:02d} - C{j:02d} : {d:.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cluster_root",
        default="cluster_outputs/obama/geolip_cluster",
    )
    ap.add_argument("--topn", type=int, default=20)
    args = ap.parse_args()

    root = Path(args.cluster_root).resolve()
    train = root / "train"
    out = root / "distance_analysis"
    out.mkdir(parents=True, exist_ok=True)

    centers = np.load(train / "kmeans_centers_pca.npy").astype(np.float64)
    mean_lip = np.load(train / "cluster_mean_lip_landmarks.npy").astype(np.float64)
    mean_region = np.load(train / "cluster_mean_region_xyz.npy").astype(np.float64)
    sizes = np.load(train / "cluster_sizes.npy").astype(np.int64)

    k = len(centers)

    print("cluster_root :", root)
    print("K            :", k)
    print("cluster sizes:", sizes.tolist())
    print("PCA center shape     :", centers.shape)
    print("mean lip shape       :", mean_lip.shape)
    print("mean region shape    :", mean_region.shape)

    pca_dist = pairwise_euclidean(centers)
    lip_rms = pairwise_rms_xyz(mean_lip)
    region_rms = pairwise_rms_xyz(mean_region)

    print_matrix("1) PCA CENTROID EUCLIDEAN DISTANCE", pca_dist)
    print_pairs(
        "Closest PCA centroid pairs",
        sorted_pairs(pca_dist),
        topn=args.topn,
    )
    print_pairs(
        "Farthest PCA centroid pairs",
        sorted_pairs(pca_dist),
        topn=min(args.topn, 10),
        reverse=True,
    )

    print_matrix("2) MEAN 3D LIP-LANDMARK RMS DISTANCE", lip_rms)
    print_pairs(
        "Closest mean-lip geometry pairs",
        sorted_pairs(lip_rms),
        topn=args.topn,
    )

    print_matrix("3) MEAN MOUTH-REGION RMS DISTANCE", region_rms)
    print_pairs(
        "Closest mean-region geometry pairs",
        sorted_pairs(region_rms),
        topn=args.topn,
    )

    np.savetxt(
        out / "pca_centroid_distance.csv",
        pca_dist,
        delimiter=",",
        fmt="%.8f",
    )
    np.savetxt(
        out / "mean_lip_rms_distance.csv",
        lip_rms,
        delimiter=",",
        fmt="%.8f",
    )
    np.savetxt(
        out / "mean_region_rms_distance.csv",
        region_rms,
        delimiter=",",
        fmt="%.8f",
    )

    # Compact summary txt
    with open(out / "sorted_pairs.txt", "w") as f:
        f.write("Closest PCA centroid pairs\n")
        for d, i, j in sorted_pairs(pca_dist):
            f.write(f"C{i:02d}-C{j:02d}: {d:.8f}\n")

        f.write("\nClosest mean lip geometry pairs\n")
        for d, i, j in sorted_pairs(lip_rms):
            f.write(f"C{i:02d}-C{j:02d}: {d:.8f}\n")

        f.write("\nClosest mean mouth-region geometry pairs\n")
        for d, i, j in sorted_pairs(region_rms):
            f.write(f"C{i:02d}-C{j:02d}: {d:.8f}\n")

    print("\nSaved:")
    print(" ", out / "pca_centroid_distance.csv")
    print(" ", out / "mean_lip_rms_distance.csv")
    print(" ", out / "mean_region_rms_distance.csv")
    print(" ", out / "sorted_pairs.txt")


if __name__ == "__main__":
    main()
