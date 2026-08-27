#!/usr/bin/env python3
"""
Train-only viewpoint clustering for GaussianTalker3 using the FULL 3D rotation.

Purpose
-------
This script ONLY performs viewpoint clustering / diagnostics.
It does NOT build canonical Key/Value memory or any attention module.

Protocol
--------
1. Use transforms_train.json only.
2. Read track_params.pt -> euler for the corresponding train img_ids.
3. Reproduce GaussianTalker's Euler -> CameraInfo.R conversion.
4. Compute one reference/mean training orientation R_ref.
5. Convert every frame to a relative rotation:

       R_rel = R_ref^T @ R_frame

6. Convert R_rel to a 3D axis-angle rotation vector (Rodrigues vector):

       rotvec = [rx, ry, rz]

   The vector direction is the rotation axis and its magnitude is the
   rotation angle. We express each component in degrees for readability.

7. Run K-means directly on [rx, ry, rz]. Default K=4.

Why this representation?
------------------------
- Keeps all three rotational degrees of freedom.
- Avoids raw Euler discontinuities such as +/-180 or +/-360 degrees.
- Avoids manually enumerating yaw/pitch/roll combinations.
- All 3 dimensions have the same physical unit (angle), so no per-axis
  standardization is applied in the first experiment.

Translation T is intentionally excluded from clustering for now.
The baseline Stage2 viewpoint Query may still use the original camera
embedding (R+T); this script only defines the canonical grouping criterion.
"""

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from sklearn.cluster import KMeans


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def euler2rot(euler_angle: torch.Tensor) -> torch.Tensor:
    """GaussianTalker convention: Rx(theta) @ Ry(phi) @ Rz(psi)."""
    b = euler_angle.shape[0]
    theta = euler_angle[:, 0].reshape(-1, 1, 1)
    phi = euler_angle[:, 1].reshape(-1, 1, 1)
    psi = euler_angle[:, 2].reshape(-1, 1, 1)

    one = torch.ones((b, 1, 1), dtype=euler_angle.dtype, device=euler_angle.device)
    zero = torch.zeros_like(one)

    rot_x = torch.cat((
        torch.cat((one, zero, zero), 1),
        torch.cat((zero, theta.cos(), theta.sin()), 1),
        torch.cat((zero, -theta.sin(), theta.cos()), 1),
    ), 2)

    rot_y = torch.cat((
        torch.cat((phi.cos(), zero, -phi.sin()), 1),
        torch.cat((zero, one, zero), 1),
        torch.cat((phi.sin(), zero, phi.cos()), 1),
    ), 2)

    rot_z = torch.cat((
        torch.cat((psi.cos(), -psi.sin(), zero), 1),
        torch.cat((psi.sin(), psi.cos(), zero), 1),
        torch.cat((zero, zero, one), 1),
    ), 2)

    return torch.bmm(rot_x, torch.bmm(rot_y, rot_z))


def baseline_camera_R(euler: torch.Tensor) -> torch.Tensor:
    """Reproduce the CameraInfo.R construction used by GaussianTalker."""
    R = euler2rot(euler)

    flip_rot = torch.tensor(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=R.dtype,
        device=R.device,
    ).view(1, 3, 3)

    R = torch.matmul(flip_rot, R)
    R = -R.transpose(1, 2)
    return R


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix to the nearest proper rotation matrix."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def mean_rotation_so3(rotations: np.ndarray) -> np.ndarray:
    """Simple chordal mean followed by projection to SO(3)."""
    return project_to_so3(rotations.mean(axis=0))


def relative_rotation_vectors(R_cam: np.ndarray):
    """
    Convert per-frame CameraInfo.R to relative axis-angle rotation vectors.

    Returns
    -------
    rotvec_deg : [N,3]
        [rx, ry, rz], expressed in degrees.
        These are axis-angle vector components, NOT Euler pitch/yaw/roll.
    angle_deg : [N]
        Magnitude ||rotvec||, i.e. angular distance from the reference pose.
    R_ref : [3,3]
        Reference mean orientation.
    R_rel : [N,3,3]
        Relative rotations.
    """
    R_ref = mean_rotation_so3(R_cam)

    # Relative orientation in the reference coordinate system.
    R_rel = np.einsum("ij,njk->nik", R_ref.T, R_cam)

    # Numerical cleanup: force each matrix back onto SO(3) before scipy.
    R_rel_clean = np.stack([project_to_so3(R) for R in R_rel], axis=0)

    rotvec_rad = Rotation.from_matrix(R_rel_clean).as_rotvec()
    rotvec_deg = np.degrees(rotvec_rad).astype(np.float32)
    angle_deg = np.linalg.norm(rotvec_deg, axis=1).astype(np.float32)

    return (
        rotvec_deg,
        angle_deg,
        R_ref.astype(np.float32),
        R_rel_clean.astype(np.float32),
    )


def make_contact_sheet(image_paths, labels, out_path: Path, thumb=(180, 180), cols=4):
    tiles = []

    for p, label in zip(image_paths, labels):
        img = Image.open(p).convert("RGB")
        img.thumbnail(thumb)

        canvas = Image.new("RGB", thumb, "white")
        x = (thumb[0] - img.width) // 2
        y = (thumb[1] - img.height) // 2
        canvas.paste(img, (x, y))

        d = ImageDraw.Draw(canvas)
        d.rectangle((0, 0, thumb[0], 34), fill="white")
        d.text((4, 3), label, fill="black")
        tiles.append(canvas)

    if not tiles:
        return

    rows = int(np.ceil(len(tiles) / cols))
    sheet = Image.new("RGB", (cols * thumb[0], rows * thumb[1]), "white")

    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * thumb[0], (i // cols) * thumb[1]))

    sheet.save(out_path)


def save_pair_plot(features, labels, centers, x_idx, y_idx, names, out_path, title):
    plt.figure(figsize=(8, 7))
    plt.scatter(
        features[:, x_idx],
        features[:, y_idx],
        c=labels,
        s=8,
        alpha=0.35,
    )
    plt.scatter(
        centers[:, x_idx],
        centers[:, y_idx],
        marker="X",
        s=180,
        edgecolors="black",
        linewidths=1.2,
    )

    for cid in range(len(centers)):
        plt.text(
            float(centers[cid, x_idx]),
            float(centers[cid, y_idx]),
            f"  C{cid}",
            fontsize=10,
        )

    plt.axhline(0.0, linewidth=1)
    plt.axvline(0.0, linewidth=1)
    plt.xlabel(f"{names[x_idx]} (deg)")
    plt.ylabel(f"{names[y_idx]} (deg)")
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_3d_plot(features, labels, centers, out_path, title):
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        features[:, 0],
        features[:, 1],
        features[:, 2],
        c=labels,
        s=8,
        alpha=0.30,
    )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        marker="X",
        s=180,
        edgecolors="black",
        linewidths=1.2,
    )

    for cid in range(len(centers)):
        ax.text(
            float(centers[cid, 0]),
            float(centers[cid, 1]),
            float(centers[cid, 2]),
            f"C{cid}",
        )

    ax.set_xlabel("rx (deg)")
    ax.set_ylabel("ry (deg)")
    ax.set_zlabel("rz (deg)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def print_axis_stats(name, x):
    print(
        f"[{name}] min={x.min():8.3f} max={x.max():8.3f} "
        f"mean={x.mean():8.3f} std={x.std():8.3f} "
        f"p05={np.percentile(x,5):8.3f} p95={np.percentile(x,95):8.3f}"
    )


def main():
    ap = argparse.ArgumentParser(
        "GaussianTalker train-only viewpoint K-means using relative rotation vectors"
    )
    ap.add_argument("-s", "--source_path", required=True)
    ap.add_argument("--num_clusters", type=int, default=4)
    ap.add_argument("--seed", type=int, default=6666)
    ap.add_argument("--n_init", type=int, default=20)
    ap.add_argument("--nearest_preview", type=int, default=12)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    setup_seed(args.seed)

    source = Path(os.path.abspath(args.source_path))
    out = Path(args.output_dir)
    previews = out / "previews"

    out.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)

    transforms_path = source / "transforms_train.json"
    track_path = source / "track_params.pt"

    if not transforms_path.is_file():
        raise FileNotFoundError(transforms_path)
    if not track_path.is_file():
        raise FileNotFoundError(track_path)

    with transforms_path.open("r") as f:
        transforms = json.load(f)

    frames = transforms.get("frames", [])
    if not frames:
        raise RuntimeError(f"No frames in {transforms_path}")

    # Keep the same assignment key convention as the previous train-only scripts:
    # uid 0..N_train-1, while img_id points to the original video frame.
    frame_ids = np.arange(len(frames), dtype=np.int64)
    img_ids = np.asarray([int(x["img_id"]) for x in frames], dtype=np.int64)

    track = torch.load(track_path, map_location="cpu")
    if "euler" not in track:
        raise KeyError(f"{track_path} has no 'euler'")

    euler_all = torch.as_tensor(track["euler"]).detach().cpu().float()

    if int(img_ids.max()) >= euler_all.shape[0]:
        raise RuntimeError(
            f"max img_id={int(img_ids.max())} >= euler length={euler_all.shape[0]}"
        )

    euler_train = euler_all[torch.from_numpy(img_ids)]

    # ------------------------------------------------------------
    # GaussianTalker pose -> proper per-frame CameraInfo.R
    # ------------------------------------------------------------
    with torch.no_grad():
        R_cam = baseline_camera_R(euler_train).cpu().numpy().astype(np.float64)

    dets = np.linalg.det(R_cam)
    print(
        f"[R determinant] min={dets.min():.6f} "
        f"max={dets.max():.6f} mean={dets.mean():.6f}"
    )

    if not np.allclose(dets, 1.0, atol=1e-4):
        raise RuntimeError(
            "CameraInfo.R is not a proper rotation matrix. "
            f"det range: {dets.min()} .. {dets.max()}"
        )

    # ------------------------------------------------------------
    # FULL rotation representation: relative SO(3) -> rotvec [3]
    # ------------------------------------------------------------
    rotvec_deg, angle_deg, R_ref, R_rel = relative_rotation_vectors(R_cam)
    features = rotvec_deg.astype(np.float32)

    print("\n========================================")
    print("VIEWPOINT CLUSTER INPUT")
    print("========================================")
    print(f"train frames : {len(frame_ids)}")
    print(f"K            : {args.num_clusters}")
    print("feature      : relative rotation vector [rx, ry, rz]")
    print("unit         : degrees")
    print("standardize  : False")
    print("translation  : excluded")
    print("NOTE         : rx/ry/rz are axis-angle components, NOT Euler angles")
    print()

    print_axis_stats("rx", features[:, 0])
    print_axis_stats("ry", features[:, 1])
    print_axis_stats("rz", features[:, 2])
    print_axis_stats("|r|", angle_deg)

    # ------------------------------------------------------------
    # K-means in 3D rotation-vector space
    # ------------------------------------------------------------
    km = KMeans(
        n_clusters=args.num_clusters,
        init="k-means++",
        n_init=args.n_init,
        random_state=args.seed,
    )

    labels = km.fit_predict(features)
    centers = km.cluster_centers_.astype(np.float32)
    sizes = np.bincount(labels, minlength=args.num_clusters).astype(np.int64)

    print("\n[K-means clusters]")
    for cid in range(args.num_clusters):
        center_angle = float(np.linalg.norm(centers[cid]))
        print(
            f"  C{cid:02d}: n={int(sizes[cid]):4d} "
            f"center=[{centers[cid,0]:7.3f}, "
            f"{centers[cid,1]:7.3f}, "
            f"{centers[cid,2]:7.3f}] deg "
            f"|center|={center_angle:7.3f} deg"
        )

    if np.any(sizes == 0):
        raise RuntimeError(f"Empty clusters: {np.where(sizes == 0)[0].tolist()}")

    # ------------------------------------------------------------
    # Save assignments / arrays
    # ------------------------------------------------------------
    assignments = {
        str(int(uid)): int(cid)
        for uid, cid in zip(frame_ids, labels)
    }

    (out / "assignments.json").write_text(json.dumps(assignments, indent=2))
    (out / "cluster_sizes.json").write_text(
        json.dumps({str(i): int(x) for i, x in enumerate(sizes)}, indent=2)
    )

    np.save(out / "frame_ids.npy", frame_ids)
    np.save(out / "img_ids.npy", img_ids)
    np.save(out / "labels.npy", labels.astype(np.int64))
    np.save(out / "rotvec_deg.npy", features)
    np.save(out / "rotation_angle_deg.npy", angle_deg)
    np.save(out / "centroids_rotvec_deg.npy", centers)
    np.save(out / "reference_rotation.npy", R_ref)
    np.save(out / "relative_rotations.npy", R_rel)

    cfg = {
        "source_path": str(source),
        "num_clusters": int(args.num_clusters),
        "seed": int(args.seed),
        "split": "transforms_train_only",
        "representation": "relative_axis_angle_rotation_vector_3d",
        "feature": ["rx_deg", "ry_deg", "rz_deg"],
        "reference": "SO3_projection_of_mean_GaussianTalker_CameraInfo_R",
        "relative_rotation": "R_ref.T @ R_frame",
        "standardize": False,
        "use_translation": False,
        "use_full_rotation": True,
        "kmeans_init": "k-means++",
        "n_init": int(args.n_init),
        "note": "rx/ry/rz are axis-angle vector components, not Euler pitch/yaw/roll",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    # ------------------------------------------------------------
    # Visual diagnostics
    # ------------------------------------------------------------
    names = ["rx", "ry", "rz"]

    save_pair_plot(
        features, labels, centers,
        0, 1, names,
        out / "rotvec_rx_ry_kmeans.png",
        f"Viewpoint RotVec KMeans K={args.num_clusters}: rx vs ry",
    )

    save_pair_plot(
        features, labels, centers,
        0, 2, names,
        out / "rotvec_rx_rz_kmeans.png",
        f"Viewpoint RotVec KMeans K={args.num_clusters}: rx vs rz",
    )

    save_pair_plot(
        features, labels, centers,
        1, 2, names,
        out / "rotvec_ry_rz_kmeans.png",
        f"Viewpoint RotVec KMeans K={args.num_clusters}: ry vs rz",
    )

    save_3d_plot(
        features, labels, centers,
        out / "rotvec_3d_kmeans.png",
        f"Viewpoint Relative Rotation-Vector KMeans K={args.num_clusters}",
    )

    # ------------------------------------------------------------
    # Representative REAL frames nearest to each 3D centroid
    # ------------------------------------------------------------
    representative = {}

    for cid in range(args.num_clusters):
        inds = np.where(labels == cid)[0]

        d2 = np.sum(
            (features[inds] - centers[cid][None, :]) ** 2,
            axis=1,
        )

        order = np.argsort(d2)
        chosen = inds[order[:args.nearest_preview]]

        paths = []
        text = []
        rows = []

        for i in chosen:
            img_id = int(img_ids[i])
            p = source / "ori_imgs" / f"{img_id}.jpg"

            if not p.is_file():
                raise FileNotFoundError(p)

            r = features[i]
            mag = float(angle_deg[i])
            dist = float(np.linalg.norm(features[i] - centers[cid]))

            paths.append(p)
            text.append(
                f"img={img_id} r=({r[0]:.1f},{r[1]:.1f},{r[2]:.1f})\n"
                f"|r|={mag:.1f} d={dist:.2f}"
            )

            rows.append({
                "uid": int(frame_ids[i]),
                "img_id": img_id,
                "rx_deg": float(r[0]),
                "ry_deg": float(r[1]),
                "rz_deg": float(r[2]),
                "rotation_angle_deg": mag,
                "distance_to_centroid": dist,
            })

        representative[str(cid)] = rows

        make_contact_sheet(
            paths,
            text,
            previews / f"cluster_{cid:02d}_n{len(inds):04d}.jpg",
        )

    (out / "representative_frames.json").write_text(
        json.dumps(representative, indent=2)
    )

    print("\n========================================")
    print("VIEWPOINT ROTVEC CLUSTERING DONE")
    print("========================================")
    print("output      :", out)
    print("assignments :", out / "assignments.json")
    print("3D plot     :", out / "rotvec_3d_kmeans.png")
    print("rx/ry plot  :", out / "rotvec_rx_ry_kmeans.png")
    print("rx/rz plot  :", out / "rotvec_rx_rz_kmeans.png")
    print("ry/rz plot  :", out / "rotvec_ry_rz_kmeans.png")
    print("previews    :", previews)


if __name__ == "__main__":
    main()
