
# GaussianTalker - Stage1 Frozen-Baseline Cluster Geometry
#
# One modality per run:
#   lip  : K=16
#   eye  : K=3
#   view : K=4
#
# Protocol:
#   1) Load ONE already-trained baseline coarse deformation.pth.
#   2) Freeze the complete baseline deformation network.
#      In particular, canonical tri-plane grid -> feature_out -> opacity/SH
#      remains exactly fixed.
#   3) Initialize each cluster G_k from the mean of that cluster's fitted 3DMM
#      vertices.
#   4) Train only cluster-specific Gaussian state using the baseline coarse
#      render/loss/densify/prune path.
#      With canonical factors ['opacity','shs'], the effective rendered geometry
#      parameters are xyz / scaling / rotation; opacity/SH come from the frozen
#      baseline canonical field.
#   5) Every G_k sees only frames assigned to cluster k.
#
# This is intentionally separate from archive/multicanonical/train_stage1_multicanonical.py, where
# the shared canonical field is jointly optimized across clusters.

import os
import sys
import json
import copy
import random
from argparse import ArgumentParser, Namespace

import numpy as np
import torch
from tqdm import tqdm
from torchvision.utils import save_image

from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from scene import Scene, GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import SH2RGB
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, ssim, VGGPerceptualLoss
from utils.image_utils import psnr
from gaussian_renderer import network_gui, render_from_batch
from scene.dataset_readers import add_points

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg_perceptual_loss = VGGPerceptualLoss().to(DEVICE)

MODALITY_DEFAULT_K = {"lip": 16, "eye": 3, "view": 4}


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class ClusterCycleSampler:
    """One shuffled pool per cluster; one frame per cluster per cycle."""

    def __init__(self, frame_ids, labels, num_clusters, seed=6666):
        self.num_clusters = int(num_clusters)
        self.rngs = [random.Random(seed + 1009 * k) for k in range(self.num_clusters)]
        self.frames_by_cluster = []
        self.orders = []
        self.ptrs = []

        frame_ids = np.asarray(frame_ids, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)

        for k in range(self.num_clusters):
            frames = frame_ids[labels == k].tolist()
            if not frames:
                raise RuntimeError(f"cluster {k} has no frames")
            self.frames_by_cluster.append(frames)
            order = frames.copy()
            self.rngs[k].shuffle(order)
            self.orders.append(order)
            self.ptrs.append(0)

    def next(self, cluster_id: int) -> int:
        k = int(cluster_id)
        if self.ptrs[k] >= len(self.orders[k]):
            order = self.frames_by_cluster[k].copy()
            self.rngs[k].shuffle(order)
            self.orders[k] = order
            self.ptrs[k] = 0
        frame_id = self.orders[k][self.ptrs[k]]
        self.ptrs[k] += 1
        return int(frame_id)


def load_cluster_assignment(cluster_dir: str, expected_k: int):
    frame_ids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")
    if not os.path.isfile(frame_ids_path):
        raise FileNotFoundError(frame_ids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    frame_ids = np.load(frame_ids_path).astype(np.int64)
    labels = np.load(labels_path).astype(np.int64)
    if frame_ids.ndim != 1 or labels.ndim != 1:
        raise RuntimeError(f"Expected 1D arrays, got {frame_ids.shape}, {labels.shape}")
    if len(frame_ids) != len(labels):
        raise RuntimeError(f"frame_ids/labels mismatch: {len(frame_ids)} vs {len(labels)}")

    unique_labels = sorted(np.unique(labels).tolist())
    expected_labels = list(range(expected_k))
    if unique_labels != expected_labels:
        raise RuntimeError(f"Expected labels {expected_labels}, got {unique_labels}")

    sizes = {k: int((labels == k).sum()) for k in range(expected_k)}
    return frame_ids, labels, sizes


def load_train_frames(source_path: str):
    path = os.path.join(source_path, "transforms_train.json")
    with open(path, "r") as f:
        return json.load(f)["frames"]


def frame_uid_to_img_id(train_frames, frame_uid: int) -> int:
    if frame_uid < 0 or frame_uid >= len(train_frames):
        raise IndexError(
            f"frame_uid={frame_uid} outside transforms_train [0,{len(train_frames)-1}]"
        )
    return int(train_frames[frame_uid]["img_id"])


def make_cluster_pcd(vertices, train_frames, cluster_frame_uids, cluster_id, add_extra_points=False):
    """Cluster mean of already fitted per-frame 3DMM vertices -> initial 3DGS PCD."""
    img_ids = [frame_uid_to_img_id(train_frames, int(uid)) for uid in cluster_frame_uids]
    img_ids_t = torch.as_tensor(img_ids, dtype=torch.long, device=vertices.device)
    if int(img_ids_t.max()) >= vertices.shape[0]:
        raise RuntimeError(
            f"cluster {cluster_id}: img_id max={int(img_ids_t.max())} >= vertices frames={vertices.shape[0]}"
        )

    xyz = vertices.index_select(0, img_ids_t).mean(dim=0).detach().cpu().numpy()
    rng = np.random.RandomState(6666 + int(cluster_id))
    shs = rng.random((xyz.shape[0], 3)) / 255.0
    colors = SH2RGB(shs)
    normals = np.zeros((xyz.shape[0], 3))
    pcd = BasicPointCloud(points=xyz, colors=colors, normals=normals)

    if add_extra_points:
        pcd = add_points(pcd, xyz_max=xyz.max(axis=0), xyz_min=xyz.min(axis=0))
    return pcd



@torch.no_grad()
def materialize_frozen_appearance(gaussian, factors):
    if set(factors) != {"opacity", "shs"}:
        raise RuntimeError('Frozen-baseline Stage1 requires canonical_tri_plane_factor_list=["opacity","shs"]')

    means3D = gaussian.get_xyz.unsqueeze(0)
    scales = gaussian._scaling.unsqueeze(0)
    rotations = gaussian._rotation.unsqueeze(0)
    opacity = gaussian._opacity.unsqueeze(0)
    shs = gaussian.get_features.unsqueeze(0)

    _, _, _, opacity_temp, shs_temp = gaussian._deformation(
        means3D, scales, rotations, opacity, shs, None, None, None
    )
    gaussian.replace_gaussian(None, None, opacity_temp, shs_temp)


def save_stage1_state(
    model_path,
    iteration,
    gaussians,
    frozen_deformation,
    factors,
    cluster_sizes,
    pipe,
    train_cams,
    preview_frame_uids,
    baseline_canonical_dir,
):
    """
    Save cluster-specific Gaussian PLYs plus baseline-style [GT | Render] PNGs.
    The canonical field itself is not duplicated K times; one immutable baseline
    checkpoint is referenced from metadata.
    """
    for g in gaussians:
        materialize_frozen_appearance(g, factors)

    for k, g in enumerate(gaussians):
        out_dir = os.path.join(
            model_path,
            f"cluster_{k:02d}",
            "point_cloud",
            f"coarse_iteration_{iteration}",
        )
        os.makedirs(out_dir, exist_ok=True)

        g.save_ply(os.path.join(out_dir, "point_cloud.ply"))

        frame_uid = int(preview_frame_uids[k])
        viewpoint_cam = train_cams[frame_uid]
        preview_output = render_from_batch(
            [viewpoint_cam],
            g,
            pipe,
            random_color=False,
            stage="coarse",
            batch_size=1,
            canonical_tri_plane_factor_list=factors,
            iteration=iteration,
        )

        gt = preview_output["gt_tensor"].detach().cpu()
        rendered = preview_output["rendered_image_tensor"].detach().cpu()
        save_image(
            torch.cat([gt, rendered], dim=0),
            os.path.join(out_dir, f"{frame_uid}.png"),
        )

    shared_dir = os.path.join(model_path, "frozen_baseline")
    os.makedirs(shared_dir, exist_ok=True)

    metadata = {
        "protocol": "frozen_baseline_cluster_geometry",
        "iteration": int(iteration),
        "num_clusters": int(len(gaussians)),
        "cluster_sizes": {str(k): int(v) for k, v in cluster_sizes.items()},
        "point_counts": {str(k): int(g.get_xyz.shape[0]) for k, g in enumerate(gaussians)},
        "canonical_tri_plane_factor_list": list(factors),
        "baseline_canonical_dir": os.path.abspath(baseline_canonical_dir),
        "baseline_deformation": os.path.abspath(
            os.path.join(baseline_canonical_dir, "deformation.pth")
        ),
        "preview_frame_uids": {
            str(k): int(v) for k, v in enumerate(preview_frame_uids)
        },
        "preview_format": "baseline_style_gt_then_render",
        "frozen_deformation_trainable_params": int(
            sum(p.numel() for p in frozen_deformation.parameters() if p.requires_grad)
        ),
    }
    with open(os.path.join(shared_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"\n[FROZEN-BASE][ITER {iteration}] saved "
        f"{len(gaussians)} cluster PLYs + {len(gaussians)} previews"
    )


def resolve_baseline_canonical_dir(path: str):
    path = os.path.abspath(os.path.expanduser(path))
    ply = os.path.join(path, "point_cloud.ply")
    deformation = os.path.join(path, "deformation.pth")
    if not os.path.isfile(ply):
        raise FileNotFoundError(ply)
    if not os.path.isfile(deformation):
        raise FileNotFoundError(deformation)
    return path, ply, deformation


def load_and_freeze_baseline_deformation(deformation, baseline_dir: str):
    _, _, deformation_path = resolve_baseline_canonical_dir(baseline_dir)
    state = torch.load(deformation_path, map_location="cuda")
    incompatible = deformation.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Baseline deformation strict load failed: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    deformation.to("cuda")
    deformation.requires_grad_(False)
    deformation.eval()

    trainable = [(n, p.numel()) for n, p in deformation.named_parameters() if p.requires_grad]
    if trainable:
        raise RuntimeError(f"Frozen deformation still has trainable params: {trainable[:10]}")

    tri = deformation.deformation_net.tri_plane
    print(f"[FROZEN-BASE] loaded deformation : {deformation_path}")
    print(
        "[FROZEN-BASE] tri-plane path      : "
        "grid -> feature_out -> opacity/shs"
    )
    print(
        "[FROZEN-BASE] trainable deformation params: "
        f"{sum(p.numel() for p in deformation.parameters() if p.requires_grad)}"
    )
    print(
        "[FROZEN-BASE] frozen tri params          : "
        f"{sum(p.numel() for p in tri.parameters())}"
    )
    return deformation_path


def snapshot_canonical_field(deformation):
    tri = deformation.deformation_net.tri_plane
    return {
        k: v.detach().cpu().clone()
        for k, v in tri.state_dict().items()
        if torch.is_tensor(v)
    }


def assert_canonical_field_unchanged(deformation, snapshot):
    tri = deformation.deformation_net.tri_plane
    now = tri.state_dict()
    changed = []
    for k, ref in snapshot.items():
        cur = now[k].detach().cpu()
        if not torch.equal(cur, ref):
            changed.append(k)
    if changed:
        raise RuntimeError(
            "Frozen baseline canonical field changed unexpectedly. "
            f"First changed keys: {changed[:10]}"
        )
    print("[FROZEN-BASE AUDIT] canonical tri-plane unchanged: PASS")

def apply_baseline_densify_prune(gaussian, output, iteration, opt, scene, model_path, cluster_id):
    if iteration >= opt.densify_until_iter:
        return

    visibility_filter = output["visibility_filter_tensor"]
    radii = output["radii"]
    viewspace_list = output["viewspace_point_tensor_list"]
    viewspace_grad = torch.zeros_like(viewspace_list[0])
    for t in viewspace_list:
        if t.grad is not None:
            viewspace_grad = viewspace_grad + t.grad

    gaussian.max_radii2D[visibility_filter] = torch.max(
        gaussian.max_radii2D[visibility_filter], radii[visibility_filter]
    )
    gaussian.add_densification_stats(viewspace_grad, visibility_filter)

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse
    cluster_model_path = os.path.join(model_path, f"cluster_{cluster_id:02d}")
    os.makedirs(cluster_model_path, exist_ok=True)

    if (
        iteration > opt.densify_from_iter
        and iteration % opt.densification_interval == 0
        and gaussian.get_xyz.shape[0] < 50000
    ):
        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
        gaussian.densify(
            densify_threshold,
            opacity_threshold,
            scene.cameras_extent,
            size_threshold,
            5,
            5,
            cluster_model_path,
            iteration,
            "coarse",
        )

    if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
        gaussian.prune(
            densify_threshold,
            opacity_threshold,
            scene.cameras_extent,
            size_threshold,
        )

    if (
        iteration % opt.densification_interval == 0
        and gaussian.get_xyz.shape[0] < 50000
        and opt.add_point
    ):
        gaussian.grow(5, 5, cluster_model_path, iteration, "coarse")


def compute_baseline_coarse_loss(output, opt):
    image = output["rendered_image_tensor"]
    gt = output["gt_tensor"]

    Ll1 = l1_loss(image, gt[:, :3, :, :])
    perceptual = vgg_perceptual_loss(image, gt[:, :3, :, :])
    ssim_value = ssim(image, gt)
    loss = 0.8 * Ll1 + 0.01 * perceptual + 0.2 * (1.0 - ssim_value)

    if opt.lip_fine_tuning:
        loss = loss + 0.4 * l1_loss(output["rendered_lips_tensor"], output["gt_lips_tensor"])

    if opt.depth_fine_tuning:
        generated_mask = torch.sigmoid(output["depth_tensor"]) * 2 - 1
        loss = loss + 0.4 * l1_loss(output["gt_masks_tensor"], generated_mask)

    return loss, float(psnr(image, gt).mean().double().detach().item())


def train_stage1(dataset, hyper, opt, pipe, args):
    if set(opt.canonical_tri_plane_factor_list) != {"opacity", "shs"}:
        raise RuntimeError(
            'This implementation is fixed to canonical_tri_plane_factor_list=["opacity","shs"]'
        )

    baseline_dir, baseline_ply, baseline_deformation_path = resolve_baseline_canonical_dir(
        args.baseline_canonical_dir
    )

    frame_ids, labels, cluster_sizes = load_cluster_assignment(
        args.cluster_dir, args.num_clusters
    )
    train_frames = load_train_frames(dataset.source_path)
    if int(frame_ids.max()) >= len(train_frames):
        raise RuntimeError(
            f"frame_ids max={int(frame_ids.max())}, "
            f"transforms_train size={len(train_frames)}"
        )

    track_params = torch.load(
        os.path.join(dataset.source_path, "track_params.pt"),
        map_location="cpu",
    )
    vertices = track_params["vertices"]

    print("=" * 76)
    print("FROZEN-BASELINE CLUSTER GEOMETRY STAGE1")
    print("=" * 76)
    print("modality       :", args.modality)
    print("cluster_dir    :", args.cluster_dir)
    print("num_clusters   :", args.num_clusters)
    print("cluster_sizes  :", cluster_sizes)
    print("baseline dir   :", baseline_dir)
    print("baseline PLY   :", baseline_ply)
    print("baseline deform:", baseline_deformation_path)
    print("coarse cycles  :", opt.coarse_iterations)
    print("factors        :", opt.canonical_tri_plane_factor_list)
    print("train meaning  : cluster G_k geometry; canonical field frozen")
    print("=" * 76)

    # Scene is used only for cameras, camera extent and normal baseline renderer setup.
    g0 = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    scene = Scene(dataset, g0, load_coarse=None)
    train_cams = scene.getTrainCameras()

    # Load the already-trained full-frame baseline canonical field ONCE.
    frozen_deformation = g0._deformation
    load_and_freeze_baseline_deformation(frozen_deformation, baseline_dir)
    frozen_snapshot = snapshot_canonical_field(frozen_deformation)

    # Build cluster-specific initial 3DGS geometry from existing fitted 3DMM vertices.
    gaussians = []
    for k in range(args.num_clusters):
        cluster_uids = frame_ids[labels == k]
        cluster_pcd = make_cluster_pcd(
            vertices,
            train_frames,
            cluster_uids,
            k,
            add_extra_points=bool(dataset.add_points),
        )

        if k == 0:
            g = g0
        else:
            g = GaussianModel(dataset.sh_degree, hyper)
            # Discard this temporary model's random deformation and attach exactly
            # the same frozen full-frame baseline canonical field.
            g._deformation = frozen_deformation

        g.create_from_pcd(cluster_pcd, scene.cameras_extent, scene.maxtime)

        if g._deformation is not frozen_deformation:
            raise RuntimeError(f"cluster {k}: frozen deformation identity broken")
        gaussians.append(g)

    print(
        f"[FROZEN-BASE AUDIT] shared frozen deformation identity: "
        f"PASS ({len(gaussians)}/{len(gaussians)})"
    )

    # Cluster-average 3DMM initialization must actually differ.
    ref_xyz = gaussians[0].get_xyz.detach()
    init_diffs = []
    for k in range(1, len(gaussians)):
        if gaussians[k].get_xyz.shape == ref_xyz.shape:
            diff = (
                gaussians[k].get_xyz.detach() - ref_xyz
            ).abs().mean().item()
            init_diffs.append(diff)
            print(
                f"[FROZEN-BASE AUDIT] init xyz mean|G{k:02d}-G00| "
                f"= {diff:.8f}"
            )
    if init_diffs and max(init_diffs) == 0.0:
        raise RuntimeError(
            "All cluster initial geometries are identical; "
            "cluster 3DMM initialization failed"
        )

    # Keep baseline Gaussian optimizer groups required by densify/prune.
    # There is deliberately NO deformation/grid optimizer group.
    gaussian_opt = copy.copy(opt)
    gaussian_opt.train_l = [
        "xyz",
        "f_dc",
        "f_rest",
        "opacity",
        "scaling",
        "rotation",
    ]

    frozen_ids = {id(p) for p in frozen_deformation.parameters()}
    for k, g in enumerate(gaussians):
        g.training_setup(gaussian_opt)
        group_names = [x["name"] for x in g.optimizer.param_groups]
        if "deformation" in group_names or any("grid" in n for n in group_names):
            raise RuntimeError(
                f"G{k:02d}: deformation/grid unexpectedly entered Gaussian optimizer"
            )
        g_ids = {
            id(p)
            for group in g.optimizer.param_groups
            for p in group["params"]
        }
        overlap = frozen_ids & g_ids
        if overlap:
            raise RuntimeError(
                f"G{k:02d}: optimizer overlaps frozen baseline params: {len(overlap)}"
            )
        print(
            f"[FrozenStage1] G{k:02d}: points={g.get_xyz.shape[0]}, "
            f"groups={group_names}"
        )

    print(
        "[FROZEN-BASE AUDIT] G/frozen optimizer overlap: "
        f"PASS (0 params across {len(gaussians)} G optimizers)"
    )

    sampler = ClusterCycleSampler(
        frame_ids, labels, args.num_clusters, args.seed
    )

    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))
    with open(os.path.join(args.model_path, "stage1_config.json"), "w") as f:
        json.dump(
            {
                "protocol": "frozen_baseline_cluster_geometry",
                "modality": args.modality,
                "cluster_dir": args.cluster_dir,
                "num_clusters": args.num_clusters,
                "cluster_sizes": cluster_sizes,
                "baseline_canonical_dir": baseline_dir,
                "baseline_point_cloud": baseline_ply,
                "baseline_deformation": baseline_deformation_path,
                "canonical_tri_plane_factor_list": list(
                    opt.canonical_tri_plane_factor_list
                ),
                "gaussian_optimizer_groups": gaussian_opt.train_l,
            },
            f,
            indent=2,
        )

    final_iter = int(opt.coarse_iterations)
    progress = tqdm(
        range(1, final_iter + 1),
        desc=f"FrozenStage1-{args.modality}",
    )
    ema_loss = 0.0

    for iteration in progress:
        for g in gaussians:
            g.update_learning_rate(iteration)
            if iteration % 1000 == 0:
                g.oneupSHdegree()

        losses = []
        psnrs = []
        point_counts = []
        preview_frame_uids = [None] * args.num_clusters

        # Because the baseline canonical field is frozen, clusters are completely
        # independent except that they reference the same immutable module.
        for k, g in enumerate(gaussians):
            frame_uid = sampler.next(k)
            preview_frame_uids[k] = int(frame_uid)
            viewpoint_cam = train_cams[frame_uid]

            g.optimizer.zero_grad(set_to_none=True)

            output = render_from_batch(
                [viewpoint_cam],
                g,
                pipe,
                random_color=False,
                stage="coarse",
                batch_size=1,
                canonical_tri_plane_factor_list=(
                    opt.canonical_tri_plane_factor_list
                ),
                iteration=iteration,
            )

            loss, psnr_value = compute_baseline_coarse_loss(output, opt)
            loss.backward()

            if torch.isnan(loss).any():
                raise RuntimeError(
                    f"NaN: modality={args.modality} cluster={k} "
                    f"iter={iteration} frame={frame_uid}"
                )

            # A frozen module may still participate in autograd w.r.t. xyz inputs,
            # but its parameters themselves must never accumulate gradients.
            bad_frozen_grads = [
                n
                for n, p in frozen_deformation.named_parameters()
                if p.grad is not None
            ]
            if bad_frozen_grads:
                raise RuntimeError(
                    "Frozen baseline received parameter gradients: "
                    f"{bad_frozen_grads[:10]}"
                )

            with torch.no_grad():
                apply_baseline_densify_prune(
                    g,
                    output,
                    iteration,
                    opt,
                    scene,
                    args.model_path,
                    k,
                )

            if iteration < opt.iterations:
                g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)

            losses.append(float(loss.detach().item()))
            psnrs.append(psnr_value)
            point_counts.append(int(g.get_xyz.shape[0]))

        mean_loss = float(np.mean(losses))
        ema_loss = 0.4 * mean_loss + 0.6 * ema_loss
        progress.set_postfix(
            loss=f"{ema_loss:.6f}",
            psnr=f"{float(np.mean(psnrs)):.2f}",
            pts="/".join(map(str, point_counts[:4]))
            + ("..." if len(point_counts) > 4 else ""),
        )

        if iteration == 1 or iteration == final_iter or (
            args.save_every > 0 and iteration % args.save_every == 0
        ):
            assert_canonical_field_unchanged(
                frozen_deformation, frozen_snapshot
            )
            save_stage1_state(
                args.model_path,
                iteration,
                gaussians,
                frozen_deformation,
                opt.canonical_tri_plane_factor_list,
                cluster_sizes,
                pipe,
                train_cams,
                preview_frame_uids,
                baseline_dir,
            )

    assert_canonical_field_unchanged(frozen_deformation, frozen_snapshot)
    print("\nFrozen-baseline cluster geometry training complete.")
    print("Output:", args.model_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Frozen-baseline cluster geometry Stage1")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument("--modality", required=True, choices=["lip", "eye", "view"])
    parser.add_argument(
        "--baseline_canonical_dir",
        type=str,
        required=True,
        help="Baseline coarse_iteration directory containing point_cloud.ply and deformation.pth",
    )
    parser.add_argument("--cluster_dir", type=str, default="")
    parser.add_argument("--num_clusters", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--configs", type=str, default="")

    args = parser.parse_args(sys.argv[1:])
    setup_seed(args.seed)

    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    if args.num_clusters <= 0:
        args.num_clusters = MODALITY_DEFAULT_K[args.modality]

    subject = os.path.basename(os.path.normpath(args.source_path))
    if not args.cluster_dir:
        args.cluster_dir = os.path.join(
            "cluster_outputs", subject, f"{args.modality}_cluster", "train"
        )

    if not args.model_path:
        args.model_path = os.path.join("./stage1_canonical", subject, "frozen_geometry", args.modality)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)

    train_stage1(
        lp.extract(args),
        hp.extract(args),
        op.extract(args),
        pp.extract(args),
        args,
    )
