# Multi-Canonical GaussianTalker - Stage1
#
# One modality per run:
#   lip  : K=16
#   eye  : K=3
#   view : K=4
#
# Design:
#   - cluster-specific 3DGS geometry: xyz / scale / rotation
#   - one shared canonical triplane per modality
#   - shared triplane produces opacity / SH
#   - each G_k receives only its own cluster-frame loss
#   - shared triplane accumulates gradients from all clusters in one cycle,
#     then shared grads are averaged by K and stepped once
#   - each G_k gets opt.coarse_iterations local updates
#   - densify/prune follows baseline coarse schedule with local iteration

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
from utils.general_utils import safe_state, get_expon_lr_func
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from gaussian_renderer import network_gui, render_from_batch
from scene.dataset_readers import add_points
from utils.loss_utils import VGGPerceptualLoss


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


def build_shared_optimizer(shared_deformation, opt, spatial_lr_scale):
    tri = shared_deformation.deformation_net.tri_plane
    grid_params = list(tri.grid.parameters())
    canonical_mlp_params = (
        list(tri.feature_out.parameters())
        + list(tri.opacity.parameters())
        + list(tri.shs.parameters())
    )

    optimizer = torch.optim.Adam(
        [
            {
                "params": grid_params,
                "lr": opt.grid_lr_init * spatial_lr_scale,
                "name": "shared_grid",
            },
            {
                "params": canonical_mlp_params,
                "lr": opt.deformation_lr_init * spatial_lr_scale,
                "name": "shared_canonical_mlp",
            },
        ],
        lr=0.0,
        eps=1e-15,
    )

    grid_scheduler = get_expon_lr_func(
        lr_init=opt.grid_lr_init * spatial_lr_scale,
        lr_final=opt.grid_lr_final * spatial_lr_scale,
        lr_delay_mult=opt.deformation_lr_delay_mult,
        max_steps=opt.position_lr_max_steps,
    )
    mlp_scheduler = get_expon_lr_func(
        lr_init=opt.deformation_lr_init * spatial_lr_scale,
        lr_final=opt.deformation_lr_final * spatial_lr_scale,
        lr_delay_mult=opt.deformation_lr_delay_mult,
        max_steps=opt.position_lr_max_steps,
    )
    return optimizer, grid_scheduler, mlp_scheduler, grid_params + canonical_mlp_params


def update_shared_lr(optimizer, grid_scheduler, mlp_scheduler, iteration):
    for group in optimizer.param_groups:
        if group["name"] == "shared_grid":
            group["lr"] = grid_scheduler(iteration)
        elif group["name"] == "shared_canonical_mlp":
            group["lr"] = mlp_scheduler(iteration)


@torch.no_grad()
def materialize_shared_appearance(gaussian, factors):
    if set(factors) != {"opacity", "shs"}:
        raise RuntimeError('Stage1 v1 requires canonical_tri_plane_factor_list=["opacity","shs"]')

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
    shared_deformation,
    factors,
    cluster_sizes,
    pipe,
    train_cams,
    preview_frame_uids,
):
    """
    Save the same kind of coarse visualization as baseline Scene.save():
        [GT, Render] -> <cluster>/point_cloud/coarse_iteration_<iter>/<frame_uid>.png

    The shared optimizer has already stepped, so first refresh every G_k with
    the newest shared triplane and then re-render one current cluster frame.
    """
    # Shared optimizer has already stepped. Refresh every G_k with newest shared T.
    for g in gaussians:
        materialize_shared_appearance(g, factors)

    for k, g in enumerate(gaussians):
        out_dir = os.path.join(
            model_path,
            f"cluster_{k:02d}",
            "point_cloud",
            f"coarse_iteration_{iteration}",
        )
        os.makedirs(out_dir, exist_ok=True)

        # Canonical 3DGS state.
        g.save_ply(os.path.join(out_dir, "point_cloud.ply"))

        # Baseline-style visualization: GT + rendered result.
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

        # Matches baseline Scene.save(torch.cat([gt, image]), ...).
        save_image(
            torch.cat([gt, rendered], dim=0),
            os.path.join(out_dir, f"{frame_uid}.png"),
        )

    shared_dir = os.path.join(model_path, "shared", f"coarse_iteration_{iteration}")
    os.makedirs(shared_dir, exist_ok=True)
    tri = shared_deformation.deformation_net.tri_plane
    torch.save(tri.state_dict(), os.path.join(shared_dir, "shared_tri_plane.pth"))

    metadata = {
        "iteration": int(iteration),
        "num_clusters": int(len(gaussians)),
        "cluster_sizes": {str(k): int(v) for k, v in cluster_sizes.items()},
        "point_counts": {str(k): int(g.get_xyz.shape[0]) for k, g in enumerate(gaussians)},
        "shared_factor_list": list(factors),
        "preview_frame_uids": {str(k): int(v) for k, v in enumerate(preview_frame_uids)},
        "preview_format": "baseline_style_gt_then_render",
    }
    with open(os.path.join(shared_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"\n[Stage1][ITER {iteration}] saved "
        f"{len(gaussians)} canonicals + shared triplane + {len(gaussians)} previews"
    )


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

    frame_ids, labels, cluster_sizes = load_cluster_assignment(args.cluster_dir, args.num_clusters)
    train_frames = load_train_frames(dataset.source_path)
    if int(frame_ids.max()) >= len(train_frames):
        raise RuntimeError(
            f"frame_ids max={int(frame_ids.max())}, transforms_train size={len(train_frames)}"
        )

    track_params = torch.load(os.path.join(dataset.source_path, "track_params.pt"), map_location="cpu")
    vertices = track_params["vertices"]

    print("=" * 72)
    print("MULTI-CANONICAL STAGE1")
    print("=" * 72)
    print("modality      :", args.modality)
    print("cluster_dir   :", args.cluster_dir)
    print("num_clusters  :", args.num_clusters)
    print("cluster_sizes :", cluster_sizes)
    print("coarse cycles :", opt.coarse_iterations)
    print("factors       :", opt.canonical_tri_plane_factor_list)
    print("=" * 72)

    # Build Scene once for cameras / extent / baseline AABB.
    g0 = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    scene = Scene(dataset, g0, load_coarse=None)
    train_cams = scene.getTrainCameras()

    # One shared deformation object -> one shared canonical triplane.
    shared_deformation = g0._deformation

    # Explicitly preserve the baseline full-subject coordinate box for the shared triplane.
    global_average_mesh = vertices.mean(dim=0)
    global_xyz_max = global_average_mesh.max(dim=0).values.cpu().numpy()
    global_xyz_min = global_average_mesh.min(dim=0).values.cpu().numpy()
    shared_deformation.deformation_net.set_aabb(global_xyz_max, global_xyz_min)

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
            # Critical: throw away per-cluster deformation and share the same object.
            g._deformation = shared_deformation

        # Cluster-specific geometry initialization.
        g.create_from_pcd(cluster_pcd, scene.cameras_extent, scene.maxtime)

        if g._deformation is not shared_deformation:
            raise RuntimeError(f"cluster {k}: shared deformation identity broken")
        gaussians.append(g)

    print(f"[Stage1 AUDIT] shared deformation identity: PASS ({len(gaussians)}/{len(gaussians)})")

    # Initial cluster-average 3DMM geometries must not all be identical.
    ref_xyz = gaussians[0].get_xyz.detach()
    init_diffs = []
    for k in range(1, len(gaussians)):
        if gaussians[k].get_xyz.shape == ref_xyz.shape:
            diff = (gaussians[k].get_xyz.detach() - ref_xyz).abs().mean().item()
            init_diffs.append(diff)
            print(f"[Stage1 AUDIT] init xyz mean|G{k:02d}-G00| = {diff:.8f}")
    if init_diffs and max(init_diffs) == 0.0:
        raise RuntimeError("All cluster initial geometries are identical; cluster 3DMM initialization failed")

    # Independent optimizer per G_k. Shared deformation/grid are intentionally excluded.
    gaussian_opt = copy.copy(opt)
    gaussian_opt.train_l = ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"]
    for k, g in enumerate(gaussians):
        g.training_setup(gaussian_opt)
        print(
            f"[Stage1] G{k:02d}: points={g.get_xyz.shape[0]}, "
            f"groups={[x['name'] for x in g.optimizer.param_groups]}"
        )

    shared_optimizer, grid_sched, mlp_sched, shared_params = build_shared_optimizer(
        shared_deformation, opt, scene.cameras_extent
    )
    print("[Stage1] shared groups:", [x["name"] for x in shared_optimizer.param_groups])

    # Audit: no shared triplane parameter is allowed inside G_k optimizers.
    shared_ids = {id(p) for p in shared_params}
    for k, g in enumerate(gaussians):
        g_ids = {id(p) for group in g.optimizer.param_groups for p in group["params"]}
        overlap = shared_ids & g_ids
        if overlap:
            raise RuntimeError(f"G{k:02d} optimizer overlaps shared params: {len(overlap)}")
    print(f"[Stage1 AUDIT] G/shared optimizer overlap: PASS (0 params across {len(gaussians)} G optimizers)")

    sampler = ClusterCycleSampler(frame_ids, labels, args.num_clusters, args.seed)

    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))
    with open(os.path.join(args.model_path, "stage1_config.json"), "w") as f:
        json.dump(
            {
                "modality": args.modality,
                "cluster_dir": args.cluster_dir,
                "num_clusters": args.num_clusters,
                "cluster_sizes": cluster_sizes,
            },
            f,
            indent=2,
        )

    final_iter = int(opt.coarse_iterations)
    progress = tqdm(range(1, final_iter + 1), desc=f"Stage1-{args.modality}")
    ema_loss = 0.0

    for iteration in progress:
        # Same local coarse schedule for every G_k.
        for g in gaussians:
            g.update_learning_rate(iteration)
            if iteration % 1000 == 0:
                g.oneupSHdegree()
        update_shared_lr(shared_optimizer, grid_sched, mlp_sched, iteration)

        shared_optimizer.zero_grad(set_to_none=True)
        losses = []
        psnrs = []
        point_counts = []
        preview_frame_uids = [None] * args.num_clusters

        # One cluster frame per G_k in every cycle.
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
                canonical_tri_plane_factor_list=opt.canonical_tri_plane_factor_list,
                iteration=iteration,
            )

            loss, psnr_value = compute_baseline_coarse_loss(output, opt)

            # Full L_k: G_k must not be scaled by 1/K.
            loss.backward()
            if torch.isnan(loss).any():
                raise RuntimeError(
                    f"NaN: modality={args.modality} cluster={k} iter={iteration} frame={frame_uid}"
                )

            # Baseline coarse densify/prune for this G_k only.
            with torch.no_grad():
                apply_baseline_densify_prune(
                    g, output, iteration, opt, scene, args.model_path, k
                )

            if iteration < opt.iterations:
                g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)

            # Shared grads are intentionally NOT zeroed here.
            losses.append(float(loss.detach().item()))
            psnrs.append(psnr_value)
            point_counts.append(int(g.get_xyz.shape[0]))

        # shared grad = sum_k grad(L_k); average ONLY shared grads.
        with torch.no_grad():
            for p in shared_params:
                if p.grad is not None:
                    p.grad.div_(args.num_clusters)

        if iteration < opt.iterations:
            shared_optimizer.step()
        shared_optimizer.zero_grad(set_to_none=True)

        mean_loss = float(np.mean(losses))
        ema_loss = 0.4 * mean_loss + 0.6 * ema_loss
        progress.set_postfix(
            loss=f"{ema_loss:.6f}",
            psnr=f"{float(np.mean(psnrs)):.2f}",
            pts="/".join(map(str, point_counts[:4])) + ("..." if len(point_counts) > 4 else ""),
        )

        if iteration == 1 or iteration == final_iter or (
            args.save_every > 0 and iteration % args.save_every == 0
        ):
            save_stage1_state(
                args.model_path,
                iteration,
                gaussians,
                shared_deformation,
                opt.canonical_tri_plane_factor_list,
                cluster_sizes,
                pipe,
                train_cams,
                preview_frame_uids,
            )

    print("\nStage1 training complete.")
    print("Output:", args.model_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Multi-Canonical GaussianTalker Stage1")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument("--modality", required=True, choices=["lip", "eye", "view"])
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
        args.model_path = os.path.join("./stage1_canonical", subject, args.modality)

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
