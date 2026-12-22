import copy
import json
import os
import random
import sys
from argparse import ArgumentParser, Namespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from gaussian_renderer import network_gui, render_from_batch
from scene import Scene, GaussianModel
from archive.multicanonical.deformation_stage2_semantic_multicanonical import (
    SCRIPT_VERSION,
    MODALITY_K,
    deform_network_stage2_multicanonical,
    resolve_stage1_ply_paths,
)
from utils.general_utils import get_expon_lr_func, safe_state
from utils.image_utils import psnr
from utils.loader_utils import FineSampler
from utils.loss_utils import VGGPerceptualLoss, l1_loss, ssim
from utils.params_utils import merge_hparams


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VGG_LOSS = VGGPerceptualLoss().to(DEVICE)


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def resolve_baseline_dir(path: str):
    path = os.path.abspath(os.path.expanduser(path))
    ply = os.path.join(path, "point_cloud.ply")
    deformation = os.path.join(path, "deformation.pth")
    if not os.path.isfile(ply):
        raise FileNotFoundError(ply)
    if not os.path.isfile(deformation):
        raise FileNotFoundError(deformation)
    return path, ply, deformation


def resolve_semantic_paths(semantic_root, baseline_ply, canonical_paths):
    semantic_root = os.path.abspath(os.path.expanduser(semantic_root))
    if not os.path.isdir(semantic_root):
        raise FileNotFoundError(semantic_root)

    result = {
        "baseline_lip": os.path.join(semantic_root, "baseline", "lip_indices.npy"),
        "baseline_eye": os.path.join(semantic_root, "baseline", "eye_indices.npy"),
        "lip": [],
        "eye": [],
    }

    for p in [result["baseline_lip"], result["baseline_eye"]]:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    # Validate that masks were produced from exactly the PLYs Stage2 is loading.
    baseline_meta_path = os.path.join(
        semantic_root, "baseline", "semantic_gaussian_indices.json"
    )
    if os.path.isfile(baseline_meta_path):
        with open(baseline_meta_path, "r") as f:
            meta = json.load(f)
        recorded = os.path.abspath(meta.get("ply", ""))
        if recorded and recorded != os.path.abspath(baseline_ply):
            raise RuntimeError(
                "Baseline semantic mask PLY mismatch:\n"
                f"  mask: {recorded}\n  stage2: {os.path.abspath(baseline_ply)}"
            )

    for modality in ["lip", "eye"]:
        index_name = f"{modality}_indices.npy"
        for k, ply_path in enumerate(canonical_paths[modality]):
            d = os.path.join(semantic_root, modality, f"cluster_{k:02d}")
            idx_path = os.path.join(d, index_name)
            if not os.path.isfile(idx_path):
                raise FileNotFoundError(idx_path)

            meta_path = os.path.join(d, "semantic_gaussian_indices.json")
            if os.path.isfile(meta_path):
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                recorded = os.path.abspath(meta.get("ply", ""))
                if recorded and recorded != os.path.abspath(ply_path):
                    raise RuntimeError(
                        f"{modality} cluster {k:02d} semantic mask PLY mismatch:\n"
                        f"  mask: {recorded}\n  stage2: {os.path.abspath(ply_path)}"
                    )
            result[modality].append(idx_path)

    return semantic_root, result


def read_grid_aabb(grid):
    """Return (xyz_min, xyz_max) robustly from HexPlaneField.get_aabb."""
    aabb = getattr(grid, "get_aabb", None)
    if callable(aabb):
        aabb = aabb()
    if aabb is None:
        raise RuntimeError("HexPlaneField does not expose get_aabb")

    if isinstance(aabb, (tuple, list)):
        if len(aabb) != 2:
            raise RuntimeError(f"Unexpected AABB tuple length: {len(aabb)}")
        aabb = torch.stack(
            [
                x.detach().to(device="cuda", dtype=torch.float32)
                if torch.is_tensor(x)
                else torch.as_tensor(x, device="cuda", dtype=torch.float32)
                for x in aabb
            ],
            dim=0,
        )
    else:
        aabb = (
            aabb.detach().to(device="cuda", dtype=torch.float32)
            if torch.is_tensor(aabb)
            else torch.as_tensor(aabb, device="cuda", dtype=torch.float32)
        )

    if aabb.shape != (2, 3):
        raise RuntimeError(f"Expected AABB [2,3], got {tuple(aabb.shape)}")

    # Do not rely on whether the original implementation returns (max,min) or
    # (min,max); resolve elementwise.
    xyz_min = torch.minimum(aabb[0], aabb[1])
    xyz_max = torch.maximum(aabb[0], aabb[1])
    return xyz_min, xyz_max


def freeze_base_gaussians(gaussians: GaussianModel):
    names = [
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_opacity",
        "_scaling",
        "_rotation",
    ]
    for name in names:
        tensor = getattr(gaussians, name)
        if isinstance(tensor, torch.Tensor):
            tensor.requires_grad_(False)

    bad = [name for name in names if getattr(gaussians, name).requires_grad]
    if bad:
        raise RuntimeError(f"Baseline Gaussian freeze failed: {bad}")


def load_baseline_and_install_stage2(dataset, hyper, args):
    subject = os.path.basename(os.path.normpath(dataset.source_path))

    if not args.baseline_canonical_dir:
        args.baseline_canonical_dir = os.path.join(
            "stage1_canonical",
            subject,
            "baseline",
            "point_cloud",
            "coarse_iteration_7500",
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

    baseline_dir, baseline_ply, baseline_deformation = resolve_baseline_dir(
        args.baseline_canonical_dir
    )

    canonical_paths = {}
    resolved_iterations = {}
    for modality, k in MODALITY_K.items():
        paths, resolved_iter = resolve_stage1_ply_paths(
            args.stage1_root,
            modality,
            k,
            iteration=args.stage1_iteration,
        )
        canonical_paths[modality] = paths
        resolved_iterations[modality] = resolved_iter

    semantic_root, semantic_paths = resolve_semantic_paths(
        args.semantic_mask_root,
        baseline_ply,
        canonical_paths,
    )

    # Scene supplies the exact training cameras, camera extent, and dataset AABB.
    # We then replace its temporary Gaussian cloud with the frozen baseline G_base.
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    scene = Scene(dataset, gaussians, load_coarse=None)

    print("[Stage2] loading baseline G_base:", baseline_ply)
    gaussians.load_ply(baseline_ply)
    gaussians.max_radii2D = torch.zeros(
        gaussians.get_xyz.shape[0], device="cuda"
    )
    gaussians._deformation_table = torch.ones(
        gaussians.get_xyz.shape[0], dtype=torch.bool, device="cuda"
    )
    gaussians._deformation_accum = torch.zeros(
        (gaussians.get_xyz.shape[0], 3), device="cuda"
    )

    # Load the already-trained Stage1-A baseline deformation only to obtain T_base.
    baseline_net = gaussians._deformation
    state = torch.load(baseline_deformation, map_location="cuda")
    incompatible = baseline_net.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Baseline deformation strict load failed: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    baseline_net.to("cuda")

    frozen_tri_plane = baseline_net.deformation_net.tri_plane
    frozen_tri_plane.requires_grad_(False)
    frozen_tri_plane.eval()

    # Scene already called set_aabb(xyz_max, xyz_min) on the baseline tri-plane.
    # Read it directly from the actual HexPlaneField; the original Deformation.get_aabb
    # property references self.grid even though the field lives at tri_plane.grid.
    xyz_min, xyz_max = read_grid_aabb(frozen_tri_plane.grid)

    print("[Stage2] global AABB max:", xyz_max.detach().cpu().numpy())
    print("[Stage2] global AABB min:", xyz_min.detach().cpu().numpy())
    print("[Stage2] building frozen raw canonical memories...")

    stage2_net = deform_network_stage2_multicanonical(
        hyper,
        frozen_tri_plane=frozen_tri_plane,
        canonical_paths=canonical_paths,
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        q_chunk_size=args.q_chunk_size,
        cluster_embed_dim=args.cluster_embed_dim,
        checkpoint_attention=not args.no_checkpoint_attention,
        semantic_paths=semantic_paths,
    ).to("cuda")

    # Reuse trained baseline condition encoders and deformation heads.
    stage2_net.deformation_net.initialize_from_baseline(baseline_net)

    # Explicitly replace the original baseline dynamic deformation network.
    gaussians._deformation = stage2_net
    del baseline_net

    freeze_base_gaussians(gaussians)

    # Strong audits for the intended Stage2 V1 freeze policy.
    if any(p.requires_grad for p in stage2_net.deformation_net.tri_plane.parameters()):
        raise RuntimeError("T_base still has trainable parameters")

    trainable = [p for p in stage2_net.parameters() if p.requires_grad]
    frozen = [p for p in stage2_net.parameters() if not p.requires_grad]
    print("[Stage2] G_base points:", gaussians.get_xyz.shape[0])
    print("[Stage2] bank summary:", json.dumps(stage2_net.deformation_net.bank_summary(), indent=2))
    print("[Stage2] trainable params:", sum(p.numel() for p in trainable))
    print("[Stage2] frozen module params:", sum(p.numel() for p in frozen))
    print("[Stage2] Stage1 iterations:", resolved_iterations)

    return (
        gaussians,
        scene,
        baseline_dir,
        canonical_paths,
        resolved_iterations,
        semantic_root,
    )


def compute_stage2_loss(output, opt):
    image = output["rendered_image_tensor"]
    gt = output["gt_tensor"]

    Ll1 = l1_loss(image, gt[:, :3, :, :])
    perceptual = VGG_LOSS(image, gt[:, :3, :, :])
    ssim_value = ssim(image, gt)
    loss = 0.8 * Ll1 + 0.01 * perceptual + 0.2 * (1.0 - ssim_value)

    lip_loss = None
    depth_loss = None
    if opt.lip_fine_tuning:
        lip_loss = 0.4 * l1_loss(
            output["rendered_lips_tensor"], output["gt_lips_tensor"]
        )
        loss = loss + lip_loss

    if opt.depth_fine_tuning:
        generated_mask = torch.sigmoid(output["depth_tensor"]) * 2 - 1
        depth_loss = 0.4 * l1_loss(output["gt_masks_tensor"], generated_mask)
        loss = loss + depth_loss

    metrics = {
        "l1": float(Ll1.detach().item()),
        "perceptual": float(perceptual.detach().item()),
        "ssim": float(ssim_value.detach().item()),
        "psnr": float(psnr(image, gt).mean().double().detach().item()),
        "lip": None if lip_loss is None else float(lip_loss.detach().item()),
        "depth": None if depth_loss is None else float(depth_loss.detach().item()),
    }
    return loss, metrics


def save_stage2(
    model_path,
    iteration,
    gaussians,
    optimizer,
    output,
    viewpoint_cams,
):
    out_dir = os.path.join(model_path, "point_cloud", f"iteration_{iteration}")
    os.makedirs(out_dir, exist_ok=True)

    gaussians.save_ply(os.path.join(out_dir, "point_cloud.ply"))
    torch.save(
        gaussians._deformation.state_dict(),
        os.path.join(out_dir, "deformation.pth"),
    )

    if output is not None and viewpoint_cams:
        gt = output["gt_tensor"][:1].detach().cpu()
        render = output["rendered_image_tensor"][:1].detach().cpu()
        uid = int(viewpoint_cams[0].uid)
        save_image(torch.cat([gt, render], dim=0), os.path.join(out_dir, f"{uid}.png"))

    checkpoint_path = os.path.join(model_path, f"chkpnt{iteration}.pth")
    torch.save(
        {
            "iteration": int(iteration),
            "deformation": gaussians._deformation.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        checkpoint_path,
    )
    print(f"\n[Stage2][ITER {iteration}] saved {out_dir}")


def make_loader(train_cams, opt, batch_size, num_workers):
    if opt.custom_sampler is not None:
        sampler = FineSampler(train_cams)
        loader = DataLoader(
            train_cams,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=list,
            drop_last=True,
        )
    else:
        loader = DataLoader(
            train_cams,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=list,
            drop_last=True,
        )
    return loader


def train_stage2(dataset, hyper, opt, pipe, args):
    if set(opt.canonical_tri_plane_factor_list) != {"opacity", "shs"}:
        raise RuntimeError(
            'Stage2 V1 expects canonical_tri_plane_factor_list=["opacity","shs"]'
        )
    if int(hyper.d_model) != 64 or int(hyper.n_head) != 2:
        raise RuntimeError(
            f"Stage2 V1 currently fixed to baseline d_model=64,n_head=2; "
            f"got {hyper.d_model},{hyper.n_head}"
        )

    os.makedirs(args.model_path, exist_ok=True)

    (
        gaussians,
        scene,
        baseline_dir,
        canonical_paths,
        resolved_iterations,
        semantic_root,
    ) = load_baseline_and_install_stage2(dataset, hyper, args)
    stage2_net = gaussians._deformation
    stage2_net.train()

    trainable = [p for p in stage2_net.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No Stage2 trainable parameters")

    base_lr = opt.deformation_lr_init * gaussians.spatial_lr_scale
    optimizer = torch.optim.Adam(trainable, lr=base_lr, eps=1e-15)
    lr_schedule = get_expon_lr_func(
        lr_init=opt.deformation_lr_init * gaussians.spatial_lr_scale,
        lr_final=opt.deformation_lr_final * gaussians.spatial_lr_scale,
        lr_delay_mult=opt.position_lr_delay_mult,
        max_steps=opt.position_lr_max_steps,
    )

    start_iter = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cuda")
        stage2_net.load_state_dict(checkpoint["deformation"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iter = int(checkpoint["iteration"])
        print(f"[Stage2] resumed from iteration {start_iter}: {args.resume}")

    final_iter = int(args.stage2_iterations if args.stage2_iterations > 0 else opt.iterations)
    batch_size = int(args.stage2_batch_size)
    if batch_size <= 0:
        raise ValueError("stage2_batch_size must be > 0")

    train_cams = scene.getTrainCameras()
    loader = make_loader(train_cams, opt, batch_size, args.num_workers)
    loader_iter = iter(loader)

    metadata = {
        "protocol": "stage2_v2_semantic_multicanonical_point_memory",
        "script_version": SCRIPT_VERSION,
        "baseline_canonical_dir": os.path.abspath(baseline_dir),
        "semantic_mask_root": os.path.abspath(semantic_root),
        "stage1_root": os.path.abspath(args.stage1_root),
        "stage1_iterations": resolved_iterations,
        "canonical_paths": canonical_paths,
        "bank_summary": stage2_net.deformation_net.bank_summary(),
        "q_chunk_size": int(args.q_chunk_size),
        "checkpoint_attention": bool(not args.no_checkpoint_attention),
        "cluster_embed_dim": int(args.cluster_embed_dim),
        "batch_size": batch_size,
        "d_model": int(hyper.d_model),
        "n_head": int(hyper.n_head),
        "n_layer": int(hyper.n_layer),
        "ffn_hidden": int(hyper.ffn_hidden),
        "drop_prob": float(hyper.drop_prob),
        "freeze": {
            "G_base": True,
            "T_base": True,
            "Stage1_canonicals": True,
        },
        "query": {
            "lip": "F_base[lip_indices] + current audio",
            "eye": "F_base[eye_indices] + current AU45",
            "view": "F_base[all points] + current camera",
        },
        "key": "[F_kj(64), xyz_norm(3), cluster_emb(16)] -> KeyEnc -> 64 -> W_K",
        "value": "[F_kj(64), xyz_norm(3), _scaling(3), rot6d(6)] -> StateEnc -> 64 -> W_V",
        "memory_scope": {
            "lip": "lip semantic points only",
            "eye": "eye semantic points only",
            "view": "all canonical points",
        },
        "fusion": "scatter semantic Lip/Eye to full N; concat(H_lip,H_eye,H_view): 192 -> 128 -> 64",
    }
    with open(os.path.join(args.model_path, "stage2_config.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))

    print("=" * 80)
    print("STAGE2 V2 SEMANTIC MULTI-CANONICAL POINT MEMORY")
    print("script_version     :", SCRIPT_VERSION)
    print("output             :", args.model_path)
    print("iterations         :", final_iter)
    print("batch_size         :", batch_size, "(config batch_size=", opt.batch_size, "is overridden)")
    print("q_chunk_size       :", args.q_chunk_size)
    print("checkpoint attention:", not args.no_checkpoint_attention)
    print("G_base             : FROZEN")
    print("T_base             : FROZEN")
    print("Stage1 banks       : FROZEN raw memory")
    print("semantic masks     :", semantic_root)
    print("Lip Q/K/V          : LIP POINTS ONLY")
    print("Eye Q/K/V          : EYE POINTS ONLY")
    print("View Q/K/V         : FULL POINTS")
    print("densify/prune      : DISABLED")
    print("=" * 80)

    ema_loss = 0.0
    progress = tqdm(range(start_iter + 1, final_iter + 1), desc="Stage2-Semantic-V2")

    last_output = None
    last_cams = None
    for iteration in progress:
        lr = lr_schedule(iteration)
        for group in optimizer.param_groups:
            group["lr"] = lr

        try:
            viewpoint_cams = next(loader_iter)
        except StopIteration:
            loader = make_loader(train_cams, opt, batch_size, args.num_workers)
            loader_iter = iter(loader)
            viewpoint_cams = next(loader_iter)

        optimizer.zero_grad(set_to_none=True)

        output = render_from_batch(
            viewpoint_cams,
            gaussians,
            pipe,
            random_color=False,
            stage="fine",
            batch_size=batch_size,
            canonical_tri_plane_factor_list=opt.canonical_tri_plane_factor_list,
            iteration=iteration,
        )

        loss, metrics = compute_stage2_loss(output, opt)
        if torch.isnan(loss).any():
            raise RuntimeError(f"NaN loss at Stage2 iteration {iteration}")

        loss.backward()
        optimizer.step()

        # Freeze audit: these tensors must never acquire gradients.
        base_attrs = [
            gaussians._xyz,
            gaussians._features_dc,
            gaussians._features_rest,
            gaussians._opacity,
            gaussians._scaling,
            gaussians._rotation,
        ]
        if any(x.grad is not None for x in base_attrs):
            raise RuntimeError("Frozen G_base unexpectedly received gradients")
        if any(
            p.grad is not None
            for p in stage2_net.deformation_net.tri_plane.parameters()
        ):
            raise RuntimeError("Frozen T_base unexpectedly received gradients")

        ema_loss = 0.4 * float(loss.detach().item()) + 0.6 * ema_loss
        progress.set_postfix(
            loss=f"{ema_loss:.6f}",
            psnr=f"{metrics['psnr']:.2f}",
            lr=f"{lr:.2e}",
        )

        last_output = output
        last_cams = viewpoint_cams
        if (
            iteration == 1
            or iteration == final_iter
            or (args.save_every > 0 and iteration % args.save_every == 0)
        ):
            save_stage2(
                args.model_path,
                iteration,
                gaussians,
                optimizer,
                output,
                viewpoint_cams,
            )

    print("\nStage2 semantic V2 training complete.")
    print("Output:", args.model_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="GaussianTalker4 Stage2 semantic V2 multi-canonical retrieval")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument(
        "--semantic_mask_root",
        type=str,
        default="",
        help="Root containing baseline/lip/eye semantic indices from Stage2 preprocessing.",
    )
    parser.add_argument(
        "--stage1_iteration",
        type=int,
        default=-1,
        help="Common coarse_iteration for each modality; -1 resolves the latest common iteration.",
    )
    parser.add_argument("--q_chunk_size", type=int, default=1024)
    parser.add_argument("--cluster_embed_dim", type=int, default=16)
    parser.add_argument("--stage2_batch_size", type=int, default=1)
    parser.add_argument("--stage2_iterations", type=int, default=-1)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--no_checkpoint_attention", action="store_true")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6016)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--expname", type=str, default="obama_stage2_semantic_v2")
    parser.add_argument("--configs", type=str, default="")

    args = parser.parse_args(sys.argv[1:])
    setup_seed(args.seed)

    if args.configs:
        import mmcv
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    if not args.model_path:
        args.model_path = os.path.join("./output", args.expname)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    network_gui.init(args.ip, args.port)

    train_stage2(
        lp.extract(args),
        hp.extract(args),
        op.extract(args),
        pp.extract(args),
        args,
    )
