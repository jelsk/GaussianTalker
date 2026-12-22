#!/usr/bin/env python3
"""
Render GaussianTalker4 Stage2 Semantic KNN-V3 checkpoints.

This renderer is required because baseline render.py constructs the baseline
deformation module before loading deformation.pth. The semantic Stage2
checkpoint instead needs the semantic multi-canonical module installed first.

Runtime structure:
  Lip  : baseline lip Q -> Lip-canonical lip K/V
  Eye  : baseline eye Q -> Eye-canonical eye K/V
  View : full baseline Q -> full View-canonical K/V
"""

import concurrent.futures
import json
import os
from argparse import ArgumentParser
from os import makedirs

import cv2
import imageio
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

from arguments import (
    ModelParams,
    PipelineParams,
    ModelHiddenParams,
    get_combined_args,
)
from gaussian_renderer import render_from_batch
from scene import Scene, GaussianModel
from archive.knn.deformation_stage2_semantic_knn_v3 import (
    SCRIPT_VERSION,
    MODALITY_K,
    deform_network_stage2_semantic_knn_v3,
    resolve_stage1_ply_paths,
)
from utils.general_utils import safe_state


def resolve_baseline_dir(path):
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

    for p in (result["baseline_lip"], result["baseline_eye"]):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    baseline_meta = os.path.join(
        semantic_root, "baseline", "semantic_gaussian_indices.json"
    )
    if os.path.isfile(baseline_meta):
        with open(baseline_meta, "r") as f:
            meta = json.load(f)
        recorded = os.path.abspath(meta.get("ply", ""))
        if recorded and recorded != os.path.abspath(baseline_ply):
            raise RuntimeError(
                "Baseline semantic mask PLY mismatch:\n"
                f"  mask: {recorded}\n"
                f"  expected: {os.path.abspath(baseline_ply)}"
            )

    for modality in ("lip", "eye"):
        idx_name = f"{modality}_indices.npy"
        for k, ply_path in enumerate(canonical_paths[modality]):
            d = os.path.join(semantic_root, modality, f"cluster_{k:02d}")
            idx_path = os.path.join(d, idx_name)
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
                        f"  mask: {recorded}\n"
                        f"  expected: {os.path.abspath(ply_path)}"
                    )
            result[modality].append(idx_path)

    return semantic_root, result


def read_grid_aabb(grid):
    aabb = getattr(grid, "get_aabb", None)
    if callable(aabb):
        aabb = aabb()
    if aabb is None:
        raise RuntimeError("HexPlaneField does not expose get_aabb")

    if isinstance(aabb, (tuple, list)):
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

    xyz_min = torch.minimum(aabb[0], aabb[1])
    xyz_max = torch.maximum(aabb[0], aabb[1])
    return xyz_min, xyz_max


def multithread_write(image_list, path):
    makedirs(path, exist_ok=True)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=None)

    def write_image(image, count):
        try:
            torchvision.utils.save_image(
                image,
                os.path.join(path, f"{count:05d}.png"),
            )
            return True
        except Exception:
            return False

    tasks = [executor.submit(write_image, image, i) for i, image in enumerate(image_list)]
    executor.shutdown()
    for i, task in enumerate(tasks):
        if not task.result():
            torchvision.utils.save_image(
                image_list[i],
                os.path.join(path, f"{i:05d}.png"),
            )


def tensor_to_image(tensor):
    arr = tensor.detach().cpu().numpy()
    arr = (255.0 * arr).clip(0, 255).astype(np.uint8)
    if arr.ndim == 4:
        arr = arr.transpose(0, 2, 3, 1)
    elif arr.ndim == 3:
        arr = arr.transpose(1, 2, 0)
    return arr


def write_frames_to_video(frames, path, fps=25):
    imageio.mimwrite(
        f"{path}.mp4",
        frames,
        fps=fps,
        quality=8,
        output_params=["-vf", f"fps={fps}"],
        macro_block_size=None,
    )


def load_semantic_stage2(dataset, hyper, args, scene, gaussians):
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
            "stage1_canonical", subject, "frozen_geometry"
        )
    if not args.semantic_mask_root:
        args.semantic_mask_root = os.path.join(
            args.stage1_root, "stage2_semantic_masks"
        )

    baseline_dir, baseline_ply, baseline_deform = resolve_baseline_dir(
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

    # Build T_base from the baseline Stage1 deformation.
    baseline_state = torch.load(baseline_deform, map_location="cuda")
    incompatible = gaussians._deformation.load_state_dict(
        baseline_state, strict=True
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Baseline deformation load failed: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    gaussians._deformation.to("cuda")

    frozen_tri_plane = gaussians._deformation.deformation_net.tri_plane
    frozen_tri_plane.requires_grad_(False)
    frozen_tri_plane.eval()

    xyz_min, xyz_max = read_grid_aabb(frozen_tri_plane.grid)

    stage2_net = deform_network_stage2_semantic_knn_v3(
        hyper,
        frozen_tri_plane=frozen_tri_plane,
        canonical_paths=canonical_paths,
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        q_chunk_size=args.q_chunk_size,
        cluster_embed_dim=args.cluster_embed_dim,
        knn_k=args.knn_k,
        knn_build_chunk=args.knn_build_chunk,
        checkpoint_attention=False,
        semantic_paths=semantic_paths,
    ).to("cuda")

    ckpt_dir = os.path.join(
        dataset.model_path,
        "point_cloud",
        f"iteration_{args.iteration}",
    )
    final_ply = os.path.join(ckpt_dir, "point_cloud.ply")
    final_deform = os.path.join(ckpt_dir, "deformation.pth")
    if not os.path.isfile(final_ply):
        raise FileNotFoundError(final_ply)
    if not os.path.isfile(final_deform):
        raise FileNotFoundError(final_deform)

    # G_base is frozen during Stage2, but load the final saved PLY explicitly.
    gaussians.load_ply(final_ply)

    final_state = torch.load(final_deform, map_location="cuda")
    incompatible = stage2_net.load_state_dict(final_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Stage2 semantic KNN-V3 deformation strict load failed: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    # KNN tables are intentionally not checkpointed because G_base and all
    # Stage1 canonical geometry are frozen. Rebuild them once for rendering.
    stage2_net.deformation_net.prepare_knn(
        gaussians.get_xyz.detach(),
        force=True,
    )

    gaussians._deformation = stage2_net
    gaussians._deformation.eval()

    n = gaussians.get_xyz.shape[0]
    gaussians.max_radii2D = torch.zeros(n, device="cuda")
    gaussians._deformation_table = torch.ones(
        n, dtype=torch.bool, device="cuda"
    )
    gaussians._deformation_accum = torch.zeros((n, 3), device="cuda")

    scene.loaded_iter = int(args.iteration)

    print("=" * 80)
    print("STAGE2 SEMANTIC KNN-V3 RENDERER")
    print("script_version    :", SCRIPT_VERSION)
    print("checkpoint        :", ckpt_dir)
    print("G_base points     :", n)
    print("Stage1 iterations :", resolved_iterations)
    print("semantic masks    :", semantic_root)
    print("q_chunk_size      :", args.q_chunk_size)
    print("knn_k             :", args.knn_k)
    print("query alphas      :", stage2_net.deformation_net.query_alpha_values())
    print("bank summary      :")
    print(json.dumps(stage2_net.deformation_net.bank_summary(), indent=2))
    print("=" * 80)


@torch.no_grad()
def render_set(
    model_path,
    name,
    iteration,
    viewpoint_stack,
    gaussians,
    pipeline,
    audio_path,
    batch_size,
    num_workers,
):
    render_path = os.path.join(
        model_path, name, f"ours_{iteration}", "renders"
    )
    gt_path = os.path.join(
        model_path, name, f"ours_{iteration}", "gt"
    )
    makedirs(render_path, exist_ok=True)
    if name != "custom":
        makedirs(gt_path, exist_ok=True)

    loader = DataLoader(
        viewpoint_stack,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list,
    )

    process_until = (
        min(1000, len(viewpoint_stack.dataset))
        if name == "train"
        else len(viewpoint_stack.dataset)
    )

    images = []
    gts = []
    total_time = 0.0
    rendered = 0

    for viewpoint_cams in tqdm(loader, desc=f"Rendering {name}"):
        if rendered >= process_until:
            break
        remaining = process_until - rendered
        if len(viewpoint_cams) > remaining:
            viewpoint_cams = viewpoint_cams[:remaining]

        output = render_from_batch(
            viewpoint_cams,
            gaussians,
            pipeline,
            random_color=False,
            stage="fine",
            batch_size=len(viewpoint_cams),
            visualize_attention=False,
            only_infer=True,
        )

        images.append(output["rendered_image_tensor"].detach().cpu())
        if name != "custom":
            gts.append(output["gt_tensor"].detach().cpu())

        total_time += float(output.get("inference_time", 0.0))
        rendered += len(viewpoint_cams)

    image_tensor = torch.cat(images, dim=0)[:process_until]
    multithread_write(image_tensor, render_path)

    if name != "custom":
        gt_tensor = torch.cat(gts, dim=0)[:process_until]
        multithread_write(gt_tensor, gt_path)

    print(f"[Render] {name} frames: {len(image_tensor)}")
    if total_time > 0:
        print(f"[Render] FPS: {len(image_tensor) / total_time:.3f}")

    write_frames_to_video(
        tensor_to_image(image_tensor),
        os.path.join(render_path, "renders"),
    )
    if name != "custom":
        write_frames_to_video(
            tensor_to_image(gt_tensor),
            os.path.join(gt_path, "gt"),
        )

    exp_name = os.path.basename(os.path.normpath(model_path))

    if name != "custom":
        gt_mov = os.path.join(
            gt_path,
            f"{exp_name}_{name}_{iteration}iter_gt.mov",
        )
        rc = os.system(
            f'ffmpeg -loglevel quiet -y '
            f'-i "{gt_path}/gt.mp4" -i "{audio_path}" '
            f'-c:v copy -c:a aac "{gt_mov}"'
        )
        if rc != 0:
            raise RuntimeError(f"ffmpeg GT mux failed: rc={rc}")
        os.remove(os.path.join(gt_path, "gt.mp4"))

    render_mov = os.path.join(
        render_path,
        f"{exp_name}_{name}_{iteration}iter_renders.mov",
    )
    rc = os.system(
        f'ffmpeg -loglevel quiet -y '
        f'-i "{render_path}/renders.mp4" -i "{audio_path}" '
        f'-c:v copy -c:a aac "{render_mov}"'
    )
    if rc != 0:
        raise RuntimeError(f"ffmpeg render mux failed: rc={rc}")
    os.remove(os.path.join(render_path, "renders.mp4"))

    print("[Render] render video:", render_mov)
    if name != "custom":
        print("[Render] GT video    :", gt_mov)


def render_sets(dataset, hyper, pipeline, args):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hyper)

        # Do not auto-load point_cloud/deformation with baseline Scene logic.
        scene = Scene(
            dataset,
            gaussians,
            load_iteration=None,
            shuffle=False,
            custom_aud=args.custom_aud,
        )

        load_semantic_stage2(
            dataset, hyper, args, scene, gaussians
        )

        gaussians.eval()

        data_dir = dataset.source_path

        if args.custom_aud:
            audio_path = os.path.join(data_dir, args.custom_wav)
            render_set(
                dataset.model_path,
                "custom",
                args.iteration,
                scene.getCustomCameras(),
                gaussians,
                pipeline,
                audio_path,
                args.batch,
                args.num_workers,
            )

        if not args.skip_train:
            render_set(
                dataset.model_path,
                "train",
                args.iteration,
                scene.getTrainCameras(),
                gaussians,
                pipeline,
                os.path.join(data_dir, "aud_train.wav"),
                args.batch,
                args.num_workers,
            )

        if not args.skip_test:
            render_set(
                dataset.model_path,
                "test",
                args.iteration,
                scene.getTestCameras(),
                gaussians,
                pipeline,
                os.path.join(data_dir, "aud_novel.wav"),
                args.batch,
                args.num_workers,
            )


if __name__ == "__main__":
    parser = ArgumentParser(
        description="GaussianTalker4 Stage2 semantic KNN-V3 renderer"
    )
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyper = ModelHiddenParams(parser)

    parser.add_argument("--iteration", type=int, default=10000)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--configs", type=str, default="")

    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument("--semantic_mask_root", type=str, default="")
    parser.add_argument("--stage1_iteration", type=int, default=7999)
    parser.add_argument("--q_chunk_size", type=int, default=8192)
    parser.add_argument("--cluster_embed_dim", type=int, default=16)
    parser.add_argument("--knn_k", type=int, default=8)
    parser.add_argument("--knn_build_chunk", type=int, default=1024)

    parser.add_argument("--custom_aud", type=str, default="")
    parser.add_argument("--custom_wav", type=str, default="")

    args = get_combined_args(parser)

    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        cfg = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, cfg)

    safe_state(args.quiet)
    args.only_infer = True

    print("Rendering", args.model_path)
    render_sets(
        model.extract(args),
        hyper.extract(args),
        pipeline.extract(args),
        args,
    )
