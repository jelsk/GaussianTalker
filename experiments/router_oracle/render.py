#!/usr/bin/env python3
"""
GaussianTalker4 dedicated renderer:
MatrixQ + LipOpen + Oracle Top-1 GeoLip K7 routing.

Training checkpoint:
    output/obama_stage2_router_oracle_v1/
        point_cloud/iteration_10000/deformation.pth

Routing:
    camera.uid
      -> cluster_outputs/.../frame_ids.npy + labels.npy
      -> GT Ck
      -> ONLY the individual Lip K/V points belonging to Ck
      -> existing MatrixQ attention / ResFix / Fusion / shared deformation

No cluster averaging.
No router MLP.
No router CE.
No LipHead.

Expected trainable architecture count: 543680.
"""

import os
import subprocess
from argparse import ArgumentParser

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import (
    ModelParams,
    PipelineParams,
    OptimizationParams,
    ModelHiddenParams,
    get_combined_args,
)
from gaussian_renderer import render_from_batch
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams

# Reuse the exact Oracle training helpers that already passed the smoke test.
import experiments.router_oracle.train as oracle_train

# This is the original MatrixQ+LipOpen module object. We patch only its imported
# Stage2 scene symbols to Oracle-v1 before constructing the model.
stage2_train = oracle_train.base


SCRIPT_TAG = "MATRIXQ_LIPOPEN_ORACLE_TOP1_RENDER"
EXPECTED_TRAINABLE_PARAMS = 543680

EXPECTED_LIP_POINTS = {
    0: 2655,
    1: 2372,
    2: 2834,
    3: 3921,
    4: 2664,
    5: 3585,
    6: 3267,
}


def _resolve_stage2_deformation(model_path: str, iteration: int) -> str:
    path = os.path.join(
        model_path,
        "point_cloud",
        f"iteration_{iteration}",
        "deformation.pth",
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "Stage2 deformation checkpoint not found:\n"
            f"  {path}\n"
            "Expected the checkpoint saved by experiments/router_oracle/train.py."
        )
    return path


def _strict_load_stage2(gaussians, model_path: str, iteration: int):
    path = _resolve_stage2_deformation(model_path, iteration)

    print(f"[{SCRIPT_TAG}] loading trained Stage2 deformation:")
    print(" ", path)

    state = torch.load(path, map_location="cuda")
    if isinstance(state, dict) and "deformation" in state:
        state = state["deformation"]

    incompatible = gaussians._deformation.load_state_dict(
        state,
        strict=True,
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Strict Stage2 load unexpectedly returned incompatible keys: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    gaussians._deformation.to("cuda")
    gaussians._deformation.eval()

    trainable_count = sum(
        p.numel()
        for p in gaussians._deformation.parameters()
        if p.requires_grad
    )

    print(f"[{SCRIPT_TAG}] strict checkpoint load: PASS")
    print(
        f"[{SCRIPT_TAG}] G_base points:",
        int(gaussians.get_xyz.shape[0]),
    )
    print(
        f"[{SCRIPT_TAG}] trainable-param architecture count:",
        trainable_count,
    )

    if trainable_count != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Wrong architecture installed: trainable params={trainable_count}, "
            f"expected={EXPECTED_TRAINABLE_PARAMS}"
        )

    impl = gaussians._deformation.deformation_net
    if not hasattr(impl, "forced_lip_cluster"):
        raise RuntimeError(
            "Wrong deformation architecture: "
            "missing deformation_net.forced_lip_cluster"
        )
    if not hasattr(impl.lip_branch, "forward_oracle_top1"):
        raise RuntimeError(
            "Wrong Lip branch architecture: "
            "missing forward_oracle_top1"
        )


def _save_batch(tensor, out_dir: str, start_index: int):
    tensor = tensor.detach().cpu()

    for b in range(tensor.shape[0]):
        img = tensor[b]
        if img.shape[0] > 3:
            img = img[:3]

        save_image(
            img,
            os.path.join(
                out_dir,
                f"{start_index + b:05d}.png",
            ),
        )


def _make_video(
    image_dir: str,
    out_path: str,
    fps: int,
    audio_path: str = "",
):
    pattern = os.path.join(image_dir, "%05d.png")

    cmd = [
        "ffmpeg",
        "-loglevel",
        "warning",
        "-y",
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        pattern,
    ]

    if audio_path and os.path.isfile(audio_path):
        cmd += ["-i", audio_path]

    cmd += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    ]

    if audio_path and os.path.isfile(audio_path):
        cmd += [
            "-c:a",
            "aac",
            "-shortest",
        ]

    cmd += [out_path]

    print(f"[{SCRIPT_TAG}] ffmpeg -> {out_path}")
    subprocess.run(cmd, check=True)


@torch.no_grad()
def render_split(
    scene,
    gaussians,
    pipeline,
    opt,
    model_path,
    iteration,
    split,
    batch_size,
    num_workers,
    fps,
    source_path,
    oracle_assignments,
):
    # Oracle routing is frame-specific and different Ck have different point
    # counts, so keep this renderer deliberately at B=1.
    if int(batch_size) != 1:
        raise RuntimeError(
            "Oracle Top-1 renderer requires --batch 1; "
            f"got {batch_size}"
        )

    if split == "test":
        cameras = scene.getTestCameras()
        audio_path = os.path.join(
            source_path,
            "aud_novel.wav",
        )
    elif split == "train":
        cameras = scene.getTrainCameras()
        audio_path = os.path.join(
            source_path,
            "aud_train.wav",
        )
    else:
        raise ValueError(
            f"Unsupported split: {split}"
        )

    root = os.path.join(
        model_path,
        split,
        f"ours_{iteration}",
    )
    render_dir = os.path.join(root, "renders")
    gt_dir = os.path.join(root, "gt")

    os.makedirs(render_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    loader = DataLoader(
        cameras,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list,
    )

    total_frames = len(cameras)

    print("=" * 88)
    print(f"[{SCRIPT_TAG}] split       : {split}")
    print(f"[{SCRIPT_TAG}] frames      : {total_frames}")
    print(f"[{SCRIPT_TAG}] batch       : 1")
    print(f"[{SCRIPT_TAG}] output      : {root}")
    print(f"[{SCRIPT_TAG}] routing     : GT GeoLip K7 Top-1")
    print(f"[{SCRIPT_TAG}] averaging   : NONE")
    print("=" * 88)

    frame_index = 0
    total_inference_time = 0.0
    seen_clusters = set()

    impl = gaussians._deformation.deformation_net

    for viewpoint_cams in tqdm(
        loader,
        desc=f"Rendering {split}",
    ):
        if len(viewpoint_cams) != 1:
            raise RuntimeError(
                f"Expected one camera, got {len(viewpoint_cams)}"
            )

        uid = int(viewpoint_cams[0].uid)

        if uid not in oracle_assignments:
            raise RuntimeError(
                f"No GeoLip K7 Oracle label for camera uid={uid}. "
                "Oracle rendering requires a GT cluster label for every "
                "rendered frame."
            )

        cid = int(oracle_assignments[uid])

        # This is the only Oracle-specific runtime state.
        impl.forced_lip_cluster = cid

        output = render_from_batch(
            viewpoint_cams,
            gaussians,
            pipeline,
            random_color=False,
            stage="fine",
            batch_size=1,
            visualize_attention=False,
            only_infer=True,
            canonical_tri_plane_factor_list=(
                opt.canonical_tri_plane_factor_list
            ),
            iteration=iteration,
        )

        routed_cid = int(
            getattr(
                impl.lip_branch,
                "last_routed_cluster",
                -1,
            )
        )
        routed_points = int(
            getattr(
                impl.lip_branch,
                "last_routed_point_count",
                -1,
            )
        )

        if routed_cid != cid:
            raise RuntimeError(
                f"Oracle routing mismatch at uid={uid}: "
                f"requested C{cid}, used C{routed_cid}"
            )

        expected_points = EXPECTED_LIP_POINTS[cid]
        if routed_points != expected_points:
            raise RuntimeError(
                f"Oracle C{cid} point count mismatch at uid={uid}: "
                f"{routed_points} != {expected_points}"
            )

        if frame_index < 10 or frame_index % 500 == 0:
            print(
                f"[{SCRIPT_TAG}] frame={frame_index:05d} "
                f"uid={uid} C{cid} points={routed_points}"
            )

        seen_clusters.add(cid)

        rendered = output["rendered_image_tensor"]
        gt = output["gt_tensor"]

        _save_batch(
            rendered,
            render_dir,
            frame_index,
        )
        _save_batch(
            gt,
            gt_dir,
            frame_index,
        )

        frame_index += rendered.shape[0]
        total_inference_time += float(
            output.get("inference_time", 0.0)
        )

    if frame_index != total_frames:
        raise RuntimeError(
            f"Rendered frame count mismatch: "
            f"got {frame_index}, expected {total_frames}"
        )

    if total_inference_time > 0:
        print(
            f"[{SCRIPT_TAG}] renderer FPS:",
            frame_index / total_inference_time,
        )

    model_name = os.path.basename(
        os.path.normpath(model_path)
    )

    renders_mov = os.path.join(
        render_dir,
        f"{model_name}_{split}_{iteration}iter_renders.mov",
    )
    gt_mov = os.path.join(
        gt_dir,
        f"{model_name}_{split}_{iteration}iter_gt.mov",
    )

    _make_video(
        render_dir,
        renders_mov,
        fps=fps,
        audio_path=audio_path,
    )
    _make_video(
        gt_dir,
        gt_mov,
        fps=fps,
        audio_path=audio_path,
    )

    print("=" * 88)
    print(f"[{SCRIPT_TAG}] DONE")
    print(f"[{SCRIPT_TAG}] seen clusters:", sorted(seen_clusters))
    print(" renders:", renders_mov)
    print(" gt     :", gt_mov)
    print("=" * 88)


def render_stage2(
    dataset,
    hyper,
    opt,
    pipeline,
    args,
):
    # The training wrapper already has the safe scene-symbol replacement logic
    # that passed Oracle training smoke. Apply it BEFORE model construction.
    oracle_train.install_oracle_scene_into_base()

    oracle_assignments = oracle_train.load_oracle_assignments(
        args.oracle_cluster_dir
    )

    (
        gaussians,
        scene,
        baseline_dir,
        canonical_paths,
        resolved_iterations,
        semantic_root,
    ) = stage2_train.load_baseline_and_install_stage2(
        dataset,
        hyper,
        args,
    )

    _strict_load_stage2(
        gaussians,
        dataset.model_path,
        args.iteration,
    )

    print(f"[{SCRIPT_TAG}] baseline:", baseline_dir)
    print(f"[{SCRIPT_TAG}] semantic:", semantic_root)
    print(
        f"[{SCRIPT_TAG}] Stage1 iters:",
        resolved_iterations,
    )

    render_split(
        scene=scene,
        gaussians=gaussians,
        pipeline=pipeline,
        opt=opt,
        model_path=dataset.model_path,
        iteration=args.iteration,
        split=args.split,
        batch_size=args.batch,
        num_workers=args.num_workers,
        fps=args.fps,
        source_path=dataset.source_path,
        oracle_assignments=oracle_assignments,
    )


if __name__ == "__main__":
    parser = ArgumentParser(
        description=(
            "GaussianTalker4 dedicated renderer: "
            f"{SCRIPT_TAG}"
        )
    )

    lp = ModelParams(
        parser,
        sentinel=True,
    )
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument(
        "--baseline_canonical_dir",
        type=str,
        default="",
    )
    parser.add_argument(
        "--stage1_root",
        type=str,
        default="",
    )
    parser.add_argument(
        "--semantic_mask_root",
        type=str,
        default="",
    )
    parser.add_argument(
        "--stage1_iteration",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--global_q_chunk_size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--view_q_chunk_size",
        type=int,
        default=8192,
    )
    parser.add_argument(
        "--knn_k",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--knn_build_chunk",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--no_checkpoint_attention",
        action="store_true",
    )

    parser.add_argument(
        "--oracle_cluster_dir",
        type=str,
        default=(
            "cluster_outputs/obama/"
            "geolip_cluster_k7/train"
        ),
        help=(
            "Directory containing frame_ids.npy and labels.npy "
            "used for GT Top-1 Oracle routing."
        ),
    )

    parser.add_argument(
        "--iteration",
        type=int,
        default=10000,
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--split",
        choices=["test", "train"],
        default="test",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default="",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = get_combined_args(parser)

    if args.configs:
        import mmcv

        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(
            args,
            config,
        )

    if not args.model_path:
        raise RuntimeError(
            "--model_path / -m is required"
        )
    if not args.source_path:
        raise RuntimeError(
            "--source_path / -s is required"
        )
    if int(args.batch) != 1:
        raise RuntimeError(
            "Oracle Top-1 renderer requires --batch 1"
        )

    safe_state(args.quiet)
    args.only_infer = True

    print("=" * 88)
    print(
        f"DEDICATED STAGE2 RENDERER: "
        f"{SCRIPT_TAG}"
    )
    print(
        "base train module :",
        stage2_train.__name__,
    )
    print(
        "oracle helper     :",
        oracle_train.__name__,
    )
    print(
        "model path        :",
        args.model_path,
    )
    print(
        "iteration         :",
        args.iteration,
    )
    print(
        "oracle cluster dir:",
        args.oracle_cluster_dir,
    )
    print("=" * 88)

    render_stage2(
        lp.extract(args),
        hp.extract(args),
        op.extract(args),
        pp.extract(args),
        args,
    )
