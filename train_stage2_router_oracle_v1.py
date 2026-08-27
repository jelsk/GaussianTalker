#!/usr/bin/env python3
"""
GaussianTalker4 Stage2 Oracle Top-1 diagnostic.

Base training implementation:
    train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen.py

Oracle architecture:
    scene/deformation_stage2_router_oracle_v1.py

Only experimental change:
    current frame uid -> GT GeoLip K7 label Ck
    -> Lip attention sees ONLY the individual K/V points in Ck.

Unchanged:
    MatrixQuery
    K = KeyEncoder([F, cluster_embedding])
    V = F
    ResFix
    Eye/View branches
    Lip+View / Eye+View fusion
    shared deformation heads
    MatrixQ+LipOpen losses
    optimizer/schedule/save logic

No router MLP.
No router CE.
No cluster averaging.
No LipHead.
No additional trainable parameters.
Expected trainable parameters: 543680.
"""

import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch

from arguments import (
    ModelParams,
    PipelineParams,
    OptimizationParams,
    ModelHiddenParams,
)

import train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen as base
import scene.deformation_stage2_geolip_k7_keyid_resfix_matrixq as original_scene
import scene.deformation_stage2_router_oracle_v1 as oracle_scene


EXPECTED_TRAINABLE = 543680
NUM_CLUSTERS = 7

# Obama GeoLip K7 semantic point counts. Used only as a runtime audit.
EXPECTED_LIP_POINTS = {
    0: 2655,
    1: 2372,
    2: 2834,
    3: 3921,
    4: 2664,
    5: 3585,
    6: 3267,
}


def load_oracle_assignments(cluster_dir: str):
    cluster_dir = os.path.abspath(os.path.expanduser(cluster_dir))
    frame_ids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")

    if not os.path.isfile(frame_ids_path):
        raise FileNotFoundError(frame_ids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    frame_ids = np.asarray(np.load(frame_ids_path), dtype=np.int64)
    labels = np.asarray(np.load(labels_path), dtype=np.int64)

    if frame_ids.ndim != 1 or labels.ndim != 1:
        raise RuntimeError(
            f"Expected 1-D frame_ids/labels, got "
            f"{frame_ids.shape}, {labels.shape}"
        )
    if len(frame_ids) != len(labels):
        raise RuntimeError(
            f"frame_ids/labels length mismatch: "
            f"{len(frame_ids)} vs {len(labels)}"
        )
    if len(frame_ids) == 0:
        raise RuntimeError("Empty Oracle assignment set")
    if len(np.unique(frame_ids)) != len(frame_ids):
        raise RuntimeError("Oracle frame_ids contain duplicates")

    unique = sorted(np.unique(labels).tolist())
    if unique != list(range(NUM_CLUSTERS)):
        raise RuntimeError(
            f"Expected GeoLip K7 labels 0..6, got {unique}"
        )

    mapping = {
        int(uid): int(cid)
        for uid, cid in zip(frame_ids.tolist(), labels.tolist())
    }
    counts = np.bincount(labels, minlength=NUM_CLUSTERS)

    print("=" * 88)
    print("[Oracle-v1] assignments loaded")
    print("[Oracle-v1] dir            :", cluster_dir)
    print("[Oracle-v1] frames         :", len(frame_ids))
    print("[Oracle-v1] cluster counts :", counts.tolist())
    print("[Oracle-v1] routing        : GT Top-1")
    print("[Oracle-v1] averaging      : NONE")
    print("[Oracle-v1] extra loss     : NONE")
    print("=" * 88)

    return mapping


def install_oracle_scene_into_base():
    """
    The original LipOpen trainer imports its Stage2 deformation class into
    module globals. Replace only symbols originating from the original
    MatrixQ scene module with same-named symbols from the Oracle scene.

    This lets us reuse base.train_stage2() completely unchanged.
    """
    replaced = []

    for name, value in list(vars(base).items()):
        module_name = getattr(value, "__module__", None)
        if module_name != original_scene.__name__:
            continue
        if not hasattr(oracle_scene, name):
            continue

        oracle_value = getattr(oracle_scene, name)
        setattr(base, name, oracle_value)
        replaced.append(name)

    # The main wrapper class is the important one. Its exact name can vary
    # slightly across generated experiments, so verify by capability rather
    # than hard-coding only one symbol name.
    candidate_classes = []
    for name, value in vars(base).items():
        if not isinstance(value, type):
            continue
        if getattr(value, "__module__", None) != oracle_scene.__name__:
            continue
        candidate_classes.append(name)

    if not replaced:
        raise RuntimeError(
            "No MatrixQ scene symbols were replaced in the base trainer. "
            "The current trainer import layout differs from the expected one."
        )

    print("=" * 88)
    print("[Oracle-v1] patched base trainer scene symbols:")
    for name in replaced:
        print("  -", name)
    print("[Oracle-v1] Oracle classes visible in base:", candidate_classes)
    print("=" * 88)


class OracleRenderRouter:
    """
    Wrap the exact render_from_batch function used by MatrixQ+LipOpen.

    The base training loop remains untouched. Immediately before each render,
    set the GT Ck on the installed Oracle deformation module.
    """

    def __init__(self, original_render, assignments):
        self.original_render = original_render
        self.assignments = assignments
        self.calls = 0
        self.seen_clusters = set()

    def __call__(self, viewpoint_cams, gaussians, *args, **kwargs):
        if len(viewpoint_cams) != 1:
            raise RuntimeError(
                "Oracle-v1 requires --stage2_batch_size 1; "
                f"got {len(viewpoint_cams)} cameras"
            )

        uid = int(viewpoint_cams[0].uid)
        if uid not in self.assignments:
            raise RuntimeError(
                f"No GeoLip K7 Oracle label for camera uid={uid}"
            )

        cid = int(self.assignments[uid])

        if not hasattr(gaussians, "_deformation"):
            raise RuntimeError("GaussianModel has no _deformation")
        impl = gaussians._deformation.deformation_net

        if not hasattr(impl, "forced_lip_cluster"):
            raise RuntimeError(
                "Installed Stage2 model is NOT Oracle-v1: "
                "missing deformation_net.forced_lip_cluster"
            )
        if not hasattr(impl.lip_branch, "forward_oracle_top1"):
            raise RuntimeError(
                "Installed Lip branch is NOT Oracle-v1: "
                "missing forward_oracle_top1"
            )

        impl.forced_lip_cluster = cid

        output = self.original_render(
            viewpoint_cams,
            gaussians,
            *args,
            **kwargs,
        )

        routed_cid = int(
            getattr(impl.lip_branch, "last_routed_cluster", -1)
        )
        routed_points = int(
            getattr(impl.lip_branch, "last_routed_point_count", -1)
        )

        if routed_cid != cid:
            raise RuntimeError(
                f"Oracle routing mismatch: requested C{cid}, "
                f"branch used C{routed_cid}"
            )

        # Audit known Obama point counts. Do not silently accept a wrong bank.
        expected_points = EXPECTED_LIP_POINTS.get(cid)
        if expected_points is not None and routed_points != expected_points:
            raise RuntimeError(
                f"Oracle C{cid} point-count mismatch: "
                f"{routed_points} != {expected_points}"
            )

        self.calls += 1
        self.seen_clusters.add(cid)

        if self.calls <= 10 or self.calls % 500 == 0:
            print(
                f"[Oracle-v1][RENDER {self.calls}] "
                f"uid={uid} C{cid} points={routed_points}"
            )

        return output


def install_oracle_render(assignments):
    if not hasattr(base, "render_from_batch"):
        raise RuntimeError(
            "Base MatrixQ+LipOpen trainer does not expose render_from_batch"
        )

    original_render = base.render_from_batch
    wrapper = OracleRenderRouter(original_render, assignments)
    base.render_from_batch = wrapper
    return wrapper


def build_parser():
    parser = ArgumentParser(
        description=(
            "GaussianTalker4 MatrixQ+LipOpen Oracle Top-1 "
            "GeoLip K7 routing diagnostic"
        )
    )

    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    # Exact Stage2 arguments used by the current MatrixQ+LipOpen trainer.
    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument(
        "--semantic_mask_root",
        type=str,
        default="",
        help=(
            "Root containing baseline/, eye/, and geolip_k7/ "
            "semantic indices."
        ),
    )
    parser.add_argument("--stage1_iteration", type=int, default=-1)
    parser.add_argument("--global_q_chunk_size", type=int, default=256)
    parser.add_argument("--view_q_chunk_size", type=int, default=8192)
    parser.add_argument("--knn_k", type=int, default=8)
    parser.add_argument("--knn_build_chunk", type=int, default=1024)
    parser.add_argument("--stage2_batch_size", type=int, default=1)
    parser.add_argument("--stage2_iterations", type=int, default=-1)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--no_checkpoint_attention", action="store_true")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6027)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--detect_anomaly",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--expname",
        type=str,
        default="obama_stage2_router_oracle_v1",
    )
    parser.add_argument("--configs", type=str, default="")

    # MatrixQ+LipOpen arguments.
    parser.add_argument(
        "--loss_preset",
        type=str,
        choices=["low", "mid", "high"],
        default="mid",
    )
    parser.add_argument(
        "--lip_l1_weight",
        type=float,
        default=-1.0,
    )
    parser.add_argument(
        "--lambda_open",
        type=float,
        default=-1.0,
    )
    parser.add_argument(
        "--open_ul_margin",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--open_3dmm_dir",
        type=str,
        default="data_utils/face_tracking/3DMM",
    )

    # Oracle-only data path.
    parser.add_argument(
        "--oracle_cluster_dir",
        type=str,
        default="cluster_outputs/obama/geolip_cluster_k7/train",
        help="Directory containing GeoLip K7 frame_ids.npy and labels.npy.",
    )

    return parser, lp, op, pp, hp


def main():
    parser, lp, op, pp, hp = build_parser()
    args = parser.parse_args(sys.argv[1:])

    if int(args.stage2_batch_size) != 1:
        raise RuntimeError(
            "Oracle-v1 is intentionally fixed to --stage2_batch_size 1"
        )

    base.setup_seed(args.seed)

    if args.configs:
        import mmcv
        config = mmcv.Config.fromfile(args.configs)
        args = base.merge_hparams(args, config)

    # Config merge can overwrite it, so assert again.
    if int(args.stage2_batch_size) != 1:
        raise RuntimeError(
            "Config merge changed stage2_batch_size; Oracle-v1 requires 1"
        )

    if not args.model_path:
        args.model_path = os.path.join("./output", args.expname)

    assignments = load_oracle_assignments(args.oracle_cluster_dir)

    # Do this BEFORE base.train_stage2 constructs the Stage2 network.
    install_oracle_scene_into_base()

    # Do this BEFORE base.train_stage2 enters its render loop.
    render_wrapper = install_oracle_render(assignments)

    base.safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    base.network_gui.init(args.ip, args.port)

    print("=" * 88)
    print("[Oracle-v1] controlled ablation")
    print("[Oracle-v1] base trainer     : MatrixQ + LipOpen")
    print("[Oracle-v1] expected params :", EXPECTED_TRAINABLE)
    print("[Oracle-v1] GT Ck affects   : Lip K/V token set ONLY")
    print("[Oracle-v1] router/CE       : NONE")
    print("[Oracle-v1] cluster average : NONE")
    print("=" * 88)

    base.train_stage2(
        lp.extract(args),
        hp.extract(args),
        op.extract(args),
        pp.extract(args),
        args,
    )

    print("=" * 88)
    print("[Oracle-v1] training finished")
    print("[Oracle-v1] routed renders :", render_wrapper.calls)
    print(
        "[Oracle-v1] seen clusters  :",
        sorted(render_wrapper.seen_clusters),
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
