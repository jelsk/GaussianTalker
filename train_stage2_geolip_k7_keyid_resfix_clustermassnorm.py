#!/usr/bin/env python3
"""
GaussianTalker4 Stage2:
KeyID + ResFix + point-count-normalized GeoLip K7 cluster-mass supervision.

Architecture is IDENTICAL to:
  train_stage2_geolip_k7_keyid_resfix.py
  scene/deformation_stage2_geolip_k7_keyid_resfix.py

Only the TRAINING LOSS changes.

For Lip first-layer attention P(j | q):
    raw_mass_k(q) = sum_{j in cluster k} P(j | q)
    density_k(q)  = raw_mass_k(q) / num_points_k
    p_k(q)        = density_k(q) / sum_l density_l(q)

Frame-level distribution:
    p_frame = mean_{heads, lip_queries}(p_k(q))

Auxiliary loss:
    L_cluster = -log p_frame[GT_GeoLip_cluster]

Total:
    L_total = L_recon + lambda_cluster_mass * L_cluster

This removes canonical point-count bias from the auxiliary supervision while
leaving Q/K/V, ResFix, fusion, shared deformation heads, and renderer unchanged.
"""

import json
import math
import os
import sys
from argparse import ArgumentParser, Namespace

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from arguments import (
    ModelParams,
    PipelineParams,
    OptimizationParams,
    ModelHiddenParams,
)
from gaussian_renderer import network_gui, render_from_batch
from utils.general_utils import get_expon_lr_func, safe_state
from utils.params_utils import merge_hparams

# Reuse the exact existing ResFix architecture / loader / recon loss / save path.
import train_stage2_geolip_k7_keyid_resfix as base


SCRIPT_VERSION = "2026-08-25-geolip-k7-keyid-resfix-clustermassnorm-v1"
EXPECTED_TRAINABLE_PARAMS = 277440
NUM_LIP_CLUSTERS = 7


def load_geolip_frame_labels(cluster_dir: str):
    frame_ids_path = os.path.join(cluster_dir, "frame_ids.npy")
    labels_path = os.path.join(cluster_dir, "labels.npy")

    if not os.path.isfile(frame_ids_path):
        raise FileNotFoundError(frame_ids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    frame_ids = np.load(frame_ids_path)
    labels = np.load(labels_path)

    if frame_ids.ndim != 1 or labels.ndim != 1:
        raise RuntimeError(
            f"Expected 1D frame_ids/labels, got {frame_ids.shape}, {labels.shape}"
        )
    if len(frame_ids) != len(labels):
        raise RuntimeError(
            f"frame_ids/labels length mismatch: {len(frame_ids)} vs {len(labels)}"
        )
    if not np.issubdtype(frame_ids.dtype, np.integer):
        raise RuntimeError(f"frame_ids must be integer, got {frame_ids.dtype}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise RuntimeError(f"labels must be integer, got {labels.dtype}")

    frame_ids = frame_ids.astype(np.int64, copy=False)
    labels = labels.astype(np.int64, copy=False)

    if len(np.unique(frame_ids)) != len(frame_ids):
        raise RuntimeError("GeoLip frame_ids contain duplicates")

    unique = sorted(np.unique(labels).tolist())
    if unique != list(range(NUM_LIP_CLUSTERS)):
        raise RuntimeError(
            f"Expected GeoLip K7 labels {list(range(NUM_LIP_CLUSTERS))}, got {unique}"
        )

    mapping = {int(uid): int(label) for uid, label in zip(frame_ids, labels)}
    counts = np.bincount(labels, minlength=NUM_LIP_CLUSTERS)

    print("[ClusterMassNorm] GeoLip assignment dir:", cluster_dir)
    print("[ClusterMassNorm] train frames:", len(mapping))
    print("[ClusterMassNorm] frame-label counts:", counts.tolist())

    return mapping


class LipAttentionCapture:
    """
    Capture the exact Q and K source tensors entering the trained Lip first-layer
    cross-attention. Tensors are NOT detached because L_cluster must backpropagate
    through Q/K projections, KeyEncoder, cluster embedding, and audio path.
    """

    def __init__(self, stage2_net):
        model = stage2_net.deformation_net
        branch = model.lip_branch

        if len(branch.transformer.layers) != 1:
            raise RuntimeError(
                "ClusterMassNorm v1 expects n_layer=1, got "
                f"{len(branch.transformer.layers)}"
            )

        self.branch = branch
        self.attn = branch.transformer.layers[0].enc_dec_attention
        self.query_input = None
        self.key_source = None

        def _pre_hook(_module, inputs):
            if len(inputs) != 3:
                raise RuntimeError(
                    f"Expected Lip attention(q,k,v), got {len(inputs)} inputs"
                )
            self.query_input = inputs[0]
            self.key_source = inputs[1]

        self.handle = self.attn.register_forward_pre_hook(_pre_hook)

    def clear(self):
        self.query_input = None
        self.key_source = None

    def close(self):
        self.handle.remove()


def _project_qk(attn, query_input, key_source):
    """
    Uses the exact projection helpers already used by the attention module.
    Expected common shapes:
      q_proj: [B,H,Q,Dh]
      k_proj: [H,M,Dh]     (shared canonical memory)
    or
      k_proj: [B,H,M,Dh].
    """
    q_proj = attn._split_q(attn.w_q(query_input))
    k_proj = attn._split_kv(attn.w_k(key_source))

    if q_proj.dim() != 4:
        raise RuntimeError(f"Unexpected q_proj shape: {tuple(q_proj.shape)}")
    if k_proj.dim() not in (3, 4):
        raise RuntimeError(f"Unexpected k_proj shape: {tuple(k_proj.shape)}")

    return q_proj, k_proj


def compute_pointcount_normalized_cluster_distribution(
    capture: LipAttentionCapture,
    q_chunk: int = 32,
):
    """
    Returns:
      frame_prob: [B,7] differentiable frame-level canonical distribution.

    Important:
    - The original attention softmax is still over ALL 21K Lip canonical points.
    - We only change how the AUXILIARY supervision interprets that attention.
    - raw cluster mass is divided by the cluster's semantic point count before
      the 7-way renormalization.
    """
    if capture.query_input is None or capture.key_source is None:
        raise RuntimeError(
            "Lip attention was not captured. "
            "render_from_batch must execute the Lip branch before this loss."
        )

    branch = capture.branch
    attn = capture.attn
    point_counts = [int(x) for x in branch.point_counts]

    if len(point_counts) != NUM_LIP_CLUSTERS:
        raise RuntimeError(
            f"Expected {NUM_LIP_CLUSTERS} Lip canonical banks, "
            f"got {len(point_counts)}"
        )
    if sum(point_counts) != int(capture.key_source.shape[-2]):
        raise RuntimeError(
            "Lip key-source length does not match point_counts: "
            f"{capture.key_source.shape[-2]} vs {sum(point_counts)}"
        )
    if q_chunk <= 0:
        raise ValueError("cluster_mass_q_chunk must be > 0")

    q_proj, k_proj = _project_qk(
        attn,
        capture.query_input,
        capture.key_source,
    )

    B, H, Nq, _ = q_proj.shape
    scale = 1.0 / math.sqrt(float(attn.d_head))

    offsets = [0]
    for n in point_counts:
        offsets.append(offsets[-1] + n)

    counts = torch.tensor(
        point_counts,
        device=q_proj.device,
        dtype=q_proj.dtype,
    ).view(1, 1, 1, NUM_LIP_CLUSTERS)

    # Accumulate already-renormalized 7-way distributions so every head/query
    # contributes equally to the frame-level target.
    frame_sum = torch.zeros(
        B,
        NUM_LIP_CLUSTERS,
        device=q_proj.device,
        dtype=q_proj.dtype,
    )
    denom = 0

    for q0 in range(0, Nq, q_chunk):
        q1 = min(q0 + q_chunk, Nq)
        qq = q_proj[:, :, q0:q1, :]

        if k_proj.dim() == 3:
            # q: [B,H,Q,D], k: [H,M,D]
            scores = torch.einsum("bhqd,hmd->bhqm", qq, k_proj) * scale
        else:
            # q: [B,H,Q,D], k: [B,H,M,D]
            if k_proj.shape[0] == 1 and B > 1:
                kk = k_proj.expand(B, -1, -1, -1)
            else:
                kk = k_proj
            scores = torch.einsum("bhqd,bhmd->bhqm", qq, kk) * scale

        point_prob = torch.softmax(scores, dim=-1)

        raw_cluster_mass = []
        for k in range(NUM_LIP_CLUSTERS):
            c0, c1 = offsets[k], offsets[k + 1]
            raw_cluster_mass.append(
                point_prob[..., c0:c1].sum(dim=-1)
            )
        raw_cluster_mass = torch.stack(raw_cluster_mass, dim=-1)
        # [B,H,Qchunk,7]

        # B-version requested:
        #   density_k = mass_k / number_of_points_in_cluster_k
        density = raw_cluster_mass / counts
        cluster_prob = density / density.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)

        frame_sum = frame_sum + cluster_prob.sum(dim=(1, 2))
        denom += H * (q1 - q0)

    frame_prob = frame_sum / float(denom)
    frame_prob = frame_prob / frame_prob.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-12)

    return frame_prob


def get_gt_cluster_tensor(viewpoint_cams, uid_to_label, device):
    labels = []
    for cam in viewpoint_cams:
        uid = int(cam.uid)
        if uid not in uid_to_label:
            raise KeyError(
                f"Training camera uid={uid} has no GeoLip K7 label"
            )
        labels.append(uid_to_label[uid])
    return torch.tensor(labels, device=device, dtype=torch.long)


def cluster_mass_loss(frame_prob, gt_cluster):
    if frame_prob.dim() != 2 or frame_prob.shape[1] != NUM_LIP_CLUSTERS:
        raise RuntimeError(
            f"Expected frame_prob [B,7], got {tuple(frame_prob.shape)}"
        )
    if gt_cluster.shape[0] != frame_prob.shape[0]:
        raise RuntimeError(
            f"GT batch mismatch: {gt_cluster.shape[0]} vs {frame_prob.shape[0]}"
        )

    target_prob = frame_prob.gather(
        1, gt_cluster[:, None]
    ).squeeze(1).clamp_min(1e-12)

    loss = -torch.log(target_prob).mean()

    pred = frame_prob.argmax(dim=-1)
    acc = (pred == gt_cluster).float().mean()

    entropy = -(
        frame_prob.clamp_min(1e-12)
        * frame_prob.clamp_min(1e-12).log()
    ).sum(dim=-1)
    entropy = entropy / math.log(NUM_LIP_CLUSTERS)

    metrics = {
        "cluster_loss": float(loss.detach().item()),
        "cluster_target_prob": float(target_prob.detach().mean().item()),
        "cluster_top1": float(acc.detach().item()),
        "cluster_entropy": float(entropy.detach().mean().item()),
        "cluster_pred": [int(x) for x in pred.detach().cpu().tolist()],
        "cluster_gt": [int(x) for x in gt_cluster.detach().cpu().tolist()],
        "cluster_prob": frame_prob.detach().cpu().tolist(),
    }
    return loss, metrics


def train_stage2(dataset, hyper, opt, pipe, args):
    if set(opt.canonical_tri_plane_factor_list) != {"opacity", "shs"}:
        raise RuntimeError(
            'Stage2 expects canonical_tri_plane_factor_list=["opacity","shs"]'
        )
    if int(hyper.d_model) != 64 or int(hyper.n_head) != 2:
        raise RuntimeError(
            f"Stage2 is fixed to d_model=64,n_head=2; "
            f"got {hyper.d_model},{hyper.n_head}"
        )
    if float(args.lambda_cluster_mass) < 0:
        raise ValueError("lambda_cluster_mass must be >= 0")

    os.makedirs(args.model_path, exist_ok=True)

    (
        gaussians,
        scene,
        baseline_dir,
        canonical_paths,
        resolved_iterations,
        semantic_root,
    ) = base.load_baseline_and_install_stage2(dataset, hyper, args)

    stage2_net = gaussians._deformation
    stage2_net.train()

    trainable = [p for p in stage2_net.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    if trainable_count != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Architecture changed unexpectedly: trainable params={trainable_count}, "
            f"expected={EXPECTED_TRAINABLE_PARAMS}"
        )

    subject = os.path.basename(os.path.normpath(dataset.source_path))
    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join(
            "cluster_outputs",
            subject,
            "geolip_cluster_k7",
            "train",
        )
    uid_to_label = load_geolip_frame_labels(args.lip_cluster_dir)

    capture = LipAttentionCapture(stage2_net)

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
        checkpoint_data = torch.load(args.resume, map_location="cuda")
        stage2_net.load_state_dict(
            checkpoint_data["deformation"],
            strict=True,
        )
        optimizer.load_state_dict(checkpoint_data["optimizer"])
        start_iter = int(checkpoint_data["iteration"])
        print(
            f"[ClusterMassNorm] resumed from iteration {start_iter}: "
            f"{args.resume}"
        )

    final_iter = int(
        args.stage2_iterations
        if args.stage2_iterations > 0
        else opt.iterations
    )
    batch_size = int(args.stage2_batch_size)
    if batch_size <= 0:
        raise ValueError("stage2_batch_size must be > 0")

    train_cams = scene.getTrainCameras()
    loader = base.make_loader(
        train_cams,
        opt,
        batch_size,
        args.num_workers,
    )
    loader_iter = iter(loader)

    metadata = {
        "protocol": "geolip_k7_keyid_resfix_clustermassnorm",
        "script_version": SCRIPT_VERSION,
        "base_architecture": "KeyID + ResFix, V=F",
        "architecture_changed": False,
        "trainable_params": trainable_count,
        "baseline_canonical_dir": os.path.abspath(baseline_dir),
        "semantic_mask_root": os.path.abspath(semantic_root),
        "stage1_root": os.path.abspath(args.stage1_root),
        "stage1_iterations": resolved_iterations,
        "canonical_paths": canonical_paths,
        "bank_summary": stage2_net.deformation_net.bank_summary(),
        "lip_cluster_dir": os.path.abspath(args.lip_cluster_dir),
        "cluster_supervision": {
            "enabled": True,
            "type": "point-count-normalized attention cluster mass NLL",
            "lambda": float(args.lambda_cluster_mass),
            "q_chunk": int(args.cluster_mass_q_chunk),
            "formula": (
                "mass_k=sum(point_attention in Ck); "
                "density_k=mass_k/|Ck|; "
                "p_k=density_k/sum(density); "
                "L=-log(p_GT)"
            ),
        },
        "global_q_chunk_size": int(args.global_q_chunk_size),
        "view_q_chunk_size": int(args.view_q_chunk_size),
        "view_knn_k": int(args.knn_k),
        "batch_size": batch_size,
    }

    with open(
        os.path.join(args.model_path, "stage2_config.json"),
        "w",
    ) as f:
        json.dump(metadata, f, indent=2)

    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))

    print("=" * 92)
    print("STAGE2 GEOLIP K7 / KEYID + RESFIX + CLUSTER MASS NORM LOSS")
    print("script_version         :", SCRIPT_VERSION)
    print("output                 :", args.model_path)
    print("iterations             :", final_iter)
    print("trainable params       :", trainable_count, "(UNCHANGED)")
    print("ResFix architecture    : UNCHANGED")
    print("K/V                    : K=KeyEncoder([F,cid]); V=F")
    print("Cluster loss           : ENABLED")
    print("Cluster loss type      : point-count-normalized mass NLL")
    print("lambda_cluster_mass    :", args.lambda_cluster_mass)
    print("cluster_mass_q_chunk   :", args.cluster_mass_q_chunk)
    print("GeoLip labels          :", args.lip_cluster_dir)
    print("G_base / tri-plane / Stage1 banks: FROZEN")
    print("=" * 92)

    ema_total = 0.0
    progress = tqdm(
        range(start_iter + 1, final_iter + 1),
        desc="Stage2-ResFix-ClusterMass",
    )

    try:
        for iteration in progress:
            lr = lr_schedule(iteration)
            for group in optimizer.param_groups:
                group["lr"] = lr

            try:
                viewpoint_cams = next(loader_iter)
            except StopIteration:
                loader = base.make_loader(
                    train_cams,
                    opt,
                    batch_size,
                    args.num_workers,
                )
                loader_iter = iter(loader)
                viewpoint_cams = next(loader_iter)

            optimizer.zero_grad(set_to_none=True)
            capture.clear()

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

            recon_loss, metrics = base.compute_stage2_loss(output, opt)

            frame_prob = compute_pointcount_normalized_cluster_distribution(
                capture,
                q_chunk=int(args.cluster_mass_q_chunk),
            )
            gt_cluster = get_gt_cluster_tensor(
                viewpoint_cams,
                uid_to_label,
                device=frame_prob.device,
            )

            c_loss, c_metrics = cluster_mass_loss(
                frame_prob,
                gt_cluster,
            )

            total_loss = (
                recon_loss
                + float(args.lambda_cluster_mass) * c_loss
            )

            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    f"Non-finite loss at iteration {iteration}: "
                    f"recon={float(recon_loss.detach())}, "
                    f"cluster={float(c_loss.detach())}"
                )

            total_loss.backward()
            optimizer.step()

            # Frozen-state audits.
            base_attrs = [
                gaussians._xyz,
                gaussians._features_dc,
                gaussians._features_rest,
                gaussians._opacity,
                gaussians._scaling,
                gaussians._rotation,
            ]
            if any(x.grad is not None for x in base_attrs):
                raise RuntimeError(
                    "Frozen G_base unexpectedly received gradients"
                )
            if any(
                p.grad is not None
                for p in stage2_net.deformation_net.tri_plane.parameters()
            ):
                raise RuntimeError(
                    "Frozen baseline tri-plane unexpectedly received gradients"
                )

            rec_value = float(recon_loss.detach().item())
            total_value = float(total_loss.detach().item())
            ema_total = 0.4 * total_value + 0.6 * ema_total

            progress.set_postfix(
                loss=f"{ema_total:.5f}",
                rec=f"{rec_value:.4f}",
                cls=f"{c_metrics['cluster_loss']:.3f}",
                pgt=f"{c_metrics['cluster_target_prob']:.3f}",
                hit=f"{c_metrics['cluster_top1']:.0f}",
                ent=f"{c_metrics['cluster_entropy']:.3f}",
                psnr=f"{metrics['psnr']:.2f}",
            )

            if (
                iteration == 1
                or iteration == final_iter
                or (
                    args.log_cluster_every > 0
                    and iteration % args.log_cluster_every == 0
                )
            ):
                print(
                    f"\n[ClusterMassNorm][ITER {iteration}] "
                    f"rec={rec_value:.6f} "
                    f"cluster={c_metrics['cluster_loss']:.6f} "
                    f"lambda={args.lambda_cluster_mass:.4f} "
                    f"weighted_cluster="
                    f"{args.lambda_cluster_mass * c_metrics['cluster_loss']:.6f}"
                )
                print(
                    "  GT / Pred:",
                    c_metrics["cluster_gt"],
                    "/",
                    c_metrics["cluster_pred"],
                )
                for b, p in enumerate(c_metrics["cluster_prob"]):
                    print(
                        f"  sample {b} p_norm:",
                        [round(float(x), 4) for x in p],
                    )
                print(
                    "  target_prob:",
                    f"{c_metrics['cluster_target_prob']:.4f}",
                    "entropy:",
                    f"{c_metrics['cluster_entropy']:.4f}",
                )

            if (
                iteration == 1
                or iteration == final_iter
                or (
                    args.save_every > 0
                    and iteration % args.save_every == 0
                )
            ):
                base.save_stage2(
                    args.model_path,
                    iteration,
                    gaussians,
                    optimizer,
                    output,
                    viewpoint_cams,
                )

        print("\nClusterMassNorm Stage2 training complete.")
        print("Output:", args.model_path)

    finally:
        capture.close()


if __name__ == "__main__":
    parser = ArgumentParser(
        description=(
            "GaussianTalker4 Stage2 KeyID + ResFix + "
            "point-count-normalized GeoLip K7 attention supervision"
        )
    )
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    # Exact ResFix reconstruction args.
    parser.add_argument("--baseline_canonical_dir", type=str, default="")
    parser.add_argument("--stage1_root", type=str, default="")
    parser.add_argument("--semantic_mask_root", type=str, default="")
    parser.add_argument("--stage1_iteration", type=int, default=-1)
    parser.add_argument("--global_q_chunk_size", type=int, default=256)
    parser.add_argument("--view_q_chunk_size", type=int, default=8192)
    parser.add_argument("--knn_k", type=int, default=8)
    parser.add_argument("--knn_build_chunk", type=int, default=1024)
    parser.add_argument("--no_checkpoint_attention", action="store_true")

    # Training args.
    parser.add_argument("--stage2_batch_size", type=int, default=1)
    parser.add_argument("--stage2_iterations", type=int, default=-1)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6021)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--detect_anomaly",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--expname",
        type=str,
        default="obama_stage2_geolip_k7_keyid_resfix_clustermassnorm",
    )
    parser.add_argument("--configs", type=str, default="")

    # New auxiliary loss args.
    parser.add_argument(
        "--lip_cluster_dir",
        type=str,
        default="",
        help=(
            "Directory containing GeoLip train/frame_ids.npy and labels.npy. "
            "Default: cluster_outputs/<subject>/geolip_cluster_k7/train"
        ),
    )
    parser.add_argument(
        "--lambda_cluster_mass",
        type=float,
        default=0.01,
        help=(
            "Weight of point-count-normalized K7 attention supervision. "
            "Uniform K7 NLL is ~1.946, so 0.01 contributes ~0.0195 initially."
        ),
    )
    parser.add_argument(
        "--cluster_mass_q_chunk",
        type=int,
        default=32,
        help=(
            "Lip query chunk for differentiable auxiliary attention-score "
            "recomputation. Lower if memory is tight."
        ),
    )
    parser.add_argument(
        "--log_cluster_every",
        type=int,
        default=100,
    )

    args = parser.parse_args(sys.argv[1:])
    base.setup_seed(args.seed)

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
