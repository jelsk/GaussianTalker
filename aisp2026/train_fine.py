"""Fine 단계: 복원 손실로 기존 파라미터를, SyncNet·시간 손실로 LoRA를 번갈아 학습한다."""
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aisp2026.lora import add_lora, lora_state_dict, merged_state_dict, train_only
from aisp2026.losses import asymmetric_temporal_loss, sync_loss
from aisp2026.windows import WINDOW, WindowDataset
from gaussian_renderer import render_from_batch
from syncnet.sync_utils import build_syncnet_video_input, get_mfcc_segment
from syncnet.sync_wrapper import SyncNetWrapper
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


def endless(loader):
    while True:
        yield from loader


def render(cameras, gaussians, pipe, opt, iteration):
    return render_from_batch(cameras, gaussians, pipe, stage="fine", batch_size=len(cameras),
                             canonical_tri_plane_factor_list=opt.canonical_tri_plane_factor_list, iteration=iteration)


def reconstruction_loss(output, opt, perceptual):
    """train.py의 fine 단계와 같은 손실."""
    pred, gt = output["rendered_image_tensor"], output["gt_tensor"]
    loss = 0.8 * l1_loss(pred, gt[:, :3]) + 0.01 * perceptual(pred, gt[:, :3]) + 0.2 * (1.0 - ssim(pred, gt))
    if opt.lip_fine_tuning:
        loss = loss + 0.4 * l1_loss(output["rendered_lips_tensor"], output["gt_lips_tensor"])
    if opt.depth_fine_tuning:
        loss = loss + 0.4 * l1_loss(output["gt_masks_tensor"], torch.sigmoid(output["depth_tensor"]) * 2 - 1)
    return loss


def lora_losses(output, frame_ids, mfcc, syncnet, offset):
    pred, gt, mask = output["rendered_image_tensor"], output["gt_tensor"], output["gt_masks_tensor"]
    rects = output["face_rects"]
    n = len(frame_ids)
    video = torch.cat([build_syncnet_video_input(list(pred[w * WINDOW:(w + 1) * WINDOW]), rects[w * WINDOW:(w + 1) * WINDOW])
                       for w in range(n)])
    audio = torch.cat([get_mfcc_segment(mfcc, first + offset) for first in frame_ids])
    l_sync = sync_loss(syncnet.get_video_embedding(video), syncnet.get_audio_embedding(audio))
    split = lambda x: x.reshape(n, WINDOW, *x.shape[1:])
    return l_sync, asymmetric_temporal_loss(split(pred), split(gt[:, :3]), split(mask))


def save(scene, gaussians, iteration, images, image_id):
    scene.save(iteration, "fine", images, image_id)
    folder = os.path.join(scene.model_path, f"point_cloud/iteration_{iteration}")
    # render.py에서 LoRA 코드 없이 불러올 수 있도록 더한 가중치를 저장한다.
    torch.save(merged_state_dict(gaussians._deformation), os.path.join(folder, "deformation.pth"))
    torch.save(lora_state_dict(gaussians._deformation), os.path.join(folder, "lora.pth"))


def train_fine(args, opt, pipe, gaussians, scene, perceptual, tb_writer=None):
    if opt.split_gs_in_fine_stage:
        raise ValueError("split_gs_in_fine_stage=True는 지원하지 않습니다.")
    network = gaussians._deformation

    # 기존 optimizer를 먼저 만들어 LoRA가 기존 파라미터 그룹에 들어가지 않게 한다.
    gaussians.training_setup(opt)
    gaussians.mlp2cpu()
    lora = add_lora(network.deformation_net.transformer, args.lora_rank, args.lora_alpha)
    lora_optimizer = torch.optim.Adam(lora, lr=0.0, eps=1e-15)
    base = [p for g in gaussians.optimizer.param_groups for p in g["params"]]
    everything = list({id(p): p for p in [*base, *network.parameters()]}.values())

    mfcc = torch.from_numpy(np.load(args.sync_mfcc)).float()
    syncnet = SyncNetWrapper(args.syncnet_ckpt)
    cameras = scene.getTrainCameras()
    frames = endless(DataLoader(cameras, batch_size=opt.batch_size, shuffle=True, num_workers=args.num_workers,
                                collate_fn=list, drop_last=True))
    windows = WindowDataset(cameras, mfcc.shape[-1], args.sync_audio_offset)
    window_batches = endless(DataLoader(windows, batch_size=min(args.window_batch, len(windows)), shuffle=True,
                                        num_workers=args.num_workers, collate_fn=list, drop_last=True))

    progress = tqdm(range(1, opt.iterations + 1), desc="AISP 2026 fine")
    for iteration in progress:
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # 1. 복원 손실 -> 기존 파라미터
        batch = next(frames)
        with train_only(everything, base):
            output = render(batch, gaussians, pipe, opt, iteration)
            loss_rec = reconstruction_loss(output, opt, perceptual)
            loss_rec.backward()
        images = torch.cat([output["gt_tensor"], output["rendered_image_tensor"]]).detach()
        log = {"loss_rec": loss_rec.item(),
               "psnr": psnr(output["rendered_image_tensor"].detach(), output["gt_tensor"]).mean().item()}
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        del output, loss_rec

        # 2. SyncNet 손실 + 시간 손실 -> LoRA
        if iteration % args.lora_interval == 0:
            batch_w = next(window_batches)
            frame_ids = [first for first, _ in batch_w]
            for group in lora_optimizer.param_groups:
                group["lr"] = gaussians.deformation_scheduler_args(iteration)
            network.eval()  # 프레임마다 다른 dropout이 시간 손실에 섞이지 않게 한다.
            try:
                with train_only(everything, lora):
                    output = render([c for _, cams in batch_w for c in cams], gaussians, pipe, opt, iteration)
                    l_sync, l_temp = lora_losses(output, frame_ids, mfcc, syncnet, args.sync_audio_offset)
                    (args.lambda_sync * l_sync + args.lambda_temp * l_temp).backward()
            finally:
                network.train()
            lora_optimizer.step()
            lora_optimizer.zero_grad(set_to_none=True)
            log.update(loss_sync=l_sync.item(), loss_temp=l_temp.item())
            del output, l_sync, l_temp

        if not all(np.isfinite(v) for k, v in log.items() if k.startswith("loss")):
            raise FloatingPointError(f"iteration {iteration}: {log}")
        if iteration % 10 == 0:
            progress.set_postfix({k: f"{v:.4f}" for k, v in log.items()})
            if tb_writer:
                for k, v in log.items():
                    tb_writer.add_scalar(f"aisp2026/{k}", v, iteration)
        if iteration % 500 == 0 or iteration in (1, opt.iterations):
            with torch.no_grad():
                save(scene, gaussians, iteration, images, batch[0].uid)
