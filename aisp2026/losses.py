"""논문의 식 (1) SyncNet 손실과 식 (2) 비대칭 시간 손실."""
import torch
import torch.nn.functional as F


def sync_loss(video_embedding, audio_embedding):
    """식 (1): L_sync = 1 - cos(v, a)"""
    return (1.0 - F.cosine_similarity(video_embedding, audio_embedding, dim=1)).mean()


def asymmetric_temporal_loss(pred, gt, mask):
    """식 (2): L_temp = 1/|M| * sum_{i in M} max(|dI_pred(i)| - |dI_gt(i)|, 0)

    pred, gt: [W, T, C, H, W'] 연속 프레임 구간 W개, mask: [W, T, 1, H, W'] 얼굴 영역.
    구간 사이의 차이는 계산하지 않는다. 이웃한 두 프레임 중 하나라도 얼굴인 픽셀을 M으로 쓴다.
    """
    if pred.shape != gt.shape or pred.dim() != 5 or pred.shape[1] < 2:
        raise ValueError(f"[W, T>=2, C, H, W'] 형태가 필요합니다: pred={tuple(pred.shape)}, gt={tuple(gt.shape)}")
    d_pred = (pred[:, 1:] - pred[:, :-1]).abs()
    d_gt = (gt[:, 1:] - gt[:, :-1]).abs()
    region = torch.maximum(mask[:, 1:], mask[:, :-1]).to(pred.dtype)
    excess = F.relu(d_pred - d_gt).mean(dim=2, keepdim=True)
    return (excess * region).sum() / region.sum().clamp_min(1.0)
