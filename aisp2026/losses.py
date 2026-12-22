"""논문의 식 (1) SyncNet 손실과 식 (2) 비대칭 시간 손실."""
import torch.nn.functional as F


def sync_loss(video_embedding, audio_embedding):
    """식 (1): L_sync = 1 - cos(v, a)"""
    return (1.0 - F.cosine_similarity(video_embedding, audio_embedding, dim=1)).mean()


def asymmetric_temporal_loss(pred, gt, mask):
    """식 (2): L_temp = 1/|M| * sum_{i in M} max(|dI_pred(i)| - |dI_gt(i)|, 0)

    pred, gt: [W, T, C, H, W'] 연속 프레임 구간 W개, mask: [W, T, 1, H, W'] 얼굴 영역.
    |dI(i)|는 픽셀 i의 RGB 변화량의 L2 norm이다. M은 앞 프레임의 얼굴 영역이며,
    프레임 쌍마다 평균을 구한 뒤 전체 쌍을 평균한다. 구간 사이의 차이는 계산하지 않는다.
    """
    if pred.shape != gt.shape or pred.dim() != 5 or pred.shape[1] < 2:
        raise ValueError(f"[W, T>=2, C, H, W'] 형태가 필요합니다: pred={tuple(pred.shape)}, gt={tuple(gt.shape)}")
    d_pred = (pred[:, 1:] - pred[:, :-1]).norm(dim=2, keepdim=True)
    d_gt = (gt[:, 1:] - gt[:, :-1]).norm(dim=2, keepdim=True)
    region = mask[:, :-1].to(pred.dtype)
    excess = F.relu(d_pred - d_gt) * region
    return (excess.sum(dim=(2, 3, 4)) / region.sum(dim=(2, 3, 4)).clamp_min(1.0)).mean()
