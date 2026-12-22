"""SyncNet 손실과 시간 손실에 사용할 연속 5프레임 구간."""
from torch.utils.data import Dataset

WINDOW = 5
MFCC_PER_FRAME = 4  # 25fps 영상 1프레임 = MFCC 4개
MFCC_LENGTH = 20


def valid_starts(frame_ids, mfcc_length, offset):
    """프레임 번호가 끊기지 않고 MFCC 범위 안에 있는 구간의 시작 위치."""
    starts = []
    for i in range(len(frame_ids) - WINDOW + 1):
        first = frame_ids[i]
        mfcc_start = (first + offset) * MFCC_PER_FRAME
        consecutive = all(frame_ids[i + k] == first + k for k in range(WINDOW))
        if consecutive and mfcc_start >= 0 and mfcc_start + MFCC_LENGTH <= mfcc_length:
            starts.append(i)
    return starts


class WindowDataset(Dataset):
    def __init__(self, cameras, mfcc_length, offset):
        self.cameras = cameras
        self.frame_ids = [int(info.image_name) for info in cameras.dataset]
        self.starts = valid_starts(self.frame_ids, mfcc_length, offset)
        if not self.starts:
            raise ValueError("연속 5프레임 구간이 없습니다. 영상, MFCC 길이, 음성 보정값을 확인하세요.")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return self.frame_ids[start], [self.cameras[start + k] for k in range(WINDOW)]
