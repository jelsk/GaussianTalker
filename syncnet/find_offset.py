"""
원본 SyncNet(run_syncnet.py)의 offset 계산 방식과 동일하게,
shift(-10~+10) 각각에 대해 "여러 지점(수백~수천 개)에 걸친 평균 distance"를
계산해서 진짜 안정적인 offset이 존재하는지 확인한다.

원본 evaluate()의 로직:
    im_feat = forward_lip(전체 video)   # N개
    cc_feat = forward_aud(전체 audio)   # N개
    dists = calc_pdist(im_feat, cc_feat, vshift=10)   # 각 위치마다 21개 shift 거리 계산
    mdist = mean(dists across all N positions)         # 위치 전체에 대해 평균
    -> shift별 mdist 중 최소값이 진짜 offset

우리는 매 지점마다 새로 video/audio embedding을 뽑는 대신, 동일한 아이디어로
(start_idx 여러 개) x (shift -10~10) 조합의 distance를 다 모아서 shift별로 평균낸다.

사용법:
    # 저장소 최상위 폴더에서 실행
    python -m syncnet.find_offset --data_dir data/obama --mfcc syncnet/obama_mfcc.npy
"""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from syncnet.sync_utils import build_syncnet_video_input, get_mfcc_segment
from syncnet.sync_wrapper import SyncNetWrapper

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data/obama")
parser.add_argument("--mfcc", default="syncnet/obama_mfcc.npy")
parser.add_argument("--syncnet_ckpt", default="syncnet/syncnet_v2.model")
args = parser.parse_args()
DATA_DIR = args.data_dir
VSHIFT = 10
START_RANGE = (100, 3000)   # 원본 예시와 동일하게 넓은 연속 구간에서 샘플링
STEP = 5                    # 이 간격으로 start_idx를 훑음 (너무 촘촘하면 오래 걸림)


def load_gt_frame_as_tensor(img_id):
    path = os.path.join(DATA_DIR, "ori_imgs", f"{img_id}.jpg")
    img_bgr = cv2.imread(path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0


def load_face_rect(img_id):
    lms = np.loadtxt(os.path.join(DATA_DIR, "ori_imgs", f"{img_id}.lms"))
    xmin, xmax = int(lms[:, 1].min()), int(lms[:, 1].max())
    ymin, ymax = int(lms[:, 0].min()), int(lms[:, 0].max())
    return [xmin, xmax, ymin, ymax]


def main():
    mfcc = np.load(args.mfcc)
    mfcc = torch.from_numpy(mfcc).float()

    wrapper = SyncNetWrapper(args.syncnet_ckpt)

    start_indices = list(range(START_RANGE[0], START_RANGE[1], STEP))
    print(f"[INFO] {len(start_indices)}개 지점에서 shift별 distance 수집 중 (start_idx {START_RANGE[0]}~{START_RANGE[1]}, step={STEP})")

    # shift -10~10 각각에 대한 distance 리스트를 누적
    shift_distances = {shift: [] for shift in range(-VSHIFT, VSHIFT + 1)}

    with torch.no_grad():
        for start_idx in tqdm(start_indices):
            frames = [load_gt_frame_as_tensor(start_idx + i) for i in range(5)]
            rects = [load_face_rect(start_idx + i) for i in range(5)]
            video_input = build_syncnet_video_input(frames, rects)
            v_feat = wrapper.get_video_embedding(video_input)

            for shift in range(-VSHIFT, VSHIFT + 1):
                shifted_idx = start_idx + shift
                if shifted_idx < 0:
                    continue
                try:
                    a_input = get_mfcc_segment(mfcc, shifted_idx)
                except ValueError:
                    continue
                a_feat = wrapper.get_audio_embedding(a_input)
                dist = F.pairwise_distance(v_feat, a_feat).item()
                shift_distances[shift].append(dist)

    print("\n[RESULT] shift별 평균 distance (원본 SyncNet의 mdist와 동일한 방식):")
    print(f"{'shift':>6} {'mean_dist':>10} {'n_samples':>10}")
    mean_dists = {}
    for shift in range(-VSHIFT, VSHIFT + 1):
        vals = shift_distances[shift]
        if len(vals) == 0:
            continue
        mean_dists[shift] = np.mean(vals)
        marker = ""
        print(f"{shift:>+6d} {mean_dists[shift]:>10.3f} {len(vals):>10d}")

    best_shift = min(mean_dists, key=mean_dists.get)
    print(f"\n[RESULT] 평균 distance가 최소인 shift: {best_shift} (mean_dist={mean_dists[best_shift]:.3f})")
    print("이 값을 train.py의 --sync_audio_offset에 넣습니다.")


if __name__ == "__main__":
    main()
