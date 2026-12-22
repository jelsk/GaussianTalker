"""
SyncNet 통합용 유틸 함수 모음.

crop_and_resize_for_syncnet():
    run_pipeline.py의 crop_video() 안에 있는 패딩/정사각형 crop 로직을 그대로 가져온 것.
    S3FD 얼굴 검출 대신, GaussianTalker가 이미 갖고 있는 face_rect(landmark 기반)로
    중심점(cx,cy)과 반지름(bs)을 계산해서 동일한 수식을 적용한다.

    원본 run_pipeline.py 로직:
        bs  = dets['s'][fidx]                      # 박스 크기의 절반
        bsi = int(bs*(1+2*cs))                      # 여유 패딩
        frame = np.pad(image, ((bsi,bsi),(bsi,bsi),(0,0)), 'constant', constant_values=(110,110))
        my, mx = y+bsi, x+bsi
        face = frame[my-bs : my+bs*(1+2*cs), mx-bs*(1+cs) : mx+bs*(1+cs)]
        resize to (224,224)

get_mfcc_segment():
    SyncNetInstance.py의 오디오 슬라이싱 규칙(vframe*4 : vframe*4+20)을 그대로 사용.
"""

import numpy as np
import torch
import torch.nn.functional as F
import cv2


def make_syncnet_style_crop_numpy(image_bgr, face_rect, crop_scale=0.8, size=224, pad_value=110, y_offset_ratio=0.6):
    """
    numpy/cv2 버전 (전처리 검증, 시각화용).

    image_bgr: [H,W,3] uint8 BGR 이미지 (cv2.imread 결과)
    face_rect: [xmin, xmax, ymin, ymax] -> gaussian_renderer 관례상 (y1,y2,x1,x2)로 해석
    y_offset_ratio: crop 중심을 세로로 이동시키는 비율 (bs 기준 배수).
                    양수면 중심이 아래로 내려가서 정수리/이마 쪽이 더 많이 포함됨.
                    음수면 중심이 위로 올라가서 turn/어깨 쪽이 더 많이 포함됨.
    """
    y1, y2, x1, x2 = face_rect
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bs = max(x2 - x1, y2 - y1) / 2.0
    cs = crop_scale

    # y_offset_ratio를 양수로 주면 cy(세로 중심)가 작아져서 crop window 전체가 위로 이동함
    # -> 원래 chin/neck 쪽으로 치우쳐 있던 여백이 hair/forehead 쪽으로 옮겨감 (머리가 더 많이 보임)
    cy = cy - bs * y_offset_ratio

    bsi = int(bs * (1 + 2 * cs))
    padded = np.pad(
        image_bgr,
        ((bsi, bsi), (bsi, bsi), (0, 0)),
        mode="constant",
        constant_values=pad_value,
    )

    my, mx = cy + bsi, cx + bsi
    y_start, y_end = int(my - bs), int(my + bs * (1 + 2 * cs))
    x_start, x_end = int(mx - bs * (1 + cs)), int(mx + bs * (1 + cs))

    face = padded[y_start:y_end, x_start:x_end]
    face_resized = cv2.resize(face, (size, size))

    return face_resized


def crop_and_resize_for_syncnet(rendered_frame, face_rect, crop_scale=0.8, size=224, pad_value=110.0 / 255.0, y_offset_ratio=0.6):
    """
    torch 버전 (학습 loop에서 gradient 흐르게 사용).

    rendered_frame: [3,H,W] RGB 텐서, 값 범위 0~1
    face_rect: [xmin, xmax, ymin, ymax] -> (y1,y2,x1,x2)로 해석 (gaussian_renderer 관례와 동일)

    crop_scale=0.8, y_offset_ratio=0.6 은 obama 데이터로 run_pipeline.py의 실제 결과물과
    비교 검증하여 확정한 기본값 (make_syncnet_style_crop_numpy와 동일 로직).

    반환: [3,size,size] BGR 텐서, 값 범위 0~255
    """
    y1, y2, x1, x2 = face_rect
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bs = max(x2 - x1, y2 - y1) / 2.0
    cs = crop_scale

    cy = cy - bs * y_offset_ratio

    bsi = int(bs * (1 + 2 * cs))

    padded = F.pad(rendered_frame, (bsi, bsi, bsi, bsi), mode="constant", value=pad_value)

    my, mx = cy + bsi, cx + bsi
    y_start, y_end = int(my - bs), int(my + bs * (1 + 2 * cs))
    x_start, x_end = int(mx - bs * (1 + cs)), int(mx + bs * (1 + cs))

    crop = padded[:, y_start:y_end, x_start:x_end]

    if crop.shape[1] == 0 or crop.shape[2] == 0:
        raise ValueError(f"face_rect가 유효한 crop 영역을 만들지 못함: rect={face_rect}")

    crop = crop.unsqueeze(0)
    crop_resized = F.interpolate(crop, size=(size, size), mode="bilinear", align_corners=False)
    crop_resized = crop_resized.squeeze(0)

    crop_bgr = crop_resized[[2, 1, 0], :, :]
    crop_bgr_255 = crop_bgr * 255.0

    return crop_bgr_255


def build_syncnet_video_input(rendered_frames, face_rects, size=224):
    """
    연속 5프레임을 SyncNet forward_lip 입력 포맷 [1,3,5,size,size]로 묶는다.
    """
    assert len(rendered_frames) == len(face_rects), "프레임 수와 face_rect 수가 다름"

    crops = [
        crop_and_resize_for_syncnet(frame, rect, size=size)
        for frame, rect in zip(rendered_frames, face_rects)
    ]
    stacked = torch.stack(crops, dim=1)
    return stacked.unsqueeze(0)


def get_mfcc_segment(mfcc_array, start_idx):
    """
    SyncNetInstance.py의 슬라이싱 규칙: cct[:,:,:,vframe*4:vframe*4+20]
    """
    start = start_idx * 4
    end = start + 20
    segment = mfcc_array[:, :, :, start:end]

    if segment.shape[-1] != 20:
        raise ValueError(
            f"mfcc 구간이 20프레임을 채우지 못함 (start_idx={start_idx}, "
            f"mfcc 길이={mfcc_array.shape[-1]})."
        )

    return segment
