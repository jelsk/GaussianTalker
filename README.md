# 3DGS 기반 발화자 얼굴 생성의 음성-입술 동기화 및 시간적 안정성 향상

정인하, 소예준, 고근수 · AISP 2026 · 2557~2560쪽

> **논문과 당시 실험 기록을 바탕으로 다시 구현한 코드입니다. 논문 수치를 낸 당시의 코드 파일이 아니며, 아직 GPU에서 학습해 결과를 확인하지 않았습니다.**

[GaussianTalker](https://github.com/joungbinlee/GaussianTalker)의 cross-attention에 LoRA(기존 가중치에 작은 행렬 두 개의 곱을 더해 학습하는 방법)를 추가하고, SyncNet 손실과 비대칭 시간 손실로 학습합니다. 같은 저장소의 입술·눈·시점 attention 연구는 [`research-main`](https://github.com/jelsk/GaussianTalker/tree/research-main)에 있습니다.

## 방법

Fine 단계에서 두 가지 업데이트를 번갈아 진행합니다.

| 업데이트 | 손실 | 학습하는 파라미터 | 입력 |
|---|---|---|---|
| 1 | 기존 GaussianTalker의 복원 손실 | 기존 파라미터 | 무작위 프레임 |
| 2 | `0.5 × L_sync + 0.5 × L_temp` | LoRA (rank 4, alpha 1.0) | 연속 5프레임 구간 |

- **SyncNet 손실 (식 1):** 입술 영상 임베딩 `v`와 음성 임베딩 `a`를 가깝게 합니다. `L_sync = 1 - cos(v, a)`
- **비대칭 시간 손실 (식 2):** 인접 프레임의 변화량이 실제 영상보다 큰 부분에만 적용해, 말할 때 필요한 입술 움직임은 줄이지 않습니다. `L_temp = 1/|M| Σ max(|ΔI_pred| - |ΔI_gt|, 0)`

| 파일 | 내용 |
|---|---|
| `aisp2026/lora.py` | LoRA 추가, 가중치 합치기 |
| `aisp2026/losses.py` | 식 1, 식 2 |
| `aisp2026/windows.py` | 연속 5프레임 구간 선택 |
| `aisp2026/train_fine.py` | 교대 학습 |

## 논문에 자세히 나오지 않은 설정

**당시 실험 기록과 저자 확인을 거친 값**

| 항목 | 값 |
|---|---|
| LoRA를 추가한 위치 | cross-attention 블록의 모든 Linear: Query, Key, Value, 출력, feed-forward 2개 |
| LoRA 학습 시작 | Coarse 단계가 끝난 뒤 Fine 단계의 처음부터 |
| 교대 순서 | 매 iteration마다 복원 업데이트 → LoRA 업데이트 (`--lora_interval 1`) |
| LoRA의 learning rate | 기존 deformation의 초기값 (Adam) |
| 식 2의 변화량 | 픽셀별 RGB 변화량의 L2 norm |
| 식 2의 얼굴 영역 `M` | 두 프레임 중 앞 프레임의 얼굴 영역 |

**확인하지 못해 새로 정한 값**

| 항목 | 이 구현 |
|---|---|
| LoRA의 배율 | `alpha / rank` = 0.25 |
| LoRA learning rate의 감소 | 사용하지 않음 |
| LoRA 업데이트의 5프레임 구간 수 | 6 (`--window_batch`) |
| LoRA 업데이트의 dropout | 사용하지 않음 |

## 논문의 결과

Lieu, Macron, May, Obama 영상 4개의 평균이며, **논문에 실린 값입니다. 이 코드로 얻은 값이 아닙니다.**

| 모델 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | LSE-D ↓ | LSE-C ↑ | TWE ×10⁻⁴ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| GaussianTalker | 31.738 | 0.917 | **0.049** | 8.745 | 5.787 | 2.244 |
| 제안 방법 | **31.857** | **0.918** | 0.050 | **8.445** | **6.050** | **2.216** |

## 실행

환경 설치와 데이터 준비는 [원저자의 설명](docs/README_original.md)을 따릅니다. CUDA GPU가 필요합니다. [syncnet_python](https://github.com/joonson/syncnet_python)에서 받은 `syncnet_v2.model`을 `syncnet/`에 저장합니다.

```bash
# 1. 음성 feature 추출
python syncnet/extract_syncnet_mfcc.py --wav data/obama/aud.wav --out syncnet/obama_mfcc.npy

# 2. 영상과 음성의 시간 차이 확인 (인물마다 다름)
python -m syncnet.find_offset --data_dir data/obama --mfcc syncnet/obama_mfcc.npy

# 3. 학습 (Coarse 단계는 기존과 같고, Fine 단계에 논문의 방법을 적용)
python train.py -s data/obama --model_path output/obama_aisp2026 --configs arguments/64_dim_1_transformer.py \
  --aisp2026 --sync_mfcc syncnet/obama_mfcc.npy --sync_audio_offset 6

# 4. 렌더링
python render.py -s data/obama --model_path output/obama_aisp2026 --configs arguments/64_dim_1_transformer.py \
  --iteration 10000 --batch 32
```

`--aisp2026`을 빼면 기존 GaussianTalker와 같은 방식으로 학습합니다. `deformation.pth`에는 LoRA를 더한 가중치를 저장하므로 렌더링 코드는 원본 그대로 사용합니다. LoRA만 따로 저장한 파일은 `lora.pth`입니다.

`--sync_audio_offset`의 기본값 6은 Obama 영상에서 구한 값입니다. 다른 인물은 2단계에서 구한 값을 넣어야 합니다.

## 확인한 범위

- `tests/`: LoRA를 추가한 직후의 출력이 기존과 같은지, 두 손실이 식과 같은지, 각 손실이 정해진 파라미터만 업데이트하는지 CPU에서 확인합니다. 렌더러와 데이터는 작은 가짜로 대신합니다.
- 실제 데이터와 GPU를 사용한 학습, 렌더링, 논문 수치 재현은 확인하지 않았습니다.
- 평가 지표(LSE-C/D, TWE 등)를 계산하는 코드는 포함하지 않습니다.

## 출처와 라이선스

- 원본: Cho et al., *GaussianTalker: Real-Time High-Fidelity Talking Head Synthesis with Audio-Driven 3D Gaussian Splatting*, ACM MM 2024. [코드](https://github.com/joungbinlee/GaussianTalker) · [논문](https://arxiv.org/abs/2404.16012v2)
- [LICENSE.md](LICENSE.md)의 Gaussian-Splatting License에 따라 **비상업적 연구와 평가 목적으로만** 사용할 수 있습니다.
- `syncnet/SyncNetModel.py`는 [syncnet_python](https://github.com/joonson/syncnet_python)의 코드이며, 라이선스는 [syncnet/LICENSE.syncnet_python.md](syncnet/LICENSE.syncnet_python.md)에 있습니다.
