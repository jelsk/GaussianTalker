# Facial Attribute–Gaussian Correspondence

[GaussianTalker](https://github.com/joungbinlee/GaussianTalker)(ACM MM 2024)를 바탕으로, 음성·눈·시점 조건이 각각 관련된 3D Gaussian을 직접 참조하도록 attention 구조를 바꿔 본 연구 코드입니다.

- 기간: 2026.06 ~ 2026.08, 가톨릭대학교 컴퓨터 비전 연구실
- 담당: 기존 attention 구조 분석, 새 attention 설계와 실험
- 결과: 눈과 시점은 기존 모델처럼 움직임을 생성했지만, **입술은 음성에 맞는 상태를 명확하게 선택하지 못하고 평균적인 움직임을 생성했습니다.**

같은 시기에 진행한 SyncNet 파인튜닝 실험은 [`research-syncnet`](https://github.com/jelsk/GaussianTalker/tree/research-syncnet) 브랜치에 따로 정리했습니다.

이 저장소는 AISP 2026 논문의 LoRA 방식과 다른 연구이며, 논문 코드는 포함하지 않습니다. 원저자의 설명은 [docs/README_original.md](docs/README_original.md)에 있습니다.

## 폴더 구조

```text
train.py, render.py   기존 GaussianTalker 학습과 렌더링
scene/, utils/ 등      기존 GaussianTalker 모듈 (scene/transformer/에 가까운 Gaussian만 참조하는 attention 추가)
preprocess/           입술·눈·시점 상태 구분, 입술·눈 영역의 Gaussian 선택
stage1/               상태별 기준 Gaussian 학습
stage2/               attention 3개를 사용하는 기본 구조
experiments/          추가 실험 (실험마다 model.py, train.py, render.py)
diagnostics/          학습된 모델과 음성 feature를 분석하는 코드와 결과
archive/              이전 단계의 실험과 코드 생성 스크립트
```

## 1. 문제 정의

GaussianTalker는 기준 얼굴(canonical 3D Gaussian) 하나에서 음성, 눈, 시점에 따른 변형을 함께 예측합니다. 입술·눈·시점 상태별로 기준 Gaussian을 따로 구성하고 각 조건이 대응하는 Gaussian을 직접 선택하게 하면, 조건과 얼굴 움직임의 대응을 더 명확하게 학습할 수 있다고 가정했습니다.

## 2. 상태별 기준 Gaussian 구성

| 구분 | 상태를 나누는 기준 | 상태 수 | 사용하는 Gaussian |
|---|---|---:|---|
| 입술 | 3DMM 입 모양을 K-means로 구분 (닫힘 → 크게 벌림) | 7 | 입술 영역 |
| 눈 | AU45(눈 감김 정도) 0.5와 0.99를 기준으로 구분 | 3 | 눈 영역 |
| 시점 | 머리 회전을 K-means로 구분 | 4 | 얼굴 전체 |

## 3. Attention 구조

입술, 눈, 시점의 attention을 3개로 분리했습니다. 코드는 `stage2/model.py`에 있습니다.

| Attention | Query | Key / Value |
|---|---|---|
| 입술 | 입술 위치의 feature + 음성 feature | 입술 상태 7개의 Gaussian feature |
| 눈 | 눈 위치의 feature + 눈 feature | 눈 상태 3개의 Gaussian feature |
| 시점 | 얼굴 전체 위치의 feature + 카메라 feature | 시점 상태 4개에서 각각 가까운 Gaussian 8개의 feature |

- **Gaussian feature:** 각 Gaussian의 xyz 위치에서 기존 모델의 tri-plane(3차원 위치의 feature를 평면 여러 개에 저장한 구조)으로 얻은 64차원 값입니다. Value는 이 값을 그대로 쓰고, Key는 상태 번호 embedding을 함께 넣어 변환합니다.
- **결합:** 입술과 눈의 출력은 각각 시점 출력과 합치고, 나머지 얼굴은 시점 출력을 사용합니다.
- **손실:** 전체 얼굴의 L1, perceptual, SSIM 손실과 입술 영역의 L1 손실을 사용합니다.

## 4. 결과

- **눈과 시점:** 기존 모델처럼 눈 깜빡임과 머리·시점 움직임을 생성했습니다.
- **입술:** 음성에 대응하는 Gaussian을 명확하게 선택하지 못하고, 복원 손실을 만족하는 평균적인 움직임을 생성했습니다.

### 추가 실험

입술 문제를 해결하기 위해 다음 구조와 손실을 시도했습니다.

| 실험 | 바꾼 점 | 학습 | 렌더링 |
|---|---|---|---|
| ResFix | attention의 residual 입력에서 조건 feature를 제외 | `experiments/resfix/train.py` | `experiments/resfix/render.py` |
| MatrixQuery | 입술 Query를 위치별 64×64 행렬과 음성 feature의 곱으로 변경 | `experiments/matrixquery/train.py` | `experiments/matrixquery/render.py` |
| LipOpen | 입 벌림 정도에 대한 손실 추가 | `experiments/lipopen/train.py` | MatrixQuery와 구조가 같음 |
| LipHead | 입술 위치 변화만 예측하는 출력층 추가 | `experiments/liphead/train.py` | 전용 코드 없음 |
| Router | 음성으로 입술 상태 1개를 예측해 해당 Gaussian만 참조 | `experiments/router/train.py` | `experiments/router/render.py` |
| Router Oracle | 정답 상태를 직접 입력하는 진단 실험 | `experiments/router_oracle/train.py` | `experiments/router_oracle/render.py` |

마지막으로 Gaussian feature를 Query로 두고 cross-attention 4개로 대응하는 음성을 선택하는 구조를 시도했습니다. 이 구조도 평균적인 움직임으로 수렴해 연구를 마무리했습니다. **이 구조의 코드는 남아 있지 않아 저장소에 포함하지 않습니다.**

그 전 단계의 실험은 `archive/`에 있습니다.

### 진단: 음성으로 입술 상태를 구분할 수 있는가

학습된 음성 feature만으로 7개 입술 상태를 구분할 수 있는지 작은 분류기(MLP)로 확인했습니다. Obama 영상 1개의 7,272프레임을 사용했고, ResFix 체크포인트에서 측정한 값입니다.

| 검증 데이터 | Top-1 정확도 | 무작위 선택 |
|---|---:|---:|
| 무작위로 나눈 20% | 31.0% | 14.3% |
| 영상의 마지막 20% | 28.5% | 14.3% |

무작위보다는 높지만 상태를 정확하게 고르기에는 낮습니다. 원본 기록은 `diagnostics/results/audio_to_geolip_k7_consistency/results_k7_consistency.json`에 있습니다.

## 5. 실행 순서

환경 설치와 데이터 준비는 [원저자의 설명](docs/README_original.md)을 따릅니다. CUDA GPU가 필요하며, 모든 명령은 저장소 최상위 폴더에서 실행합니다.

```bash
CFG=arguments/64_dim_1_transformer.py
S1=stage1_canonical/obama/frozen_geometry
C=cluster_outputs/obama
BASE=<기존 모델 폴더>/point_cloud/coarse_iteration_<번호>

# 1. 기존 GaussianTalker 학습
python train.py -s data/obama --model_path <기존 모델 폴더> --configs $CFG

# 2. 프레임을 입술, 눈, 시점 상태로 구분
python -m preprocess.cluster_geolip_3dmm --data_dir data/obama --num_clusters 7 --out_root $C/geolip_cluster_k7
python -m preprocess.eye_cluster -s data/obama --output_dir $C/eye_cluster/train
python -m preprocess.view_cluster -s data/obama --num_clusters 4 --output_dir $C/view_cluster/train

# 3. 상태별 기준 Gaussian 학습
python -m stage1.train -s data/obama --modality lip --num_clusters 7 \
  --cluster_dir $C/geolip_cluster_k7/train --model_path $S1/geolip_k7 --baseline_canonical_dir $BASE --configs $CFG
python -m stage1.train -s data/obama --modality eye --baseline_canonical_dir $BASE --configs $CFG
python -m stage1.train -s data/obama --modality view --baseline_canonical_dir $BASE --configs $CFG

# 4. 입술과 눈 영역의 Gaussian 선택
python -m preprocess.build_semantic_masks --data_dir data/obama \
  --model_dir data_utils/face_tracking/3DMM --baseline_ply $BASE/point_cloud.ply --stage1_root $S1 \
  --lip_name geolip_k7 --lip_num_clusters 7 --lip_cluster_dir $C/geolip_cluster_k7/train --stage1_iteration -1

# 5. 학습과 렌더링 (전용 렌더링 코드가 있는 MatrixQuery 예시)
python -m experiments.matrixquery.train -s data/obama --baseline_canonical_dir $BASE \
  --model_path output/obama_matrixq --configs $CFG
python -m experiments.matrixquery.render -s data/obama --baseline_canonical_dir $BASE \
  --model_path output/obama_matrixq --iteration 10000 --configs $CFG
```

이 순서는 코드의 인자와 입출력 폴더를 확인해 정리한 것이며, **정리한 뒤 전체 과정을 다시 실행하지는 않았습니다.**

## 한계

- 마지막으로 시도한 구조의 코드가 없어, 위 표의 실험까지만 코드로 확인할 수 있습니다.
- 데이터와 체크포인트가 없어 이 저장소만으로 결과를 바로 재현할 수 없습니다.
- 기존 모델과 비교한 PSNR, LSE-C/D 등의 수치는 포함하지 않습니다.
- 진단은 인물 1명의 영상에서만 진행했습니다.

정리하면서 내용이 같거나 사용하지 않는 파일 6개를 삭제하고, 다음 내용을 보완했습니다.

- `experiments/router/train.py`: 누락된 파일을 `archive/generators/make_router_v1_experiment.py`로 다시 생성했습니다. 함께 생성되는 모델과 렌더링 파일은 기존 파일과 같습니다.
- 입술 상태 7개의 영역을 선택하는 코드가 없어 4단계 스크립트에 `--lip_name`, `--lip_num_clusters`를 추가했습니다. 연구 당시 사용한 코드와 같은지는 확인하지 못했습니다.

- 파일을 위 폴더 구조로 옮기고 이름을 줄였습니다. import와 경로만 바꾸었고 모델과 손실 계산은 바꾸지 않았습니다.
- `archive/generators/`의 스크립트는 정리 전 파일 위치를 기준으로 작성한 기록이며, 현재 구조에서는 실행되지 않습니다.

정리 전 상태는 `archive/original-2026-08` 태그에 있습니다.

## 출처와 라이선스

- 원본: Cho et al., *GaussianTalker: Real-Time High-Fidelity Talking Head Synthesis with Audio-Driven 3D Gaussian Splatting*, ACM MM 2024. [코드](https://github.com/joungbinlee/GaussianTalker) · [논문](https://arxiv.org/abs/2404.16012v2)
- 원본 코드의 마지막 커밋은 `250fb93`이며, 그 이후가 이 연구에서 추가한 내용입니다.
- [LICENSE.md](LICENSE.md)의 Gaussian-Splatting License에 따라 **비상업적 연구와 평가 목적으로만** 사용할 수 있습니다.
