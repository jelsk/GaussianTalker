"""논문 방법의 학습 인자."""
import os


def add_arguments(parser):
    group = parser.add_argument_group("AISP 2026")
    group.add_argument("--aisp2026", action="store_true", help="Fine 단계를 논문의 방법으로 학습")
    group.add_argument("--lora_rank", type=int, default=4)
    group.add_argument("--lora_alpha", type=float, default=1.0)
    group.add_argument("--lambda_sync", type=float, default=0.5)
    group.add_argument("--lambda_temp", type=float, default=0.5)
    # 논문 결과를 낸 실험은 매 iteration마다 복원 -> LoRA 순서로 업데이트했다.
    group.add_argument("--lora_interval", type=int, default=1, help="기존 파라미터를 몇 번 업데이트할 때마다 LoRA를 1번 업데이트할지")
    # 아래 값은 당시 설정을 확인하지 못해 다시 구현하면서 정했다.
    group.add_argument("--window_batch", type=int, default=6, help="LoRA 업데이트에 사용할 5프레임 구간의 수")
    group.add_argument("--sync_mfcc", type=str, default="", help="syncnet/extract_syncnet_mfcc.py로 만든 .npy")
    group.add_argument("--syncnet_ckpt", type=str, default="syncnet/syncnet_v2.model")
    group.add_argument("--sync_audio_offset", type=int, default=6, help="음성 위치 보정(프레임). Obama에서 구한 값")


def check_arguments(args):
    if not args.aisp2026:
        return
    for name in ("sync_mfcc", "syncnet_ckpt"):
        if not os.path.isfile(getattr(args, name)):
            raise FileNotFoundError(f"--{name} 파일이 없습니다: {getattr(args, name)!r}")
    if args.lora_interval < 1 or args.window_batch < 1:
        raise ValueError("--lora_interval과 --window_batch는 1 이상이어야 합니다.")
    if args.start_checkpoint:
        raise ValueError("--aisp2026은 --start_checkpoint를 지원하지 않습니다.")
