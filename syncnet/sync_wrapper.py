"""
SyncNetWrapper

원본 SyncNetModel.py의 S 클래스와 forward_lip()/forward_aud()를 전혀 수정하지 않고
그대로 불러와서 video/audio embedding을 뽑는 wrapper.

- CNN 연산 자체는 원본 로직 그대로 (S.forward_lip, S.forward_aud)
- pretrained weight(syncnet_v2.model) 그대로 로드
- 여기서 하는 일은 오직: 모델 로드 + freeze(eval + requires_grad=False) + 함수 호출을 감싸는 것뿐
"""

import torch
import torch.nn as nn

from syncnet.SyncNetModel import S


class SyncNetWrapper(nn.Module):
    def __init__(self, ckpt_path, device=None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = S()
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        missing, unexpected = self.model.load_state_dict(checkpoint, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"SyncNet checkpoint 로드 불일치: missing={missing}, unexpected={unexpected}"
            )

        self.model.to(self.device)

        # SyncNet은 완전히 freeze — eval + requires_grad=False 둘 다 적용
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def get_video_embedding(self, video_input):
        """
        video_input: [B,3,5,224,224] (build_syncnet_video_input의 출력)
        반환: [B, num_layers_in_fc_layers] (기본 1024)

        주의: no_grad를 쓰지 않는다 — SyncNet 파라미터는 requires_grad=False로 이미 고정되어
        업데이트되지 않지만, LoRA 학습에서는 이 forward를 통과해 GaussianTalker(렌더링) 쪽으로
        gradient가 흘러야 하므로 autograd 그래프는 유지해야 한다.
        """
        return self.model.forward_lip(video_input.to(self.device))

    def get_audio_embedding(self, audio_input):
        """
        audio_input: [B,1,13,20] (get_mfcc_segment의 출력)
        반환: [B, num_layers_in_fc_layers] (기본 1024)
        """
        return self.model.forward_aud(audio_input.to(self.device))
