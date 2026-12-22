"""Cross-attention 블록(attention과 feed-forward)의 Linear에 LoRA를 추가한다."""
import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("w_q", "w_k", "w_v", "w_concat", "linear1", "linear2")


class LoRALinear(nn.Linear):
    """W x + (alpha / rank) * B A x.

    기존 weight와 bias를 그대로 공유하므로 이름과 optimizer 등록이 바뀌지 않는다.
    B를 0으로 초기화해 추가한 직후의 출력은 기존 모델과 같다.
    """

    def __init__(self, base, rank, alpha):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(self.weight.new_empty(rank, self.in_features))
        self.lora_B = nn.Parameter(self.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling

    def delta(self):
        return (self.lora_B @ self.lora_A) * self.scaling


def add_lora(attention_root, rank=4, alpha=1.0, targets=TARGETS):
    """attention_root 안의 대상 Linear를 LoRALinear로 바꾸고 LoRA 파라미터를 반환한다."""
    if rank < 1:
        raise ValueError("rank는 1 이상이어야 합니다.")
    replaced = []
    for module in list(attention_root.modules()):
        for name in targets:
            child = getattr(module, name, None)
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                layer = LoRALinear(child, rank, alpha)
                setattr(module, name, layer)
                replaced.append(layer)
    if not replaced:
        raise ValueError(f"LoRA를 추가할 Linear를 찾지 못했습니다: {targets}")
    return [p for layer in replaced for p in (layer.lora_A, layer.lora_B)]


def lora_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def merged_state_dict(model):
    """LoRA를 기존 가중치에 더한 state dict. 원본 render.py로 그대로 불러올 수 있다."""
    state = {k: v for k, v in model.state_dict().items() if "lora_" not in k}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            key = f"{name}.weight" if name else "weight"
            state[key] = (module.weight + module.delta()).detach()
    return state


@contextmanager
def train_only(all_params, selected):
    """블록 안에서 selected만 gradient를 계산하고, 끝나면 원래 설정으로 되돌린다."""
    all_params = list(all_params)
    chosen = {id(p) for p in selected}
    before = [p.requires_grad for p in all_params]
    try:
        for p, flag in zip(all_params, before):
            p.requires_grad_(flag and id(p) in chosen)
        yield
    finally:
        for p, flag in zip(all_params, before):
            p.requires_grad_(flag)
