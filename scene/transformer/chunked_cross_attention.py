import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from scene.transformer.layer_norm import LayerNorm
from scene.transformer.position_wise_feed_forward import PositionwiseFeedForward


class ChunkedMultiHeadAttention(nn.Module):
    """
    Baseline-compatible multi-head cross attention with exact Q chunking.

    The parameterization is intentionally the same as the baseline
    MultiHeadAttention:
        w_q, w_k, w_v, w_concat

    Difference from the baseline implementation:
      1) K/V are projected once per layer/forward.
      2) Q is processed in chunks along the query-length dimension.
      3) full attention-score tensors are never returned/stored.
      4) during training, each Q-chunk attention is activation-checkpointed so
         the per-chunk score/probability matrix is not retained until backward.

    This preserves the same attention equation:
        softmax(Q K^T / sqrt(d_head)) V
    over the full K/V memory for every query token.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        q_chunk_size: int = 128,
        checkpoint_attention: bool = True,
    ):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_head={n_head}")
        if q_chunk_size <= 0:
            raise ValueError("q_chunk_size must be > 0")

        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.d_head = self.d_model // self.n_head
        self.q_chunk_size = int(q_chunk_size)
        self.checkpoint_attention = bool(checkpoint_attention)

        # Keep the exact baseline parameter structure/names.
        self.w_q = nn.Linear(self.d_model, self.d_model)
        self.w_k = nn.Linear(self.d_model, self.d_model)
        self.w_v = nn.Linear(self.d_model, self.d_model)
        self.w_concat = nn.Linear(self.d_model, self.d_model)

    def split(self, tensor: torch.Tensor) -> torch.Tensor:
        """[B, L, D] -> [B, H, L, D/H], identical to baseline."""
        batch_size, length, d_model = tensor.size()
        d_tensor = d_model // self.n_head
        return tensor.view(batch_size, length, self.n_head, d_tensor).transpose(1, 2)

    def concat(self, tensor: torch.Tensor) -> torch.Tensor:
        """[B, H, L, Dh] -> [B, L, D], identical to baseline."""
        batch_size, head, length, d_tensor = tensor.size()
        d_model = head * d_tensor
        return tensor.transpose(1, 2).contiguous().view(batch_size, length, d_model)

    def project_kv(self, k_source: torch.Tensor, v_source: torch.Tensor):
        """
        Project K/V exactly once.

        k_source/v_source may be:
            [M, D]       (shared memory bank)
            [1, M, D]    (shared memory bank with batch dim)
            [B, M, D]    (batch-specific memory; supported but not used here)
        """
        if k_source.dim() == 2:
            k_source = k_source.unsqueeze(0)
        if v_source.dim() == 2:
            v_source = v_source.unsqueeze(0)

        if k_source.dim() != 3 or v_source.dim() != 3:
            raise ValueError(
                f"K/V source must be 2D or 3D, got {k_source.shape}, {v_source.shape}"
            )
        if k_source.shape[-1] != self.d_model or v_source.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected K/V feature dim {self.d_model}, got "
                f"{k_source.shape[-1]} and {v_source.shape[-1]}"
            )
        if k_source.shape[:-1] != v_source.shape[:-1]:
            raise ValueError(
                f"K/V source shape mismatch: {k_source.shape} vs {v_source.shape}"
            )

        k_proj = self.split(self.w_k(k_source))
        v_proj = self.split(self.w_v(v_source))
        return k_proj, v_proj

    def _attend_preprojected(
        self,
        q_chunk: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
    ) -> torch.Tensor:
        """Attention for one Q chunk against the full preprojected K/V bank."""
        q_proj = self.split(self.w_q(q_chunk))  # [B,H,C,Dh]

        # k_proj/v_proj are normally [1,H,M,Dh]. torch.matmul broadcasts the
        # batch dimension to B without physically repeating the bank.
        score = torch.matmul(q_proj, k_proj.transpose(2, 3)) / math.sqrt(self.d_head)
        prob = torch.softmax(score, dim=-1)
        out = torch.matmul(prob, v_proj)
        out = self.concat(out)
        out = self.w_concat(out)
        return out

    def forward(
        self,
        q: torch.Tensor,
        k_source: torch.Tensor,
        v_source: torch.Tensor,
        mask=None,
    ):
        if mask is not None:
            raise NotImplementedError(
                "Stage2 V1 canonical attention does not use an attention mask."
            )
        if q.dim() != 3:
            raise ValueError(f"Q must be [B,N,D], got {q.shape}")
        if q.shape[-1] != self.d_model:
            raise ValueError(f"Expected Q feature dim {self.d_model}, got {q.shape[-1]}")

        k_proj, v_proj = self.project_kv(k_source, v_source)

        outputs = []
        n_query = q.shape[1]
        for start in range(0, n_query, self.q_chunk_size):
            end = min(start + self.q_chunk_size, n_query)
            q_chunk = q[:, start:end, :]

            if self.training and self.checkpoint_attention:
                # Checkpoint only the huge attention operation. K/V are projected
                # once outside the loop and shared by every Q chunk.
                try:
                    out_chunk = checkpoint(
                        self._attend_preprojected,
                        q_chunk,
                        k_proj,
                        v_proj,
                        use_reentrant=False,
                    )
                except TypeError:
                    # Compatibility with older PyTorch versions.
                    out_chunk = checkpoint(
                        self._attend_preprojected,
                        q_chunk,
                        k_proj,
                        v_proj,
                    )
            else:
                out_chunk = self._attend_preprojected(q_chunk, k_proj, v_proj)

            outputs.append(out_chunk)

        out = torch.cat(outputs, dim=1)
        # We intentionally do not return the full [B,H,N,M] attention tensor.
        return out, None


class ChunkedSpatialAttentionLayer(nn.Module):
    """
    Exact baseline transformer-layer order:

        CrossAttention
        -> Dropout
        -> Residual Add
        -> LayerNorm
        -> FFN
        -> Dropout
        -> Residual Add
        -> LayerNorm
    """

    def __init__(self, args, q_chunk_size=128, checkpoint_attention=True):
        super().__init__()
        self.enc_dec_attention = ChunkedMultiHeadAttention(
            d_model=args.d_model,
            n_head=args.n_head,
            q_chunk_size=q_chunk_size,
            checkpoint_attention=checkpoint_attention,
        )
        self.norm1 = LayerNorm(d_model=args.d_model)
        self.dropout1 = nn.Dropout(p=args.drop_prob)

        self.ffn = PositionwiseFeedForward(
            d_model=args.d_model,
            hidden=args.ffn_hidden,
            drop_prob=args.drop_prob,
        )
        self.norm2 = LayerNorm(d_model=args.d_model)
        self.dropout2 = nn.Dropout(p=args.drop_prob)

    def forward(self, x, key_source, value_source):
        residual = x
        x, _ = self.enc_dec_attention(
            q=x,
            k_source=key_source,
            v_source=value_source,
            mask=None,
        )
        x = self.dropout1(x)
        x = self.norm1(x + residual)

        residual = x
        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + residual)
        return x


class ChunkedSpatialAttentionModule(nn.Module):
    """Baseline n-layer transformer topology with canonical K/V memory."""

    def __init__(self, args, q_chunk_size=128, checkpoint_attention=True):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ChunkedSpatialAttentionLayer(
                    args,
                    q_chunk_size=q_chunk_size,
                    checkpoint_attention=checkpoint_attention,
                )
                for _ in range(args.n_layer)
            ]
        )

    def forward(self, x, key_source, value_source):
        for layer in self.layers:
            x = layer(x, key_source, value_source)
        return x, None
