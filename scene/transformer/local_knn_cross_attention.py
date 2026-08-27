import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from scene.transformer.layer_norm import LayerNorm
from scene.transformer.position_wise_feed_forward import PositionwiseFeedForward


class LocalKNNMultiHeadAttention(nn.Module):
    """
    Query-indexed local cross-attention.

    Q source:
        [B, N, D]

    K/V source:
        [N, C, D]

    where C = num_canonicals * knn_k and each query i owns its own local
    candidate set. Q/K/V are still projected with learned W_Q/W_K/W_V exactly
    before scaled dot-product attention.

    Candidate order is required to be:
        canonical 0 KNNs, canonical 1 KNNs, ..., canonical K-1 KNNs.

    The full [B,H,N,C] attention tensor is never retained. Instead, the module
    returns only frame/query-level canonical mass [B,N,num_clusters], obtained
    by summing the KNN probabilities inside each canonical and averaging heads.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        q_chunk_size: int,
        num_clusters: int,
        knn_k: int,
        checkpoint_attention: bool = True,
    ):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_head={n_head}")
        if q_chunk_size <= 0:
            raise ValueError("q_chunk_size must be > 0")
        if num_clusters <= 0:
            raise ValueError("num_clusters must be > 0")
        if knn_k <= 0:
            raise ValueError("knn_k must be > 0")

        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.d_head = self.d_model // self.n_head
        self.q_chunk_size = int(q_chunk_size)
        self.num_clusters = int(num_clusters)
        self.knn_k = int(knn_k)
        self.candidates_per_query = self.num_clusters * self.knn_k
        self.checkpoint_attention = bool(checkpoint_attention)

        # Same learned Q/K/V projections as the baseline attention.
        self.w_q = nn.Linear(self.d_model, self.d_model)
        self.w_k = nn.Linear(self.d_model, self.d_model)
        self.w_v = nn.Linear(self.d_model, self.d_model)
        self.w_concat = nn.Linear(self.d_model, self.d_model)

    def _split_q(self, x):
        # [B,N,D] -> [B,H,N,Dh]
        B, N, D = x.shape
        return x.view(B, N, self.n_head, self.d_head).permute(0, 2, 1, 3)

    def _split_local_kv(self, x):
        # [N,C,D] -> [H,N,C,Dh]
        N, C, D = x.shape
        return x.view(N, C, self.n_head, self.d_head).permute(2, 0, 1, 3)

    def _concat(self, x):
        # [B,H,N,Dh] -> [B,N,D]
        B, H, N, Dh = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(B, N, H * Dh)

    def _attend_chunk(self, q_proj, k_proj, v_proj):
        """
        q_proj: [B,H,Q,Dh]
        k_proj: [H,Q,C,Dh]
        v_proj: [H,Q,C,Dh]
        """
        score = torch.einsum("bhqd,hqcd->bhqc", q_proj, k_proj)
        score = score / math.sqrt(self.d_head)
        prob = torch.softmax(score, dim=-1)

        out = torch.einsum("bhqc,hqcd->bhqd", prob, v_proj)
        out = self.w_concat(self._concat(out))

        # [B,H,Q,C] -> [B,H,Q,Kcluster,KNN] -> [B,Q,Kcluster]
        B, H, Q, C = prob.shape
        if C != self.candidates_per_query:
            raise RuntimeError(
                f"candidate count mismatch: got {C}, expected {self.candidates_per_query}"
            )
        cluster_mass = prob.reshape(
            B, H, Q, self.num_clusters, self.knn_k
        ).sum(dim=-1).mean(dim=1)
        return out, cluster_mass

    def forward(self, q, k_source, v_source):
        if q.dim() != 3:
            raise ValueError(f"Q must be [B,N,D], got {q.shape}")
        if k_source.dim() != 3 or v_source.dim() != 3:
            raise ValueError(
                f"Local K/V must be [N,C,D], got {k_source.shape}, {v_source.shape}"
            )
        if k_source.shape != v_source.shape:
            raise ValueError(f"K/V shape mismatch: {k_source.shape} vs {v_source.shape}")
        if q.shape[1] != k_source.shape[0]:
            raise ValueError(
                f"Q count {q.shape[1]} != local K/V query count {k_source.shape[0]}"
            )
        if q.shape[-1] != self.d_model or k_source.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected D={self.d_model}, got Q={q.shape[-1]}, K={k_source.shape[-1]}"
            )
        if k_source.shape[1] != self.candidates_per_query:
            raise ValueError(
                f"Expected {self.candidates_per_query} local candidates/query, "
                f"got {k_source.shape[1]}"
            )

        q_proj_all = self._split_q(self.w_q(q))
        k_proj_all = self._split_local_kv(self.w_k(k_source))
        v_proj_all = self._split_local_kv(self.w_v(v_source))

        out_chunks = []
        mass_chunks = []
        N = q.shape[1]

        for start in range(0, N, self.q_chunk_size):
            end = min(start + self.q_chunk_size, N)

            q_proj = q_proj_all[:, :, start:end, :]
            k_proj = k_proj_all[:, start:end, :, :]
            v_proj = v_proj_all[:, start:end, :, :]

            if self.training and self.checkpoint_attention:
                try:
                    out, mass = checkpoint(
                        self._attend_chunk,
                        q_proj,
                        k_proj,
                        v_proj,
                        use_reentrant=False,
                    )
                except TypeError:
                    out, mass = checkpoint(
                        self._attend_chunk,
                        q_proj,
                        k_proj,
                        v_proj,
                    )
            else:
                out, mass = self._attend_chunk(q_proj, k_proj, v_proj)

            out_chunks.append(out)
            mass_chunks.append(mass)

        return torch.cat(out_chunks, dim=1), torch.cat(mass_chunks, dim=1)


class LocalKNNSpatialAttentionLayer(nn.Module):
    """
    Baseline transformer order:
      local cross-attention -> dropout -> residual -> LayerNorm
      -> FFN -> dropout -> residual -> LayerNorm
    """

    def __init__(
        self,
        args,
        num_clusters,
        knn_k,
        q_chunk_size=8192,
        checkpoint_attention=True,
    ):
        super().__init__()
        self.enc_dec_attention = LocalKNNMultiHeadAttention(
            d_model=args.d_model,
            n_head=args.n_head,
            q_chunk_size=q_chunk_size,
            num_clusters=num_clusters,
            knn_k=knn_k,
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
        x, cluster_mass = self.enc_dec_attention(
            q=x,
            k_source=key_source,
            v_source=value_source,
        )
        x = self.dropout1(x)
        x = self.norm1(x + residual)

        residual = x
        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + residual)
        return x, cluster_mass


class LocalKNNSpatialAttentionModule(nn.Module):
    """N-layer baseline-style transformer over per-query KNN candidate memories."""

    def __init__(
        self,
        args,
        num_clusters,
        knn_k,
        q_chunk_size=8192,
        checkpoint_attention=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LocalKNNSpatialAttentionLayer(
                    args,
                    num_clusters=num_clusters,
                    knn_k=knn_k,
                    q_chunk_size=q_chunk_size,
                    checkpoint_attention=checkpoint_attention,
                )
                for _ in range(args.n_layer)
            ]
        )

    def forward(self, x, key_source, value_source):
        cluster_mass = None
        for layer in self.layers:
            x, cluster_mass = layer(x, key_source, value_source)
        return x, cluster_mass
