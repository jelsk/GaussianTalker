import glob
import os
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from plyfile import PlyData
from torch.utils.checkpoint import checkpoint

from scene.networks import AudioNet, AudioAttNet, MLP
from scene.transformer.layer_norm import LayerNorm
from scene.transformer.local_knn_cross_attention import LocalKNNSpatialAttentionModule
from scene.transformer.position_wise_feed_forward import PositionwiseFeedForward
from utils.general_utils import build_rotation
from utils.graphics_utils import batch_quaternion_multiply


SCRIPT_VERSION = "2026-08-24-geolip-k7-keyid-resfix-richv-v1"

# Logical branch K. Lip is the new geometry-based GeoLip bank.
MODALITY_K = {"lip": 7, "eye": 3, "view": 4}

# Stage1 folders under <stage1_root>.
STAGE1_SUBDIR = {"lip": "geolip_k7", "eye": "eye", "view": "view"}


def _load_semantic_indices(path: str, num_points: int, device: torch.device, label: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    idx = np.load(path)
    idx = np.asarray(idx)
    if idx.ndim != 1:
        raise RuntimeError(f"{label}: expected 1D semantic indices, got {idx.shape}")
    if idx.size == 0:
        raise RuntimeError(f"{label}: semantic index set is empty")
    if not np.issubdtype(idx.dtype, np.integer):
        raise RuntimeError(f"{label}: semantic indices must be integer, got {idx.dtype}")
    idx = idx.astype(np.int64, copy=False)
    if int(idx.min()) < 0 or int(idx.max()) >= int(num_points):
        raise RuntimeError(
            f"{label}: semantic index range [{int(idx.min())},{int(idx.max())}] "
            f"is invalid for PLY with {num_points} points"
        )
    if len(np.unique(idx)) != len(idx):
        raise RuntimeError(f"{label}: semantic indices contain duplicates")
    return torch.from_numpy(idx).to(device=device, dtype=torch.long)


def _xavier_linear_init(module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight, gain=1.0)


def _normalize_xyz(xyz: torch.Tensor, xyz_min: torch.Tensor, xyz_max: torch.Tensor):
    denom = (xyz_max - xyz_min).clamp_min(1e-8)
    return 2.0 * (xyz - xyz_min) / denom - 1.0


def _load_xyz_from_ply(ply_path: str, device: torch.device):
    plydata = PlyData.read(ply_path)
    elem = plydata.elements[0]
    xyz = np.stack(
        [np.asarray(elem["x"]), np.asarray(elem["y"]), np.asarray(elem["z"])],
        axis=1,
    ).astype(np.float32)
    return torch.from_numpy(xyz).to(device=device)



def _rotation_quaternion_to_6d(
    rotation_q: torch.Tensor,
) -> torch.Tensor:
    """
    Gaussian raw quaternion [N,4]
      -> build_rotation()
      -> [N,3,3]
      -> first two matrix columns
      -> continuous rotation6D [N,6]
    """
    rot_m = build_rotation(rotation_q)
    return torch.cat(
        [
            rot_m[:, :, 0],
            rot_m[:, :, 1],
        ],
        dim=-1,
    )


def _load_geometry_from_ply(
    ply_path: str,
    device: torch.device,
):
    """
    Load the geometric attributes needed by RichV.

    xyz          : [N,3]
    raw_scaling  : [N,3]  (PLY scale_* raw parameter)
    raw_rotation : [N,4]  (PLY quaternion parameter)
    """
    plydata = PlyData.read(ply_path)
    elem = plydata.elements[0]

    xyz = np.stack(
        [
            np.asarray(elem["x"]),
            np.asarray(elem["y"]),
            np.asarray(elem["z"]),
        ],
        axis=1,
    ).astype(np.float32)

    scale_names = sorted(
        [
            p.name
            for p in elem.properties
            if p.name.startswith("scale_")
        ],
        key=lambda x: int(x.split("_")[-1]),
    )

    if len(scale_names) != 3:
        raise RuntimeError(
            f"Expected 3 scale fields in {ply_path}, "
            f"got {scale_names}"
        )

    scaling = np.stack(
        [np.asarray(elem[n]) for n in scale_names],
        axis=1,
    ).astype(np.float32)

    rot_names = sorted(
        [
            p.name
            for p in elem.properties
            if p.name.startswith("rot")
        ],
        key=lambda x: int(x.split("_")[-1]),
    )

    if len(rot_names) != 4:
        raise RuntimeError(
            f"Expected 4 rotation fields in {ply_path}, "
            f"got {rot_names}"
        )

    rotation = np.stack(
        [np.asarray(elem[n]) for n in rot_names],
        axis=1,
    ).astype(np.float32)

    xyz = torch.from_numpy(xyz).to(device=device)
    scaling = torch.from_numpy(scaling).to(device=device)
    rotation = torch.from_numpy(rotation).to(device=device)

    return xyz, scaling, rotation


def resolve_stage1_ply_paths(
    stage1_root: str,
    modality: str,
    num_clusters: int,
    iteration: int = -1,
) -> Tuple[List[str], int]:
    """
    Resolve Stage1 canonical PLYs.

    Lip is intentionally routed to:
      <stage1_root>/geolip_k7/cluster_XX/...

    Eye/View remain:
      <stage1_root>/eye/cluster_XX/...
      <stage1_root>/view/cluster_XX/...
    """
    if modality not in MODALITY_K:
        raise ValueError(f"Unknown modality: {modality}")

    modality_root = os.path.join(stage1_root, STAGE1_SUBDIR[modality])
    if not os.path.isdir(modality_root):
        raise FileNotFoundError(modality_root)

    if iteration < 0:
        common = None
        for k in range(num_clusters):
            pattern = os.path.join(
                modality_root,
                f"cluster_{k:02d}",
                "point_cloud",
                "coarse_iteration_*",
                "point_cloud.ply",
            )
            found = glob.glob(pattern)
            iters = set()
            for p in found:
                m = re.search(r"coarse_iteration_(\d+)", p)
                if m:
                    iters.add(int(m.group(1)))
            if not iters:
                raise FileNotFoundError(f"No Stage1 checkpoints found: {pattern}")
            common = iters if common is None else (common & iters)
        if not common:
            raise RuntimeError(
                f"No common Stage1 iteration across all {num_clusters} {modality} clusters"
            )
        iteration = max(common)

    paths = []
    for k in range(num_clusters):
        path = os.path.join(
            modality_root,
            f"cluster_{k:02d}",
            "point_cloud",
            f"coarse_iteration_{iteration}",
            "point_cloud.ply",
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        paths.append(path)
    return paths, int(iteration)


class GlobalCanonicalMultiHeadAttention(nn.Module):
    """
    Global cross-attention for Lip/Eye.

    Q: [B, Nq, 64]
    K/V source: [M, 64]

    There is NO xyz-KNN candidate restriction. The complete semantic canonical
    memory from all clusters is visible to every semantic query.

    W_Q/W_K/W_V/W_concat are learned exactly as in the existing local module.
    The attention matrix is not returned because cluster CE is disabled.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        q_chunk_size: int = 256,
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

        self.w_q = nn.Linear(self.d_model, self.d_model)
        self.w_k = nn.Linear(self.d_model, self.d_model)
        self.w_v = nn.Linear(self.d_model, self.d_model)
        self.w_concat = nn.Linear(self.d_model, self.d_model)

    def _split_q(self, x):
        # [B,N,D] -> [B,H,N,Dh]
        B, N, D = x.shape
        return x.view(B, N, self.n_head, self.d_head).permute(0, 2, 1, 3)

    def _split_kv(self, x):
        # [M,D] -> [H,M,Dh]
        M, D = x.shape
        return x.view(M, self.n_head, self.d_head).permute(1, 0, 2)

    def _concat(self, x):
        # [B,H,N,Dh] -> [B,N,D]
        B, H, N, Dh = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(B, N, H * Dh)

    def _attend_chunk(self, q_proj, k_proj, v_proj):
        # q_proj [B,H,Q,Dh], k/v [H,M,Dh]
        B = q_proj.shape[0]
        k = k_proj.unsqueeze(0).expand(B, -1, -1, -1)
        v = v_proj.unsqueeze(0).expand(B, -1, -1, -1)
        # PyTorch SDPA uses scaled dot-product attention and avoids retaining
        # the full global probability tensor when an efficient CUDA kernel is available.
        return F.scaled_dot_product_attention(
            q_proj,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )

    def forward(self, q, k_source, v_source):
        if q.dim() != 3:
            raise ValueError(f"Q must be [B,N,D], got {q.shape}")
        if k_source.dim() != 2 or v_source.dim() != 2:
            raise ValueError(
                f"Global K/V must be [M,D], got {k_source.shape}, {v_source.shape}"
            )
        if k_source.shape != v_source.shape:
            raise ValueError(f"K/V shape mismatch: {k_source.shape} vs {v_source.shape}")
        if q.shape[-1] != self.d_model or k_source.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected D={self.d_model}, got Q={q.shape[-1]}, K={k_source.shape[-1]}"
            )

        q_proj_all = self._split_q(self.w_q(q))
        k_proj = self._split_kv(self.w_k(k_source))
        v_proj = self._split_kv(self.w_v(v_source))

        chunks = []
        N = q.shape[1]
        for start in range(0, N, self.q_chunk_size):
            end = min(start + self.q_chunk_size, N)
            q_proj = q_proj_all[:, :, start:end, :]
            if self.training and self.checkpoint_attention:
                try:
                    out = checkpoint(
                        self._attend_chunk,
                        q_proj,
                        k_proj,
                        v_proj,
                        use_reentrant=False,
                    )
                except TypeError:
                    out = checkpoint(
                        self._attend_chunk,
                        q_proj,
                        k_proj,
                        v_proj,
                    )
            else:
                out = self._attend_chunk(q_proj, k_proj, v_proj)
            chunks.append(out)

        out = torch.cat(chunks, dim=2)
        return self.w_concat(self._concat(out))


class GlobalCanonicalAttentionLayer(nn.Module):
    """Same residual/LN/FFN topology as the current SimpleKV attention block."""

    def __init__(
        self,
        args,
        q_chunk_size=256,
        checkpoint_attention=True,
    ):
        super().__init__()
        self.enc_dec_attention = GlobalCanonicalMultiHeadAttention(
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
        x = self.enc_dec_attention(x, key_source, value_source)
        x = self.dropout1(x)
        x = self.norm1(x + residual)

        residual = x
        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + residual)
        return x


class GlobalCanonicalAttentionModule(nn.Module):
    def __init__(
        self,
        args,
        q_chunk_size=256,
        checkpoint_attention=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GlobalCanonicalAttentionLayer(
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
        return x



class GlobalSemanticMemoryBranch(nn.Module):
    """
    Lip / Eye global canonical memory.

    Query:
        Q = F_base + condition

    Key:
        [F(64), cluster_embedding(16)]
        -> KeyEncoder -> 64

    Value:
        [F(64), xyz_norm(3), raw_scaling(3), rotation6d(6)]
        -> ValueEncoder -> 64

    Retrieval:
        complete semantic bank; NO KNN

    First attention residual:
        Attention(Q,K,V) + F_base

    Therefore condition does not bypass attention through the
    first residual connection.
    """

    def __init__(
        self,
        args,
        modality: str,
        ply_paths: Sequence[str],
        frozen_tri_plane: nn.Module,
        semantic_index_paths: Sequence[str],
        xyz_min: torch.Tensor,
        xyz_max: torch.Tensor,
        cluster_embed_dim: int = 16,
        q_chunk_size: int = 256,
        checkpoint_attention: bool = True,
    ):
        super().__init__()

        self.modality = modality
        self.num_clusters = len(ply_paths)
        self.cluster_embed_dim = int(cluster_embed_dim)

        if semantic_index_paths is None:
            raise RuntimeError(
                f"{modality}: semantic_index_paths are required"
            )

        if len(semantic_index_paths) != self.num_clusters:
            raise RuntimeError(
                f"{modality}: semantic_index_paths length "
                f"{len(semantic_index_paths)} != "
                f"num_clusters {self.num_clusters}"
            )

        # ----------------------------------------------------
        # Key
        # ----------------------------------------------------
        self.cluster_embedding = nn.Embedding(
            self.num_clusters,
            self.cluster_embed_dim,
        )

        self.key_encoder = nn.Sequential(
            nn.Linear(
                64 + self.cluster_embed_dim,
                64,
            ),
            nn.ReLU(),
            nn.Linear(64, 64),
        )

        # ----------------------------------------------------
        # Rich Value
        #
        # 64 + 3 + 3 + 6 = 76
        # ----------------------------------------------------
        self.value_encoder = nn.Sequential(
            nn.Linear(76, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        self.transformer = GlobalCanonicalAttentionModule(
            args,
            q_chunk_size=q_chunk_size,
            checkpoint_attention=checkpoint_attention,
        )

        self.key_encoder.apply(_xavier_linear_init)
        self.value_encoder.apply(_xavier_linear_init)
        self.transformer.apply(_xavier_linear_init)

        nn.init.normal_(
            self.cluster_embedding.weight,
            mean=0.0,
            std=0.02,
        )

        # ----------------------------------------------------
        # Frozen raw canonical memory
        # ----------------------------------------------------
        features = []
        xyz_norms = []
        scalings = []
        rotations6d = []
        cluster_ids = []

        point_counts = []
        source_point_counts = []

        device = xyz_min.device

        frozen_tri_plane.eval()

        with torch.no_grad():

            for k, ply_path in enumerate(ply_paths):

                (
                    xyz,
                    raw_scaling,
                    raw_rotation,
                ) = _load_geometry_from_ply(
                    ply_path,
                    device,
                )

                if xyz.shape[0] == 0:
                    raise RuntimeError(
                        f"Empty canonical PLY: {ply_path}"
                    )

                source_point_counts.append(
                    int(xyz.shape[0])
                )

                idx = _load_semantic_indices(
                    semantic_index_paths[k],
                    xyz.shape[0],
                    device,
                    f"{modality} cluster {k:02d}",
                )

                # IMPORTANT:
                # same semantic index applied to ALL attributes.
                xyz = xyz.index_select(0, idx)
                raw_scaling = raw_scaling.index_select(
                    0, idx
                )
                raw_rotation = raw_rotation.index_select(
                    0, idx
                )

                f_k = frozen_tri_plane(
                    xyz.unsqueeze(0),
                    only_feature=True,
                    train_tri_plane=False,
                ).squeeze(0)

                if f_k.shape[-1] != 64:
                    raise RuntimeError(
                        f"Expected canonical feature dim 64, "
                        f"got {f_k.shape} for {ply_path}"
                    )

                xyz_n = _normalize_xyz(
                    xyz,
                    xyz_min,
                    xyz_max,
                )

                rot6d = _rotation_quaternion_to_6d(
                    raw_rotation
                )

                features.append(f_k.detach())
                xyz_norms.append(xyz_n.detach())
                scalings.append(raw_scaling.detach())
                rotations6d.append(rot6d.detach())

                cluster_ids.append(
                    torch.full(
                        (xyz.shape[0],),
                        int(k),
                        dtype=torch.long,
                        device=device,
                    )
                )

                point_counts.append(
                    int(xyz.shape[0])
                )

        self.register_buffer(
            "raw_feature",
            torch.cat(features, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "xyz_norm",
            torch.cat(xyz_norms, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "raw_scaling",
            torch.cat(scalings, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "rotation6d",
            torch.cat(rotations6d, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "cluster_ids",
            torch.cat(cluster_ids, dim=0),
            persistent=False,
        )

        self.point_counts = point_counts
        self.source_point_counts = source_point_counts

        self.total_points = int(
            sum(point_counts)
        )

        self.source_total_points = int(
            sum(source_point_counts)
        )

    def forward(
        self,
        query_input: torch.Tensor,
        residual_input: torch.Tensor,
    ):
        if residual_input.shape != query_input.shape:
            raise RuntimeError(
                f"{self.modality}: residual shape "
                f"{tuple(residual_input.shape)} != "
                f"query shape {tuple(query_input.shape)}"
            )

        # ----------------------------------------------------
        # K = [F, ClusterID]
        # ----------------------------------------------------
        cluster_e = self.cluster_embedding(
            self.cluster_ids
        )

        key_source = self.key_encoder(
            torch.cat(
                [
                    self.raw_feature,
                    cluster_e,
                ],
                dim=-1,
            )
        )

        # ----------------------------------------------------
        # V = [F, xyz, scale, rotation6D]
        # ----------------------------------------------------
        value_source = self.value_encoder(
            torch.cat(
                [
                    self.raw_feature,
                    self.xyz_norm,
                    self.raw_scaling,
                    self.rotation6d,
                ],
                dim=-1,
            )
        )

        x = query_input

        for layer_idx, layer in enumerate(
            self.transformer.layers
        ):

            attention_residual = (
                residual_input
                if layer_idx == 0
                else x
            )

            x = layer.enc_dec_attention(
                x,
                key_source,
                value_source,
            )

            x = layer.dropout1(x)

            # Residual shortcut fix.
            x = layer.norm1(
                x + attention_residual
            )

            # FFN residual unchanged.
            ffn_residual = x

            x = layer.ffn(x)
            x = layer.dropout2(x)

            x = layer.norm2(
                x + ffn_residual
            )

        return x


class ViewKNNMemoryBranch(nn.Module):
    """
    View KNN canonical memory.

    Every G_base query receives K nearest points from EACH
    of the four viewpoint canonicals.

    Key:
        [F(64), cluster_embedding(16)]
        -> KeyEncoder -> 64

    Value:
        [F(64), xyz_norm(3), raw_scaling(3), rotation6d(6)]
        -> ValueEncoder -> 64

    First residual:
        Attention(F_base + Camera, K, V) + F_base
    """

    def __init__(
        self,
        args,
        ply_paths: Sequence[str],
        frozen_tri_plane: nn.Module,
        xyz_min: torch.Tensor,
        xyz_max: torch.Tensor,
        cluster_embed_dim: int = 16,
        knn_k: int = 8,
        q_chunk_size: int = 8192,
        checkpoint_attention: bool = True,
        knn_build_chunk: int = 1024,
    ):
        super().__init__()

        self.modality = "view"
        self.num_clusters = len(ply_paths)
        self.cluster_embed_dim = int(
            cluster_embed_dim
        )
        self.knn_k = int(knn_k)
        self.knn_build_chunk = int(
            knn_build_chunk
        )

        if self.knn_k <= 0:
            raise ValueError(
                "knn_k must be > 0"
            )

        if self.knn_build_chunk <= 0:
            raise ValueError(
                "knn_build_chunk must be > 0"
            )

        self.cluster_embedding = nn.Embedding(
            self.num_clusters,
            self.cluster_embed_dim,
        )

        self.key_encoder = nn.Sequential(
            nn.Linear(
                64 + self.cluster_embed_dim,
                64,
            ),
            nn.ReLU(),
            nn.Linear(64, 64),
        )

        self.value_encoder = nn.Sequential(
            nn.Linear(76, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        self.transformer = (
            LocalKNNSpatialAttentionModule(
                args,
                num_clusters=self.num_clusters,
                knn_k=self.knn_k,
                q_chunk_size=q_chunk_size,
                checkpoint_attention=checkpoint_attention,
            )
        )

        self.key_encoder.apply(
            _xavier_linear_init
        )
        self.value_encoder.apply(
            _xavier_linear_init
        )
        self.transformer.apply(
            _xavier_linear_init
        )

        nn.init.normal_(
            self.cluster_embedding.weight,
            mean=0.0,
            std=0.02,
        )

        features = []
        xyz_norms = []
        scalings = []
        rotations6d = []
        cluster_ids = []
        point_counts = []

        device = xyz_min.device

        frozen_tri_plane.eval()

        with torch.no_grad():

            for k, ply_path in enumerate(ply_paths):

                (
                    xyz,
                    raw_scaling,
                    raw_rotation,
                ) = _load_geometry_from_ply(
                    ply_path,
                    device,
                )

                if xyz.shape[0] < self.knn_k:
                    raise RuntimeError(
                        f"view cluster {k:02d}: "
                        f"only {xyz.shape[0]} points "
                        f"but knn_k={self.knn_k}"
                    )

                f_k = frozen_tri_plane(
                    xyz.unsqueeze(0),
                    only_feature=True,
                    train_tri_plane=False,
                ).squeeze(0)

                if f_k.shape[-1] != 64:
                    raise RuntimeError(
                        f"Expected canonical feature "
                        f"dim 64, got {f_k.shape} "
                        f"for {ply_path}"
                    )

                xyz_n = _normalize_xyz(
                    xyz,
                    xyz_min,
                    xyz_max,
                )

                rot6d = (
                    _rotation_quaternion_to_6d(
                        raw_rotation
                    )
                )

                features.append(
                    f_k.detach()
                )
                xyz_norms.append(
                    xyz_n.detach()
                )
                scalings.append(
                    raw_scaling.detach()
                )
                rotations6d.append(
                    rot6d.detach()
                )

                cluster_ids.append(
                    torch.full(
                        (xyz.shape[0],),
                        int(k),
                        dtype=torch.long,
                        device=device,
                    )
                )

                point_counts.append(
                    int(xyz.shape[0])
                )

        self.register_buffer(
            "raw_feature",
            torch.cat(features, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "xyz_norm",
            torch.cat(xyz_norms, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "raw_scaling",
            torch.cat(scalings, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "rotation6d",
            torch.cat(rotations6d, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "cluster_ids",
            torch.cat(cluster_ids, dim=0),
            persistent=False,
        )

        self.register_buffer(
            "knn_indices",
            torch.empty(
                (0, 0),
                dtype=torch.long,
                device=device,
            ),
            persistent=False,
        )

        self.register_buffer(
            "knn_query_xyz_norm",
            torch.empty(
                (0, 3),
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )

        self.point_counts = point_counts
        self.total_points = int(
            sum(point_counts)
        )

        offsets = [0]

        for n in point_counts:
            offsets.append(
                offsets[-1] + int(n)
            )

        self.cluster_offsets = offsets

    @torch.no_grad()
    def prepare_knn(
        self,
        query_xyz_norm: torch.Tensor,
        force: bool = False,
    ):
        if (
            query_xyz_norm.dim() != 2
            or query_xyz_norm.shape[-1] != 3
        ):
            raise ValueError(
                "view: query_xyz_norm must be "
                f"[N,3], got "
                f"{query_xyz_norm.shape}"
            )

        query_xyz_norm = (
            query_xyz_norm.detach().to(
                device=self.xyz_norm.device,
                dtype=self.xyz_norm.dtype,
            )
        )

        if (
            not force
            and self.knn_indices.numel() > 0
            and self.knn_indices.shape[0]
                == query_xyz_norm.shape[0]
        ):
            return

        print(
            "[GeoLipK7-RichV][KNN] view: "
            f"building "
            f"{query_xyz_norm.shape[0]} x "
            f"{self.num_clusters} x "
            f"{self.knn_k}"
        )

        cluster_blocks = []

        for k in range(self.num_clusters):

            start = self.cluster_offsets[k]
            end = self.cluster_offsets[k + 1]

            canonical_xyz = (
                self.xyz_norm[start:end]
            )

            q_results = []

            for q0 in range(
                0,
                query_xyz_norm.shape[0],
                self.knn_build_chunk,
            ):
                q1 = min(
                    q0 + self.knn_build_chunk,
                    query_xyz_norm.shape[0],
                )

                dist = torch.cdist(
                    query_xyz_norm[q0:q1],
                    canonical_xyz,
                )

                local_idx = torch.topk(
                    dist,
                    k=self.knn_k,
                    dim=1,
                    largest=False,
                    sorted=True,
                ).indices

                q_results.append(
                    local_idx + start
                )

            cluster_blocks.append(
                torch.cat(q_results, dim=0)
            )

        self.knn_indices = torch.cat(
            cluster_blocks,
            dim=1,
        ).contiguous()

        self.knn_query_xyz_norm = (
            query_xyz_norm.clone()
        )

        expected = (
            self.num_clusters
            * self.knn_k
        )

        if self.knn_indices.shape != (
            query_xyz_norm.shape[0],
            expected,
        ):
            raise RuntimeError(
                "view: bad KNN table shape "
                f"{self.knn_indices.shape}, "
                f"expected "
                f"{(query_xyz_norm.shape[0], expected)}"
            )

        candidate_cluster_ids = (
            self.cluster_ids.index_select(
                0,
                self.knn_indices.reshape(-1),
            ).reshape(
                self.knn_indices.shape
            )
        )

        for k in range(self.num_clusters):
            c0 = k * self.knn_k
            c1 = (k + 1) * self.knn_k

            if not torch.all(
                candidate_cluster_ids[
                    :, c0:c1
                ] == k
            ):
                raise RuntimeError(
                    "view: KNN cluster ordering "
                    f"audit failed for "
                    f"canonical {k}"
                )

        print(
            "[GeoLipK7-RichV][KNN] "
            f"view: PASS, "
            f"candidates/query={expected}"
        )

    def invalidate_knn(self):
        self.knn_indices = torch.empty(
            (0, 0),
            dtype=torch.long,
            device=self.xyz_norm.device,
        )

        self.knn_query_xyz_norm = torch.empty(
            (0, 3),
            dtype=self.xyz_norm.dtype,
            device=self.xyz_norm.device,
        )

    def build_local_key_value_sources(self):
        if self.knn_indices.numel() == 0:
            raise RuntimeError(
                "view: KNN table not prepared"
            )

        flat_idx = (
            self.knn_indices.reshape(-1)
        )

        f = self.raw_feature.index_select(
            0,
            flat_idx,
        )

        xyz = self.xyz_norm.index_select(
            0,
            flat_idx,
        )

        scaling = (
            self.raw_scaling.index_select(
                0,
                flat_idx,
            )
        )

        rot6d = self.rotation6d.index_select(
            0,
            flat_idx,
        )

        cluster_ids = (
            self.cluster_ids.index_select(
                0,
                flat_idx,
            )
        )

        cluster_e = self.cluster_embedding(
            cluster_ids
        )

        # K unchanged from Experiment A.
        key_source = self.key_encoder(
            torch.cat(
                [
                    f,
                    cluster_e,
                ],
                dim=-1,
            )
        )

        # Rich Value.
        value_source = self.value_encoder(
            torch.cat(
                [
                    f,
                    xyz,
                    scaling,
                    rot6d,
                ],
                dim=-1,
            )
        )

        nq, candidates = (
            self.knn_indices.shape
        )

        key_source = key_source.reshape(
            nq,
            candidates,
            64,
        )

        value_source = value_source.reshape(
            nq,
            candidates,
            64,
        )

        return key_source, value_source

    def forward(
        self,
        query_input: torch.Tensor,
        residual_input: torch.Tensor,
    ):
        if self.knn_indices.numel() == 0:
            raise RuntimeError(
                "view: KNN not initialized"
            )

        if (
            query_input.shape[1]
            != self.knn_indices.shape[0]
        ):
            raise RuntimeError(
                "view: query count "
                f"{query_input.shape[1]} != "
                "KNN query count "
                f"{self.knn_indices.shape[0]}"
            )

        if residual_input.shape != query_input.shape:
            raise RuntimeError(
                "view: residual shape "
                f"{tuple(residual_input.shape)} "
                "!= query shape "
                f"{tuple(query_input.shape)}"
            )

        (
            key_source,
            value_source,
        ) = self.build_local_key_value_sources()

        x = query_input

        for layer_idx, layer in enumerate(
            self.transformer.layers
        ):

            attention_residual = (
                residual_input
                if layer_idx == 0
                else x
            )

            x, _cluster_mass = (
                layer.enc_dec_attention(
                    q=x,
                    k_source=key_source,
                    v_source=value_source,
                )
            )

            x = layer.dropout1(x)

            # Residual shortcut remains fixed.
            x = layer.norm1(
                x + attention_residual
            )

            ffn_residual = x

            x = layer.ffn(x)
            x = layer.dropout2(x)

            x = layer.norm2(
                x + ffn_residual
            )

        return x

class Stage2MultiCanonicalDeformation(nn.Module):
    def __init__(
        self,
        args,
        frozen_tri_plane: nn.Module,
        canonical_paths: Dict[str, Sequence[str]],
        xyz_min: torch.Tensor,
        xyz_max: torch.Tensor,
        global_q_chunk_size: int = 256,
        view_q_chunk_size: int = 8192,
        knn_k: int = 8,
        knn_build_chunk: int = 1024,
        checkpoint_attention: bool = True,
        semantic_paths: Dict[str, object] = None,
    ):
        super().__init__()
        if semantic_paths is None:
            raise RuntimeError("GeoLip K7 Stage2 requires semantic_paths")
        if int(args.d_model) != 64:
            raise RuntimeError(f"Stage2 is fixed to d_model=64, got {args.d_model}")
        if getattr(args, "static_mlp", False):
            raise RuntimeError("Stage2 expects static_mlp=False")
        if getattr(args, "empty_voxel", False):
            raise RuntimeError("Stage2 expects empty_voxel=False")

        self.args = args
        self.W = int(args.net_width)
        self.global_q_chunk_size = int(global_q_chunk_size)
        self.view_q_chunk_size = int(view_q_chunk_size)
        self.knn_k = int(knn_k)
        self.knn_build_chunk = int(knn_build_chunk)

        # One frozen baseline multi-resolution tri-plane is shared by Q and K/V sampling.
        self.tri_plane = frozen_tri_plane
        self.tri_plane.requires_grad_(False)
        self.tri_plane.eval()

        self.register_buffer("xyz_min", xyz_min.detach().clone(), persistent=True)
        self.register_buffer("xyz_max", xyz_max.detach().clone(), persistent=True)
        self.register_buffer(
            "base_feature_cache",
            torch.empty(0, device=xyz_min.device),
            persistent=False,
        )

        base_lip_np = np.load(semantic_paths["baseline_lip"])
        base_eye_np = np.load(semantic_paths["baseline_eye"])
        if base_lip_np.ndim != 1 or base_eye_np.ndim != 1:
            raise RuntimeError("Baseline semantic indices must be 1D")
        if len(base_lip_np) == 0 or len(base_eye_np) == 0:
            raise RuntimeError("Baseline lip/eye semantic indices must be non-empty")
        if len(np.unique(base_lip_np)) != len(base_lip_np):
            raise RuntimeError("Baseline lip semantic indices contain duplicates")
        if len(np.unique(base_eye_np)) != len(base_eye_np):
            raise RuntimeError("Baseline eye semantic indices contain duplicates")
        overlap = np.intersect1d(base_lip_np, base_eye_np)
        if len(overlap) != 0:
            raise RuntimeError(
                f"Baseline Lip/Eye semantic sets overlap at {len(overlap)} points; "
                "replacement order would be ambiguous"
            )

        self.register_buffer(
            "base_lip_indices",
            torch.as_tensor(base_lip_np, dtype=torch.long, device=xyz_min.device),
            persistent=True,
        )
        self.register_buffer(
            "base_eye_indices",
            torch.as_tensor(base_eye_np, dtype=torch.long, device=xyz_min.device),
            persistent=True,
        )

        # Baseline condition encoders; initialized from baseline checkpoint below.
        self.audio_in_dim = 29
        self.audio_dim = 32
        self.audio_net = AudioNet(self.audio_in_dim, self.audio_dim)
        self.audio_att_net = AudioAttNet(self.audio_dim)
        self.audio_mlp = MLP(32, args.d_model, 64, 2)
        self.eye_mlp = MLP(32, args.d_model, 64, 2)
        self.cam_mlp = MLP(12, args.d_model, 64, 2)

        # Lip/Eye: full semantic canonical bank, NO KNN.
        self.lip_branch = GlobalSemanticMemoryBranch(
            args,
            "lip",
            canonical_paths["lip"],
            self.tri_plane,
            semantic_paths["lip"],
            self.xyz_min,
            self.xyz_max,
            q_chunk_size=self.global_q_chunk_size,
            checkpoint_attention=checkpoint_attention,
        )
        self.eye_branch = GlobalSemanticMemoryBranch(
            args,
            "eye",
            canonical_paths["eye"],
            self.tri_plane,
            semantic_paths["eye"],
            self.xyz_min,
            self.xyz_max,
            q_chunk_size=self.global_q_chunk_size,
            checkpoint_attention=checkpoint_attention,
        )

        # View: full G_base queries, four canonicals, KNN=8 from EACH canonical.
        self.view_branch = ViewKNNMemoryBranch(
            args,
            canonical_paths["view"],
            self.tri_plane,
            self.xyz_min,
            self.xyz_max,
            knn_k=self.knn_k,
            q_chunk_size=self.view_q_chunk_size,
            checkpoint_attention=checkpoint_attention,
            knn_build_chunk=self.knn_build_chunk,
        )

        # Professor-requested branch-specific fusion.
        # Lip and Eye DO NOT share fusion parameters.
        self.lip_fusion = nn.Sequential(
            nn.Linear(64 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )
        self.eye_fusion = nn.Sequential(
            nn.Linear(64 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        # One shared baseline-shaped deformation head set.
        self.pos_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 3)
        )
        self.scales_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 3)
        )
        self.rotations_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 4)
        )
        self.opacity_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 1)
        )
        self.shs_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 16 * 3)
        )

        for module in [
            self.audio_net,
            self.audio_att_net,
            self.audio_mlp,
            self.eye_mlp,
            self.cam_mlp,
            self.lip_fusion,
            self.eye_fusion,
            self.pos_deform,
            self.scales_deform,
            self.rotations_deform,
            self.opacity_deform,
            self.shs_deform,
        ]:
            module.apply(_xavier_linear_init)

        for head in [
            self.pos_deform,
            self.scales_deform,
            self.rotations_deform,
            self.opacity_deform,
            self.shs_deform,
        ]:
            nn.init.xavier_uniform_(head[-1].weight, gain=0.1)
            nn.init.zeros_(head[-1].bias)

    def initialize_from_baseline(self, baseline_deformation):
        """
        Copy baseline condition encoders and ONE shared deformation head set.
        New Lip/Eye/View attention and the two fusion MLPs remain newly initialized.
        """
        src = baseline_deformation.deformation_net
        pairs = [
            ("audio_net", self.audio_net, src.audio_net),
            ("audio_att_net", self.audio_att_net, src.audio_att_net),
            ("audio_mlp", self.audio_mlp, src.audio_mlp),
            ("eye_mlp", self.eye_mlp, src.eye_mlp),
            ("cam_mlp", self.cam_mlp, src.cam_mlp),
            ("pos_deform", self.pos_deform, src.pos_deform),
            ("scales_deform", self.scales_deform, src.scales_deform),
            ("rotations_deform", self.rotations_deform, src.rotations_deform),
            ("opacity_deform", self.opacity_deform, src.opacity_deform),
            ("shs_deform", self.shs_deform, src.shs_deform),
        ]
        for name, dst, source in pairs:
            dst.load_state_dict(source.state_dict(), strict=True)
        print("[Stage2-GeoLipK7] baseline condition encoders + shared deformation heads copied: PASS")

    def train(self, mode: bool = True):
        super().train(mode)
        self.tri_plane.eval()
        return self

    @property
    def get_aabb(self):
        return self.tri_plane.grid.get_aabb

    def set_aabb(self, xyz_max, xyz_min):
        self.tri_plane.grid.set_aabb(xyz_max, xyz_min)
        self.xyz_max.copy_(
            torch.as_tensor(xyz_max, device=self.xyz_max.device, dtype=self.xyz_max.dtype)
        )
        self.xyz_min.copy_(
            torch.as_tensor(xyz_min, device=self.xyz_min.device, dtype=self.xyz_min.dtype)
        )
        self.base_feature_cache = torch.empty(0, device=self.xyz_min.device)
        self.view_branch.invalidate_knn()

    @torch.no_grad()
    def prepare_knn(self, base_xyz: torch.Tensor, force: bool = False):
        """Only View uses a fixed KNN table in this experiment."""
        if base_xyz.dim() != 2 or base_xyz.shape[-1] != 3:
            raise ValueError(f"base_xyz must be [N,3], got {base_xyz.shape}")

        base_xyz_norm = _normalize_xyz(
            base_xyz.detach().to(self.xyz_min.device),
            self.xyz_min,
            self.xyz_max,
        )
        N = base_xyz_norm.shape[0]
        if int(self.base_lip_indices.max()) >= N or int(self.base_eye_indices.max()) >= N:
            raise RuntimeError(f"Semantic baseline indices incompatible with G_base N={N}")
        self.view_branch.prepare_knn(base_xyz_norm, force=force)

    def _make_query(self, spatial_f: torch.Tensor, condition: torch.Tensor):
        # Exact current SimpleKV query: F_base + condition.
        return spatial_f + condition

    def eye_encoding(self, value: torch.Tensor, d_model: int = 32):
        value = value.to(device=self.xyz_min.device)
        batch_size, _ = value.shape
        positions = torch.arange(d_model, device=value.device).float()
        div_term = torch.pow(10000, (2 * (positions // 2)) / d_model)
        encoded_vec = torch.zeros(
            batch_size,
            d_model,
            device=value.device,
            dtype=positions.dtype,
        )
        encoded_vec[:, 0::2] = torch.sin(value.float() * div_term[::2])
        encoded_vec[:, 1::2] = torch.cos(value.float() * div_term[1::2])
        return encoded_vec

    def _get_base_feature(self, points: torch.Tensor):
        n_points = points.shape[1]
        if self.base_feature_cache.numel() == 0 or self.base_feature_cache.shape[1] != n_points:
            with torch.no_grad():
                f = self.tri_plane(
                    points[:1, :, :3],
                    only_feature=True,
                    train_tri_plane=False,
                )
                if f.shape[-1] != 64:
                    raise RuntimeError(f"Expected baseline feature dim 64, got {f.shape}")
                self.base_feature_cache = f.detach()
        return self.base_feature_cache

    def _encode_conditions(self, audio_features, eye_features, cam_features, dtype):
        B = audio_features.shape[0]
        audio_features = audio_features.to(dtype=dtype)
        eye_features = eye_features.to(dtype=dtype)
        cam_features = cam_features.to(dtype=dtype)

        enc_a_list = []
        for i in range(B):
            enc_a = self.audio_net(audio_features[i])
            enc_a = self.audio_att_net(enc_a.unsqueeze(0))
            enc_a_list.append(enc_a.unsqueeze(0))
        enc_a = torch.cat(enc_a_list, dim=0)
        enc_a = self.audio_mlp(enc_a)

        enc_eye = self.eye_encoding(eye_features).unsqueeze(1)
        enc_eye = self.eye_mlp(enc_eye)

        enc_cam = self.cam_mlp(cam_features).unsqueeze(1)
        return enc_a, enc_eye, enc_cam

    def forward_dynamic(
        self,
        points,
        scales_emb,
        rotations_emb,
        opacity_emb,
        shs_emb,
        audio_features,
        eye_features,
        cam_features,
    ):
        if points.dim() != 3:
            raise ValueError(f"Expected points [B,N,3], got {points.shape}")
        B = points.shape[0]
        base_f = self._get_base_feature(points).expand(B, -1, -1)

        enc_a, enc_eye, enc_cam = self._encode_conditions(
            audio_features,
            eye_features,
            cam_features,
            dtype=base_f.dtype,
        )

        N = base_f.shape[1]
        if int(self.base_lip_indices.max()) >= N or int(self.base_lip_indices.min()) < 0:
            raise RuntimeError(f"Baseline lip indices are incompatible with G_base N={N}")
        if int(self.base_eye_indices.max()) >= N or int(self.base_eye_indices.min()) < 0:
            raise RuntimeError(f"Baseline eye indices are incompatible with G_base N={N}")

        if self.view_branch.knn_indices.numel() == 0:
            self.prepare_knn(points[0, :, :3].detach())

        # Q construction is unchanged from SimpleKV, except Lip/Eye only compute
        # the rows that will actually be used at final fusion.
        lip_f = base_f.index_select(1, self.base_lip_indices)
        eye_f = base_f.index_select(1, self.base_eye_indices)

        q_lip = self._make_query(lip_f, enc_a)
        q_eye = self._make_query(eye_f, enc_eye)
        q_view = self._make_query(base_f, enc_cam)

        # Lip/Eye: no KNN. View: 4 x KNN8 local candidates.
        # --------------------------------------------------------
        # Residual shortcut fix
        #
        # Query:
        #   Lip  Q = F_lip  + Audio
        #   Eye  Q = F_eye  + Eye
        #   View Q = F_base + Camera
        #
        # First attention residual:
        #   Lip  residual = F_lip
        #   Eye  residual = F_eye
        #   View residual = F_base
        # --------------------------------------------------------
        o_lip = self.lip_branch(
            q_lip,
            residual_input=lip_f,
        )
        o_eye = self.eye_branch(
            q_eye,
            residual_input=eye_f,
        )
        o_view = self.view_branch(
            q_view,
            residual_input=base_f,
        )

        # Two independent fusion MLPs.
        o_view_lip = o_view.index_select(1, self.base_lip_indices)
        o_view_eye = o_view.index_select(1, self.base_eye_indices)

        h_lip = self.lip_fusion(torch.cat([o_lip, o_view_lip], dim=-1))
        h_eye = self.eye_fusion(torch.cat([o_eye, o_view_eye], dim=-1))

        # Start from View for all N points, then replace only Lip/Eye rows.
        hidden = o_view.index_copy(1, self.base_lip_indices, h_lip)
        hidden = hidden.index_copy(1, self.base_eye_indices, h_eye)

        # Shared baseline fine-stage deformation application remains unchanged.
        mask = torch.ones_like(opacity_emb[:, :, 0]).unsqueeze(-1)

        if self.args.no_dx:
            pts = points[:, :, :3]
        else:
            dx = self.pos_deform(hidden)
            pts = points[:, :, :3] * mask + dx

        if self.args.no_ds:
            scales = scales_emb[:, :, :3]
        else:
            ds = self.scales_deform(hidden)
            scales = scales_emb[:, :, :3] * mask + ds

        if self.args.no_dr:
            rotations = rotations_emb[:, :, :4]
        else:
            dr = self.rotations_deform(hidden)
            if self.args.apply_rotation:
                rotations = batch_quaternion_multiply(rotations_emb, dr)
            else:
                rotations = rotations_emb[:, :, :4] + dr

        if self.args.no_do:
            opacity = opacity_emb[:, :, :1]
        else:
            do = self.opacity_deform(hidden)
            opacity = opacity_emb[:, :, :1] * mask + do

        if self.args.no_dshs:
            shs = shs_emb
        else:
            dshs = self.shs_deform(hidden).reshape(
                [shs_emb.shape[0], shs_emb.shape[1], 16, 3]
            )
            shs = shs_emb * mask.unsqueeze(-1) + dshs

        attention = None
        return pts, scales, rotations, opacity, shs, attention

    def forward_static(self, points, scales, rotations, opacity, shs):
        _, scale_t, rotation_t, opacity_t, sh_t = self.tri_plane(points)
        return points, scale_t, rotation_t, opacity_t, sh_t.reshape(
            [sh_t.shape[0], sh_t.shape[1], 16, 3]
        )

    def forward(
        self,
        points,
        scales=None,
        rotations=None,
        opacity=None,
        shs=None,
        audio_features=None,
        eye_features=None,
        cam_features=None,
    ):
        if audio_features is None:
            return self.forward_static(points, scales, rotations, opacity, shs)
        return self.forward_dynamic(
            points,
            scales,
            rotations,
            opacity,
            shs,
            audio_features,
            eye_features,
            cam_features,
        )

    def get_trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def bank_summary(self):
        return {
            "baseline_query": {
                "lip_points": int(self.base_lip_indices.numel()),
                "eye_points": int(self.base_eye_indices.numel()),
                "view_points": "all G_base points",
            },
            "lip": {
                "clusters": self.lip_branch.num_clusters,
                "source_point_counts": self.lip_branch.source_point_counts,
                "semantic_point_counts": self.lip_branch.point_counts,
                "total_semantic_points": self.lip_branch.total_points,
                "retrieval": "GLOBAL semantic bank; no KNN",
            },
            "eye": {
                "clusters": self.eye_branch.num_clusters,
                "source_point_counts": self.eye_branch.source_point_counts,
                "semantic_point_counts": self.eye_branch.point_counts,
                "total_semantic_points": self.eye_branch.total_points,
                "retrieval": "GLOBAL semantic bank; no KNN",
            },
            "view": {
                "clusters": self.view_branch.num_clusters,
                "point_counts": self.view_branch.point_counts,
                "total_points": self.view_branch.total_points,
                "knn_k_per_canonical": int(self.knn_k),
                "candidates_per_query": int(self.view_branch.num_clusters * self.knn_k),
                "retrieval": "fixed normalized-xyz KNN from each canonical",
            },
            "kv": "K=KeyEncoder([F, cluster_embedding(16)])->64; V=ValueEncoder([F, xyz_norm, raw_scaling, rotation6d])->64",
            "fusion": "Lip+View -> Lip MLP; Eye+View -> Eye MLP; other -> View",
        }


class deform_network_stage2_geolip_k7(nn.Module):
    """GaussianModel-compatible wrapper for the finalized GeoLip K7 Stage2."""

    def __init__(
        self,
        args,
        frozen_tri_plane,
        canonical_paths,
        xyz_min,
        xyz_max,
        global_q_chunk_size=256,
        view_q_chunk_size=8192,
        knn_k=8,
        knn_build_chunk=1024,
        checkpoint_attention=True,
        semantic_paths=None,
    ):
        super().__init__()
        self.deformation_net = Stage2MultiCanonicalDeformation(
            args,
            frozen_tri_plane=frozen_tri_plane,
            canonical_paths=canonical_paths,
            xyz_min=xyz_min,
            xyz_max=xyz_max,
            global_q_chunk_size=global_q_chunk_size,
            view_q_chunk_size=view_q_chunk_size,
            knn_k=knn_k,
            knn_build_chunk=knn_build_chunk,
            checkpoint_attention=checkpoint_attention,
            semantic_paths=semantic_paths,
        )

    @property
    def get_aabb(self):
        return self.deformation_net.get_aabb

    @property
    def get_empty_ratio(self):
        return 0.0

    def forward(
        self,
        point,
        scales=None,
        rotations=None,
        opacity=None,
        shs=None,
        audio_features=None,
        eye_features=None,
        cam_features=None,
    ):
        return self.deformation_net(
            point,
            scales,
            rotations,
            opacity,
            shs,
            audio_features,
            eye_features,
            cam_features,
        )

    def get_mlp_parameters(self):
        return self.deformation_net.get_trainable_parameters()

    def get_grid_parameters(self):
        return []

    def mlp2cpu(self):
        pass
