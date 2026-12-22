import glob
import os
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from plyfile import PlyData

from scene.networks import AudioNet, AudioAttNet, MLP
from scene.transformer.local_knn_cross_attention import LocalKNNSpatialAttentionModule
from utils.general_utils import build_rotation
from utils.graphics_utils import batch_quaternion_multiply


SCRIPT_VERSION = "2026-08-22-stage2-semantic-knn-v3"

MODALITY_K = {"lip": 16, "eye": 3, "view": 4}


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
        # Match GaussianTalker baseline initialize_weights(): Xavier is applied
        # to Linear weights while the module's existing bias initialization is kept.
        nn.init.xavier_uniform_(module.weight, gain=1.0)


def _normalize_xyz(xyz: torch.Tensor, xyz_min: torch.Tensor, xyz_max: torch.Tensor):
    denom = (xyz_max - xyz_min).clamp_min(1e-8)
    return 2.0 * (xyz - xyz_min) / denom - 1.0


def _rotation_quaternion_to_6d(rotation_q: torch.Tensor) -> torch.Tensor:
    """
    GaussianModel stores a 4D quaternion parameter. build_rotation() normalizes
    it and returns the corresponding [N,3,3] rotation matrix. We then concatenate
    the first two matrix columns to obtain a continuous 6D rotation descriptor.
    """
    rot_m = build_rotation(rotation_q)
    return torch.cat([rot_m[:, :, 0], rot_m[:, :, 1]], dim=-1)


def _load_geometry_from_ply(ply_path: str, device: torch.device):
    plydata = PlyData.read(ply_path)
    elem = plydata.elements[0]

    xyz = np.stack(
        [np.asarray(elem["x"]), np.asarray(elem["y"]), np.asarray(elem["z"])],
        axis=1,
    ).astype(np.float32)

    scale_names = sorted(
        [p.name for p in elem.properties if p.name.startswith("scale_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    if len(scale_names) != 3:
        raise RuntimeError(f"Expected 3 scale fields in {ply_path}, got {scale_names}")
    scaling = np.stack([np.asarray(elem[n]) for n in scale_names], axis=1).astype(np.float32)

    rot_names = sorted(
        [p.name for p in elem.properties if p.name.startswith("rot")],
        key=lambda x: int(x.split("_")[-1]),
    )
    if len(rot_names) != 4:
        raise RuntimeError(f"Expected 4 rotation fields in {ply_path}, got {rot_names}")
    rotation = np.stack([np.asarray(elem[n]) for n in rot_names], axis=1).astype(np.float32)

    xyz_t = torch.from_numpy(xyz).to(device=device)
    scaling_t = torch.from_numpy(scaling).to(device=device)
    rotation_t = torch.from_numpy(rotation).to(device=device)
    return xyz_t, scaling_t, rotation_t


def resolve_stage1_ply_paths(
    stage1_root: str,
    modality: str,
    num_clusters: int,
    iteration: int = -1,
) -> Tuple[List[str], int]:
    """
    Resolve:
      <stage1_root>/<modality>/cluster_XX/point_cloud/coarse_iteration_YYYY/point_cloud.ply

    If iteration < 0, use the highest iteration that exists for every cluster.
    """
    if modality not in MODALITY_K:
        raise ValueError(f"Unknown modality: {modality}")

    modality_root = os.path.join(stage1_root, modality)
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


class CanonicalMemoryBranch(nn.Module):
    """
    One modality-specific frozen canonical memory with fixed per-query KNN lookup.

    Each baseline query point sees exactly K nearest points FROM EACH canonical:
        candidates/query = num_clusters * knn_k

    Key:
        [F_kj(64), xyz_norm(3), cluster_embedding(16)]
        -> KeyEncoder -> 64 -> W_K

    Value:
        [F_kj(64), xyz_norm(3), raw_scaling(3), rotation6d(6)]
        -> StateEncoder -> 64 -> W_V

    Q/K/V projection remains inside LocalKNNSpatialAttentionModule.
    KNN only restricts which K/V points each query is allowed to attend to.
    """

    def __init__(
        self,
        args,
        modality: str,
        ply_paths: Sequence[str],
        frozen_tri_plane: nn.Module,
        xyz_min: torch.Tensor,
        xyz_max: torch.Tensor,
        cluster_embed_dim: int = 16,
        knn_k: int = 8,
        q_chunk_size: int = 8192,
        checkpoint_attention: bool = True,
        semantic_index_paths: Sequence[str] = None,
        knn_build_chunk: int = 1024,
    ):
        super().__init__()
        self.modality = modality
        self.num_clusters = len(ply_paths)
        self.cluster_embed_dim = int(cluster_embed_dim)
        self.knn_k = int(knn_k)
        self.knn_build_chunk = int(knn_build_chunk)
        if self.knn_k <= 0:
            raise ValueError("knn_k must be > 0")
        if self.knn_build_chunk <= 0:
            raise ValueError("knn_build_chunk must be > 0")

        if semantic_index_paths is not None and len(semantic_index_paths) != self.num_clusters:
            raise RuntimeError(
                f"{modality}: semantic_index_paths length {len(semantic_index_paths)} "
                f"!= num_clusters {self.num_clusters}"
            )
        self.semantic_index_paths = (
            None if semantic_index_paths is None else list(semantic_index_paths)
        )

        self.cluster_embedding = nn.Embedding(self.num_clusters, self.cluster_embed_dim)
        self.key_encoder = nn.Sequential(
            nn.Linear(64 + 3 + self.cluster_embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(64 + 3 + 3 + 6, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )
        self.transformer = LocalKNNSpatialAttentionModule(
            args,
            num_clusters=self.num_clusters,
            knn_k=self.knn_k,
            q_chunk_size=q_chunk_size,
            checkpoint_attention=checkpoint_attention,
        )

        self.key_encoder.apply(_xavier_linear_init)
        self.state_encoder.apply(_xavier_linear_init)
        self.transformer.apply(_xavier_linear_init)
        nn.init.normal_(self.cluster_embedding.weight, mean=0.0, std=0.02)

        # Immutable raw canonical memory. The large tensors stay out of checkpoints.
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
                xyz, raw_scaling, raw_rotation = _load_geometry_from_ply(ply_path, device)
                if xyz.shape[0] == 0:
                    raise RuntimeError(f"Empty canonical PLY: {ply_path}")

                source_point_counts.append(int(xyz.shape[0]))

                # Lip/Eye keep only semantic points. View keeps the full canonical cloud.
                if self.semantic_index_paths is not None:
                    semantic_idx = _load_semantic_indices(
                        self.semantic_index_paths[k],
                        xyz.shape[0],
                        device,
                        f"{self.modality} cluster {k:02d}",
                    )
                    xyz = xyz.index_select(0, semantic_idx)
                    raw_scaling = raw_scaling.index_select(0, semantic_idx)
                    raw_rotation = raw_rotation.index_select(0, semantic_idx)

                if xyz.shape[0] < self.knn_k:
                    raise RuntimeError(
                        f"{self.modality} cluster {k:02d}: only {xyz.shape[0]} points "
                        f"but knn_k={self.knn_k}"
                    )

                f_k = frozen_tri_plane(
                    xyz.unsqueeze(0),
                    only_feature=True,
                    train_tri_plane=False,
                ).squeeze(0)
                if f_k.shape[-1] != 64:
                    raise RuntimeError(
                        f"Expected raw canonical feature dim 64, got {f_k.shape} for {ply_path}"
                    )

                xyz_n = _normalize_xyz(xyz, xyz_min, xyz_max)
                rot6d = _rotation_quaternion_to_6d(raw_rotation)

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
                point_counts.append(int(xyz.shape[0]))

        self.register_buffer("raw_feature", torch.cat(features, dim=0), persistent=False)
        self.register_buffer("xyz_norm", torch.cat(xyz_norms, dim=0), persistent=False)
        self.register_buffer("raw_scaling", torch.cat(scalings, dim=0), persistent=False)
        self.register_buffer("rotation6d", torch.cat(rotations6d, dim=0), persistent=False)
        self.register_buffer("cluster_ids", torch.cat(cluster_ids, dim=0), persistent=False)

        # Fixed KNN table:
        # [num_baseline_queries, num_clusters * knn_k], cluster-major ordering.
        self.register_buffer(
            "knn_indices",
            torch.empty((0, 0), dtype=torch.long, device=device),
            persistent=False,
        )
        self.register_buffer(
            "knn_query_xyz_norm",
            torch.empty((0, 3), dtype=torch.float32, device=device),
            persistent=False,
        )

        self.point_counts = point_counts
        self.source_point_counts = source_point_counts
        self.total_points = int(sum(point_counts))
        self.source_total_points = int(sum(source_point_counts))

        offsets = [0]
        for n in point_counts:
            offsets.append(offsets[-1] + int(n))
        self.cluster_offsets = offsets

    @torch.no_grad()
    def prepare_knn(self, query_xyz_norm: torch.Tensor, force: bool = False):
        """
        Precompute fixed normalized-xyz Euclidean KNNs from each baseline query
        point to EACH canonical separately.

        This is done once because G_base and all Stage1 canonicals are frozen.
        """
        if query_xyz_norm.dim() != 2 or query_xyz_norm.shape[-1] != 3:
            raise ValueError(
                f"{self.modality}: query_xyz_norm must be [N,3], got {query_xyz_norm.shape}"
            )

        query_xyz_norm = query_xyz_norm.detach().to(
            device=self.xyz_norm.device,
            dtype=self.xyz_norm.dtype,
        )

        if (
            not force
            and self.knn_indices.numel() > 0
            and self.knn_indices.shape[0] == query_xyz_norm.shape[0]
        ):
            return

        print(
            f"[Stage2-V3][KNN] {self.modality}: building "
            f"{query_xyz_norm.shape[0]} x {self.num_clusters} x {self.knn_k}"
        )

        cluster_blocks = []
        for k in range(self.num_clusters):
            start = self.cluster_offsets[k]
            end = self.cluster_offsets[k + 1]
            canonical_xyz = self.xyz_norm[start:end]

            q_results = []
            for q0 in range(0, query_xyz_norm.shape[0], self.knn_build_chunk):
                q1 = min(q0 + self.knn_build_chunk, query_xyz_norm.shape[0])
                dist = torch.cdist(query_xyz_norm[q0:q1], canonical_xyz)
                local_idx = torch.topk(
                    dist,
                    k=self.knn_k,
                    dim=1,
                    largest=False,
                    sorted=True,
                ).indices
                q_results.append(local_idx + start)

            cluster_blocks.append(torch.cat(q_results, dim=0))

        self.knn_indices = torch.cat(cluster_blocks, dim=1).contiguous()
        self.knn_query_xyz_norm = query_xyz_norm.clone()

        expected = self.num_clusters * self.knn_k
        if self.knn_indices.shape != (query_xyz_norm.shape[0], expected):
            raise RuntimeError(
                f"{self.modality}: bad KNN table shape {self.knn_indices.shape}, "
                f"expected {(query_xyz_norm.shape[0], expected)}"
            )

        # Audit: every contiguous KNN block must belong to the intended canonical.
        candidate_cluster_ids = self.cluster_ids.index_select(
            0, self.knn_indices.reshape(-1)
        ).reshape(self.knn_indices.shape)
        for k in range(self.num_clusters):
            c0 = k * self.knn_k
            c1 = (k + 1) * self.knn_k
            if not torch.all(candidate_cluster_ids[:, c0:c1] == k):
                raise RuntimeError(
                    f"{self.modality}: KNN cluster ordering audit failed for canonical {k}"
                )

        print(
            f"[Stage2-V3][KNN] {self.modality}: PASS, "
            f"candidates/query={expected}"
        )

    def invalidate_knn(self):
        self.knn_indices = torch.empty(
            (0, 0), dtype=torch.long, device=self.xyz_norm.device
        )
        self.knn_query_xyz_norm = torch.empty(
            (0, 3), dtype=self.xyz_norm.dtype, device=self.xyz_norm.device
        )

    def build_local_key_value_sources(self):
        if self.knn_indices.numel() == 0:
            raise RuntimeError(
                f"{self.modality}: KNN table not prepared. "
                "Call prepare_knn() before dynamic forward."
            )

        flat_idx = self.knn_indices.reshape(-1)

        f = self.raw_feature.index_select(0, flat_idx)
        xyz = self.xyz_norm.index_select(0, flat_idx)
        scaling = self.raw_scaling.index_select(0, flat_idx)
        rot6d = self.rotation6d.index_select(0, flat_idx)
        cluster_ids = self.cluster_ids.index_select(0, flat_idx)
        cluster_e = self.cluster_embedding(cluster_ids)

        key_in = torch.cat([f, xyz, cluster_e], dim=-1)
        value_in = torch.cat([f, xyz, scaling, rot6d], dim=-1)

        key_source = self.key_encoder(key_in)
        value_source = self.state_encoder(value_in)

        Nq, C = self.knn_indices.shape
        key_source = key_source.reshape(Nq, C, 64)
        value_source = value_source.reshape(Nq, C, 64)
        return key_source, value_source

    def forward(self, query_input: torch.Tensor):
        if self.knn_indices.numel() == 0:
            raise RuntimeError(f"{self.modality}: KNN not initialized")
        if query_input.shape[1] != self.knn_indices.shape[0]:
            raise RuntimeError(
                f"{self.modality}: query count {query_input.shape[1]} != "
                f"KNN query count {self.knn_indices.shape[0]}"
            )

        key_source, value_source = self.build_local_key_value_sources()
        out, cluster_mass_per_query = self.transformer(
            query_input,
            key_source,
            value_source,
        )

        # Frame-level canonical distribution used by auxiliary cluster supervision.
        frame_cluster_mass = cluster_mass_per_query.mean(dim=1)
        frame_cluster_mass = frame_cluster_mass / frame_cluster_mass.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        return out, frame_cluster_mass


class Stage2MultiCanonicalDeformation(nn.Module):
    def __init__(
        self,
        args,
        frozen_tri_plane: nn.Module,
        canonical_paths: Dict[str, Sequence[str]],
        xyz_min: torch.Tensor,
        xyz_max: torch.Tensor,
        q_chunk_size: int = 8192,
        cluster_embed_dim: int = 16,
        knn_k: int = 8,
        knn_build_chunk: int = 1024,
        checkpoint_attention: bool = True,
        semantic_paths: Dict[str, object] = None,
    ):
        super().__init__()
        if semantic_paths is None:
            raise RuntimeError("Stage2 semantic V2 requires semantic_paths")
        if int(args.d_model) != 64:
            raise RuntimeError(f"Stage2 V1 is fixed to d_model=64, got {args.d_model}")
        if getattr(args, "static_mlp", False):
            raise RuntimeError("Stage2 V1 implementation expects static_mlp=False")
        if getattr(args, "empty_voxel", False):
            raise RuntimeError("Stage2 V1 implementation expects empty_voxel=False")

        self.args = args
        self.W = int(args.net_width)
        self.q_chunk_size = int(q_chunk_size)
        self.knn_k = int(knn_k)
        self.knn_build_chunk = int(knn_build_chunk)

        # Reuse exactly the Stage1-A baseline canonical field and freeze it.
        self.tri_plane = frozen_tri_plane
        self.tri_plane.requires_grad_(False)
        self.tri_plane.eval()

        self.register_buffer("xyz_min", xyz_min.detach().clone(), persistent=True)
        self.register_buffer("xyz_max", xyz_max.detach().clone(), persistent=True)
        self.register_buffer("base_feature_cache", torch.empty(0, device=xyz_min.device), persistent=False)

        # Baseline semantic Q indices. They are validated again against the actual
        # frozen G_base point count on the first dynamic forward.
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

        # Baseline condition encoders.
        self.audio_in_dim = 29
        self.audio_dim = 32
        self.audio_net = AudioNet(self.audio_in_dim, self.audio_dim)
        self.audio_att_net = AudioAttNet(self.audio_dim)
        self.audio_mlp = MLP(32, args.d_model, 64, 2)
        self.eye_mlp = MLP(32, args.d_model, 64, 2)
        self.cam_mlp = MLP(12, args.d_model, 64, 2)

        # Three independent canonical-memory branches.
        self.lip_branch = CanonicalMemoryBranch(
            args,
            "lip",
            canonical_paths["lip"],
            self.tri_plane,
            self.xyz_min,
            self.xyz_max,
            cluster_embed_dim=cluster_embed_dim,
            knn_k=self.knn_k,
            q_chunk_size=q_chunk_size,
            checkpoint_attention=checkpoint_attention,
            semantic_index_paths=semantic_paths["lip"],
            knn_build_chunk=self.knn_build_chunk,
        )
        self.eye_branch = CanonicalMemoryBranch(
            args,
            "eye",
            canonical_paths["eye"],
            self.tri_plane,
            self.xyz_min,
            self.xyz_max,
            cluster_embed_dim=cluster_embed_dim,
            knn_k=self.knn_k,
            q_chunk_size=q_chunk_size,
            checkpoint_attention=checkpoint_attention,
            semantic_index_paths=semantic_paths["eye"],
            knn_build_chunk=self.knn_build_chunk,
        )
        self.view_branch = CanonicalMemoryBranch(
            args,
            "view",
            canonical_paths["view"],
            self.tri_plane,
            self.xyz_min,
            self.xyz_max,
            cluster_embed_dim=cluster_embed_dim,
            knn_k=self.knn_k,
            q_chunk_size=q_chunk_size,
            checkpoint_attention=checkpoint_attention,
            semantic_index_paths=None,
            knn_build_chunk=self.knn_build_chunk,
        )

        # V3 query normalization: prevent broadcast condition magnitude from
        # overwhelming point-specific F_base. Each branch gets separate norms and
        # a learnable scalar alpha, initialized to 1.0.
        self.q_feature_norm = nn.ModuleDict(
            {m: nn.LayerNorm(args.d_model) for m in ("lip", "eye", "view")}
        )
        self.q_condition_norm = nn.ModuleDict(
            {m: nn.LayerNorm(args.d_model) for m in ("lip", "eye", "view")}
        )
        self.q_alpha = nn.ParameterDict(
            {
                "lip": nn.Parameter(torch.tensor(1.0, dtype=torch.float32)),
                "eye": nn.Parameter(torch.tensor(1.0, dtype=torch.float32)),
                "view": nn.Parameter(torch.tensor(1.0, dtype=torch.float32)),
            }
        )

        # Filled on every dynamic forward. Training reads these differentiable
        # frame-level probabilities to apply auxiliary canonical-cluster loss.
        self.last_cluster_probs = {}

        self.fusion = nn.Sequential(
            nn.Linear(64 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        # Baseline deformation heads, same dimensions/topology.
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

        # Baseline deform_network applies Xavier to all Linear layers. Apply the
        # same initialization only to newly trainable modules; never touch T_base.
        for module in [
            self.audio_net,
            self.audio_att_net,
            self.audio_mlp,
            self.eye_mlp,
            self.cam_mlp,
            self.fusion,
            self.pos_deform,
            self.scales_deform,
            self.rotations_deform,
            self.opacity_deform,
            self.shs_deform,
        ]:
            module.apply(_xavier_linear_init)

        # Match baseline mlp_init_zeros() behavior for final deformation layers.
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
        Copy baseline condition encoders and deformation heads.
        New KNN attention, Key/Value encoders, query LayerNorm/alpha, cluster
        embeddings and fusion remain newly initialized.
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
        print("[Stage2] baseline condition encoders + deformation heads copied: PASS")

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen canonical field stays in eval mode even while Stage2 trains.
        self.tri_plane.eval()
        return self

    @property
    def get_aabb(self):
        return self.tri_plane.grid.get_aabb

    def set_aabb(self, xyz_max, xyz_min):
        # Kept for GaussianModel/Scene API compatibility.
        self.tri_plane.grid.set_aabb(xyz_max, xyz_min)
        self.xyz_max.copy_(torch.as_tensor(xyz_max, device=self.xyz_max.device, dtype=self.xyz_max.dtype))
        self.xyz_min.copy_(torch.as_tensor(xyz_min, device=self.xyz_min.device, dtype=self.xyz_min.dtype))
        self.base_feature_cache = torch.empty(0, device=self.xyz_min.device)
        self.lip_branch.invalidate_knn()
        self.eye_branch.invalidate_knn()
        self.view_branch.invalidate_knn()

    @torch.no_grad()
    def prepare_knn(self, base_xyz: torch.Tensor, force: bool = False):
        """Build fixed per-canonical KNN tables for Lip, Eye, and View."""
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

        self.lip_branch.prepare_knn(
            base_xyz_norm.index_select(0, self.base_lip_indices),
            force=force,
        )
        self.eye_branch.prepare_knn(
            base_xyz_norm.index_select(0, self.base_eye_indices),
            force=force,
        )
        self.view_branch.prepare_knn(base_xyz_norm, force=force)

    def query_alpha_values(self):
        return {
            k: float(v.detach().cpu().item())
            for k, v in self.q_alpha.items()
        }

    def _make_query(self, modality: str, spatial_f: torch.Tensor, condition: torch.Tensor):
        spatial_f = self.q_feature_norm[modality](spatial_f)
        condition = self.q_condition_norm[modality](condition)
        alpha = self.q_alpha[modality].to(dtype=spatial_f.dtype)
        return spatial_f + alpha * condition

    def eye_encoding(self, value: torch.Tensor, d_model: int = 32):
        # Exact baseline formula, made device-generic.
        value = value.to(device=self.xyz_min.device)
        batch_size, _ = value.shape
        positions = torch.arange(d_model, device=value.device).float()
        div_term = torch.pow(10000, (2 * (positions // 2)) / d_model)
        encoded_vec = torch.zeros(batch_size, d_model, device=value.device, dtype=positions.dtype)
        encoded_vec[:, 0::2] = torch.sin(value.float() * div_term[::2])
        encoded_vec[:, 1::2] = torch.cos(value.float() * div_term[1::2])
        return encoded_vec

    def _get_base_feature(self, points: torch.Tensor):
        # points are [B,N,3] and are identical across B in render_from_batch.
        n_points = points.shape[1]
        if self.base_feature_cache.numel() == 0 or self.base_feature_cache.shape[1] != n_points:
            with torch.no_grad():
                f = self.tri_plane(
                    points[:1, :, :3],
                    only_feature=True,
                    train_tri_plane=False,
                )
                if f.shape[-1] != 64:
                    raise RuntimeError(f"Expected F_base dim 64, got {f.shape}")
                self.base_feature_cache = f.detach()
        return self.base_feature_cache

    def _encode_conditions(self, audio_features, eye_features, cam_features, dtype):
        B = audio_features.shape[0]
        audio_features = audio_features.to(dtype=dtype)
        eye_features = eye_features.to(dtype=dtype)
        cam_features = cam_features.to(dtype=dtype)

        enc_a_list = []
        for i in range(B):
            enc_a = self.audio_net(audio_features[i])          # [8,32]
            enc_a = self.audio_att_net(enc_a.unsqueeze(0))     # [1,32]
            enc_a_list.append(enc_a.unsqueeze(0))              # [1,1,32]
        enc_a = torch.cat(enc_a_list, dim=0)                   # [B,1,32]
        enc_a = self.audio_mlp(enc_a)                          # [B,1,64]

        enc_eye = self.eye_encoding(eye_features).unsqueeze(1) # [B,1,32]
        enc_eye = self.eye_mlp(enc_eye)                        # [B,1,64]

        enc_cam = self.cam_mlp(cam_features).unsqueeze(1)      # [B,1,64]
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
            raise RuntimeError(
                f"Baseline lip indices are incompatible with G_base N={N}"
            )
        if int(self.base_eye_indices.max()) >= N or int(self.base_eye_indices.min()) < 0:
            raise RuntimeError(
                f"Baseline eye indices are incompatible with G_base N={N}"
            )

        # KNN tables depend only on frozen xyz. Normally training prepares them
        # explicitly before iteration 1; this fallback makes rendering robust.
        if (
            self.lip_branch.knn_indices.numel() == 0
            or self.eye_branch.knn_indices.numel() == 0
            or self.view_branch.knn_indices.numel() == 0
        ):
            self.prepare_knn(points[0, :, :3].detach())

        # V3 Query:
        #   LN(F_base) + alpha * LN(condition), followed by learned W_Q inside attention.
        lip_f = base_f.index_select(1, self.base_lip_indices)
        eye_f = base_f.index_select(1, self.base_eye_indices)

        q_lip_local = self._make_query("lip", lip_f, enc_a)
        q_eye_local = self._make_query("eye", eye_f, enc_eye)
        q_view = self._make_query("view", base_f, enc_cam)

        h_lip_local, p_lip = self.lip_branch(q_lip_local)
        h_eye_local, p_eye = self.eye_branch(q_eye_local)
        h_view, p_view = self.view_branch(q_view)

        self.last_cluster_probs = {
            "lip": p_lip,
            "eye": p_eye,
            "view": p_view,
        }

        # Scatter local semantic outputs back to the frozen G_base topology.
        # Outside the corresponding semantic region the branch contributes zero.
        h_lip = torch.zeros_like(base_f).index_copy(
            1, self.base_lip_indices, h_lip_local
        )
        h_eye = torch.zeros_like(base_f).index_copy(
            1, self.base_eye_indices, h_eye_local
        )

        hidden = self.fusion(torch.cat([h_lip, h_eye, h_view], dim=-1))

        # Baseline fine-stage deformation application.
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

        # Full point attention maps are not materialized. Only frame-level
        # canonical probabilities are retained in self.last_cluster_probs.
        attention = None
        return pts, scales, rotations, opacity, shs, attention

    def forward_static(self, points, scales, rotations, opacity, shs):
        # Compatibility path only; Stage2 training calls forward_dynamic.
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
            "knn": {
                "k_per_canonical": int(self.knn_k),
                "lip_candidates_per_query": int(self.lip_branch.num_clusters * self.knn_k),
                "eye_candidates_per_query": int(self.eye_branch.num_clusters * self.knn_k),
                "view_candidates_per_query": int(self.view_branch.num_clusters * self.knn_k),
                "distance": "global-AABB-normalized xyz Euclidean",
                "fixed": True,
            },
            "lip": {
                "clusters": self.lip_branch.num_clusters,
                "source_point_counts": self.lip_branch.source_point_counts,
                "semantic_point_counts": self.lip_branch.point_counts,
                "source_total_points": self.lip_branch.source_total_points,
                "total_points": self.lip_branch.total_points,
            },
            "eye": {
                "clusters": self.eye_branch.num_clusters,
                "source_point_counts": self.eye_branch.source_point_counts,
                "semantic_point_counts": self.eye_branch.point_counts,
                "source_total_points": self.eye_branch.source_total_points,
                "total_points": self.eye_branch.total_points,
            },
            "view": {
                "clusters": self.view_branch.num_clusters,
                "point_counts": self.view_branch.point_counts,
                "total_points": self.view_branch.total_points,
            },
        }


class deform_network_stage2_semantic_knn_v3(nn.Module):
    """GaussianModel-compatible wrapper for Stage2 Semantic KNN V3."""

    def __init__(
        self,
        args,
        frozen_tri_plane,
        canonical_paths,
        xyz_min,
        xyz_max,
        q_chunk_size=8192,
        cluster_embed_dim=16,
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
            q_chunk_size=q_chunk_size,
            cluster_embed_dim=cluster_embed_dim,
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
        # T_base is intentionally frozen in Stage2 V3.
        return []

    def mlp2cpu(self):
        # Not used by Stage2 training. Kept for API compatibility.
        pass
