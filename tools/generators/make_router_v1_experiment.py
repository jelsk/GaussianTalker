#!/usr/bin/env python3
from pathlib import Path
import py_compile
import re
import shutil

ROOT = Path('.')
SRC_SCENE = ROOT / 'scene/deformation_stage2_geolip_k7_keyid_resfix_matrixq.py'
SRC_TRAIN = ROOT / 'train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen.py'
SRC_RENDER = ROOT / 'render_stage2_geolip_k7_keyid_resfix_matrixq.py'

DST_SCENE = ROOT / 'scene/deformation_stage2_router_v1.py'
DST_TRAIN = ROOT / 'train_stage2_router_v1.py'
DST_RENDER = ROOT / 'render_stage2_router_v1.py'

BASE_EXPECTED = 543680
ROUTER_PARAMS = (64 * 64 + 64) + (64 * 7 + 7)  # 4615
NEW_EXPECTED = BASE_EXPECTED + ROUTER_PARAMS     # 548295
NUM_CLUSTERS = 7

OLD_SCENE_MODULE = 'scene.deformation_stage2_geolip_k7_keyid_resfix_matrixq'
NEW_SCENE_MODULE = 'scene.deformation_stage2_router_v1'


def require(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)


for p in (SRC_SCENE, SRC_TRAIN, SRC_RENDER):
    require(p)

for dst in (DST_SCENE, DST_TRAIN, DST_RENDER):
    if dst.exists():
        bak = Path(str(dst) + '.bak')
        if not bak.exists():
            shutil.copy2(dst, bak)
            print('[backup]', bak)

# =============================================================================
# Scene
# =============================================================================
scene = SRC_SCENE.read_text(encoding='utf-8')

if 'lip_cluster_router' in scene or 'forward_top1_routed' in scene:
    raise RuntimeError('Source MatrixQ scene already appears router-patched')

mq_apply = '        self.lip_query_matrix.apply(_xavier_linear_init)\n'
if mq_apply not in scene:
    raise RuntimeError('Could not find MatrixQuery init marker')

router_init = mq_apply + f'''\

        # Router-v1: frame-level audio token -> hard Top-1 GeoLip canonical.
        self.num_lip_router_clusters = len(canonical_paths["lip"])
        if self.num_lip_router_clusters != {NUM_CLUSTERS}:
            raise RuntimeError(
                f"Router-v1 requires GeoLip K7, got "
                f"{{self.num_lip_router_clusters}} Lip canonicals"
            )

        self.lip_cluster_router = nn.Sequential(
            nn.Linear(args.d_model, args.d_model),
            nn.ReLU(),
            nn.Linear(args.d_model, self.num_lip_router_clusters),
        )
        self.lip_cluster_router.apply(_xavier_linear_init)

        self.last_router_logits = None
        self.last_router_selected = None
'''
scene = scene.replace(mq_apply, router_init, 1)

class_match = re.search(r'(?m)^class GlobalSemanticMemoryBranch\(nn\.Module\):', scene)
if not class_match:
    raise RuntimeError('Could not find GlobalSemanticMemoryBranch')

next_class = re.search(
    r'(?m)^class [A-Za-z_][A-Za-z0-9_]*\(nn\.Module\):',
    scene[class_match.end():],
)
if not next_class:
    raise RuntimeError('Could not find class following GlobalSemanticMemoryBranch')

class_end = class_match.end() + next_class.start()
branch_block = scene[class_match.start():class_end]

for required in (
    'self.raw_feature',
    'self.cluster_ids',
    'self.cluster_embedding',
    'self.key_encoder',
    'self.transformer',
):
    if required not in branch_block:
        raise RuntimeError(f'Missing expected branch field: {required}')

routed_method = r'''
    def forward_top1_routed(
        self,
        query_input: torch.Tensor,
        residual_input: torch.Tensor,
        selected_cluster,
    ):
        """
        Lip-only Router-v1 path.
        Selected canonical is NOT averaged.
        All individual semantic Lip points in Ck remain K/V tokens.
        """
        if query_input.dim() != 3:
            raise RuntimeError(
                f"{self.modality}: query must be [B,N,D], "
                f"got {tuple(query_input.shape)}"
            )
        if query_input.shape[0] != 1:
            raise RuntimeError(
                "Router-v1 requires stage2 batch size 1, "
                f"got B={query_input.shape[0]}"
            )
        if residual_input.shape != query_input.shape:
            raise RuntimeError(
                f"{self.modality}: residual/query mismatch "
                f"{tuple(residual_input.shape)} vs {tuple(query_input.shape)}"
            )

        if torch.is_tensor(selected_cluster):
            if selected_cluster.numel() != 1:
                raise RuntimeError(
                    f"Expected one selected cluster, got "
                    f"{tuple(selected_cluster.shape)}"
                )
            cid = int(selected_cluster.detach().reshape(-1)[0].item())
        else:
            cid = int(selected_cluster)

        if cid < 0 or cid >= int(self.num_clusters):
            raise RuntimeError(
                f"{self.modality}: selected cluster {cid} outside "
                f"[0,{int(self.num_clusters) - 1}]"
            )

        # K/V definitions are unchanged.
        cluster_e = self.cluster_embedding(self.cluster_ids)
        key_all = self.key_encoder(
            torch.cat([self.raw_feature, cluster_e], dim=-1)
        )
        value_all = self.raw_feature

        selected_idx = torch.nonzero(
            self.cluster_ids == cid,
            as_tuple=False,
        ).squeeze(-1)

        if selected_idx.numel() == 0:
            raise RuntimeError(
                f"{self.modality}: selected C{cid} has no memory points"
            )

        key_source = key_all.index_select(0, selected_idx)
        value_source = value_all.index_select(0, selected_idx)

        self.last_routed_cluster = cid
        self.last_routed_point_count = int(selected_idx.numel())

        # Exact ResFix order.
        x = query_input
        for layer_idx, layer in enumerate(self.transformer.layers):
            attention_residual = residual_input if layer_idx == 0 else x

            x = layer.enc_dec_attention(
                x,
                key_source,
                value_source,
            )
            x = layer.dropout1(x)
            x = layer.norm1(x + attention_residual)

            ffn_residual = x
            x = layer.ffn(x)
            x = layer.dropout2(x)
            x = layer.norm2(x + ffn_residual)

        return x

'''
scene = scene[:class_end] + routed_method + scene[class_end:]

qm = re.search(
    r'(?m)^(?P<ind>[ \t]*)q_lip\s*=\s*self\._make_lip_matrix_query\(\s*lip_f\s*,\s*enc_a\s*\)\s*$',
    scene,
)
if not qm:
    raise RuntimeError('Could not find MatrixQ Lip query assignment')

qline = qm.group(0)
ind = qm.group('ind')
router_forward = qline + '\n' + ind + r'''# Audio Top-1 router.
''' + ind + r'''_router_audio = enc_a
''' + ind + r'''if _router_audio.dim() == 3:
''' + ind + r'''    if _router_audio.shape[1] != 1:
''' + ind + r'''        raise RuntimeError(
''' + ind + r'''            f"Router-v1 expects enc_a [B,1,64], "
''' + ind + r'''            f"got {tuple(_router_audio.shape)}"
''' + ind + r'''        )
''' + ind + r'''    _router_audio = _router_audio[:, 0, :]
''' + ind + r'''elif _router_audio.dim() != 2:
''' + ind + r'''    raise RuntimeError(
''' + ind + r'''        f"Router-v1 expects enc_a [B,64] or [B,1,64], "
''' + ind + r'''        f"got {tuple(_router_audio.shape)}"
''' + ind + r'''    )
''' + ind + r'''
''' + ind + r'''# Controlled ablation: CE updates router only, not shared audio encoder.
''' + ind + r'''router_logits = self.lip_cluster_router(_router_audio.detach())
''' + ind + r'''router_selected = router_logits.argmax(dim=-1)
''' + ind + r'''self.last_router_logits = router_logits
''' + ind + r'''self.last_router_selected = router_selected
'''
scene = scene[:qm.start()] + router_forward + scene[qm.end():]

lip_call_pat = re.compile(
    r'(?P<ind>[ \t]*)o_lip\s*=\s*self\.lip_branch\(\s*'
    r'q_lip\s*,\s*residual_input\s*=\s*lip_f\s*,?\s*\)',
    re.S,
)
lm = lip_call_pat.search(scene)
if not lm:
    raise RuntimeError('Could not find existing ResFix Lip branch call')

ind2 = lm.group('ind')
new_lip_call = (
    f'{ind2}o_lip = self.lip_branch.forward_top1_routed(\n'
    f'{ind2}    q_lip,\n'
    f'{ind2}    residual_input=lip_f,\n'
    f'{ind2}    selected_cluster=router_selected,\n'
    f'{ind2})'
)
scene = scene[:lm.start()] + new_lip_call + scene[lm.end():]

required_scene = [
    'self.lip_cluster_router = nn.Sequential(',
    'def forward_top1_routed(',
    'router_selected = router_logits.argmax(dim=-1)',
    'o_lip = self.lip_branch.forward_top1_routed(',
    'key_source = key_all.index_select(0, selected_idx)',
    'value_source = value_all.index_select(0, selected_idx)',
]
missing = [x for x in required_scene if x not in scene]
if missing:
    raise RuntimeError('Scene audit failed: ' + repr(missing))

if 'lip_pos_deform' in scene:
    raise RuntimeError('Router-v1 must not use LipHead scene')

DST_SCENE.write_text(scene, encoding='utf-8')
py_compile.compile(str(DST_SCENE), doraise=True)

# =============================================================================
# Trainer
# =============================================================================
train = SRC_TRAIN.read_text(encoding='utf-8')

if OLD_SCENE_MODULE not in train:
    raise RuntimeError(f'Could not find scene import: {OLD_SCENE_MODULE}')
train = train.replace(OLD_SCENE_MODULE, NEW_SCENE_MODULE)

if 'import torch.nn.functional as F\n' not in train:
    if 'import torch\n' not in train:
        raise RuntimeError('Could not find import torch')
    train = train.replace(
        'import torch\n',
        'import torch\nimport torch.nn.functional as F\n',
        1,
    )

if 'from pathlib import Path\n' not in train:
    first = re.search(r'(?m)^import ', train)
    if not first:
        raise RuntimeError('Could not locate import block')
    train = train[:first.start()] + 'from pathlib import Path\n' + train[first.start():]

if 'import numpy as np\n' not in train:
    first = re.search(r'(?m)^import ', train)
    train = train[:first.start()] + 'import numpy as np\n' + train[first.start():]

if str(BASE_EXPECTED) not in train:
    raise RuntimeError(f'Could not find expected params {BASE_EXPECTED}')
train = train.replace(str(BASE_EXPECTED), str(NEW_EXPECTED))

train_start = train.find('def train_stage2(')
if train_start < 0:
    raise RuntimeError('Could not find def train_stage2(')
train_end = train.find('\nif __name__ == ', train_start)
if train_end < 0:
    train_end = len(train)

train_block = train[train_start:train_end]
open_pos = train_block.find('    open_sup = build_opening_supervision(')
if open_pos < 0:
    raise RuntimeError('Could not find LipOpen supervision setup')

close_pos = train_block.find('\n    )', open_pos)
if close_pos < 0:
    raise RuntimeError('Could not find end of LipOpen setup')
close_pos += len('\n    )')

router_setup = r'''

    # Router-v1 supervision.
    _router_dir = Path(args.router_cluster_dir)
    _router_fids_path = _router_dir / "frame_ids.npy"
    _router_labels_path = _router_dir / "labels.npy"

    if not _router_fids_path.is_file():
        raise FileNotFoundError(_router_fids_path)
    if not _router_labels_path.is_file():
        raise FileNotFoundError(_router_labels_path)

    _router_fids = np.asarray(np.load(_router_fids_path), dtype=np.int64)
    _router_labels = np.asarray(np.load(_router_labels_path), dtype=np.int64)

    if (
        _router_fids.ndim != 1
        or _router_labels.ndim != 1
        or len(_router_fids) != len(_router_labels)
    ):
        raise RuntimeError(
            f"Bad router arrays: frame_ids={_router_fids.shape}, "
            f"labels={_router_labels.shape}"
        )
    if len(np.unique(_router_fids)) != len(_router_fids):
        raise RuntimeError("Router frame_ids contain duplicates")
    if _router_labels.min() < 0 or _router_labels.max() >= 7:
        raise RuntimeError(
            f"Router-v1 requires labels C0..C6, got "
            f"min={_router_labels.min()} max={_router_labels.max()}"
        )

    _router_label_by_uid = {
        int(uid): int(cid)
        for uid, cid in zip(_router_fids, _router_labels)
    }

    _router_counts = np.bincount(
        _router_labels,
        minlength=7,
    ).astype(np.float32)
    if (_router_counts <= 0).any():
        raise RuntimeError(
            f"Empty GeoLip router cluster: {_router_counts.tolist()}"
        )

    _router_weights_np = (
        _router_counts.sum() / np.maximum(_router_counts, 1.0)
    )
    _router_weights_np = _router_weights_np / _router_weights_np.mean()
    _router_class_weights = torch.as_tensor(
        _router_weights_np,
        dtype=torch.float32,
        device="cuda",
    )

    _router_impl = stage2_net.deformation_net
    if not hasattr(_router_impl, "lip_cluster_router"):
        raise RuntimeError("Router-v1 architecture is not installed")

    _router_params = sum(
        p.numel()
        for p in _router_impl.lip_cluster_router.parameters()
        if p.requires_grad
    )
    if _router_params != 4615:
        raise RuntimeError(
            f"Router param mismatch: {_router_params} != 4615"
        )

    print("=" * 84)
    print("[Router-v1] supervision prepared")
    print("[Router-v1] routing         : predicted hard Top-1")
    print("[Router-v1] GT use          : CE only, never K/V routing")
    print("[Router-v1] router input    : detached enc_a[64]")
    print("[Router-v1] cluster counts  :", _router_counts.astype(int).tolist())
    print("[Router-v1] router params   :", _router_params)
    print("[Router-v1] K/V             : selected Ck individual points")
    print("[Router-v1] expected params : 548295")
    print("=" * 84)
'''

insert_at = train_start + close_pos
train = train[:insert_at] + router_setup + train[insert_at:]

old_loss = '''        open_weighted = float(lambda_open) * open_raw\n\n        loss = baseline_loss + open_weighted\n'''
if old_loss not in train:
    raise RuntimeError('Could not find LipOpen final loss block')

new_loss = r'''        open_weighted = float(lambda_open) * open_raw

        _router_logits = stage2_net.deformation_net.last_router_logits
        _router_selected = stage2_net.deformation_net.last_router_selected

        if _router_logits is None or _router_selected is None:
            raise RuntimeError("Router forward did not expose logits/selection")
        if _router_logits.shape[0] != len(viewpoint_cams):
            raise RuntimeError(
                f"Router batch mismatch: logits={tuple(_router_logits.shape)}, "
                f"cams={len(viewpoint_cams)}"
            )

        _router_gt_list = []
        for _cam in viewpoint_cams:
            _uid = int(_cam.uid)
            if _uid not in _router_label_by_uid:
                raise RuntimeError(
                    f"No GeoLip K7 router label for camera uid={_uid}"
                )
            _router_gt_list.append(_router_label_by_uid[_uid])

        _router_gt = torch.as_tensor(
            _router_gt_list,
            dtype=torch.long,
            device=_router_logits.device,
        )

        router_ce = F.cross_entropy(
            _router_logits,
            _router_gt,
            weight=_router_class_weights.to(_router_logits.device),
        )
        router_weighted = float(args.lambda_router) * router_ce

        loss = baseline_loss + open_weighted + router_weighted
'''
train = train.replace(old_loss, new_loss, 1)

metric_marker = '''        metrics["open_abs_error"] = float(\n            (open_pred.detach() - open_target.detach())\n            .abs().mean().item()\n        )\n'''
if metric_marker not in train:
    raise RuntimeError('Could not find LipOpen metric marker')

router_metrics = metric_marker + r'''
        _router_correct = (
            _router_selected.detach().reshape(-1)
            == _router_gt.detach().reshape(-1)
        ).float().mean()

        metrics["router_ce"] = float(router_ce.detach().item())
        metrics["router_weighted"] = float(router_weighted.detach().item())
        metrics["router_acc"] = float(_router_correct.item())
        metrics["router_selected"] = int(
            _router_selected.detach().reshape(-1)[0].item()
        )
        metrics["router_gt"] = int(
            _router_gt.detach().reshape(-1)[0].item()
        )
        metrics["router_points"] = int(
            getattr(
                stage2_net.deformation_net.lip_branch,
                "last_routed_point_count",
                -1,
            )
        )
'''
train = train.replace(metric_marker, router_metrics, 1)

grad_marker = '''            print(\n                "[MatrixQ+LipOpen][GRAD] pos_deform mean_abs:",\n                None\n                if pos_param.grad is None\n                else float(pos_param.grad.abs().mean().item()),\n            )\n'''
if grad_marker in train:
    train = train.replace(
        grad_marker,
        grad_marker + r'''            _router_param0 = next(
                stage2_net.deformation_net.lip_cluster_router.parameters()
            )
            print(
                "[Router-v1][GRAD] lip_cluster_router mean_abs:",
                None
                if _router_param0.grad is None
                else float(_router_param0.grad.abs().mean().item()),
            )
''',
        1,
    )

train_start2 = train.find('def train_stage2(')
train_end2 = train.find('\nif __name__ == ', train_start2)
if train_end2 < 0:
    train_end2 = len(train)
block2 = train[train_start2:train_end2]

pm = re.search(
    r'        progress\.set_postfix\(\n.*?        \)\n',
    block2,
    re.S,
)
if not pm:
    raise RuntimeError('Could not find progress.set_postfix')

new_progress = r'''        progress.set_postfix(
            loss=f"{ema_loss:.5f}",
            rec=f"{metrics['recon_loss']:.4f}",
            lip=(
                "None"
                if metrics["lip_weighted"] is None
                else f"{metrics['lip_weighted']:.4f}"
            ),
            op=f"{metrics['open_weighted']:.4f}",
            pg=f"{metrics['open_pred_mean']:.3f}",
            tg=f"{metrics['open_target_mean']:.3f}",
            rt=f"{metrics['router_weighted']:.4f}",
            racc=f"{metrics['router_acc']:.0f}",
            rsel=f"C{metrics['router_selected']}/C{metrics['router_gt']}",
            rp=f"{metrics['router_points']}",
            psnr=f"{metrics['psnr']:.2f}",
            lr=f"{lr:.1e}",
        )
'''
train = (
    train[:train_start2 + pm.start()]
    + new_progress
    + train[train_start2 + pm.end():]
)

resume_marker = '    parser.add_argument("--resume", type=str, default="")\n'
if resume_marker not in train:
    raise RuntimeError('Could not find --resume parser marker')

router_cli = r'''    parser.add_argument(
        "--router_cluster_dir",
        type=str,
        default="cluster_outputs/obama/geolip_cluster_k7/train",
    )
    parser.add_argument(
        "--lambda_router",
        type=float,
        default=1.0,
        help=(
            "Class-balanced CE weight. Router input is detached, "
            "so CE updates only router parameters."
        ),
    )
'''
train = train.replace(resume_marker, router_cli + resume_marker, 1)

required_train = [
    NEW_SCENE_MODULE,
    '548295',
    '--router_cluster_dir',
    '--lambda_router',
    'router_ce = F.cross_entropy(',
    'last_router_logits',
    'last_router_selected',
]
missing = [x for x in required_train if x not in train]
if missing:
    raise RuntimeError('Trainer audit failed: ' + repr(missing))

if 'lip_pos_deform' in train:
    raise RuntimeError('Router-v1 must not include LipHead code')

DST_TRAIN.write_text(train, encoding='utf-8')
py_compile.compile(str(DST_TRAIN), doraise=True)

# =============================================================================
# Renderer
# =============================================================================
render = SRC_RENDER.read_text(encoding='utf-8')
render = render.replace(
    'import train_stage2_geolip_k7_keyid_resfix_matrixq as stage2_train',
    'import train_stage2_router_v1 as stage2_train',
)
render = render.replace(
    'from train_stage2_geolip_k7_keyid_resfix_matrixq import',
    'from train_stage2_router_v1 import',
)
render = render.replace(OLD_SCENE_MODULE, NEW_SCENE_MODULE)
render = render.replace(str(BASE_EXPECTED), str(NEW_EXPECTED))
render = render.replace(
    'obama_stage2_geolip_k7_keyid_resfix_matrixq',
    'obama_stage2_router_v1',
)

DST_RENDER.write_text(render, encoding='utf-8')
py_compile.compile(str(DST_RENDER), doraise=True)

# Final audit.
assert 'forward_top1_routed' in DST_SCENE.read_text(encoding='utf-8')
assert 'router_selected = router_logits.argmax(dim=-1)' in DST_SCENE.read_text(encoding='utf-8')
assert '548295' in DST_TRAIN.read_text(encoding='utf-8')

print('=' * 96)
print('ROUTER-V1 TOP-1 EXPERIMENT CREATED')
print('scene :', DST_SCENE)
print('train :', DST_TRAIN)
print('render:', DST_RENDER)
print('syntax: PASS')
print()
print('Audio -> Router(64->64->7) -> predicted Top-1 Ck')
print('Lip Q: MatrixQuery unchanged')
print('Lip K: KeyEncoder([F,cluster_emb]) unchanged')
print('Lip V: F unchanged')
print("Only selected Ck's individual Lip points are used as K/V")
print('No cluster averaging')
print('Eye/View/Fusion/shared heads/LipOpen unchanged')
print('LipHead NOT used')
print('GT Ck is used only for router CE, never for routing')
print('Batch size must be 1')
print('params:', BASE_EXPECTED, '+', ROUTER_PARAMS, '=', NEW_EXPECTED)
print('=' * 96)
