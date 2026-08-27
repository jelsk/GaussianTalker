#!/usr/bin/env python3
from pathlib import Path
import py_compile
import re
import shutil

ROOT = Path(".")
SRC_SCENE = ROOT / "scene/deformation_stage2_geolip_k7_keyid_resfix_matrixq.py"
DST_SCENE = ROOT / "scene/deformation_stage2_geolip_k7_keyid_resfix_matrixq_liphead.py"

SRC_TRAIN = ROOT / "train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen.py"
DST_TRAIN = ROOT / "train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen_liphead.py"

OLD_SCENE_STEM = "deformation_stage2_geolip_k7_keyid_resfix_matrixq"
NEW_SCENE_STEM = "deformation_stage2_geolip_k7_keyid_resfix_matrixq_liphead"

OLD_VERSION = "2026-08-25-geolip-k7-keyid-resfix-matrixq-v1"
NEW_VERSION = "2026-08-26-geolip-k7-keyid-resfix-matrixq-liphead-v1"

D_MODEL = 64
NET_WIDTH = 128
LIP_HEAD_PARAMS = D_MODEL * NET_WIDTH + NET_WIDTH + NET_WIDTH * 3 + 3  # 8707
OLD_EXPECTED = 543680
NEW_EXPECTED = OLD_EXPECTED + LIP_HEAD_PARAMS  # 552387


def require(path):
    if not path.is_file():
        raise FileNotFoundError(path)


require(SRC_SCENE)
require(SRC_TRAIN)

for dst in (DST_SCENE, DST_TRAIN):
    if dst.exists():
        bak = Path(str(dst) + ".bak")
        if not bak.exists():
            shutil.copy2(dst, bak)
            print("[backup]", bak)

# =============================================================================
# Scene architecture
# =============================================================================
scene = SRC_SCENE.read_text(encoding="utf-8")
scene = scene.replace(OLD_VERSION, NEW_VERSION)

if "self.lip_pos_deform = nn.Sequential(" in scene:
    raise RuntimeError("Source scene already contains lip_pos_deform")

pos_block = '''        self.pos_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 3)
        )
'''
if pos_block not in scene:
    raise RuntimeError("Could not find exact pos_deform definition")

lip_block = pos_block + '''        # Lip-specific XYZ decoder.
        # Same topology as shared pos_deform; both are loaded from the same
        # baseline pos_deform checkpoint before Stage2 optimization.
        self.lip_pos_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(args.d_model, self.W), nn.ReLU(), nn.Linear(self.W, 3)
        )
'''
scene = scene.replace(pos_block, lip_block, 1)

needle = '''            self.pos_deform,
            self.scales_deform,
'''
replacement = '''            self.pos_deform,
            self.lip_pos_deform,
            self.scales_deform,
'''

# Module initialization list.
if needle not in scene:
    raise RuntimeError("Could not find pos_deform in module init list")
scene = scene.replace(needle, replacement, 1)

# Final-head small-gain list.
if needle not in scene:
    raise RuntimeError("Could not find pos_deform in head init list")
scene = scene.replace(needle, replacement, 1)

pair = '''            ("pos_deform", self.pos_deform, src.pos_deform),
'''
if pair not in scene:
    raise RuntimeError("Could not find pos_deform baseline init pair")
scene = scene.replace(
    pair,
    pair + '''            ("lip_pos_deform", self.lip_pos_deform, src.pos_deform),
''',
    1,
)

old_dx = '''        if self.args.no_dx:
            pts = points[:, :, :3]
        else:
            dx = self.pos_deform(hidden)
            pts = points[:, :, :3] * mask + dx
'''
new_dx = '''        if self.args.no_dx:
            pts = points[:, :, :3]
        else:
            # Shared decoder remains responsible for all non-Lip points.
            dx = self.pos_deform(hidden)

            # Only the Lip rows get a dedicated xyz decoder.
            lip_dx = self.lip_pos_deform(h_lip)

            if lip_dx.shape[:2] != (
                points.shape[0],
                self.base_lip_indices.numel(),
            ):
                raise RuntimeError(
                    f"LipHead shape mismatch: lip_dx={tuple(lip_dx.shape)}, "
                    f"B={points.shape[0]}, Nlip={self.base_lip_indices.numel()}"
                )

            # Replacing Lip rows makes their xyz loss backprop through
            # lip_pos_deform -> h_lip, while non-Lip rows keep pos_deform.
            dx = dx.index_copy(
                1,
                self.base_lip_indices,
                lip_dx,
            )

            pts = points[:, :, :3] * mask + dx
'''
if old_dx not in scene:
    raise RuntimeError("Could not find expected shared pos_deform forward block")
scene = scene.replace(old_dx, new_dx, 1)

scene_required = [
    "self.lip_pos_deform = nn.Sequential(",
    '("lip_pos_deform", self.lip_pos_deform, src.pos_deform)',
    "lip_dx = self.lip_pos_deform(h_lip)",
    "dx = dx.index_copy(",
    "self.scales_deform(hidden)",
    "self.rotations_deform(hidden)",
]
missing = [x for x in scene_required if x not in scene]
if missing:
    raise RuntimeError("Scene audit failed: " + repr(missing))

DST_SCENE.write_text(scene, encoding="utf-8")
py_compile.compile(str(DST_SCENE), doraise=True)

# =============================================================================
# Trainer
# =============================================================================
train = SRC_TRAIN.read_text(encoding="utf-8")

if OLD_SCENE_STEM not in train:
    candidates = [
        line for line in train.splitlines()
        if "deformation_stage2_geolip" in line
    ]
    raise RuntimeError(
        "Could not find MatrixQ scene import/stem in trainer:\n"
        + "\n".join(candidates[:20])
    )

train = train.replace(OLD_SCENE_STEM, NEW_SCENE_STEM)
train = train.replace(OLD_VERSION, NEW_VERSION)

if str(OLD_EXPECTED) not in train:
    raise RuntimeError(
        f"Could not find old expected param count {OLD_EXPECTED}"
    )
train = train.replace(str(OLD_EXPECTED), str(NEW_EXPECTED))

marker = '''    print("[MatrixQ] actual trainable params   =", _trainable_count_matrixq)
'''
if marker not in train:
    raise RuntimeError("Could not find MatrixQ parameter audit print")

liphead_audit = marker + f'''
    _impl_liphead = stage2_net.deformation_net

    if not hasattr(_impl_liphead, "lip_pos_deform"):
        raise RuntimeError("Lip-specific pos head was not installed")

    _liphead_params = sum(
        p.numel()
        for p in _impl_liphead.lip_pos_deform.parameters()
        if p.requires_grad
    )
    if _liphead_params != {LIP_HEAD_PARAMS}:
        raise RuntimeError(
            f"LipHead param mismatch: {{_liphead_params}} != {LIP_HEAD_PARAMS}"
        )

    # Clean ablation audit: at iteration 0, both xyz heads must be exact
    # copies of the same baseline pos_deform.
    _shared_sd = _impl_liphead.pos_deform.state_dict()
    _lip_sd = _impl_liphead.lip_pos_deform.state_dict()
    _head_max_abs = 0.0
    for _k in _shared_sd:
        _head_max_abs = max(
            _head_max_abs,
            float((_shared_sd[_k] - _lip_sd[_k]).abs().max().item()),
        )

    print("[LipHead] Lip xyz head params      :", _liphead_params)
    print("[LipHead] shared/lip init max_abs :", _head_max_abs)
    print("[LipHead] expected total trainable:", {NEW_EXPECTED})
    print("[LipHead] actual total trainable  :", _trainable_count_matrixq)
    print("[LipHead] routing: Lip -> lip_pos_deform | non-Lip -> pos_deform")
    print("[LipHead] scale/rotation/opacity/SH heads remain shared")

    if _head_max_abs != 0.0:
        raise RuntimeError(
            f"LipHead must start identical to shared pos_deform, "
            f"max_abs={{_head_max_abs}}"
        )
'''
train = train.replace(marker, liphead_audit, 1)

old_grad = '''            pos_param = next(
                stage2_net.deformation_net.pos_deform.parameters()
            )
'''
if old_grad in train:
    train = train.replace(
        old_grad,
        old_grad + '''            lip_pos_param = next(
                stage2_net.deformation_net.lip_pos_deform.parameters()
            )
''',
        1,
    )

old_print = '''            print(
                "[MatrixQ+LipOpen][GRAD] pos_deform mean_abs:",
                None
                if pos_param.grad is None
                else float(pos_param.grad.abs().mean().item()),
            )
'''
if old_print in train:
    train = train.replace(
        old_print,
        old_print + '''            print(
                "[MatrixQ+LipOpen][GRAD] lip_pos_deform mean_abs:",
                None
                if lip_pos_param.grad is None
                else float(lip_pos_param.grad.abs().mean().item()),
            )
''',
        1,
    )

train_required = [
    NEW_SCENE_STEM,
    str(NEW_EXPECTED),
    "lip_pos_deform",
    "[LipHead] routing:",
    "compute_open_loss(",
    "lip_l1_weight=lip_l1_weight",
    "--loss_preset",
]
missing = [x for x in train_required if x not in train]
if missing:
    raise RuntimeError("Trainer audit failed: " + repr(missing))

DST_TRAIN.write_text(train, encoding="utf-8")
py_compile.compile(str(DST_TRAIN), doraise=True)

print("=" * 96)
print("MATRIXQ + LIPOPEN + LIP-SPECIFIC XYZ HEAD CREATED")
print("scene :", DST_SCENE)
print("train :", DST_TRAIN)
print("syntax: PASS")
print()
print("Architecture:")
print("  H_lip        -> lip_pos_deform -> dx_lip")
print("  H_nonlip     -> pos_deform     -> dx_nonlip")
print("  scale/rotation/opacity/SH remain shared")
print()
print("Lip head params        :", LIP_HEAD_PARAMS)
print("Old MatrixQ trainable  :", OLD_EXPECTED)
print("New expected trainable :", NEW_EXPECTED)
print()
print("Recommended controlled loss: --loss_preset mid")
print("=" * 96)
