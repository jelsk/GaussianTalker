#!/usr/bin/env python3
from pathlib import Path
import re
import shutil
import py_compile

ROOT = Path("/home/ubuntu/code/ihjung/GaussianTalker4")

SRC_SCENE = ROOT / "scene/deformation_stage2_geolip_k7_keyid_resfix.py"
SRC_TRAIN = ROOT / "train_stage2_geolip_k7_keyid_resfix.py"

DST_SCENE = ROOT / "scene/deformation_stage2_geolip_k7_keyid_resfix_matrixq.py"
DST_TRAIN = ROOT / "train_stage2_geolip_k7_keyid_resfix_matrixq.py"

OLD_STEM = "geolip_k7_keyid_resfix"
NEW_STEM = "geolip_k7_keyid_resfix_matrixq"

OLD_VERSION = "2026-08-24-geolip-k7-keyid-resfix-v1"
NEW_VERSION = "2026-08-25-geolip-k7-keyid-resfix-matrixq-v1"

D_MODEL = 64
MATRIX_PARAMS = D_MODEL * (D_MODEL * D_MODEL) + (D_MODEL * D_MODEL)
BASE_RESFIX_PARAMS = 277440
EXPECTED_PARAMS = BASE_RESFIX_PARAMS + MATRIX_PARAMS  # 543680


def require(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)


require(SRC_SCENE)
require(SRC_TRAIN)

for dst in (DST_SCENE, DST_TRAIN):
    if dst.exists():
        backup = Path(str(dst) + ".bak_before_matrixq_regen")
        if not backup.exists():
            shutil.copy2(dst, backup)
            print("[backup existing]", backup)

scene = SRC_SCENE.read_text(encoding="utf-8")
scene = scene.replace(OLD_STEM, NEW_STEM)
scene = scene.replace(OLD_VERSION, NEW_VERSION)

if "self.lip_query_matrix" not in scene:
    pat = re.compile(
        r'(?P<indent>[ \t]*)self\.cam_mlp\s*=\s*MLP\(\s*12\s*,\s*args\.d_model\s*,\s*64\s*,\s*2\s*\)\s*\n'
    )
    m = pat.search(scene)
    if not m:
        raise RuntimeError(
            "Could not find self.cam_mlp = MLP(12, args.d_model, 64, 2)"
        )

    indent = m.group("indent")
    add = (
        m.group(0)
        + "\n"
        + indent + "# MatrixQuery (Lip only): F_lip[64] -> M_i[64,64].\n"
        + indent + "# Audio is the existing baseline audio_mlp 64D token.\n"
        + indent + "self.lip_query_matrix = nn.Linear(\n"
        + indent + "    args.d_model,\n"
        + indent + "    args.d_model * args.d_model,\n"
        + indent + ")\n"
        + indent + "self.lip_query_matrix.apply(_xavier_linear_init)\n"
    )
    scene = scene[:m.start()] + add + scene[m.end():]

if "def _make_lip_matrix_query(" not in scene:
    marker = re.search(r'(?m)^    def _make_query\(', scene)
    if not marker:
        raise RuntimeError("Could not find def _make_query(")

    method = '''    def _make_lip_matrix_query(
        self,
        spatial_feature: torch.Tensor,
        audio_token: torch.Tensor,
    ) -> torch.Tensor:
        """
        Lip MatrixQuery:
            F_lip [B,N,D]
              -> Linear(D,D*D)
              -> M [B,N,D,D]

            Audio [B,1,D] -> [B,D,1]

            Q_i = M_i @ Audio
              -> [B,N,D]

        No GT cluster or GT geometry is used.
        """
        if spatial_feature.dim() != 3:
            raise RuntimeError(
                f"MatrixQuery expects spatial_feature [B,N,D], "
                f"got {tuple(spatial_feature.shape)}"
            )

        B, N, D = spatial_feature.shape
        if D != self.args.d_model:
            raise RuntimeError(
                f"MatrixQuery D mismatch: feature D={D}, "
                f"d_model={self.args.d_model}"
            )

        if audio_token.dim() == 2:
            audio_token = audio_token.unsqueeze(1)
        if audio_token.dim() != 3:
            raise RuntimeError(
                f"MatrixQuery expects audio [B,1,D] or [B,D], "
                f"got {tuple(audio_token.shape)}"
            )
        if audio_token.shape[-1] != D:
            raise RuntimeError(
                f"MatrixQuery audio D={audio_token.shape[-1]} != feature D={D}"
            )
        if audio_token.shape[1] != 1:
            raise RuntimeError(
                f"MatrixQuery expects one frame-level audio token, "
                f"got {tuple(audio_token.shape)}"
            )

        if audio_token.shape[0] == 1 and B > 1:
            audio_token = audio_token.expand(B, -1, -1)
        elif audio_token.shape[0] != B:
            raise RuntimeError(
                f"MatrixQuery batch mismatch: spatial B={B}, "
                f"audio B={audio_token.shape[0]}"
            )

        matrix = self.lip_query_matrix(spatial_feature).reshape(B, N, D, D)
        audio_col = audio_token[:, 0, :].unsqueeze(-1)

        query = torch.matmul(
            matrix,
            audio_col[:, None, :, :],
        ).squeeze(-1)

        if query.shape != spatial_feature.shape:
            raise RuntimeError(
                f"MatrixQuery output {tuple(query.shape)} "
                f"!= spatial shape {tuple(spatial_feature.shape)}"
            )
        if not torch.isfinite(query).all():
            raise RuntimeError("MatrixQuery produced non-finite values")

        return query

'''
    scene = scene[:marker.start()] + method + scene[marker.start():]

patterns = [
    re.compile(r'q_lip\s*=\s*self\._make_query\(\s*lip_f\s*,\s*enc_a\s*\)'),
]
hits = []
for pat in patterns:
    hits.extend(list(pat.finditer(scene)))

spans = sorted(set((m.start(), m.end()) for m in hits))
if len(spans) != 1:
    candidates = [
        line for line in scene.splitlines()
        if "q_lip" in line or "_make_query(" in line
    ]
    raise RuntimeError(
        "Expected exactly one Lip additive query assignment, "
        f"found {len(spans)}.\nCandidates:\n" + "\n".join(candidates[:30])
    )

st, en = spans[0]
scene = scene[:st] + (
    "q_lip = self._make_lip_matrix_query(lip_f, enc_a)"
) + scene[en:]

DST_SCENE.write_text(scene, encoding="utf-8")

train = SRC_TRAIN.read_text(encoding="utf-8")
train = train.replace(OLD_STEM, NEW_STEM)
train = train.replace(OLD_VERSION, NEW_VERSION)
train = train.replace(str(BASE_RESFIX_PARAMS), str(EXPECTED_PARAMS))

needle = "    stage2_net.train()\n"
positions = [m.start() for m in re.finditer(re.escape(needle), train)]
if not positions:
    raise RuntimeError("No stage2_net.train() location found")

audit = f'''    stage2_net.train()

    _matrixq = stage2_net.deformation_net.lip_query_matrix
    if tuple(_matrixq.weight.shape) != (4096, 64):
        raise RuntimeError(
            f"Wrong MatrixQuery weight shape: {{tuple(_matrixq.weight.shape)}} "
            "!= (4096, 64)"
        )

    _trainable_count_matrixq = sum(
        p.numel() for p in stage2_net.parameters() if p.requires_grad
    )

    print("[MatrixQ] Lip Q = reshape(Linear(F_lip), [64,64]) @ Audio[64,1]")
    print("[MatrixQ] Eye/View Q = unchanged additive query")
    print("[MatrixQ] K/V = unchanged ResFix | K=KeyID(F), V=F")
    print("[MatrixQ] ResFix residual = unchanged A + baseline spatial F")
    print("[MatrixQ] loss = reconstruction only")
    print("[MatrixQ] added params =", {MATRIX_PARAMS})
    print("[MatrixQ] expected trainable params =", {EXPECTED_PARAMS})
    print("[MatrixQ] actual trainable params   =", _trainable_count_matrixq)

    if _trainable_count_matrixq != {EXPECTED_PARAMS}:
        raise RuntimeError(
            f"MatrixQuery trainable-param mismatch: "
            f"{{_trainable_count_matrixq}} != {EXPECTED_PARAMS}"
        )
'''

pos = positions[-1]
train = train[:pos] + audit + train[pos + len(needle):]

DST_TRAIN.write_text(train, encoding="utf-8")

py_compile.compile(str(DST_SCENE), doraise=True)
py_compile.compile(str(DST_TRAIN), doraise=True)

scene_check = DST_SCENE.read_text(encoding="utf-8")
train_check = DST_TRAIN.read_text(encoding="utf-8")

assert "self.lip_query_matrix = nn.Linear(" in scene_check
assert "def _make_lip_matrix_query(" in scene_check
assert "q_lip = self._make_lip_matrix_query(lip_f, enc_a)" in scene_check
assert "q_eye = self._make_lip_matrix_query" not in scene_check
assert "q_view = self._make_lip_matrix_query" not in scene_check
assert NEW_STEM in train_check

print("=" * 88)
print("MATRIXQUERY EXPERIMENT CREATED")
print("scene :", DST_SCENE)
print("train :", DST_TRAIN)
print("syntax: PASS")
print("added MatrixQuery params :", MATRIX_PARAMS)
print("expected total trainable :", EXPECTED_PARAMS)
print("Lip  : Q = M(F_lip) @ Audio")
print("Eye  : unchanged")
print("View : unchanged")
print("K/V  : unchanged")
print("Loss : reconstruction only")
print("=" * 88)
