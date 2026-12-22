#!/usr/bin/env python3
from pathlib import Path
import py_compile

repo = Path(".")
src_helper = repo / "debugging/diagnose_stage2_geolip_k7_keyid_resfix_matrixq.py"
dst_helper = repo / "debugging/diagnose_stage2_geolip_k7_keyid_resfix_matrixq_liphead.py"

src_main = repo / "debugging/diagnose_matrixq_lip_opening_bottleneck.py"
dst_main = repo / "debugging/diagnose_matrixq_lip_opening_bottleneck_liphead.py"

for p in (src_helper, src_main):
    if not p.is_file():
        raise FileNotFoundError(p)

s = src_helper.read_text(encoding="utf-8")

old = "from train_stage2_geolip_k7_keyid_resfix_matrixq import ("
new = "from train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen_liphead import ("
if old not in s:
    raise RuntimeError("Could not find MatrixQ trainer import in helper diagnostic")
s = s.replace(old, new, 1)

if "EXPECTED_PARAMS = 543680" not in s:
    raise RuntimeError("Could not find old EXPECTED_PARAMS")
s = s.replace("EXPECTED_PARAMS = 543680", "EXPECTED_PARAMS = 552387", 1)

s = s.replace(
    'VERSION = "2026-08-25-matrixq-point-specific-diagnostic-v1"',
    'VERSION = "2026-08-26-matrixq-liphead-point-specific-diagnostic-v1"',
    1,
)

old_dx = '"dx": model.pos_deform(hidden).index_select(1, lip_idx),'
new_dx = '"dx": model.lip_pos_deform(H),'
if old_dx not in s:
    raise RuntimeError(
        "Could not find old shared-pos_deform dx calculation in run_variant"
    )
s = s.replace(old_dx, new_dx, 1)

needle = '''    if not hasattr(model, "_make_lip_matrix_query"):
        raise RuntimeError("model._make_lip_matrix_query is missing")
'''
insert = needle + '''    if not hasattr(model, "lip_pos_deform"):
        raise RuntimeError("model.lip_pos_deform is missing")
'''
if needle not in s:
    raise RuntimeError("Could not find MatrixQ architecture audit")
s = s.replace(needle, insert, 1)

required = [
    "train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen_liphead",
    "EXPECTED_PARAMS = 552387",
    '"dx": model.lip_pos_deform(H),',
    'hasattr(model, "lip_pos_deform")',
]
missing = [x for x in required if x not in s]
if missing:
    raise RuntimeError(f"Helper audit failed: {missing}")

dst_helper.write_text(s, encoding="utf-8")
py_compile.compile(str(dst_helper), doraise=True)

m = src_main.read_text(encoding="utf-8")

old_import = (
    "from debugging.diagnose_stage2_geolip_k7_keyid_resfix_matrixq import ("
)
new_import = (
    "from debugging.diagnose_stage2_geolip_k7_keyid_resfix_matrixq_liphead import ("
)
if old_import not in m:
    raise RuntimeError("Could not find MatrixQ helper import in main diagnostic")
m = m.replace(old_import, new_import, 1)

m = m.replace(
    'VERSION = "2026-08-26-matrixq-lip-opening-bottleneck-v1"',
    'VERSION = "2026-08-26-matrixq-liphead-opening-bottleneck-v1"',
    1,
)

if "diagnose_stage2_geolip_k7_keyid_resfix_matrixq_liphead" not in m:
    raise RuntimeError("Main diagnostic audit failed")

dst_main.write_text(m, encoding="utf-8")
py_compile.compile(str(dst_main), doraise=True)

print("=" * 88)
print("LIPHEAD BOTTLENECK DIAGNOSTIC CREATED")
print("helper:", dst_helper)
print("main  :", dst_main)
print("syntax: PASS")
print("expected params: 552387")
print("dx path: H_lip -> lip_pos_deform -> dx_lip")
print("=" * 88)
