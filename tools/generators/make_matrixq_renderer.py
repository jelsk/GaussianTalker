#!/usr/bin/env python3
from pathlib import Path
import py_compile

src = Path("render_stage2_geolip_k7_keyid_resfix.py")
dst = Path("render_stage2_geolip_k7_keyid_resfix_matrixq.py")

if not src.is_file():
    raise FileNotFoundError(src)

s = src.read_text(encoding="utf-8")

old = "import train_stage2_geolip_k7_keyid_resfix as stage2_train"
new = "import train_stage2_geolip_k7_keyid_resfix_matrixq as stage2_train"
if old not in s:
    raise RuntimeError(f"Could not find expected import: {old}")
s = s.replace(old, new, 1)

old = 'SCRIPT_TAG = "GEOLIP_K7_KEYID_RESFIX_RENDER"'
new = 'SCRIPT_TAG = "GEOLIP_K7_KEYID_RESFIX_MATRIXQ_RENDER"'
if old not in s:
    raise RuntimeError("Could not find SCRIPT_TAG")
s = s.replace(old, new, 1)

old = "EXPECTED_TRAINABLE_PARAMS = 277440"
new = "EXPECTED_TRAINABLE_PARAMS = 543680"
if old not in s:
    raise RuntimeError("Could not find EXPECTED_TRAINABLE_PARAMS")
s = s.replace(old, new, 1)

required = [
    "train_stage2_geolip_k7_keyid_resfix_matrixq as stage2_train",
    'SCRIPT_TAG = "GEOLIP_K7_KEYID_RESFIX_MATRIXQ_RENDER"',
    "EXPECTED_TRAINABLE_PARAMS = 543680",
    "load_baseline_and_install_stage2",
    "strict=True",
]
missing = [x for x in required if x not in s]
if missing:
    raise RuntimeError("Renderer audit failed: " + repr(missing))

dst.write_text(s, encoding="utf-8")
py_compile.compile(str(dst), doraise=True)

print("created:", dst)
print("syntax: PASS")
print("expected MatrixQ trainable params: 543680")
