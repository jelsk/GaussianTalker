#!/usr/bin/env python3
from pathlib import Path
import py_compile
import re

SRC = Path("train_stage2_geolip_k7_keyid_resfix_matrixq.py")
DST = Path("train_stage2_geolip_k7_keyid_resfix_matrixq_lipopen.py")
HELPER = Path("utils/lip_open_supervision.py")

if not SRC.is_file():
    raise FileNotFoundError(SRC)
if not HELPER.is_file():
    raise FileNotFoundError(
        f"{HELPER} missing. Copy lip_open_supervision.py to utils/ first."
    )

text = SRC.read_text(encoding="utf-8")

# 1) Import helper.
if "from utils.lip_open_supervision import (" not in text:
    needle = "from utils.params_utils import merge_hparams\n"
    if needle not in text:
        raise RuntimeError("Could not find merge_hparams import")

    insert = (
        "from utils.params_utils import merge_hparams\n"
        "from utils.lip_open_supervision import (\n"
        "    LIPOPEN_VERSION,\n"
        "    build_opening_supervision,\n"
        "    compute_open_loss,\n"
        "    resolve_loss_weights,\n"
        ")\n"
    )
    text = text.replace(needle, insert, 1)

# 2) Replace compute_stage2_loss.
loss_pat = re.compile(
    r"def compute_stage2_loss\(output,\s*opt\):\n.*?(?=\ndef save_stage2\()",
    re.S,
)
m = loss_pat.search(text)
if not m:
    raise RuntimeError("Could not isolate compute_stage2_loss()")

new_loss = '''def compute_stage2_loss(output, opt, lip_l1_weight):
    image = output["rendered_image_tensor"]
    gt = output["gt_tensor"]

    Ll1 = l1_loss(image, gt[:, :3, :, :])
    perceptual = VGG_LOSS(image, gt[:, :3, :, :])
    ssim_value = ssim(image, gt)

    image_loss = (
        0.8 * Ll1
        + 0.01 * perceptual
        + 0.2 * (1.0 - ssim_value)
    )
    loss = image_loss

    lip_raw = None
    lip_weighted = None
    depth_loss = None

    if opt.lip_fine_tuning:
        lip_raw = l1_loss(
            output["rendered_lips_tensor"],
            output["gt_lips_tensor"],
        )
        lip_weighted = float(lip_l1_weight) * lip_raw
        loss = loss + lip_weighted

    if opt.depth_fine_tuning:
        generated_mask = torch.sigmoid(output["depth_tensor"]) * 2 - 1
        depth_loss = 0.4 * l1_loss(
            output["gt_masks_tensor"],
            generated_mask,
        )
        loss = loss + depth_loss

    metrics = {
        "l1": float(Ll1.detach().item()),
        "perceptual": float(perceptual.detach().item()),
        "ssim": float(ssim_value.detach().item()),
        "psnr": float(psnr(image, gt).mean().double().detach().item()),
        "image_loss": float(image_loss.detach().item()),
        "lip_raw": None if lip_raw is None else float(lip_raw.detach().item()),
        "lip_weighted": (
            None
            if lip_weighted is None
            else float(lip_weighted.detach().item())
        ),
        "depth": (
            None
            if depth_loss is None
            else float(depth_loss.detach().item())
        ),
    }
    return loss, metrics


'''
text = text[:m.start()] + new_loss + text[m.end():]

# 3) Insert supervision setup after stage2_net.train() inside train_stage2.
train_start = text.find("def train_stage2(")
if train_start < 0:
    raise RuntimeError("Could not find def train_stage2(")

train_end = text.find("\nif __name__ == ", train_start)
if train_end < 0:
    train_end = len(text)

train_block = text[train_start:train_end]

if "[MatrixQ+LipOpen] supervision init" not in train_block:
    rel = train_block.find("    stage2_net.train()\n")
    if rel < 0:
        candidates = [
            line for line in train_block.splitlines()
            if "stage2_net" in line or ".train()" in line
        ]
        raise RuntimeError(
            "Could not find stage2_net.train() inside train_stage2().\n"
            + "\n".join(candidates[:30])
        )

    insert_at = train_start + rel + len("    stage2_net.train()\n")

    setup = '''
    # [MatrixQ+LipOpen] supervision init
    loss_preset, lip_l1_weight, lambda_open = resolve_loss_weights(args)

    if not opt.lip_fine_tuning:
        raise RuntimeError(
            "MatrixQ+LipOpen requires opt.lip_fine_tuning=True"
        )

    open_sup = build_opening_supervision(
        dataset,
        args,
        gaussians,
        stage2_net,
        margin=float(args.open_ul_margin),
    )

    print("=" * 84)
    print("[MatrixQ+LipOpen] version       :", LIPOPEN_VERSION)
    print("[MatrixQ+LipOpen] preset        :", loss_preset)
    print("[MatrixQ+LipOpen] Lip L1 weight :", lip_l1_weight)
    print("[MatrixQ+LipOpen] lambda_open   :", lambda_open)
    print("[MatrixQ+LipOpen] other losses  : unchanged")
    print("[MatrixQ+LipOpen] L_open target : calibrated per-frame 3DMM opening")
    print("=" * 84)
'''
    text = text[:insert_at] + setup + text[insert_at:]

# 4) Replace render/loss/backward block robustly.
if 'metrics["open_raw"]' not in text:
    train_start = text.find("def train_stage2(")
    train_end = text.find("\nif __name__ == ", train_start)
    if train_end < 0:
        train_end = len(text)
    block = text[train_start:train_end]

    out_pos_rel = block.find("        output = render_from_batch(")
    if out_pos_rel < 0:
        raise RuntimeError(
            "Could not find output = render_from_batch() in train_stage2"
        )

    loss_line = "        loss, metrics = compute_stage2_loss(output, opt)"
    loss_pos_rel = block.find(loss_line, out_pos_rel)
    if loss_pos_rel < 0:
        raise RuntimeError(
            "Could not find loss, metrics = compute_stage2_loss(output, opt)"
        )

    end_marker = '        metrics["total_loss"] = float(loss.detach().item())\n'
    end_rel = block.find(end_marker, loss_pos_rel)
    if end_rel < 0:
        raise RuntimeError(
            "Could not find metrics['total_loss'] assignment"
        )
    end_rel += len(end_marker)

    render_text = block[out_pos_rel:loss_pos_rel].rstrip("\n")
    render_lines = render_text.splitlines()
    indented_render = "\n".join("    " + line for line in render_lines)

    replacement = '''        _capture = {}

        def _capture_deformation_output(_module, _inputs, _output):
            if not isinstance(_output, (tuple, list)) or len(_output) < 1:
                raise RuntimeError("Unexpected deformation output")
            _capture["means3D_final"] = _output[0]

        _hook = stage2_net.register_forward_hook(
            _capture_deformation_output
        )
        try:
''' + indented_render + '''
        finally:
            _hook.remove()

        if "means3D_final" not in _capture:
            raise RuntimeError(
                "Failed to capture means3D_final from renderer deformation forward"
            )

        baseline_loss, metrics = compute_stage2_loss(
            output,
            opt,
            lip_l1_weight=lip_l1_weight,
        )

        open_raw, open_pred, open_target = compute_open_loss(
            _capture["means3D_final"],
            viewpoint_cams,
            open_sup,
        )
        open_weighted = float(lambda_open) * open_raw

        loss = baseline_loss + open_weighted

        metrics["open_raw"] = float(open_raw.detach().item())
        metrics["open_weighted"] = float(open_weighted.detach().item())
        metrics["open_pred_mean"] = float(
            open_pred.detach().mean().item()
        )
        metrics["open_target_mean"] = float(
            open_target.detach().mean().item()
        )
        metrics["open_abs_error"] = float(
            (open_pred.detach() - open_target.detach())
            .abs().mean().item()
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite Stage2 loss at iteration {iteration}"
            )
        if not open_raw.requires_grad:
            raise RuntimeError(
                "L_open has no gradient path to means3D_final"
            )

        loss.backward()

        if iteration == start_iter + 1:
            mq = stage2_net.deformation_net.lip_query_matrix.weight
            pos_param = next(
                stage2_net.deformation_net.pos_deform.parameters()
            )
            print(
                "[MatrixQ+LipOpen][GRAD] lip_query_matrix mean_abs:",
                None
                if mq.grad is None
                else float(mq.grad.abs().mean().item()),
            )
            print(
                "[MatrixQ+LipOpen][GRAD] pos_deform mean_abs:",
                None
                if pos_param.grad is None
                else float(pos_param.grad.abs().mean().item()),
            )

        optimizer.step()

        metrics["recon_loss"] = float(
            baseline_loss.detach().item()
        )
        metrics["total_loss"] = float(loss.detach().item())
'''

    abs_start = train_start + out_pos_rel
    abs_end = train_start + end_rel
    text = text[:abs_start] + replacement + text[abs_end:]

# 5) Progress logging.
if 'op=f"{metrics[\'open_weighted\']:.4f}"' not in text:
    train_start = text.find("def train_stage2(")
    train_end = text.find("\nif __name__ == ", train_start)
    if train_end < 0:
        train_end = len(text)

    block = text[train_start:train_end]
    pm = re.search(
        r"        progress\.set_postfix\(\n.*?        \)\n",
        block,
        re.S,
    )
    if not pm:
        raise RuntimeError("Could not find progress.set_postfix(...)")

    new_progress = '''        progress.set_postfix(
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
            psnr=f"{metrics['psnr']:.2f}",
            lr=f"{lr:.1e}",
        )
'''
    abs_start = train_start + pm.start()
    abs_end = train_start + pm.end()
    text = text[:abs_start] + new_progress + text[abs_end:]

# 6) CLI args.
if "--loss_preset" not in text:
    needle = '    parser.add_argument("--resume", type=str, default="")\n'
    if needle not in text:
        raise RuntimeError("Could not find --resume parser argument")

    cli = '''    parser.add_argument(
        "--loss_preset",
        type=str,
        choices=["low", "mid", "high"],
        default="mid",
        help=(
            "low=(LipL1 0.40, Lopen 0.05), "
            "mid=(LipL1 0.60, Lopen 0.10), "
            "high=(LipL1 0.80, Lopen 0.20)"
        ),
    )
    parser.add_argument(
        "--lip_l1_weight",
        type=float,
        default=-1.0,
        help="Override preset Lip crop L1 weight; -1 uses preset.",
    )
    parser.add_argument(
        "--lambda_open",
        type=float,
        default=-1.0,
        help="Override preset L_open weight; -1 uses preset.",
    )
    parser.add_argument(
        "--open_ul_margin",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--open_3dmm_dir",
        type=str,
        default="data_utils/face_tracking/3DMM",
    )
'''
    text = text.replace(needle, cli + needle, 1)

# 7) Audits.
required = [
    "build_opening_supervision(",
    "compute_open_loss(",
    "lip_l1_weight=lip_l1_weight",
    'metrics["open_raw"]',
    'metrics["open_weighted"]',
    "--loss_preset",
    "--lambda_open",
    "lip_query_matrix",
]
missing = [x for x in required if x not in text]
if missing:
    raise RuntimeError(
        "Patched trainer audit failed; missing:\n  "
        + "\n  ".join(missing)
    )

DST.write_text(text, encoding="utf-8")
py_compile.compile(str(DST), doraise=True)

print("=" * 88)
print("MATRIXQ + LIPOPEN TRAINER CREATED")
print("source :", SRC)
print("output :", DST)
print("syntax : PASS")
print("MatrixQ architecture: UNCHANGED")
print("baseline image/VGG/SSIM/depth: UNCHANGED")
print("presets:")
print("  low  : Lip L1=0.40, Lopen=0.05")
print("  mid  : Lip L1=0.60, Lopen=0.10")
print("  high : Lip L1=0.80, Lopen=0.20")
print("=" * 88)
