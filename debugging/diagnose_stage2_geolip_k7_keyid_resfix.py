#!/usr/bin/env python3
import argparse, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent if _THIS.parent.name == 'debugging' else _THIS.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from arguments import ModelParams, ModelHiddenParams
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams
from train_stage2_geolip_k7_keyid_resfix import load_baseline_and_install_stage2
from debugging.diagnose_stage2_geolip_k7_keyid_audio_response import (
    camera_conditions, choose_far_audio, mean_l2, parse_ids, relative_diff,
)

VERSION = '2026-08-25-resfix-diagnostic-v2-pointtv'
EXPECTED_PARAMS = 277440


def entropy(p):
    p = p.clamp_min(1e-12)
    return float((-(p * p.log()).sum() / math.log(p.numel())).item())


def rel(a, b):
    return relative_diff(a, b)[1]


def load_assignments(cluster_dir):
    frame_ids_path = os.path.join(cluster_dir, 'frame_ids.npy')
    labels_path = os.path.join(cluster_dir, 'labels.npy')

    if not os.path.isfile(frame_ids_path):
        raise FileNotFoundError(frame_ids_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)

    frame_ids = np.load(frame_ids_path)
    labels = np.load(labels_path)

    if frame_ids.ndim != 1 or labels.ndim != 1 or len(frame_ids) != len(labels):
        raise RuntimeError(
            f'bad GeoLip assignment arrays: '
            f'frame_ids={frame_ids.shape}, labels={labels.shape}'
        )

    if not np.issubdtype(frame_ids.dtype, np.integer):
        raise RuntimeError(f'frame_ids must be integer, got {frame_ids.dtype}')
    if not np.issubdtype(labels.dtype, np.integer):
        raise RuntimeError(f'labels must be integer, got {labels.dtype}')

    frame_ids = frame_ids.astype(np.int64, copy=False)
    labels = labels.astype(np.int64, copy=False)

    if len(np.unique(frame_ids)) != len(frame_ids):
        raise RuntimeError('duplicate frame_ids in GeoLip assignments')

    if len(labels) == 0 or int(labels.min()) < 0 or int(labels.max()) > 6:
        raise RuntimeError(
            f'Expected GeoLip K7 labels 0..6, '
            f'got range [{labels.min()},{labels.max()}]'
        )

    out = {int(uid): int(label) for uid, label in zip(frame_ids, labels)}

    counts = np.bincount(labels, minlength=7)
    print('[DIAG] GeoLip assignments:', cluster_dir)
    print('[DIAG] frames:', len(frame_ids))
    print('[DIAG] label counts:', counts.tolist())

    return out


@torch.no_grad()
def load_model(dataset, hyper, args):
    gaussians, scene, *_ = load_baseline_and_install_stage2(dataset, hyper, args)
    ckpt = os.path.join(dataset.model_path, 'point_cloud', f'iteration_{args.iteration}', 'deformation.pth')
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)
    print('[DIAG] load:', ckpt)
    state = torch.load(ckpt, map_location='cuda')
    if isinstance(state, dict) and 'deformation' in state:
        state = state['deformation']
    gaussians._deformation.load_state_dict(state, strict=True)
    gaussians._deformation.to('cuda').eval()
    gaussians._deformation.deformation_net.eval()
    n = sum(p.numel() for p in gaussians._deformation.parameters() if p.requires_grad)
    print('[DIAG] strict load PASS | params =', n)
    if n != EXPECTED_PARAMS:
        raise RuntimeError(f'Wrong architecture: {n} != {EXPECTED_PARAMS}')
    return gaussians, scene


@torch.no_grad()
def fixed_context(model, gaussians, camera):
    points = gaussians.get_xyz.unsqueeze(0)
    base_f = model._get_base_feature(points)
    aud, eye, cam = camera_conditions(camera)
    _, enc_eye, enc_cam = model._encode_conditions(aud, eye, cam, dtype=base_f.dtype)

    lip_f = base_f.index_select(1, model.base_lip_indices)
    eye_f = base_f.index_select(1, model.base_eye_indices)

    q_eye = model._make_query(eye_f, enc_eye)
    q_view = model._make_query(base_f, enc_cam)

    o_eye = model.eye_branch(q_eye, residual_input=eye_f)
    o_view = model.view_branch(q_view, residual_input=base_f)

    o_view_lip = o_view.index_select(1, model.base_lip_indices)
    o_view_eye = o_view.index_select(1, model.base_eye_indices)
    h_eye = model.eye_fusion(torch.cat([o_eye, o_view_eye], dim=-1))

    return dict(base_f=base_f, lip_f=lip_f, aud=aud, eye=eye, cam=cam,
                o_view=o_view, o_view_lip=o_view_lip, h_eye=h_eye)


@torch.no_grad()
def lip_probe(model, q_lip, lip_f):
    branch = model.lip_branch
    if len(branch.transformer.layers) != 1:
        raise RuntimeError('Expected n_layer=1')
    layer = branch.transformer.layers[0]
    attn = layer.enc_dec_attention
    cap = {}

    def pre_hook(_m, inputs):
        cap['K'] = inputs[1].detach()
        cap['V'] = inputs[2].detach()

    def out_hook(_m, _inputs, output):
        cap['A'] = output.detach()

    h1 = attn.register_forward_pre_hook(pre_hook)
    h2 = attn.register_forward_hook(out_hook)
    try:
        O = branch(q_lip, residual_input=lip_f)
    finally:
        h1.remove(); h2.remove()

    A = cap['A']
    r1 = layer.norm1(layer.dropout1(A) + lip_f)
    ff = layer.dropout2(layer.ffn(r1))
    rebuilt = layer.norm2(ff + r1)
    err = float((rebuilt - O).abs().max().item())
    if err > 1e-5:
        raise RuntimeError(f'ResFix rebuild error {err:.3e}')
    return O, A, cap['K'], err


@torch.no_grad()
def run_variant(model, ctx, aud):
    enc_a, _, _ = model._encode_conditions(aud, ctx['eye'], ctx['cam'], dtype=ctx['base_f'].dtype)
    Q = model._make_query(ctx['lip_f'], enc_a)
    O, A, K, err = lip_probe(model, Q, ctx['lip_f'])
    H = model.lip_fusion(torch.cat([O, ctx['o_view_lip']], dim=-1))

    hidden = ctx['o_view'].index_copy(1, model.base_lip_indices, H)
    hidden = hidden.index_copy(1, model.base_eye_indices, ctx['h_eye'])
    lip_idx = model.base_lip_indices

    return {
        'enc_a': enc_a,
        'Q': Q,
        'A': A,
        'O': O,
        'H': H,
        'dx': model.pos_deform(hidden).index_select(1, lip_idx),
        'ds': model.scales_deform(hidden).index_select(1, lip_idx),
        'dr': model.rotations_deform(hidden).index_select(1, lip_idx),
        'do': model.opacity_deform(hidden).index_select(1, lip_idx),
        'K': K,
        'rebuild_err': err,
    }


@torch.no_grad()
def cluster_mass(model, Q, K, max_queries=256, q_chunk=32):
    branch = model.lip_branch
    attn = branch.transformer.layers[0].enc_dec_attention
    take = min(int(max_queries), Q.shape[1])
    idx = torch.linspace(0, Q.shape[1]-1, steps=take, device=Q.device).round().long().unique()
    q = Q.index_select(1, idx)
    q_proj = attn._split_q(attn.w_q(q))
    k_proj = attn._split_kv(attn.w_k(K))
    scale = 1.0 / math.sqrt(attn.d_head)

    offsets = [0]
    for n in branch.point_counts:
        offsets.append(offsets[-1] + int(n))
    if len(offsets) != 8:
        raise RuntimeError(f'Expected K7, got {len(offsets)-1}')

    mass_sum = torch.zeros(7, device=Q.device, dtype=torch.float64)
    for q0 in range(0, q_proj.shape[2], int(q_chunk)):
        q1 = min(q0 + int(q_chunk), q_proj.shape[2])
        scores = torch.einsum('bhqd,hmd->bhqm', q_proj[:, :, q0:q1, :], k_proj) * scale
        probs = torch.softmax(scores, dim=-1)
        for k in range(7):
            mass_sum[k] += probs[..., offsets[k]:offsets[k+1]].sum().double()

    mass = mass_sum / mass_sum.sum().clamp_min(1e-12)
    return mass.float()


def l1_prob(a, b):
    return float(torch.abs(a-b).sum().item())


def auto_frames(assignments):
    ids = []
    for c in range(7):
        cand = sorted(k for k,v in assignments.items() if v == c)
        if cand:
            ids.append(cand[len(cand)//2])
    return ids



@torch.no_grad()
def attention_tv_decomposition(
    model,
    Q_a,
    K_a,
    Q_b,
    K_b,
    max_queries=256,
    q_chunk=32,
):
    """
    Compare two Lip point-attention distributions.

    For each head/query:
      Full Point TV
        = 0.5 * sum_j |P_a(j) - P_b(j)|

      Cluster TV
        = 0.5 * sum_k |M_a(k) - M_b(k)|

      Hidden Within TV
        = Full Point TV - Cluster TV

    Since cluster aggregation is a deterministic coarsening:
        Cluster TV <= Full Point TV

    So:
      between_fraction = ClusterTV / FullPointTV

    Interpretation:
      between_fraction high
        -> Audio change mostly moves mass BETWEEN C0..C6

      between_fraction low
        -> Audio change mostly rearranges points INSIDE clusters

    We also compute conditional within-cluster TV:
      TV(P_a(.|Ck), P_b(.|Ck))
    """

    branch = model.lip_branch
    attn = branch.transformer.layers[0].enc_dec_attention

    if Q_a.shape != Q_b.shape:
        raise RuntimeError(
            f"Q shape mismatch: {Q_a.shape} vs {Q_b.shape}"
        )

    take = min(int(max_queries), Q_a.shape[1])

    idx = torch.linspace(
        0,
        Q_a.shape[1] - 1,
        steps=take,
        device=Q_a.device,
    ).round().long().unique()

    qa = Q_a.index_select(1, idx)
    qb = Q_b.index_select(1, idx)

    qa_proj = attn._split_q(attn.w_q(qa))
    qb_proj = attn._split_q(attn.w_q(qb))

    ka_proj = attn._split_kv(attn.w_k(K_a))
    kb_proj = attn._split_kv(attn.w_k(K_b))

    scale = 1.0 / math.sqrt(attn.d_head)

    offsets = [0]
    for n in branch.point_counts:
        offsets.append(offsets[-1] + int(n))

    if len(offsets) != 8:
        raise RuntimeError(
            f"Expected K7, got {len(offsets)-1}"
        )

    full_sum = torch.zeros(
        (), device=Q_a.device, dtype=torch.float64
    )
    between_sum = torch.zeros(
        (), device=Q_a.device, dtype=torch.float64
    )
    hidden_sum = torch.zeros(
        (), device=Q_a.device, dtype=torch.float64
    )

    within_equal_sum = torch.zeros(
        (), device=Q_a.device, dtype=torch.float64
    )
    within_weighted_sum = torch.zeros(
        (), device=Q_a.device, dtype=torch.float64
    )

    within_cluster_sum = torch.zeros(
        7, device=Q_a.device, dtype=torch.float64
    )

    sample_count = 0

    for q0 in range(0, qa_proj.shape[2], int(q_chunk)):
        q1 = min(
            q0 + int(q_chunk),
            qa_proj.shape[2],
        )

        sa = torch.einsum(
            'bhqd,hmd->bhqm',
            qa_proj[:, :, q0:q1, :],
            ka_proj,
        ) * scale

        sb = torch.einsum(
            'bhqd,hmd->bhqm',
            qb_proj[:, :, q0:q1, :],
            kb_proj,
        ) * scale

        pa = torch.softmax(sa, dim=-1)
        pb = torch.softmax(sb, dim=-1)

        # ---------------------------------------------------------
        # Full point-level TV
        # [B,H,Q]
        # ---------------------------------------------------------
        full_tv = 0.5 * torch.abs(
            pa - pb
        ).sum(dim=-1)

        # ---------------------------------------------------------
        # Aggregate to C0..C6
        # [B,H,Q,7]
        # ---------------------------------------------------------
        ma = []
        mb = []

        for k in range(7):
            c0, c1 = offsets[k], offsets[k + 1]

            ma.append(
                pa[..., c0:c1].sum(dim=-1)
            )
            mb.append(
                pb[..., c0:c1].sum(dim=-1)
            )

        ma = torch.stack(ma, dim=-1)
        mb = torch.stack(mb, dim=-1)

        cluster_tv = 0.5 * torch.abs(
            ma - mb
        ).sum(dim=-1)

        # Variation invisible after cluster aggregation.
        hidden_tv = (
            full_tv - cluster_tv
        ).clamp_min(0.0)

        # ---------------------------------------------------------
        # Conditional distribution INSIDE each cluster
        # ---------------------------------------------------------
        conditional_tvs = []

        for k in range(7):
            c0, c1 = offsets[k], offsets[k + 1]

            pa_k = pa[..., c0:c1]
            pb_k = pb[..., c0:c1]

            pa_cond = pa_k / ma[..., k].unsqueeze(
                -1
            ).clamp_min(1e-12)

            pb_cond = pb_k / mb[..., k].unsqueeze(
                -1
            ).clamp_min(1e-12)

            tv_k = 0.5 * torch.abs(
                pa_cond - pb_cond
            ).sum(dim=-1)

            conditional_tvs.append(tv_k)

        conditional_tvs = torch.stack(
            conditional_tvs,
            dim=-1,
        )
        # [B,H,Q,7]

        # Equal weighting across C0..C6
        within_equal = conditional_tvs.mean(dim=-1)

        # Weight each conditional change by the average mass
        # that cluster had under the two inputs.
        mean_mass = 0.5 * (ma + mb)

        within_weighted = (
            mean_mass * conditional_tvs
        ).sum(dim=-1)

        n = int(full_tv.numel())
        sample_count += n

        full_sum += full_tv.sum().double()
        between_sum += cluster_tv.sum().double()
        hidden_sum += hidden_tv.sum().double()

        within_equal_sum += (
            within_equal.sum().double()
        )
        within_weighted_sum += (
            within_weighted.sum().double()
        )

        within_cluster_sum += (
            conditional_tvs
            .sum(dim=(0, 1, 2))
            .double()
        )

    if sample_count <= 0:
        raise RuntimeError("No attention samples measured")

    full = float(
        (full_sum / sample_count).item()
    )
    between = float(
        (between_sum / sample_count).item()
    )
    hidden = float(
        (hidden_sum / sample_count).item()
    )

    eps = 1e-12

    return {
        "full_point_tv": full,
        "cluster_tv": between,
        "hidden_within_tv": hidden,

        "between_fraction": (
            between / max(full, eps)
        ),
        "hidden_within_fraction": (
            hidden / max(full, eps)
        ),

        "within_equal_mean": float(
            (within_equal_sum / sample_count).item()
        ),
        "within_mass_weighted": float(
            (within_weighted_sum / sample_count).item()
        ),

        "within_by_cluster": [
            float(
                (
                    within_cluster_sum[k]
                    / sample_count
                ).item()
            )
            for k in range(7)
        ],
    }


def target_rank(mass, target):
    order = torch.argsort(mass, descending=True)
    rank = int((order == int(target)).nonzero(as_tuple=False)[0,0].item()) + 1
    return rank, int(order[0].item())


def main():
    ap = argparse.ArgumentParser()
    lp = ModelParams(ap)
    hp = ModelHiddenParams(ap)
    ap.add_argument('--configs', default='')
    ap.add_argument('--baseline_canonical_dir', default='')
    ap.add_argument('--stage1_root', default='')
    ap.add_argument('--semantic_mask_root', default='')
    ap.add_argument('--stage1_iteration', type=int, default=7999)
    ap.add_argument('--global_q_chunk_size', type=int, default=256)
    ap.add_argument('--view_q_chunk_size', type=int, default=8192)
    ap.add_argument('--knn_k', type=int, default=8)
    ap.add_argument('--knn_build_chunk', type=int, default=1024)
    ap.add_argument('--no_checkpoint_attention', action='store_true')
    ap.add_argument('--iteration', type=int, default=10000)
    ap.add_argument('--frame_ids', default='2595,2103,0,1454,2908,4363,5817,7271')
    ap.add_argument('--lip_cluster_dir', default='')
    ap.add_argument('--swap_candidates', type=int, default=32)
    ap.add_argument('--attention_probe_queries', type=int, default=256)
    ap.add_argument('--attention_score_q_chunk', type=int, default=32)
    ap.add_argument('--diagnostic_dir', default='')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    if args.configs:
        import mmcv
        args = merge_hparams(args, mmcv.Config.fromfile(args.configs))

    safe_state(args.quiet)
    dataset = lp.extract(args)
    hyper = hp.extract(args)
    subject = os.path.basename(os.path.normpath(dataset.source_path))

    if not args.lip_cluster_dir:
        args.lip_cluster_dir = os.path.join(
            'cluster_outputs', subject, 'geolip_cluster_k7', 'train'
        )
    assignments = load_assignments(args.lip_cluster_dir)

    if not args.diagnostic_dir:
        args.diagnostic_dir = os.path.join(dataset.model_path, f'diagnostics_resfix_iter{args.iteration}')
    os.makedirs(args.diagnostic_dir, exist_ok=True)

    print('='*90)
    print('RESFIX DIAGNOSTIC', VERSION)
    print('model:', dataset.model_path)
    print('lip_cluster_dir:', args.lip_cluster_dir)
    print('='*90)

    gaussians, scene = load_model(dataset, hyper, args)
    model = gaussians._deformation.deformation_net
    train_set = scene.getTrainCameras()

    ids = parse_ids(args.frame_ids) + auto_frames(assignments)
    ids = list(dict.fromkeys(i for i in ids if 0 <= i < len(train_set) and i in assignments))

    rows = []
    details = {}

    for uid in ids:
        gt = assignments[uid]
        print(f'\n[FRAME {uid}] GT=C{gt}')
        cam = train_set[uid]
        ctx = fixed_context(model, gaussians, cam)
        far = choose_far_audio(model, train_set, uid, ctx['base_f'].dtype, candidate_count=args.swap_candidates)

        orig = run_variant(model, ctx, ctx['aud'])
        zero = run_variant(model, ctx, torch.zeros_like(ctx['aud']))
        swap = run_variant(model, ctx, far['audio'])

        mo = cluster_mass(model, orig['Q'], orig['K'], args.attention_probe_queries, args.attention_score_q_chunk)
        mz = cluster_mass(model, zero['Q'], zero['K'], args.attention_probe_queries, args.attention_score_q_chunk)
        ms = cluster_mass(model, swap['Q'], swap['K'], args.attention_probe_queries, args.attention_score_q_chunk)

        tv_zero = attention_tv_decomposition(
            model,
            orig['Q'], orig['K'],
            zero['Q'], zero['K'],
            args.attention_probe_queries,
            args.attention_score_q_chunk,
        )

        tv_swap = attention_tv_decomposition(
            model,
            orig['Q'], orig['K'],
            swap['Q'], swap['K'],
            args.attention_probe_queries,
            args.attention_score_q_chunk,
        )

        rank, top = target_rank(mo, gt)

        row = {
            'frame': uid, 'gt_cluster': gt, 'swap_frame': int(far['uid']),
            'swap_gt_cluster': int(assignments.get(int(far['uid']), -1)),
            'Q_zero_rel': rel(orig['Q'], zero['Q']), 'A_zero_rel': rel(orig['A'], zero['A']),
            'O_zero_rel': rel(orig['O'], zero['O']), 'H_zero_rel': rel(orig['H'], zero['H']),
            'dx_zero_rel': rel(orig['dx'], zero['dx']),
            'Q_swap_rel': rel(orig['Q'], swap['Q']), 'A_swap_rel': rel(orig['A'], swap['A']),
            'O_swap_rel': rel(orig['O'], swap['O']), 'H_swap_rel': rel(orig['H'], swap['H']),
            'dx_swap_rel': rel(orig['dx'], swap['dx']),
            'entropy_orig': entropy(mo), 'target_mass': float(mo[gt].item()),
            'target_rank': rank, 'top_cluster': top,
            'mass_zero_L1': l1_prob(mo, mz), 'mass_swap_L1': l1_prob(mo, ms),

            'pointTV_zero': tv_zero['full_point_tv'],
            'clusterTV_zero': tv_zero['cluster_tv'],
            'hiddenWithinTV_zero': tv_zero['hidden_within_tv'],
            'betweenFrac_zero': tv_zero['between_fraction'],
            'hiddenWithinFrac_zero': tv_zero['hidden_within_fraction'],
            'withinEqual_zero': tv_zero['within_equal_mean'],
            'withinWeighted_zero': tv_zero['within_mass_weighted'],

            'pointTV_swap': tv_swap['full_point_tv'],
            'clusterTV_swap': tv_swap['cluster_tv'],
            'hiddenWithinTV_swap': tv_swap['hidden_within_tv'],
            'betweenFrac_swap': tv_swap['between_fraction'],
            'hiddenWithinFrac_swap': tv_swap['hidden_within_fraction'],
            'withinEqual_swap': tv_swap['within_equal_mean'],
            'withinWeighted_swap': tv_swap['within_mass_weighted'],

            'rebuild_err': orig['rebuild_err'], 'dx_norm': mean_l2(orig['dx']),
        }
        rows.append(row)
        details[str(uid)] = {
            'gt_cluster': gt,
            'orig_mass': [float(x) for x in mo.cpu().tolist()],
            'zero_mass': [float(x) for x in mz.cpu().tolist()],
            'swap_mass': [float(x) for x in ms.cpu().tolist()],

            'zero_tv_decomposition': tv_zero,
            'swap_tv_decomposition': tv_swap,
        }

        print('  orig mass:', [round(float(x),4) for x in mo], f'entropy={entropy(mo):.5f}')
        print('  zero mass:', [round(float(x),4) for x in mz])
        print('  swap mass:', [round(float(x),4) for x in ms])
        print(f'  GT C{gt}: mass={float(mo[gt]):.4f} rank={rank}/7 top=C{top}')
        print(f"  ZERO: Q={row['Q_zero_rel']:.4f} A={row['A_zero_rel']:.4f} O={row['O_zero_rel']:.4f} H={row['H_zero_rel']:.4f} dx={row['dx_zero_rel']:.4f}")
        print(f"  SWAP: Q={row['Q_swap_rel']:.4f} A={row['A_swap_rel']:.4f} O={row['O_swap_rel']:.4f} H={row['H_swap_rel']:.4f} dx={row['dx_swap_rel']:.4f}")
        print(f"  mass L1 zero={row['mass_zero_L1']:.6f} swap={row['mass_swap_L1']:.6f}")

        print(
            "  TV ZERO:"
            f" full={tv_zero['full_point_tv']:.4f}"
            f" cluster={tv_zero['cluster_tv']:.4f}"
            f" hidden={tv_zero['hidden_within_tv']:.4f}"
            f" between_frac={tv_zero['between_fraction']:.3f}"
        )

        print(
            "  TV SWAP:"
            f" full={tv_swap['full_point_tv']:.4f}"
            f" cluster={tv_swap['cluster_tv']:.4f}"
            f" hidden={tv_swap['hidden_within_tv']:.4f}"
            f" between_frac={tv_swap['between_fraction']:.3f}"
        )

        print(
            "  SWAP within C0..C6:",
            [
                round(x, 4)
                for x in tv_swap['within_by_cluster']
            ]
        )

    keys = ['Q_zero_rel','A_zero_rel','O_zero_rel','H_zero_rel','dx_zero_rel',
            'Q_swap_rel','A_swap_rel','O_swap_rel','H_swap_rel','dx_swap_rel',
            'entropy_orig','target_mass','mass_zero_L1','mass_swap_L1',
            'pointTV_zero','clusterTV_zero','hiddenWithinTV_zero',
            'betweenFrac_zero','hiddenWithinFrac_zero',
            'withinEqual_zero','withinWeighted_zero',
            'pointTV_swap','clusterTV_swap','hiddenWithinTV_swap',
            'betweenFrac_swap','hiddenWithinFrac_swap',
            'withinEqual_swap','withinWeighted_swap']
    means = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    by_cluster = {}
    for c in range(7):
        rr = [r for r in rows if r['gt_cluster'] == c]
        if rr:
            by_cluster[str(c)] = {
                'n': len(rr),
                'target_mass': float(np.mean([r['target_mass'] for r in rr])),
                'target_rank': float(np.mean([r['target_rank'] for r in rr])),
                'top1_match': float(np.mean([r['top_cluster'] == c for r in rr])),
                'entropy': float(np.mean([r['entropy_orig'] for r in rr])),
                'A_swap_rel': float(np.mean([r['A_swap_rel'] for r in rr])),
                'dx_swap_rel': float(np.mean([r['dx_swap_rel'] for r in rr])),
            }

    result = {'version': VERSION, 'means': means, 'by_cluster': by_cluster, 'rows': rows, 'details': details}
    out = os.path.join(args.diagnostic_dir, 'resfix_diagnostic.json')
    with open(out, 'w') as f:
        json.dump(result, f, indent=2)

    print('\n' + '='*90)
    print('MEANS')
    print(json.dumps(means, indent=2))
    print('BY_CLUSTER')
    print(json.dumps(by_cluster, indent=2))
    print('saved:', out)
    print('='*90)


if __name__ == '__main__':
    main()
