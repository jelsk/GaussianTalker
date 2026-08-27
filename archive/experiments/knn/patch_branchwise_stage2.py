from pathlib import Path
import re, shutil, py_compile

root = Path("/home/ubuntu/code/ihjung/GaussianTalker4")
deform_path = root / "scene/deformation_stage2_branchwise_knn.py"
train_path = root / "train_stage2_branchwise_knn.py"

for p in (deform_path, train_path):
    if not p.exists():
        raise FileNotFoundError(p)
    bak = Path(str(p) + ".bak_before_branchwise_patch")
    if not bak.exists():
        shutil.copy2(p, bak)
        print("[backup]", bak)

s = deform_path.read_text()

marker = "class Stage2MultiCanonicalDeformation(nn.Module):"
branch_class = """
class BranchDeformHeads(nn.Module):
    def __init__(self, d_model: int, width: int):
        super().__init__()
        self.pos_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(d_model, width), nn.ReLU(), nn.Linear(width, 3)
        )
        self.scales_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(d_model, width), nn.ReLU(), nn.Linear(width, 3)
        )
        self.rotations_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(d_model, width), nn.ReLU(), nn.Linear(width, 4)
        )
        self.opacity_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(d_model, width), nn.ReLU(), nn.Linear(width, 1)
        )
        self.shs_deform = nn.Sequential(
            nn.ReLU(), nn.Linear(d_model, width), nn.ReLU(), nn.Linear(width, 16 * 3)
        )

    def all_heads(self):
        return [
            self.pos_deform,
            self.scales_deform,
            self.rotations_deform,
            self.opacity_deform,
            self.shs_deform,
        ]

    def forward(self, h):
        return {
            "dx": self.pos_deform(h),
            "ds": self.scales_deform(h),
            "dr": self.rotations_deform(h),
            "do": self.opacity_deform(h),
            "dshs": self.shs_deform(h),
        }

    def load_from_baseline(self, src):
        self.pos_deform.load_state_dict(src.pos_deform.state_dict(), strict=True)
        self.scales_deform.load_state_dict(src.scales_deform.state_dict(), strict=True)
        self.rotations_deform.load_state_dict(src.rotations_deform.state_dict(), strict=True)
        self.opacity_deform.load_state_dict(src.opacity_deform.state_dict(), strict=True)
        self.shs_deform.load_state_dict(src.shs_deform.state_dict(), strict=True)


"""

if "class BranchDeformHeads(nn.Module):" not in s:
    if marker not in s:
        raise RuntimeError("Stage2MultiCanonicalDeformation marker not found")
    s = s.replace(marker, branch_class + marker, 1)

s = s.replace(
    'SCRIPT_VERSION = "2026-08-23-exp3-simplekv-knn-v1"',
    'SCRIPT_VERSION = "2026-08-24-branchwise-knn-v1"',
    1,
)

start_token = "        self.fusion = nn.Sequential("
end_token = "            nn.init.zeros_(head[-1].bias)\n"

if start_token in s:
    a = s.index(start_token)
    b = s.index(end_token, a) + len(end_token)
    new_block = """        # Branch-specific deformation heads.
        # No concat/fusion MLP in this experiment.
        self.lip_deform = BranchDeformHeads(args.d_model, self.W)
        self.eye_deform = BranchDeformHeads(args.d_model, self.W)
        self.view_deform = BranchDeformHeads(args.d_model, self.W)

        for module in [
            self.audio_net,
            self.audio_att_net,
            self.audio_mlp,
            self.eye_mlp,
            self.cam_mlp,
            self.lip_deform,
            self.eye_deform,
            self.view_deform,
        ]:
            module.apply(_xavier_linear_init)

        for branch in [self.lip_deform, self.eye_deform, self.view_deform]:
            for head in branch.all_heads():
                nn.init.xavier_uniform_(head[-1].weight, gain=0.1)
                nn.init.zeros_(head[-1].bias)
"""
    s = s[:a] + new_block + s[b:]
elif "self.lip_deform = BranchDeformHeads" not in s:
    raise RuntimeError("old fusion/head block not found")

init_pat = re.compile(
    r'    def initialize_from_baseline\(self, baseline_deformation\):\n'
    r'.*?'
    r'        print\("\[Stage2\] baseline condition encoders \+ deformation heads copied: PASS"\)\n',
    re.S,
)
new_init = """    def initialize_from_baseline(self, baseline_deformation):
        src = baseline_deformation.deformation_net

        self.audio_net.load_state_dict(src.audio_net.state_dict(), strict=True)
        self.audio_att_net.load_state_dict(src.audio_att_net.state_dict(), strict=True)
        self.audio_mlp.load_state_dict(src.audio_mlp.state_dict(), strict=True)
        self.eye_mlp.load_state_dict(src.eye_mlp.state_dict(), strict=True)
        self.cam_mlp.load_state_dict(src.cam_mlp.state_dict(), strict=True)

        self.lip_deform.load_from_baseline(src)
        self.eye_deform.load_from_baseline(src)
        self.view_deform.load_from_baseline(src)

        print(
            "[Stage2-Branchwise] baseline condition encoders copied; "
            "baseline deformation heads copied into Lip/Eye/View: PASS"
        )
"""
if init_pat.search(s):
    s = init_pat.sub(new_init, s, count=1)
elif "self.lip_deform.load_from_baseline(src)" not in s:
    raise RuntimeError("initialize_from_baseline block not found")

fwd_a_token = "        # Scatter local semantic outputs back to the frozen G_base topology."
fwd_b_token = "        # Full point attention maps are not materialized."
if fwd_a_token in s:
    a = s.index(fwd_a_token)
    b = s.index(fwd_b_token, a)
    new_fwd = """        # Each branch directly predicts its own deformation.
        d_lip = self.lip_deform(h_lip_local)
        d_eye = self.eye_deform(h_eye_local)
        d_view = self.view_deform(h_view)

        def add_local(full_delta, local_delta, indices):
            # Add the local branch result back to the same baseline Query indices.
            return full_delta.index_add(1, indices, local_delta)

        mask = torch.ones_like(opacity_emb[:, :, 0]).unsqueeze(-1)

        # normal point: view
        # lip point   : view + lip
        # eye point   : view + eye
        if self.args.no_dx:
            pts = points[:, :, :3]
        else:
            dx = add_local(d_view["dx"], d_lip["dx"], self.base_lip_indices)
            dx = add_local(dx, d_eye["dx"], self.base_eye_indices)
            pts = points[:, :, :3] * mask + dx

        if self.args.no_ds:
            scales = scales_emb[:, :, :3]
        else:
            ds = add_local(d_view["ds"], d_lip["ds"], self.base_lip_indices)
            ds = add_local(ds, d_eye["ds"], self.base_eye_indices)
            scales = scales_emb[:, :, :3] * mask + ds

        if self.args.no_dr:
            rotations = rotations_emb[:, :, :4]
        else:
            dr = add_local(d_view["dr"], d_lip["dr"], self.base_lip_indices)
            dr = add_local(dr, d_eye["dr"], self.base_eye_indices)
            if self.args.apply_rotation:
                rotations = batch_quaternion_multiply(rotations_emb, dr)
            else:
                rotations = rotations_emb[:, :, :4] + dr

        if self.args.no_do:
            opacity = opacity_emb[:, :, :1]
        else:
            do = add_local(d_view["do"], d_lip["do"], self.base_lip_indices)
            do = add_local(do, d_eye["do"], self.base_eye_indices)
            opacity = opacity_emb[:, :, :1] * mask + do

        if self.args.no_dshs:
            shs = shs_emb
        else:
            dshs = add_local(d_view["dshs"], d_lip["dshs"], self.base_lip_indices)
            dshs = add_local(dshs, d_eye["dshs"], self.base_eye_indices)
            dshs = dshs.reshape(
                [shs_emb.shape[0], shs_emb.shape[1], 16, 3]
            )
            shs = shs_emb * mask.unsqueeze(-1) + dshs

        with torch.no_grad():
            self.last_branch_delta_norms = {
                "lip_dx": float(torch.linalg.vector_norm(d_lip["dx"], dim=-1).mean().item()),
                "eye_dx": float(torch.linalg.vector_norm(d_eye["dx"], dim=-1).mean().item()),
                "view_dx": float(torch.linalg.vector_norm(d_view["dx"], dim=-1).mean().item()),
            }

"""
    s = s[:a] + new_fwd + s[b:]
elif "d_lip = self.lip_deform(h_lip_local)" not in s:
    raise RuntimeError("forward fusion block not found")

s = s.replace(
    "class deform_network_stage2_exp3_simplekv_knn(nn.Module):",
    "class deform_network_stage2_branchwise_knn(nn.Module):",
    1,
)
s = s.replace(
    "GaussianModel-compatible wrapper for Exp3 Simple-KV KNN.",
    "GaussianModel-compatible wrapper for branchwise KNN Stage2.",
    1,
)

deform_path.write_text(s)

t = train_path.read_text()
old_import = """from scene.deformation_stage2_exp3_simplekv_knn import (
    SCRIPT_VERSION,
    MODALITY_K,
    deform_network_stage2_exp3_simplekv_knn,
    resolve_stage1_ply_paths,
)"""
new_import = """from scene.deformation_stage2_branchwise_knn import (
    SCRIPT_VERSION,
    MODALITY_K,
    deform_network_stage2_branchwise_knn,
    resolve_stage1_ply_paths,
)"""
if old_import in t:
    t = t.replace(old_import, new_import, 1)
elif "from scene.deformation_stage2_branchwise_knn import (" not in t:
    raise RuntimeError("train import block not found")

t = t.replace(
    "stage2_net = deform_network_stage2_exp3_simplekv_knn(",
    "stage2_net = deform_network_stage2_branchwise_knn(",
    1,
)
train_path.write_text(t)

py_compile.compile(str(deform_path), doraise=True)
py_compile.compile(str(train_path), doraise=True)

checks = {
    "wrapper": "class deform_network_stage2_branchwise_knn" in s,
    "fusion_removed": "self.fusion = nn.Sequential" not in s,
    "lip_head": "self.lip_deform = BranchDeformHeads" in s,
    "eye_head": "self.eye_deform = BranchDeformHeads" in s,
    "view_head": "self.view_deform = BranchDeformHeads" in s,
    "lip_add": 'add_local(d_view["dx"], d_lip["dx"]' in s,
    "eye_add": 'add_local(dx, d_eye["dx"]' in s,
    "train_route": "deform_network_stage2_branchwise_knn(" in t,
}
bad = [k for k,v in checks.items() if not v]
if bad:
    raise RuntimeError("audit failed: " + ", ".join(bad))

print("PATCH PASS")
for k,v in checks.items():
    print(k, v)
