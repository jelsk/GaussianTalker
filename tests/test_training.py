"""CPU에서 LoRA, 손실, 교대 학습을 확인한다. 렌더러와 데이터는 작은 가짜로 대신한다."""
import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ImportError as error:
    raise unittest.SkipTest(f"PyTorch 필요: {error}")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


# CUDA 확장을 불러오는 scene/__init__.py를 건너뛰고 실제 attention 모듈만 사용한다.
stub("scene").__path__ = [str(ROOT / "scene")]
stub("cv2")
stub("gaussian_renderer", render_from_batch=lambda cameras, gaussians, pipe, **kw: gaussians.render(cameras))
stub("utils.loss_utils", l1_loss=lambda a, b: (a - b).abs().mean(), ssim=lambda a, b: 1 - ((a - b) ** 2).mean())
stub("utils.image_utils", psnr=lambda a, b: -10 * torch.log10(((a - b) ** 2).mean() + 1e-8))

from aisp2026.lora import LoRALinear, add_lora, merged_state_dict, train_only  # noqa: E402
from aisp2026.losses import asymmetric_temporal_loss, sync_loss  # noqa: E402
from aisp2026.train_fine import train_fine  # noqa: E402
from aisp2026.windows import valid_starts  # noqa: E402
from scene.transformer.transformer import Spatial_Audio_Attention_Module  # noqa: E402
from syncnet.SyncNetModel import S  # noqa: E402

SIZE, POINTS, DIM = 32, 16, 16
ATTENTION = SimpleNamespace(d_model=DIM, n_head=2, drop_prob=0.2, ffn_hidden=32, n_layer=1)


def attention_module():
    return Spatial_Audio_Attention_Module(ATTENTION)


class LoRATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = attention_module().eval()
        self.x, self.source = torch.randn(2, POINTS, DIM), torch.randn(2, 4, DIM)

    def test_starts_as_baseline(self):
        before = self.model(self.x, self.source)[0]
        parameters = add_lora(self.model)
        self.assertEqual(len(parameters), 12)  # Linear 6개 x (A, B)
        torch.testing.assert_close(self.model(self.x, self.source)[0], before)

    def test_merged_weights_match(self):
        original = copy.deepcopy(self.model)
        for p in add_lora(self.model):
            torch.nn.init.normal_(p)
        expected = self.model(self.x, self.source)[0]
        self.assertFalse(torch.allclose(original(self.x, self.source)[0], expected))
        original.load_state_dict(merged_state_dict(self.model))  # 이름이 다르면 여기서 실패한다.
        torch.testing.assert_close(original(self.x, self.source)[0], expected, atol=1e-5, rtol=1e-4)

    def test_train_only(self):
        lora = add_lora(self.model)
        with train_only(self.model.parameters(), lora):
            self.model(self.x, self.source)[0].sum().backward()
        ids = {id(p) for p in lora}
        self.assertTrue(all((p.grad is not None) == (id(p) in ids) for p in self.model.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))


class LossTest(unittest.TestCase):
    def test_sync(self):
        a = torch.tensor([[1.0, 0.0]])
        for b, expected in (([[2.0, 0.0]], 0.0), ([[0.0, 1.0]], 1.0), ([[-1.0, 0.0]], 2.0)):
            self.assertAlmostEqual(sync_loss(a, torch.tensor(b)).item(), expected, places=5)

    def test_temporal(self):
        def video(step):
            return (torch.arange(3.0) * step).view(1, 3, 1, 1, 1).expand(1, 3, 3, 4, 4)
        mask = torch.zeros(1, 3, 1, 4, 4)
        mask[..., :2] = 1
        self.assertAlmostEqual(asymmetric_temporal_loss(video(0.3), video(0.1), mask).item(), 0.2 * 3 ** 0.5, places=5)
        self.assertEqual(asymmetric_temporal_loss(video(0.1), video(0.3), mask).item(), 0.0)
        self.assertAlmostEqual(asymmetric_temporal_loss(video(-0.3), video(0.1), mask).item(), 0.2 * 3 ** 0.5, places=5)
        self.assertEqual(asymmetric_temporal_loss(video(0.3), video(0.1), mask * 0).item(), 0.0)

    def test_windows(self):
        self.assertEqual(valid_starts([0, 1, 2, 3, 4, 5, 9, 10], 1000, 6), [0, 1])
        self.assertEqual(valid_starts(list(range(10)), 48, 6), [0, 1])
        self.assertEqual(valid_starts(list(range(8)), 1000, -2), [2, 3])


class FakeNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.deformation_net = torch.nn.Module()
        self.deformation_net.transformer = attention_module()
        self.deformation_net.head = torch.nn.Linear(DIM, 3)

    def forward(self, x, source):
        return self.deformation_net.head(self.deformation_net.transformer(x, source)[0])


class FakeGaussians:
    def __init__(self):
        self._deformation = FakeNetwork()
        self._xyz = torch.nn.Parameter(torch.randn(POINTS, DIM))
        self.spatial_lr_scale = 1.0

    def training_setup(self, opt):
        self.optimizer = torch.optim.Adam([{"params": [self._xyz]}, {"params": list(self._deformation.parameters())}], lr=1e-2)

    def mlp2cpu(self): pass
    def oneupSHdegree(self): pass
    def update_learning_rate(self, iteration): pass

    def render(self, cameras):
        source = torch.stack([c.audio for c in cameras])
        colors = self._deformation(self._xyz.expand(len(cameras), -1, -1), source)
        image = torch.sigmoid(colors).transpose(1, 2).reshape(-1, 3, 4, 4)
        image = torch.nn.functional.interpolate(image, size=(SIZE, SIZE))
        return {"rendered_image_tensor": image, "gt_tensor": torch.stack([c.image for c in cameras]),
                "gt_masks_tensor": torch.ones(len(cameras), 1, SIZE, SIZE), "face_rects": [[8, 24, 8, 24]] * len(cameras)}


class FakeCameras(torch.utils.data.Dataset):
    def __init__(self, count):
        self.dataset = [SimpleNamespace(image_name=str(i)) for i in range(count)]
        self.cameras = [SimpleNamespace(uid=i, audio=torch.randn(4, DIM), image=torch.rand(3, SIZE, SIZE)) for i in range(count)]

    def __len__(self): return len(self.cameras)
    def __getitem__(self, index): return self.cameras[index]


class TrainingTest(unittest.TestCase):
    def run_training(self, folder, **changes):
        torch.manual_seed(0)
        folder = Path(folder)
        np.save(folder / "mfcc.npy", np.random.default_rng(0).normal(size=(1, 1, 13, 200)))
        torch.save(S().state_dict(), folder / "syncnet.model")
        gaussians, cameras = FakeGaussians(), FakeCameras(12)

        class Scene:
            model_path = str(folder)
            def getTrainCameras(self): return cameras
            def save(self, iteration, stage, images, image_id):
                (folder / f"point_cloud/iteration_{iteration}").mkdir(parents=True)

        args = SimpleNamespace(lora_rank=4, lora_alpha=1.0, lambda_sync=0.5, lambda_temp=0.5, lora_interval=1, window_batch=2,
                               sync_mfcc=str(folder / "mfcc.npy"), syncnet_ckpt=str(folder / "syncnet.model"),
                               sync_audio_offset=6, num_workers=0)
        args.__dict__.update(changes)
        opt = SimpleNamespace(iterations=2, batch_size=2, split_gs_in_fine_stage=False, deformation_lr_init=1e-2, lip_fine_tuning=False,
                              depth_fine_tuning=False, canonical_tri_plane_factor_list=[])
        start = copy.deepcopy(gaussians._deformation.state_dict())
        train_fine(args, opt, None, gaussians, Scene(), lambda a, b: (a - b).abs().mean())
        return gaussians, start, folder / "point_cloud/iteration_2"

    def test_both_groups_are_updated_and_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            gaussians, start, saved = self.run_training(folder)
            network = gaussians._deformation
            layers = [m for m in network.modules() if isinstance(m, LoRALinear)]
            self.assertEqual(len(layers), 6)
            self.assertTrue(all(layer.lora_B.abs().sum() > 0 for layer in layers))
            state = network.state_dict()
            self.assertTrue(all(not torch.equal(v, state[k]) for k, v in start.items() if k.endswith("weight")))
            fresh = FakeNetwork().eval()
            fresh.load_state_dict(torch.load(saved / "deformation.pth"))
            x, source = torch.randn(1, POINTS, DIM), torch.randn(1, 4, DIM)
            torch.testing.assert_close(fresh(x, source), network.eval()(x, source), atol=1e-5, rtol=1e-4)
            self.assertEqual(len(torch.load(saved / "lora.pth")), 12)

    def test_reconstruction_does_not_update_lora(self):
        with tempfile.TemporaryDirectory() as folder:
            gaussians, _, _ = self.run_training(folder, lora_interval=100)
            self.assertTrue(all(m.lora_B.abs().sum() == 0 for m in gaussians._deformation.modules() if isinstance(m, LoRALinear)))


if __name__ == "__main__":
    unittest.main()
