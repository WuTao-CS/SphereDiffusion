from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn
from annotator.equrotation import Rot_Equirect
from annotator.equirect_rotation_fast import Rot_Equirect as rotate_array
from cldm.dcn import DeformableConv2d
from cldm.cldm import ControlLDM
from cldm.ddim_hacked import DDIMSampler
from ldm.modules.diffusionmodules.util import make_ddim_timesteps
from tutorial_dataset import EquirectangularCLIP


@pytest.mark.parametrize("channels", [1, 4, 1280])
def test_erp(channels):
    x = torch.arange(2*channels*8*16, dtype=torch.float32).reshape(2, channels, 8, 16)
    x.requires_grad_()
    assert torch.equal(Rot_Equirect(x), x)
    y = Rot_Equirect(x, (0, 0, 90))
    assert torch.equal(y, x.roll(4, -1))
    y.sum().backward()
    assert torch.all(x.grad == 1)
    angles = (2.1, 1.4, 81.3)
    a = rotate_array(x[0].detach().permute(1, 2, 0).numpy(), angles)
    np.testing.assert_array_equal(a, Rot_Equirect(x.detach(), angles)[0].permute(1, 2, 0).numpy())


def test_mask_unknown():
    _, labels, mask = EquirectangularCLIP(np.full((16, 32), 2, dtype=np.uint8)).GetPerspective(90, 0, 0, 16, 32)
    assert set(np.unique(labels)) == {2, 41}
    np.testing.assert_array_equal(labels[..., 0] == 41, mask)


def test_offset_bounds():
    layer = DeformableConv2d(1, 1, kernel_size=3, padding=1, k_d=0.25)
    with torch.no_grad():
        layer.offset_conv.bias.copy_(torch.tensor([100., -100.] * 9))
    offsets = layer.bounded_offsets(torch.ones(1, 1, 8, 16))
    assert (offsets[:, ::2] == 2).all() and (offsets[:, 1::2] == -4).all()


def test_sscl_optimizer_and_weight():
    m = NS(training=True, contrastive_loss=True, contrastive_loss_weight=0.1,
           parameterization="eps", q_sample=lambda **kw: 0,
           apply_model=lambda *a: (torch.zeros(1, 1, 2, 2), torch.tensor(1.)),
           get_loss=lambda x, y, mean: (x-y)**2, logvar=torch.zeros(1), device="cpu",
           learn_logvar=False, l_simple_weight=1., lvlb_weights=torch.ones(1),
           original_elbo_weight=0., control_model=nn.Linear(1, 1),
           predictor=nn.Linear(1, 1), sd_locked=True, learning_rate=1e-5)
    loss, _ = ControlLDM.p_losses(m, None, None, torch.tensor([0]), torch.zeros(1, 1, 2, 2))
    assert loss.item() == pytest.approx(0.1)
    opt = ControlLDM.configure_optimizers(m)
    assert any(p is m.predictor.weight for g in opt.param_groups for p in g["params"])


def test_sscl_backward():
    class Control(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 1)

        def forward(self, x, hint, timesteps, context, rotation=None):
            return [self.conv(x)]

    m = NS(training=True, contrastive_loss=True, x=3, y=3, z=360,
           model=NS(diffusion_model=lambda **kw: kw["x"]), control_scales=[1.],
           control_model=Control(), predictor=nn.Conv2d(4, 4, 1),
           criterion=nn.CosineSimilarity(dim=1), only_mid_control=False)
    x = torch.randn(2, 4, 8, 16)
    _, loss = ControlLDM.apply_model(m, x, None, dict(c_concat=[x], c_crossattn=[x]))
    loss.backward()
    for p in (m.control_model.conv.weight, m.predictor.weight):
        assert p.grad.abs().sum() > 0


@pytest.mark.parametrize("n,k,expected", [(50, 4, [10, 20, 30, 40]), (64, 4, [13, 26, 38, 51]), (50, 0, [])])
def test_sgag(n, k, expected):
    sampler = DDIMSampler(NS(num_timesteps=1000, betas=torch.ones(1)))
    sampler.ddim_timesteps = make_ddim_timesteps("uniform", n, 1000, False)
    x = torch.arange(16)[None, None, None, :]
    c = {"c_concat": [torch.arange(128)[None, None, None, :]]}
    trace = []

    def step(img, cond, ts, unconditional_conditioning, **kwargs):
        trace.append(int(img[..., 0].item()))
        for branch in (cond, unconditional_conditioning):
            assert branch["c_concat"][0][..., 0].item() == trace[-1]*8
        return img, img

    sampler.p_sample_ddim = step
    final, _ = sampler.rotation_ddim_sampling(c, x.shape, x_T=x, unconditional_conditioning=c, rotation_step=k)
    assert len(trace) == n and torch.equal(final, x)
    assert [i+1 for i, val in enumerate(trace) if i and val != trace[i-1]] == expected
    assert c["c_concat"][0][..., 0].item() == 0


def test_real_control_and_frozen_decoder(monkeypatch, tmp_path):
    import ldm.modules.attention as attention
    from cldm.cldm import ControlNet, ControlledUnetModel

    monkeypatch.setattr(attention, "XFORMERS_IS_AVAILBLE", False, raising=False)
    torch.set_num_threads(1)
    args = dict(image_size=8, in_channels=4, model_channels=32, num_res_blocks=1,
                attention_resolutions=[], channel_mult=(1,), num_heads=4, use_checkpoint=True)
    table = tmp_path / "labels.npy"
    np.save(table, np.random.default_rng(0).standard_normal((42, 768)))
    encoder = ControlNet(**args, hint_channels=42, is_clip_embed=True, hint_resize=True, class_embed_path=table,
                         use_dcn=True, dcn_mode=3)
    decoder = ControlledUnetModel(**args, out_channels=4).requires_grad_(False)
    x = torch.randn(2, 4, 8, 16)
    t = torch.tensor([10, 20])
    hint = torch.randint(0, 42, (2, 1, 64, 128))
    features = encoder(x, hint, t, None, rotation=(2, 1, 90))
    assert features[-1].shape == (2, 32, 8, 16)
    eps = decoder(x, t, control=features)
    eps.sum().backward()
    assert encoder.middle_block_out[0].weight.grad is not None
    assert all(p.grad is None for p in decoder.parameters())


def test_scene_split_and_label_mapping(tmp_path):
    import json
    from PIL import Image
    from gen_sem_label import prepare
    rows = []
    for scene in ("scene_03249", "scene_03250"):
        (tmp_path / scene).mkdir()
        Image.new("RGB", (4, 2), (174, 199, 232)).save(tmp_path / scene / "semantic.png")
        Image.new("RGB", (4, 2)).save(tmp_path / scene / "rgb.png")
        rows.append(dict(source=scene+"/semantic.png", target=scene+"/rgb.png", prompt="wall"))
    (tmp_path / "all_data_label_final.json").write_text(json.dumps(rows))
    prepare(tmp_path)
    for i, split in enumerate(["train", "test"]):
        assert json.loads((tmp_path / f"all_data_label_{split}.json").read_text()) == [rows[i]]
    assert np.all(np.asarray(Image.open(tmp_path / "scene_03250/semantic_label.png")) == 1)


def test_eval_mode_cfg_preserves_batch():
    # An eval model returns an entire tensor, not (eps, auxiliary_loss).
    a = torch.linspace(.999, .001, 1000)
    m = NS(device=torch.device("cpu"), num_timesteps=1000, betas=torch.ones(1000),
           alphas_cumprod=a, alphas_cumprod_prev=torch.cat([torch.ones(1), a[:-1]]),
           parameterization="eps")
    def predict(x, t, c):
        return torch.arange(len(x), dtype=x.dtype).view(-1, 1, 1, 1).expand_as(x)
    m.apply_model = predict
    sampler = DDIMSampler(m)
    c = dict(c_concat=[torch.zeros(2, 1, 32, 64)])
    out, _ = sampler.rotation_sample(50, 2, (4, 4, 8), c, x_T=torch.zeros(2, 4, 4, 8),
                                     unconditional_conditioning=c, unconditional_guidance_scale=9.,
                                     verbose=False)
    assert out.shape == (2, 4, 4, 8) and torch.isfinite(out).all()
    assert torch.all(out[0] == 0) and torch.any(out[1] != 0)


def test_paper_entrypoints(monkeypatch):
    import runpy
    import sys
    from omegaconf import OmegaConf
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = train.parse_args()
    cfg = OmegaConf.load(args.config_file).model.params
    assert args.rotate and (args.x, args.y, args.z) == (10, 10, 360)
    assert (cfg.x, cfg.y, cfg.z) == (3, 3, 360)
    assert cfg.contrastive_loss_weight == 0.1
    from build_label_embeddings import LABELS
    assert cfg.control_stage_config.params.hint_channels == len(LABELS) == 42
    for mode in ("single", "multi"):
        path = f"tool_{mode}_fov_clip_rotate_mask2img.py"
        monkeypatch.setattr(sys, "argv", [path, "--help"])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(path)
        assert exc.value.code == 0
