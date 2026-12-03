"""The Modeling tab on open-source model families outside transformers: timm
(ViT, Swin), torchvision's ViT and diffusers (UNet2DModel, DiT). Small random
configs, no download. Hugging Face transformers models have their own sweep:
test_hf_transformers_modeling.py.

Each model goes through the whole Modeling pipeline (test_modeling_zoo's
sweep, minus the per-type neuron edits): the traced graph, a representation
session, every layer's details, whole-layer freeze / unfreeze / perturb /
reset on every weighted layer, then a forward, and compare A vs B. Neuron
prune / add are checked where these families allow them (MLP and embedding
neurons); an edit the model's forward cannot take is refused and rolled back.

The libraries are optional: a family whose library is not installed is
skipped. The pure-torch tests at the end always run.
"""
import importlib.util
import unittest

import torch as th
import torch.nn as nn

from tests.model import test_modeling_zoo as Z
from weightslab.backend.model_interface import ModelInterface
from weightslab.components import model_comparison as mc
from weightslab.components import model_representation as mr
from weightslab.models.monkey_patcher import monkey_patch_modules

try:  # own CI job (test-modeling): these sweeps alone outlast the main test job
    import pytest
    pytestmark = pytest.mark.modeling_sweep
except ImportError:  # unittest runs need no marker
    pass

HAS = {name: importlib.util.find_spec(name) is not None for name in ("timm", "diffusers")}


def setUpModule():
    Z.setUpModule()


def tearDownModule():
    Z.tearDownModule()


class _Image(nn.Module):
    def __init__(self, net, shape, call=None):
        super().__init__()
        self.net = net
        self.input_shape = (1,) + tuple(shape)
        self._call = call

    def forward(self, x):
        return self._call(self.net, x) if self._call else self.net(x)


def _denoise(net, x):
    """A diffusion step: the noise predicted for x_t at timestep 10."""
    t = th.full((x.shape[0],), 10, dtype=th.long)
    return net(x, t).sample


class _Pipeline:
    def pipeline(self, model, mlp_suffix=None):
        """The Modeling pipeline on *model*; returns (wrapped model, items, rep, layers)."""
        items = Z._samples(model)
        model = ModelInterface(model, dummy_input=items[0].unsqueeze(0), compute_dependencies=True,
                               register=False, skip_previous_auto_load=True, log_model_signals=False)
        self.assertIsNotNone(model._neuron_editor, "no neuron graph")
        loaders = {"train_loader": Z._Loader(items)}
        rep = mr.ModelRepresentationManager()
        arch = rep.architecture(model, loaders)
        self.assertTrue(arch["success"] and arch["traced"], arch.get("trace_message"))
        layers = [n for n in arch["nodes"] if n["kind"] == "layer" and n["executed"]]
        weighted = [n for n in layers if "perturb" in n["supported_ops"]]
        self.assertTrue(weighted)

        session = rep.wait(rep.start(model, loaders, ["s0", "s1", "s2"], [])["session_id"], timeout=600)
        self.assertEqual(session.state, "done", session.message)
        stats = {s["node_id"] for s in rep.summaries(session) if len(s) > 1}
        self.assertFalse([n["id"] for n in layers if n["id"] not in stats])
        for node in layers:
            details = mr.layer_details(model, loaders, node["id"], manager=rep, skip_previews=True)
            self.assertTrue(details["success"], f"{node['id']}: {details.get('message')}")
        self.assertTrue(mr.layer_details(model, loaders, weighted[0]["id"], manager=rep)["previews"])

        model.eval()
        with th.no_grad():
            reference = Z._shapes(model(items[0].unsqueeze(0)))
        for node in weighted:
            for op in ("freeze", "unfreeze", "perturb", "reset"):
                if op in node["supported_ops"]:
                    mr.edit_layer(model, node["id"], op, manager=rep, ratio=0.1)
        model.eval()
        with th.no_grad():
            self.assertEqual(Z._shapes(model(items[0].unsqueeze(0))), reference)

        if mlp_suffix:
            mlp = next(n for n in weighted if n["id"].endswith(mlp_suffix))
            for op, idx, count in (("prune", [0, 1], 1), ("add", [], 3)):
                mr.edit_layer(model, mlp["id"], op, neuron_indices=idx, count=count, manager=rep)
                model.eval()
                with th.no_grad():
                    self.assertEqual(Z._shapes(model(items[0].unsqueeze(0))), reference, f"{mlp['id']} {op}")

        cm = mc.ComparisonManager(rep)
        group = cm.wait(cm.start(model, loaders, {"sample_ids": ["s0", "s1", "s2"]},
                                 {"sample_ids": ["s3", "s4", "s5"]})["comparison_id"], 600)
        self.assertEqual(group.state, "done", group.message)
        return model, items, rep, layers


@unittest.skipUnless(HAS["timm"], "timm not installed")
class TestTimm(_Pipeline, unittest.TestCase):
    def test_vit(self):
        # timm's blocks give the torch.fx dependency walk a cycle; reset /
        # perturb then edit each layer's own weights.
        import timm
        th.manual_seed(0)
        self.pipeline(_Image(timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=32, patch_size=8,
                                          depth=2, num_classes=10), (3, 32, 32)))

    def test_swin(self):
        import timm
        th.manual_seed(0)
        self.pipeline(_Image(timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, img_size=56,
                                          embed_dim=16, depths=(1, 1), num_heads=(1, 2), window_size=7,
                                          num_classes=10), (3, 56, 56)))


class TestTorchvisionViT(_Pipeline, unittest.TestCase):
    def test_vit(self):
        import torchvision
        th.manual_seed(0)
        self.pipeline(_Image(torchvision.models.VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=4,
                                                            hidden_dim=64, mlp_dim=128, num_classes=10),
                        (3, 32, 32)))


@unittest.skipUnless(HAS["diffusers"], "diffusers not installed")
class TestDiffusion(_Pipeline, unittest.TestCase):
    def test_unet(self):
        import diffusers as D
        th.manual_seed(0)
        unet = D.UNet2DModel(sample_size=16, in_channels=3, out_channels=3, layers_per_block=1,
                             block_out_channels=(16, 32), down_block_types=("DownBlock2D", "AttnDownBlock2D"),
                             up_block_types=("AttnUpBlock2D", "UpBlock2D"), norm_num_groups=8)
        self.pipeline(_Image(unet, (3, 16, 16), call=_denoise), mlp_suffix="time_embedding.linear_1")

    def test_dit(self):
        import diffusers as D
        th.manual_seed(0)
        dit = D.DiTTransformer2DModel(num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
                                      num_layers=2, sample_size=8, patch_size=2, num_embeds_ada_norm=1000)

        def call(net, x):
            t = th.full((x.shape[0],), 10, dtype=th.long)
            return net(x, timestep=t, class_labels=th.zeros(x.shape[0], dtype=th.long)).sample
        self.pipeline(_Image(dit, (4, 8, 8), call=call))


@unittest.skipUnless(HAS["diffusers"], "diffusers not installed")
class TestDiffusersNeuronEdits(unittest.TestCase):
    """Neuron prune / add through what diffusers' forwards fix by arithmetic."""

    def _editor(self, model):
        from weightslab.utils.neuron_graph import NeuronEditor
        x = th.randn((1,) + tuple(model.input_shape[1:]))
        model.eval()
        with th.no_grad():
            ref = model(x).shape
        return NeuronEditor(model, x), x, ref

    def test_unet_channels_follow_groups_and_downsampler(self):
        from weightslab.examples.utils.baseline_models.pytorch import models as zoo
        th.manual_seed(0)
        model = zoo.DiffusersUNet2D()
        ed, x, ref = self._editor(model)
        down = model.unet.down_blocks[0].downsamplers[0]
        before = down.channels
        # GroupNorm(8 groups) over 16 channels: one channel goes in every group.
        ed.prune(model.unet.conv_in, [0])
        self.assertEqual(model.unet.conv_in.out_channels, 8)
        self.assertEqual(down.channels, before - 8)          # Downsample2D asserts it
        self.assertEqual(model(x).shape, ref)
        # One channel per group left: an add still puts one in every group.
        ed.add(model.unet.conv_in, 1)
        self.assertEqual(model.unet.conv_in.out_channels, 16)
        self.assertEqual(model(x).shape, ref)

    def test_unet_attention_heads_follow(self):
        from weightslab.examples.utils.baseline_models.pytorch import models as zoo
        th.manual_seed(0)
        model = zoo.DiffusersUNet2D()
        ed, x, ref = self._editor(model)
        attn = model.unet.down_blocks[1].attentions[0]
        heads = attn.heads
        ed.prune(attn.to_k, [0])
        widths = {attn.to_q.out_features, attn.to_k.out_features, attn.to_v.out_features}
        self.assertEqual(len(widths), 1, "to_q / to_k / to_v share one head size")
        self.assertLessEqual(attn.heads, heads)
        self.assertEqual(model(x).shape, ref)

    def test_dit_qkv_move_together(self):
        from weightslab.examples.utils.baseline_models.pytorch import models as zoo
        th.manual_seed(0)
        model = zoo.DiffusersDiT()
        ed, x, ref = self._editor(model)
        attn = model.dit.transformer_blocks[0].attn1
        for op in ("prune", "add"):
            ed.prune(attn.to_v, [0]) if op == "prune" else ed.add(attn.to_v, 1)
            self.assertEqual(len({attn.to_q.out_features, attn.to_k.out_features, attn.to_v.out_features}), 1, op)
            self.assertEqual(model(x).shape, ref, op)
        # The last projection writes the model output: not offered.
        self.assertIsNotNone(ed.pinned_reason(model.dit.proj_out_2))


class TestPatchedForwardSignatures(unittest.TestCase):
    """WeightsLab wraps every leaf layer's forward; the wrapper must take any
    signature (Hugging Face's rotary embedding is forward(x, position_ids) and
    returns (cos, sin))."""

    def test_extra_arguments_and_keywords(self):
        class Scaled(nn.Linear):
            def forward(self, x, scale=1.0, *, shift=0.0):
                return super().forward(x) * scale + shift

        layer = monkey_patch_modules(Scaled(4, 3))
        x = th.randn(2, 4)
        plain = nn.functional.linear(x, layer.weight, layer.bias)
        self.assertTrue(th.allclose(layer(x), plain))
        self.assertTrue(th.allclose(layer(x, 2.0, shift=1.0), plain * 2 + 1))
        self.assertTrue(th.allclose(layer(x, shift=0.0), plain))

    def test_non_tensor_outputs_pass_through(self):
        class Rotary(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("inv_freq", th.ones(4))

            def forward(self, x, position_ids):
                f = position_ids[..., None].float() * self.inv_freq
                return f.cos(), f.sin()

        rotary = monkey_patch_modules(Rotary())
        cos, sin = rotary(th.randn(1, 5, 8), th.arange(5)[None])
        self.assertEqual(tuple(cos.shape), (1, 5, 4))
        self.assertEqual(tuple(sin.shape), (1, 5, 4))


if __name__ == "__main__":
    unittest.main()
