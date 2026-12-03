"""The Modeling pipeline on Hugging Face transformers models.

Tiny random configs (no download) of one model per architecture family --
decoder LMs with every attention layout (multi-head, grouped-query, fused
qkv, GPT-2's ``Conv1D``, ALiBi, sliding window), mixture-of-experts,
state-space (Mamba), encoders, encoder-decoders (T5, BART, Whisper), vision
(ViT, Swin, ConvNeXt, ResNet, VideoMAE's Conv3d), audio (wav2vec2's Conv1d)
and CLIP -- called as users call them: the raw model, a dict of keyword
inputs where it needs one, a ``ModelOutput`` back.

For every family: the graph traces, a representation session profiles every
layer, every layer's details load, freeze / unfreeze / perturb / reset work
on every weighted layer, and every prune / add the Modeling tab offers either
works -- the model still runs, its task outputs keep their shape, an added
neuron reads nothing so the output is unchanged (except through a norm over
the residual width, whose statistics shift) -- or is refused with the reason,
leaving the model exactly as it was. Per family, the layers that must be
editable are checked by name (attention heads, MLP neurons, experts ...).

Then the Studio cycle on a few of them with a real CheckpointManager: train,
edit, resume (a new run, noted), restore the run before the edit, retrain.

transformers is optional: without it this module is skipped.
"""
import importlib.util
import random
import shutil
import tempfile
import unittest
from unittest import mock

import torch as th

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

from weightslab.backend import ledgers
from weightslab.backend.model_interface import ModelInterface
from weightslab.backend.optimizer_interface import OptimizerInterface
from weightslab.components import model_comparison as mc
from weightslab.components import model_representation as mr
from weightslab.components.checkpoint_manager import CheckpointManager
from weightslab.utils import layer_layouts
from weightslab.utils import neuron_graph as NG

try:  # own CI job (test-modeling): these sweeps alone outlast the main test job
    import pytest
    pytestmark = pytest.mark.modeling_sweep
except ImportError:  # unittest runs need no marker
    pass

H, L, NH, KV, FF, V, P = 64, 2, 4, 2, 128, 128, 64


class _NoLock:
    def acquire(self, timeout=None):
        return True

    def release(self):
        pass


def setUpModule():
    global _lock_patch
    _lock_patch = mock.patch("weightslab.components.global_monitoring.weightslab_rlock", _NoLock())
    _lock_patch.start()


def tearDownModule():
    _lock_patch.stop()
    ledgers.clear_all()


# --------------------------------------------------------------------- models
def _ids(n=12):
    return lambda g: th.randint(3, V, (n,), generator=g)


def _img(c=3, s=32):
    return lambda g: th.randn(c, s, s, generator=g)


def _kw(**parts):
    return lambda g: {k: f(g) for k, f in parts.items()}


def families():
    """name -> (build, one sample, layers that must be editable (name suffixes))."""
    import transformers as T
    text = dict(hidden_size=H, num_hidden_layers=L, num_attention_heads=NH, intermediate_size=FF, vocab_size=V,
                max_position_embeddings=P)
    gqa = dict(text, num_key_value_heads=KV)
    attn = ("layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.mlp.up_proj")
    return {
        "gpt2": (lambda: T.GPT2LMHeadModel(T.GPT2Config(n_embd=H, n_layer=L, n_head=NH, vocab_size=V, n_positions=P)),
                 _ids(), ("h.0.attn.c_attn", "h.0.mlp.c_fc", "h.0.ln_1")),
        "gpt_neox": (lambda: T.GPTNeoXForCausalLM(T.GPTNeoXConfig(**text)), _ids(),
                     ("layers.0.attention.query_key_value", "layers.0.mlp.dense_h_to_4h")),
        "gptj": (lambda: T.GPTJForCausalLM(T.GPTJConfig(n_embd=H, n_layer=L, n_head=NH, vocab_size=V, n_positions=P,
                                                        rotary_dim=8)), _ids(), ("h.0.attn.q_proj", "h.0.mlp.fc_in")),
        "opt": (lambda: T.OPTForCausalLM(T.OPTConfig(hidden_size=H, num_hidden_layers=L, num_attention_heads=NH,
                                                     ffn_dim=FF, vocab_size=V, max_position_embeddings=P,
                                                     word_embed_proj_dim=H)), _ids(),
                ("layers.0.self_attn.q_proj", "layers.0.fc1")),
        "falcon": (lambda: T.FalconForCausalLM(T.FalconConfig(hidden_size=H, num_hidden_layers=L, num_attention_heads=NH,
                                                              vocab_size=V, new_decoder_architecture=True,
                                                              num_kv_heads=KV)), _ids(),
                   ("h.0.self_attention.query_key_value", "h.0.mlp.dense_h_to_4h")),
        "phi": (lambda: T.PhiForCausalLM(T.PhiConfig(**text)), _ids(), ("layers.0.self_attn.q_proj", "layers.0.mlp.fc1")),
        "gemma": (lambda: T.GemmaForCausalLM(T.GemmaConfig(head_dim=16, **gqa)), _ids(), attn),
        "llama": (lambda: T.LlamaForCausalLM(T.LlamaConfig(**gqa)), _ids(), attn + ("layers.0.input_layernorm",)),
        "mistral": (lambda: T.MistralForCausalLM(T.MistralConfig(**gqa)), _ids(), attn),
        "qwen2": (lambda: T.Qwen2ForCausalLM(T.Qwen2Config(**gqa)), _ids(), attn),
        "qwen3": (lambda: T.Qwen3ForCausalLM(T.Qwen3Config(head_dim=16, **gqa)), _ids(), attn),
        "mixtral": (lambda: T.MixtralForCausalLM(T.MixtralConfig(num_local_experts=4, num_experts_per_tok=2, **gqa)),
                    _ids(), ("layers.0.self_attn.k_proj",)),
        "mamba": (lambda: T.MambaForCausalLM(T.MambaConfig(hidden_size=H, num_hidden_layers=L, vocab_size=V,
                                                           state_size=8, expand=2, conv_kernel=4)), _ids(), ()),
        "bert": (lambda: T.BertForSequenceClassification(T.BertConfig(num_labels=3, **text)), _ids(),
                 ("layer.0.attention.self.query", "layer.0.intermediate.dense", "layer.0.output.LayerNorm")),
        "deberta_v2": (lambda: T.DebertaV2ForSequenceClassification(T.DebertaV2Config(num_labels=3, **text)), _ids(),
                       ("layer.0.attention.self.query_proj", "layer.0.intermediate.dense")),
        "t5": (lambda: T.T5ForConditionalGeneration(T.T5Config(d_model=H, d_ff=FF, num_layers=L, num_decoder_layers=L,
                                                               num_heads=NH, d_kv=16, vocab_size=V)),
               _kw(input_ids=_ids(), decoder_input_ids=_ids(6)),
               ("encoder.block.0.layer.0.SelfAttention.q", "encoder.block.0.layer.1.DenseReluDense.wi")),
        "whisper": (lambda: T.WhisperForConditionalGeneration(T.WhisperConfig(
            d_model=H, encoder_layers=L, decoder_layers=L, encoder_attention_heads=NH, decoder_attention_heads=NH,
            encoder_ffn_dim=FF, decoder_ffn_dim=FF, vocab_size=V, num_mel_bins=16, max_source_positions=32,
            max_target_positions=P, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
            suppress_tokens=[], begin_suppress_tokens=[])),
            _kw(input_features=lambda g: th.randn(16, 64, generator=g), decoder_input_ids=_ids(6)),
            ("encoder.layers.0.self_attn.q_proj", "encoder.layers.0.fc1")),
        "vit": (lambda: T.ViTForImageClassification(T.ViTConfig(image_size=32, patch_size=8, num_labels=10, **text)),
                _img(), ("layers.0.attention.q_proj", "layers.0.mlp.fc1", "embeddings.patch_embeddings.projection")),
        "swin": (lambda: T.SwinForImageClassification(T.SwinConfig(image_size=32, patch_size=2, embed_dim=16,
                                                                   depths=[1, 1], num_heads=[1, 2], window_size=4,
                                                                   num_labels=10)), _img(), ()),
        "convnext": (lambda: T.ConvNextForImageClassification(T.ConvNextConfig(
            hidden_sizes=[16, 32], depths=[1, 1], num_stages=2, out_features=["stage2"], num_labels=10)), _img(),
            ("stages.0.layers.0.dwconv", "stages.0.layers.0.pwconv1")),
        "resnet": (lambda: T.ResNetForImageClassification(T.ResNetConfig(embedding_size=16, hidden_sizes=[16, 32],
                                                                         depths=[1, 1], num_labels=10)), _img(), ()),
        "videomae": (lambda: T.VideoMAEForVideoClassification(T.VideoMAEConfig(
            image_size=32, patch_size=8, num_frames=4, tubelet_size=2, num_labels=5, **text)),
            lambda g: th.randn(4, 3, 32, 32, generator=g),
            ("layer.0.attention.attention.query", "layer.0.intermediate.dense")),
        "wav2vec2": (lambda: T.Wav2Vec2ForCTC(T.Wav2Vec2Config(
            hidden_size=H, num_hidden_layers=L, num_attention_heads=NH, intermediate_size=FF, vocab_size=32,
            conv_dim=(16, 16), conv_stride=(5, 2), conv_kernel=(10, 3), num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=4)), lambda g: th.randn(1600, generator=g), ("layers.0.attention.q_proj",)),
        "clip": (lambda: T.CLIPModel(T.CLIPConfig(
            text_config=dict(hidden_size=H, intermediate_size=FF, num_hidden_layers=L, num_attention_heads=NH,
                             vocab_size=V, max_position_embeddings=P),
            vision_config=dict(image_size=32, patch_size=8, hidden_size=H, intermediate_size=FF,
                               num_hidden_layers=L, num_attention_heads=NH), projection_dim=32)),
            _kw(input_ids=_ids(), pixel_values=_img()), ("vision_model.encoder.layers.0.mlp.fc1",)),
    }


def _batch(x, n=1):
    if isinstance(x, dict):
        return {k: v.unsqueeze(0).repeat((n,) + (1,) * v.ndim) for k, v in x.items()}
    return x.unsqueeze(0).repeat((n,) + (1,) * x.ndim)


def _task(out):
    return NG._task_outputs(out)


def _main(out):
    outs = _task(out)
    return outs[0] if outs else None


class _Tracked:
    def __init__(self, items):
        self.items = items
        self._dataset_split = "train"
        self.unique_ids = [f"s{i}" for i in range(len(items))]

    def get_index_from_sample_id(self, sid):
        return self.unique_ids.index(str(sid))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i], self.unique_ids[i], 0


class _Loader:
    def __init__(self, items):
        self.tracked_dataset = _Tracked(items)

    def get_dataloader(self):
        return None


def _norm_coupled(model, module) -> bool:
    """Does an edit of *module* change the width a norm normalizes over (the
    residual stream)? Then an added neuron shifts the norm's statistics."""
    mods = dict(mr.resolve_inner(model).named_modules())
    try:
        coupled = model._neuron_editor.coupled(module, [0])
    except Exception:
        return False
    for key in coupled:
        owner = mods.get(key.split("[")[0].rsplit(".", 1)[0])
        if owner is not None and "norm" in type(owner).__name__.lower():
            return True
    return False


# ---------------------------------------------------------------- the sweep
@unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed")
class TestModelingOnTransformers(unittest.TestCase):
    def test_every_family(self):
        for name, (build, make, must_edit) in families().items():
            with self.subTest(family=name):
                th.manual_seed(0)
                self._family(name, build().eval(), make, must_edit)

    def _family(self, name, net, make, must_edit):
        g = th.Generator().manual_seed(0)
        items = [make(g) for _ in range(6)]
        model = ModelInterface(net, dummy_input=_batch(items[0]), compute_dependencies=True, register=False,
                               skip_previous_auto_load=True, log_model_signals=False)
        self.assertIsNotNone(model._neuron_editor, f"{name}: no neuron graph")
        loaders = {"train_loader": _Loader(items)}
        rep = mr.ModelRepresentationManager()
        arch = rep.architecture(model, loaders)
        self.assertTrue(arch["success"] and arch["traced"], f"{name}: {arch.get('trace_message')}")
        layers = [n for n in arch["nodes"] if n["kind"] == "layer" and n["executed"]]
        weighted = [n for n in layers if "perturb" in n["supported_ops"]]
        self.assertTrue(weighted, f"{name}: no weighted layer")

        session = rep.wait(rep.start(model, loaders, ["s0", "s1", "s2"], [])["session_id"], timeout=600)
        self.assertEqual(session.state, "done", f"{name}: {session.message}")
        stats = {s["node_id"] for s in rep.summaries(session) if len(s) > 1}
        self.assertFalse([n["id"] for n in layers if n["id"] not in stats], f"{name}: layers without statistics")
        for node in layers:
            details = mr.layer_details(model, loaders, node["id"], manager=rep, skip_previews=True)
            self.assertTrue(details["success"], f"{name}/{node['id']}: {details.get('message')}")

        def run():
            model.eval()
            with th.no_grad():
                return mr._call_model(model, _batch(items[0]))

        reference = [tuple(t.shape) for t in _task(run())]
        for node in weighted:
            for op in ("freeze", "unfreeze", "perturb", "reset"):
                mr.edit_layer(model, node["id"], op, manager=rep, ratio=0.1)
        self.assertEqual([tuple(t.shape) for t in _task(run())], reference, f"{name}: after freeze / reset")

        inner = mr.resolve_inner(model)
        modules = dict(inner.named_modules())
        nodes = {n["id"]: n for n in rep.architecture(model, loaders)["nodes"]}
        edited = set()
        for node in weighted:
            if "prune" not in nodes[node["id"]]["supported_ops"]:
                continue
            module = modules[node["id"].split("#")[0]]
            norm = _norm_coupled(model, module)
            for op in ("add", "prune"):
                before_state = {k: v.detach().clone() for k, v in inner.state_dict().items()}
                before = _main(run())
                try:
                    mr.edit_layer(model, node["id"], op, neuron_indices=[0], count=1, manager=rep)
                except ValueError as exc:
                    # refused: the model is left exactly as it was
                    after_state = inner.state_dict()
                    self.assertEqual(set(after_state), set(before_state), f"{name}/{node['id']} {op}: {exc}")
                    for k, v in before_state.items():
                        self.assertTrue(th.equal(v, after_state[k]), f"{name}/{node['id']} refused {op} changed {k}")
                    continue
                after = run()
                self.assertEqual([tuple(t.shape) for t in _task(after)], reference, f"{name}/{node['id']} {op}")
                edited.add(node["id"].split("#")[0])
                if op == "add" and not norm:
                    self.assertTrue(th.allclose(before, _main(after), atol=1e-4, rtol=1e-3),
                                    f"{name}/{node['id']}: an added neuron changed the output")
        for suffix in must_edit:
            self.assertTrue(any(n.endswith(suffix) for n in edited), f"{name}: {suffix} could not be edited")

        cm = mc.ComparisonManager(rep)
        group = cm.wait(cm.start(model, loaders, {"sample_ids": ["s0", "s1", "s2"]},
                                 {"sample_ids": ["s3", "s4", "s5"]})["comparison_id"], 600)
        self.assertEqual(group.state, "done", f"{name}: {group.message}")


# ------------------------------------------------------------- focused checks
@unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed")
class TestTransformersLayers(unittest.TestCase):
    def _editor(self, name):
        build, make, _ = families()[name]
        model = build().eval()
        return model, NG.NeuronEditor(model, _batch(make(th.Generator().manual_seed(0))))

    def test_gpt2_conv1d_is_a_transposed_linear(self):
        model, editor = self._editor("gpt2")
        fc, proj = model.transformer.h[0].mlp.c_fc, model.transformer.h[0].mlp.c_proj
        self.assertEqual(layer_layouts.out_axis(fc), 1)
        inner = fc.nf                            # 4 x n_embd
        editor.prune(fc, [3])
        self.assertEqual((fc.nx, fc.nf), (H, inner - 1))
        self.assertEqual(tuple(fc.weight.shape), (H, inner - 1))
        self.assertEqual(tuple(proj.weight.shape), (inner - 1, H))
        self.assertEqual(proj.nx, inner - 1)

    def test_gpt2_head_prune_follows_split_size(self):
        model, editor = self._editor("gpt2")
        attn = model.transformer.h[0].attn
        editor.prune(attn.c_attn, [0])           # one head: its q, k and v
        self.assertEqual((attn.num_heads, attn.split_size), (NH - 1, H - H // NH))
        self.assertEqual(tuple(attn.c_proj.weight.shape), (H - H // NH, H))
        model(th.randint(3, V, (1, 12)))

    def test_grouped_query_attention_prunes_a_whole_kv_group(self):
        model, editor = self._editor("llama")
        a = model.model.layers[0].self_attn
        head = H // NH
        editor.prune(a.k_proj, [0])
        # one kv head and the NH / KV query heads that read it
        self.assertEqual(a.k_proj.out_features, (KV - 1) * head)
        self.assertEqual(a.v_proj.out_features, (KV - 1) * head)
        self.assertEqual(a.q_proj.out_features, (NH - NH // KV) * head)
        self.assertEqual(a.o_proj.in_features, (NH - NH // KV) * head)
        model(th.randint(3, V, (1, 12)))

    def test_the_kv_cache_is_not_a_task_output(self):
        model, _ = self._editor("llama")
        out = model(th.randint(3, V, (1, 12)))
        self.assertEqual([tuple(t.shape) for t in NG._task_outputs(out)], [(1, 12, V)])

    def test_mixture_of_experts_edits_neuron_i_of_every_expert(self):
        # Both of transformers' paths: torch's grouped matmul, and its own
        # grouped_mm_fallback op (what runs where torch's cannot, e.g. CI).
        from unittest import mock
        moe = importlib.import_module("transformers.integrations.moe")
        for path, fused in (("torch grouped_mm", True), ("transformers fallback", False)):
            with self.subTest(path=path), mock.patch.object(
                    moe, "_can_use_grouped_mm", (lambda *a, **k: False) if not fused else moe._can_use_grouped_mm):
                model, editor = self._editor("mixtral")
                experts = model.model.layers[0].mlp.experts
                n = experts.down_proj.shape[-1]
                editor.prune(experts, [0, 1, 2, 3])     # torch._grouped_mm wants 16-byte strides
                self.assertEqual(experts.down_proj.shape[-1], n - 4)
                self.assertEqual(experts.down_proj.shape[0], 4)            # the experts stay
                model(th.randint(3, V, (1, 12)))

    def test_reset_uses_the_models_own_init(self):
        for name, expected in (("gemma", 0.0), ("llama", 1.0)):
            with self.subTest(model=name):
                build, make, _ = families()[name]
                net = build().eval()
                model = ModelInterface(net, dummy_input=_batch(make(th.Generator().manual_seed(0))),
                                       compute_dependencies=True, register=False, skip_previous_auto_load=True,
                                       log_model_signals=False)
                norm = net.model.layers[0].input_layernorm
                with th.no_grad():
                    norm.weight.fill_(5.0)
                rep = mr.ModelRepresentationManager()
                mr.edit_layer(model, "model.layers.0.input_layernorm", "reset", manager=rep)
                self.assertTrue(th.allclose(norm.weight, th.full_like(norm.weight, expected)))

    def test_a_hf_model_brings_its_own_example(self):
        import transformers as T
        net = T.BertModel(T.BertConfig(hidden_size=H, num_hidden_layers=1, num_attention_heads=NH,
                                       intermediate_size=FF, vocab_size=V))
        model = ModelInterface(net, compute_dependencies=True, register=False, skip_previous_auto_load=True,
                               log_model_signals=False)       # no dummy_input: the model's dummy_inputs
        self.assertIsNotNone(model._neuron_editor)
        self.assertIsInstance(model.dummy_input, dict)

    def test_tokens_read_as_text_through_a_tokenizer(self):
        class Tok:
            def convert_ids_to_tokens(self, ids):
                return ["Ġthe" if i == 5 else "▁cat" if i == 6 else "<unk>" for i in ids]

        mr.set_tokenizer(Tok())
        try:
            self.assertEqual(mr._token_text(th.nn.Linear(1, 1), [5, 6, 7]), [" the", " cat", "<unk>"])
        finally:
            mr.set_tokenizer(None)


# ------------------------------------------------------ the Studio cycle
@unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed")
class TestTransformersEditRestoreCycle(unittest.TestCase):
    """Train, edit, resume (a new run, noted), restore, retrain -- with a real
    CheckpointManager, on transformers models (pickled with their edits)."""

    def tearDown(self):
        ledgers.clear_all()

    def test_cycle(self):
        for name, op in (("gpt2", "prune"), ("llama", "add"), ("bert", "prune"), ("vit", "reset")):
            with self.subTest(model=name, op=op):
                root = tempfile.mkdtemp(prefix=f"wl_hf_cycle_{name}_")
                try:
                    self._cycle(name, op, root)
                finally:
                    ledgers.clear_all()
                    shutil.rmtree(root, ignore_errors=True)

    def _cycle(self, name, op, root):
        th.manual_seed(0)
        build, make, must_edit = families()[name]
        net = build()
        x = _batch(make(th.Generator().manual_seed(0)), n=2)
        ledgers.clear_all()
        ledgers.register_hyperparams({"experiment_name": name, "optimizer": {"lr": 1e-3}})
        manager = CheckpointManager(root_log_dir=root, load_model=False, load_config=False, load_data=False)
        ledgers.register_checkpoint_manager(manager)
        first = x[:1] if not isinstance(x, dict) else {k: v[:1] for k, v in x.items()}
        model = ModelInterface(net, dummy_input=first, compute_dependencies=True, skip_previous_auto_load=True,
                               log_model_signals=False)
        ledgers.register_model(model)
        OptimizerInterface(th.optim.Adam(model.parameters(), lr=1e-3))

        hash_a = self._resume(manager)
        self._train(x)
        a_state = self._state()

        rep = mr.ModelRepresentationManager()
        target = next(n for n in rep.architecture(model, {})["nodes"]
                      if n["kind"] == "layer" and must_edit and n["id"].endswith(must_edit[-1]))
        result = mr.edit_layer(model, target["id"], op, neuron_indices=[0] if op != "add" else [], count=1,
                               manager=rep)
        hash_b = self._resume(manager)
        self.assertNotEqual(hash_b[8:-8], hash_a[8:-8], f"{name}: the {op} did not start a new run")
        notes = manager._load_manifest()["experiments"][hash_b].get("notes") or ""
        self.assertIn(result["message"], notes)
        self._train(x)
        b_state = self._state()

        self.assertTrue(manager.load_state(hash_a, load_logger=False, load_data=False),
                        f"{name}: restoring run A failed ({manager.error_loading_checkpoint})")
        self._assert_state(name, a_state)
        self._train(x)
        self.assertTrue(manager.load_state(hash_b, load_logger=False, load_data=False),
                        f"{name}: restoring run B failed ({manager.error_loading_checkpoint})")
        self._assert_state(name, b_state)
        self._train(x)

    @staticmethod
    def _resume(manager) -> str:
        manager.update_experiment_hash(first_time=True)
        manager.save_pending_changes()
        return manager.current_exp_hash

    @staticmethod
    def _state():
        return {k: v.detach().clone() for k, v in ledgers.get_model().state_dict().items()
                if isinstance(v, th.Tensor)}

    def _assert_state(self, name, expected):
        got = self._state()
        self.assertEqual({k: tuple(v.shape) for k, v in got.items()},
                         {k: tuple(v.shape) for k, v in expected.items()}, f"{name}: another architecture")
        differ = [k for k in expected if "_dataset_tracker." not in k
                  and not th.allclose(got[k].float(), expected[k].float())]
        self.assertFalse(differ, f"{name}: other weights: {differ[:5]}")

    def _train(self, x):
        model, optimizer = ledgers.get_model(), ledgers.get_optimizer()
        model.train()
        before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        for _ in range(2):
            optimizer.zero_grad()
            out = mr._call_model(model, x)
            loss = _main(out).float().pow(2).mean()
            loss.backward()
            optimizer.step()
            model.increase_age()
        after = [p.detach() for p in model.parameters() if p.requires_grad]
        self.assertTrue(any(not th.equal(a, b) for a, b in zip(before, after)), "training changed nothing")


if __name__ == "__main__":
    unittest.main()
