import argparse
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

import generate
from wan import image2video, text2video
from wan.modules import model as model_module
from wan.modules import t5 as t5_module
from wan.modules import vae as vae_module


class _DummyT2VPipeline:
    init_count = 0
    generate_count = 0

    def __init__(self, **kwargs):
        _DummyT2VPipeline.init_count += 1
        self.kwargs = kwargs

    def generate(self, *args, **kwargs):
        _DummyT2VPipeline.generate_count += 1
        return torch.zeros(3, 1, 2, 2, dtype=torch.float32)


class _DummyModelForGenerate:
    def __init__(self):
        self.to_calls = 0
        self.forward_calls = 0
        self.prepare_context_calls = 0
        self.call_kwargs = []

    def to(self, _device):
        self.to_calls += 1
        return self

    def cpu(self):
        return self

    def prepare_context(self, context, clip_fea=None):
        self.prepare_context_calls += 1
        batch = len(context)
        feat_dim = context[0].shape[1]
        max_len = max(int(u.shape[0]) for u in context)
        context_embeds = torch.zeros(batch, max_len, feat_dim)
        for idx, tokens in enumerate(context):
            context_embeds[idx, :tokens.shape[0]] = tokens
        if clip_fea is not None:
            clip_tokens = torch.zeros(batch, 257, feat_dim)
            context_embeds = torch.cat([clip_tokens, context_embeds], dim=1)
        context_lens = torch.tensor([u.shape[0] for u in context], dtype=torch.long)
        return context_embeds, context_lens

    def __call__(self, latent_model_input, **_kwargs):
        self.forward_calls += 1
        self.call_kwargs.append(_kwargs)
        return [torch.zeros_like(x) for x in latent_model_input]


class _DummyScheduler:
    def __init__(self, *args, **kwargs):
        self.timesteps = []

    def set_timesteps(self, _steps, device=None, shift=None):
        self.timesteps = [torch.tensor(2), torch.tensor(1), torch.tensor(0)]

    def step(self, _noise_pred, _t, sample, return_dict=False, generator=None):
        return (sample,)


class _DummyModuleWithTo:
    def to(self, _device):
        return self

    def cpu(self):
        return self


class _DummyWanBackbone:
    def __init__(self):
        self.blocks = []
        self.last_to = None

    def eval(self):
        return self

    def requires_grad_(self, _flag):
        return self

    def to(self, device):
        self.last_to = device
        return self

    def cpu(self):
        self.last_to = torch.device("cpu")
        return self


class PerformanceOptimizationTests(unittest.TestCase):
    def setUp(self):
        _DummyT2VPipeline.init_count = 0
        _DummyT2VPipeline.generate_count = 0

    def test_generate_reuses_pipeline_for_identical_runtime_args(self):
        """Repeated generate() calls should not recreate the same pipeline."""
        if hasattr(generate, "_PIPELINE_CACHE"):
            generate._PIPELINE_CACHE.clear()

        cfg = SimpleNamespace(sample_fps=16)
        args = argparse.Namespace(
            task="t2v-1.3B",
            size="832*480",
            frame_num=1,
            ckpt_dir=os.getcwd(),
            offload_model=False,
            ulysses_size=1,
            ring_size=1,
            t5_fsdp=False,
            t5_cpu=False,
            dit_fsdp=False,
            save_file="out.mp4",
            prompt="hello",
            use_prompt_extend=False,
            prompt_extend_method="local_qwen",
            prompt_extend_model=None,
            prompt_extend_target_lang="en",
            base_seed=42,
            image=None,
            sample_solver="unipc",
            sample_steps=1,
            sample_shift=1.0,
            sample_guide_scale=5.0,
            device="cpu",
        )

        with patch.object(generate, "WAN_CONFIGS", {"t2v-1.3B": cfg}), patch.object(
            generate, "SIZE_CONFIGS", {"832*480": (832, 480)}
        ), patch.object(generate.wan, "WanT2V", _DummyT2VPipeline), patch.object(
            generate, "cache_video", return_value="out.mp4"
        ), patch.object(
            generate, "_init_logging", return_value=None
        ):
            generate.generate(args)
            second_args = argparse.Namespace(**vars(args))
            second_args.base_seed = 43
            second_args.save_file = "out2.mp4"
            generate.generate(second_args)

        self.assertEqual(
            _DummyT2VPipeline.init_count,
            1,
            "pipeline should be initialized once and reused",
        )
        self.assertEqual(_DummyT2VPipeline.generate_count, 2)

    def test_want2v_generate_moves_model_to_device_once(self):
        """Sampling loop should not call model.to(device) every step."""
        model = _DummyModelForGenerate()
        instance = text2video.WanT2V.__new__(text2video.WanT2V)
        instance.device = torch.device("cpu")
        instance.config = SimpleNamespace()
        instance.rank = 0
        instance.t5_cpu = True
        instance.text_encoder = lambda texts, device: [torch.zeros(1, 4)]
        instance.vae_stride = (4, 8, 8)
        instance.patch_size = (1, 2, 2)
        instance.sp_size = 1
        instance.vae = SimpleNamespace(
            model=SimpleNamespace(z_dim=16),
            decode=lambda _x: [torch.zeros(3, 1, 2, 2)],
        )
        instance.num_train_timesteps = 10
        instance.param_dtype = torch.float32
        instance.sample_neg_prompt = "neg"
        instance.model = model

        with patch.object(
            text2video, "FlowUniPCMultistepScheduler", _DummyScheduler
        ), patch.object(text2video, "tqdm", lambda x: x):
            instance.generate(
                "prompt",
                size=(16, 16),
                frame_num=1,
                sample_solver="unipc",
                sampling_steps=3,
                guide_scale=5.0,
                n_prompt="neg",
                seed=1,
                offload_model=False,
            )

        self.assertEqual(
            model.to_calls,
            1,
            "model.to(device) should happen once per generation call",
        )
        self.assertEqual(
            model.forward_calls,
            3,
            "CFG should use one forward pass per step when offload_model=False",
        )
        self.assertEqual(
            model.prepare_context_calls,
            2,
            "context projection should be prepared once for cond and uncond prompts",
        )
        self.assertTrue(
            all(call.get("context_embeds") is not None for call in model.call_kwargs),
            "model calls should use precomputed context embeddings",
        )

    def test_want2v_honors_explicit_cpu_device(self):
        """Passing device_id='cpu' should not force MPS when available."""
        cfg = SimpleNamespace(
            num_train_timesteps=10,
            param_dtype=torch.float32,
            t5_dtype=torch.float32,
            text_len=8,
            t5_checkpoint="t5.pth",
            t5_tokenizer="tokenizer",
            vae_stride=(4, 8, 8),
            patch_size=(1, 2, 2),
            vae_checkpoint="vae.pth",
            sample_neg_prompt="neg",
        )
        backbone = _DummyWanBackbone()

        with patch.object(text2video, "T5EncoderModel", return_value=SimpleNamespace(
            model=SimpleNamespace(to=lambda *_: None, cpu=lambda: None)
        )), patch.object(
            text2video, "WanVAE", return_value=SimpleNamespace(model=SimpleNamespace(z_dim=16))
        ), patch.object(
            text2video.WanModel, "from_pretrained", return_value=backbone
        ), patch.object(
            text2video.torch.backends.mps, "is_available", return_value=True
        ):
            model = text2video.WanT2V(
                config=cfg,
                checkpoint_dir=os.getcwd(),
                device_id="cpu",
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_usp=False,
                t5_cpu=False,
            )

        self.assertEqual(model.device.type, "cpu")

    def test_wani2v_uses_single_forward_for_cfg_without_offload(self):
        """I2V CFG should use one forward pass per step when offload is disabled."""
        model = _DummyModelForGenerate()
        instance = image2video.WanI2V.__new__(image2video.WanI2V)
        instance.device = torch.device("cpu")
        instance.config = SimpleNamespace()
        instance.rank = 0
        instance.use_usp = False
        instance.t5_cpu = True
        instance.text_encoder = lambda texts, device: [torch.zeros(1, 4)]
        instance.vae_stride = (4, 8, 8)
        instance.patch_size = (1, 2, 2)
        instance.sp_size = 1
        instance.vae = SimpleNamespace(
            encode=lambda videos: [
                torch.zeros(16, 21, videos[0].shape[2] // 8, videos[0].shape[3] // 8)
            ],
            decode=lambda _x: [torch.zeros(3, 1, 2, 2)],
        )
        instance.clip = SimpleNamespace(
            model=_DummyModuleWithTo(),
            visual=lambda _videos: torch.zeros(1, 257, 1280),
        )
        instance.num_train_timesteps = 10
        instance.param_dtype = torch.float32
        instance.sample_neg_prompt = "neg"
        instance.model = model

        with patch.object(
            image2video, "FlowUniPCMultistepScheduler", _DummyScheduler
        ), patch.object(image2video, "tqdm", lambda x: x):
            instance.generate(
                "prompt",
                Image.new("RGB", (64, 64)),
                max_area=4096,
                frame_num=81,
                sample_solver="unipc",
                sampling_steps=3,
                guide_scale=5.0,
                n_prompt="neg",
                seed=1,
                offload_model=False,
            )

        self.assertEqual(
            model.forward_calls,
            3,
            "I2V CFG should use one forward pass per step when offload_model=False",
        )
        self.assertEqual(
            model.prepare_context_calls,
            2,
            "I2V should prepare cond/uncond projected context once per request",
        )
        self.assertTrue(
            all(call.get("context_embeds") is not None for call in model.call_kwargs),
            "I2V model calls should use precomputed context embeddings",
        )

    def test_want2v_offload_skips_cuda_cache_ops_on_cpu(self):
        """T2V offload path should not call torch.cuda cache ops on CPU devices."""
        model = _DummyModelForGenerate()
        instance = text2video.WanT2V.__new__(text2video.WanT2V)
        instance.device = torch.device("cpu")
        instance.config = SimpleNamespace()
        instance.rank = 0
        instance.t5_cpu = True
        instance.text_encoder = lambda texts, device: [torch.zeros(1, 4)]
        instance.vae_stride = (4, 8, 8)
        instance.patch_size = (1, 2, 2)
        instance.sp_size = 1
        instance.vae = SimpleNamespace(
            model=SimpleNamespace(z_dim=16),
            decode=lambda _x: [torch.zeros(3, 1, 2, 2)],
        )
        instance.num_train_timesteps = 10
        instance.param_dtype = torch.float32
        instance.sample_neg_prompt = "neg"
        instance.model = model

        with patch.object(
            text2video, "FlowUniPCMultistepScheduler", _DummyScheduler
        ), patch.object(text2video, "tqdm", lambda x: x), patch.object(
            text2video.torch.cuda, "empty_cache"
        ) as empty_cache_mock, patch.object(
            text2video.torch.cuda, "synchronize"
        ) as synchronize_mock:
            instance.generate(
                "prompt",
                size=(16, 16),
                frame_num=1,
                sample_solver="unipc",
                sampling_steps=2,
                guide_scale=5.0,
                n_prompt="neg",
                seed=1,
                offload_model=True,
            )

        self.assertEqual(
            empty_cache_mock.call_count,
            0,
            "torch.cuda.empty_cache should not be called for CPU generation",
        )
        self.assertEqual(
            synchronize_mock.call_count,
            0,
            "torch.cuda.synchronize should not be called for CPU generation",
        )

    def test_wani2v_offload_skips_cuda_cache_ops_on_cpu(self):
        """I2V offload path should not call torch.cuda cache ops on CPU devices."""
        model = _DummyModelForGenerate()
        instance = image2video.WanI2V.__new__(image2video.WanI2V)
        instance.device = torch.device("cpu")
        instance.config = SimpleNamespace()
        instance.rank = 0
        instance.use_usp = False
        instance.t5_cpu = True
        instance.text_encoder = lambda texts, device: [torch.zeros(1, 4)]
        instance.vae_stride = (4, 8, 8)
        instance.patch_size = (1, 2, 2)
        instance.sp_size = 1
        instance.vae = SimpleNamespace(
            encode=lambda videos: [
                torch.zeros(16, 21, videos[0].shape[2] // 8, videos[0].shape[3] // 8)
            ],
            decode=lambda _x: [torch.zeros(3, 1, 2, 2)],
        )
        instance.clip = SimpleNamespace(
            model=_DummyModuleWithTo(),
            visual=lambda _videos: torch.zeros(1, 257, 1280),
        )
        instance.num_train_timesteps = 10
        instance.param_dtype = torch.float32
        instance.sample_neg_prompt = "neg"
        instance.model = model

        with patch.object(
            image2video, "FlowUniPCMultistepScheduler", _DummyScheduler
        ), patch.object(image2video, "tqdm", lambda x: x), patch.object(
            image2video.torch.cuda, "empty_cache"
        ) as empty_cache_mock, patch.object(
            image2video.torch.cuda, "synchronize"
        ) as synchronize_mock:
            instance.generate(
                "prompt",
                Image.new("RGB", (64, 64)),
                max_area=4096,
                frame_num=81,
                sample_solver="unipc",
                sampling_steps=2,
                guide_scale=5.0,
                n_prompt="neg",
                seed=1,
                offload_model=True,
            )

        self.assertEqual(
            empty_cache_mock.call_count,
            0,
            "torch.cuda.empty_cache should not be called for CPU generation",
        )
        self.assertEqual(
            synchronize_mock.call_count,
            0,
            "torch.cuda.synchronize should not be called for CPU generation",
        )

    def test_vae_encode_concatenates_chunks_once(self):
        """VAE encode should concatenate temporal chunks once at the end."""
        instance = vae_module.WanVAE_.__new__(vae_module.WanVAE_)
        instance.z_dim = 1

        call_index = {"value": 0}

        def clear_cache():
            instance._enc_feat_map = []

        def encoder(x, feat_cache=None, feat_idx=None):
            idx = call_index["value"] + 1
            call_index["value"] += 1
            return torch.full((1, 1, x.shape[2], 1, 1), float(idx))

        instance.clear_cache = clear_cache
        instance.encoder = encoder
        instance.conv1 = lambda out: out.repeat(1, 2, 1, 1, 1)

        x = torch.zeros(1, 1, 9, 1, 1)
        with patch.object(vae_module.torch, "cat", wraps=torch.cat) as cat_mock:
            mu = instance.encode(x, scale=[0.0, 1.0])

        self.assertEqual(mu.shape, (1, 1, 9, 1, 1))
        self.assertEqual(
            cat_mock.call_count,
            1,
            "encode should use a single torch.cat for temporal chunk assembly",
        )

    def test_vae_decode_concatenates_chunks_once(self):
        """VAE decode should concatenate temporal chunks once at the end."""
        instance = vae_module.WanVAE_.__new__(vae_module.WanVAE_)
        instance.z_dim = 1

        def clear_cache():
            instance._feat_map = []

        def decoder(x, feat_cache=None, feat_idx=None):
            return x

        instance.clear_cache = clear_cache
        instance.conv2 = lambda z: z
        instance.decoder = decoder

        z = torch.zeros(1, 1, 4, 1, 1)
        with patch.object(vae_module.torch, "cat", wraps=torch.cat) as cat_mock:
            out = instance.decode(z, scale=[0.0, 1.0])

        self.assertEqual(out.shape, (1, 1, 4, 1, 1))
        self.assertEqual(
            cat_mock.call_count,
            1,
            "decode should use a single torch.cat for temporal chunk assembly",
        )

    def test_wanselfattention_precomputes_rope_factors_once_per_forward(self):
        """WanSelfAttention should compute rope factors once and reuse for q/k."""
        attn = model_module.WanSelfAttention(
            dim=24, num_heads=2, window_size=(-1, -1), qk_norm=False, eps=1e-6)
        x = torch.randn(1, 4, 24)
        seq_lens = torch.tensor([4], dtype=torch.long)
        grid_sizes = torch.tensor([[1, 2, 2]], dtype=torch.long)
        freqs = torch.polar(torch.ones(8, 6), torch.zeros(8, 6))

        def fake_flash_attention(q, k, v, **_kwargs):
            return q

        with patch.object(
            model_module, "flash_attention", side_effect=fake_flash_attention
        ), patch.object(
            model_module,
            "prepare_rope_factors",
            wraps=model_module.prepare_rope_factors,
        ) as prepare_mock:
            out = attn(x, seq_lens, grid_sizes, freqs)

        self.assertEqual(
            prepare_mock.call_count,
            1,
            "rope factors should be prepared once per attention forward",
        )
        self.assertEqual(out.shape, (1, 4, 24))

    def test_wanmodel_reuses_rope_factors_across_blocks(self):
        """WanModel forward should prepare rope factors once for all blocks."""
        model = model_module.WanModel(
            model_type="t2v",
            patch_size=(1, 1, 1),
            text_len=4,
            in_dim=2,
            dim=8,
            ffn_dim=16,
            freq_dim=8,
            text_dim=4,
            out_dim=2,
            num_heads=2,
            num_layers=2,
            window_size=(-1, -1),
            qk_norm=False,
            cross_attn_norm=False,
            eps=1e-6,
        ).eval()

        x = [torch.zeros(2, 1, 1, 1)]
        t = torch.tensor([1], dtype=torch.long)
        context = [torch.zeros(1, 4)]

        with patch.object(
            model_module,
            "prepare_rope_factors",
            wraps=model_module.prepare_rope_factors,
        ) as prepare_mock:
            out = model(x=x, t=t, context=context, seq_len=1)

        self.assertEqual(
            prepare_mock.call_count,
            1,
            "WanModel should prepare rope factors once per forward pass",
        )
        self.assertEqual(len(out), 1)

    def test_t5attention_uses_sdpa_with_unit_scale(self):
        """T5 attention should use SDPA and preserve T5's no-scale behavior."""
        attn = t5_module.T5Attention(dim=8, dim_attn=8, num_heads=2, dropout=0.0)
        x = torch.randn(1, 3, 8)
        context = torch.randn(1, 4, 8)
        mask = torch.ones(1, 4)
        pos_bias = torch.zeros(1, 2, 3, 4)

        def fake_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
            self.assertEqual(scale, 1.0)
            self.assertEqual(dropout_p, 0.0)
            self.assertFalse(is_causal)
            self.assertIsNotNone(attn_mask)
            return q

        with patch.object(
            t5_module.F,
            "scaled_dot_product_attention",
            side_effect=fake_sdpa,
        ) as sdpa_mock:
            out = attn(x, context=context, mask=mask, pos_bias=pos_bias)

        self.assertEqual(sdpa_mock.call_count, 1)
        self.assertEqual(out.shape, (1, 3, 8))


if __name__ == "__main__":
    unittest.main()
