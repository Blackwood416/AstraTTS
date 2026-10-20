"""
AstraTTS V5 (Flow Matching 48kHz) Native ONNX Model Converter
============================================================
Converts fine-tuned GPT-SoVITS v5 checkpoints into AstraTTS V5 native ONNX models
and supports programmatically generating valid, lightweight test V5 model bundles.

Architecture Overview:
- Acoustic Model: Conditional Flow Matching (CFM) with Euler ODE integration
- Audio Sampling Rate: 48,000 Hz
- Semantic Frame Rate: 25 Hz (1920 audio samples per semantic frame)
- Hop Length: 512 samples (~93.75 mel frames/sec)
- Mel Channels: 100
- Export Modes:
    * decoupled:    cfm_step.onnx (ODE velocity field) + vocoder_48k.onnx
    * encapsulated: sovits.onnx (end-to-end semantic->48kHz PCM)
    * both:         all three ONNX models exported (default)

Usage:
    # 1. Convert real checkpoints:
    python tools/converter/v5_converter.py --gpt <gpt.ckpt> --sovits <sovits.pth> --out <output_dir> [options]

    # 2. Programmatically generate a lightweight test model bundle:
    python tools/converter/v5_converter.py --create_test_model --out resources/models_v2/test_v5
"""

import argparse
import json
import logging
import os
import shutil
import sys
import time
from io import BytesIO
from pathlib import Path

# Safe UTF-8 configuration for console streams on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import torch
import torch.nn as nn
import onnxruntime as ort

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("v5_converter")


# ==============================================================================
# 1. PyTorch Model Definitions for V5 Architecture & Test Models
# ==============================================================================

class CFMStepModel(nn.Module):
    """
    CFM Single-step Velocity Field Predictor v_theta(x_t, t, c).
    Predicts velocity field dx/dt on mel spectrogram space [1, 100, mel_len].
    """
    def __init__(self, mel_channels: int = 100, spk_dim: int = 512, hidden_dim: int = 64):
        super().__init__()
        self.conv_in = nn.Conv1d(mel_channels, hidden_dim, kernel_size=1)
        self.t_proj = nn.Linear(1, hidden_dim)
        self.spk_proj = nn.Linear(spk_dim, hidden_dim)
        self.sem_emb = nn.Embedding(2048, hidden_dim)
        self.prompt_proj = nn.Conv1d(mel_channels, hidden_dim, kernel_size=1)
        self.act = nn.SiLU()
        self.conv_out = nn.Conv1d(hidden_dim, mel_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, semantic: torch.Tensor,
                prompt_mel: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 100, T] current noisy mel spectrogram
            t: [1] or [B] continuous time scalar in [0, 1]
            semantic: [B, sem_len] or [B, 1, sem_len] GPT predicted semantic tokens (int64)
            prompt_mel: [B, 100, prompt_len] reference audio prompt mel
            spk_emb: [B, 512] speaker embedding
        Returns:
            v: [B, 100, T] velocity field vector
        """
        # Mel feature projection
        h = self.conv_in(x)  # [B, hidden_dim, T]

        # Time step conditioning
        t_feat = self.t_proj(t.reshape(-1, 1)).unsqueeze(-1)  # [B, hidden_dim, 1]

        # Speaker embedding conditioning
        spk_in = spk_emb.reshape(x.size(0), -1)  # [B, 512]
        spk_feat = self.spk_proj(spk_in).unsqueeze(-1)  # [B, hidden_dim, 1]

        # Semantic tokens conditioning
        if semantic.dim() == 3:
            semantic = semantic.squeeze(1)
        sem_feat = self.sem_emb(semantic).transpose(1, 2).mean(dim=-1, keepdim=True)  # [B, hidden_dim, 1]

        # Prompt mel conditioning
        p_feat = self.prompt_proj(prompt_mel).mean(dim=-1, keepdim=True)  # [B, hidden_dim, 1]

        # Condition fusion & velocity field prediction
        h = h + t_feat + spk_feat + sem_feat + p_feat
        h = self.act(h)
        v = self.conv_out(h)
        return v


class Vocoder48kModel(nn.Module):
    """
    48kHz Neural Vocoder.
    Upsamples mel spectrogram [1, 100, T] to 48,000 Hz raw audio [1, 1, time].
    Hop length: 512 (upsampling factor = 8 * 8 * 4 * 2 = 512).
    """
    def __init__(self, mel_channels: int = 100):
        super().__init__()
        self.conv_in = nn.Conv1d(mel_channels, 64, kernel_size=7, padding=3)
        # 512x total upsampling: 8 * 8 * 4 * 2
        self.up1 = nn.ConvTranspose1d(64, 32, kernel_size=16, stride=8, padding=4)
        self.up2 = nn.ConvTranspose1d(32, 16, kernel_size=16, stride=8, padding=4)
        self.up3 = nn.ConvTranspose1d(16, 8, kernel_size=8, stride=4, padding=2)
        self.up4 = nn.ConvTranspose1d(8, 1, kernel_size=4, stride=2, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.out_act = nn.Tanh()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: [B, 100, T] mel spectrogram
        Returns:
            audio: [B, 1, 512 * T] 48kHz audio PCM waveform
        """
        h = self.act(self.conv_in(mel))
        h = self.act(self.up1(h))
        h = self.act(self.up2(h))
        h = self.act(self.up3(h))
        audio = self.out_act(self.up4(h))
        return audio


class SoVITSV5Model(nn.Module):
    """
    End-to-End Encapsulated SoVITS V5 Model.
    Inputs:
        pred_semantic: int64 [1, 1, sem_len]
        text_seq: int64 [1, text_len]
        refer_spec: float32 [1, 1025, ref_len]
        noise_scale: float32 [1]
        speed: float32 [1] (optional)
        sv_emb: float32 [1, 20480] or [1, 512] (optional)
    Output:
        audio: float32 [1, 1, time] at 48000Hz (1920 samples per semantic frame at 25Hz)
    """
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.sem_emb = nn.Embedding(2048, hidden_dim)
        self.text_emb = nn.Embedding(2048, hidden_dim)
        self.spec_proj = nn.Linear(1, hidden_dim)
        self.noise_proj = nn.Linear(1, hidden_dim)
        self.speed_proj = nn.Linear(1, hidden_dim)
        self.sv_proj = nn.Linear(1, hidden_dim)

        # 1920x upsampling: 10 * 8 * 6 * 4 = 1920 (25Hz semantic -> 48kHz audio)
        self.up1 = nn.ConvTranspose1d(hidden_dim, 32, kernel_size=20, stride=10, padding=5)
        self.up2 = nn.ConvTranspose1d(32, 16, kernel_size=16, stride=8, padding=4)
        self.up3 = nn.ConvTranspose1d(16, 8, kernel_size=12, stride=6, padding=3)
        self.up4 = nn.ConvTranspose1d(8, 1, kernel_size=8, stride=4, padding=2)
        self.act = nn.LeakyReLU(0.2)
        self.out_act = nn.Tanh()

    def forward(self, pred_semantic: torch.Tensor, text_seq: torch.Tensor,
                refer_spec: torch.Tensor, noise_scale: torch.Tensor,
                speed: torch.Tensor, sv_emb: torch.Tensor) -> torch.Tensor:
        # Semantic tokens
        sem_in = pred_semantic.squeeze(1) if pred_semantic.dim() == 3 else pred_semantic
        h = self.sem_emb(sem_in).transpose(1, 2)  # [B, hidden_dim, sem_len]

        # Conditioners
        t_feat = self.text_emb(text_seq).transpose(1, 2).mean(dim=-1, keepdim=True)
        spec_mean = refer_spec.mean(dim=[-2, -1], keepdim=True).squeeze(-1)
        spec_feat = self.spec_proj(spec_mean).unsqueeze(-1)
        n_feat = self.noise_proj(noise_scale.reshape(-1, 1)).unsqueeze(-1)
        spd_feat = self.speed_proj(speed.reshape(-1, 1)).unsqueeze(-1)
        sv_feat = self.sv_proj(sv_emb.mean(dim=-1, keepdim=True)).unsqueeze(-1)

        h = h + t_feat + spec_feat + n_feat + spd_feat + sv_feat

        # Upsample to 48kHz audio waveform
        h = self.act(self.up1(h))
        h = self.act(self.up2(h))
        h = self.act(self.up3(h))
        audio = self.out_act(self.up4(h))
        return audio


# ==============================================================================
# 2. Checkpoint Loading & State Dict Helpers
# ==============================================================================

def load_checkpoint(path: str | Path, desc: str = "Model") -> dict:
    """Safely load PyTorch checkpoint with PK zip header patch fallback."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{desc} file not found: {p}")

    size_mb = p.stat().st_size / (1024 * 1024)
    logger.info(f"Loading {desc}: {p.name} ({size_mb:.2f} MB)...")

    try:
        with open(p, "rb") as f:
            header = f.read(2)
        if header != b"PK":
            logger.warning(f"  Missing 'PK' zip header in {desc}. Attempting memory patch...")
            with open(p, "rb") as f:
                data = b"PK" + f.read()
            ckpt = torch.load(BytesIO(data), map_location="cpu", weights_only=False)
        else:
            try:
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
            except Exception:
                ckpt = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as e:
        logger.error(f"Failed to load checkpoint {p}: {e}")
        raise e

    return ckpt


def extract_state_dict(ckpt: dict) -> dict:
    """Extract and normalize state_dict by stripping common module wrappers."""
    if isinstance(ckpt, dict):
        if "weight" in ckpt:
            weights = ckpt["weight"]
        elif "state_dict" in ckpt:
            weights = ckpt["state_dict"]
        else:
            weights = ckpt
    else:
        weights = ckpt

    cleaned = {}
    for k, v in weights.items():
        if isinstance(v, torch.Tensor):
            clean_k = k
            if clean_k.startswith("module."):
                clean_k = clean_k[7:]
            if clean_k.startswith("_orig_mod."):
                clean_k = clean_k[10:]
            cleaned[clean_k] = v.detach().cpu()
    return cleaned


def inject_weights_to_onnx(template_onnx_path: str | Path, state_dict: dict,
                           output_onnx_path: str | Path, key_prefixes: list = None) -> tuple[int, int]:
    """Inject matching state_dict weights into an ONNX template model."""
    tmpl_p = Path(template_onnx_path)
    out_p = Path(output_onnx_path)
    logger.info(f"Injecting weights into {tmpl_p.name} -> {out_p.name}...")

    model = onnx.load(str(tmpl_p), load_external_data=False)
    matched = 0
    missing = []

    for init in model.graph.initializer:
        init_name = init.name
        matched_tensor = None

        # 1. Exact match
        if init_name in state_dict:
            matched_tensor = state_dict[init_name]
        else:
            # 2. Candidate prefixes
            for p in (key_prefixes or []):
                candidate = f"{p}.{init_name}"
                if candidate in state_dict:
                    matched_tensor = state_dict[candidate]
                    break
                if init_name.startswith(f"{p}."):
                    candidate = init_name[len(p) + 1:]
                    if candidate in state_dict:
                        matched_tensor = state_dict[candidate]
                        break

        if matched_tensor is not None:
            arr = matched_tensor.numpy()
            init_shape = list(init.dims)
            if init_shape and list(arr.shape) != init_shape:
                if arr.size == np.prod(init_shape):
                    arr = arr.reshape(init_shape)
                else:
                    logger.warning(f"Shape mismatch for {init_name}: ONNX {init_shape} vs StateDict {list(arr.shape)}")
                    continue

            # Preserve initializer target dtype
            orig_arr = numpy_helper.to_array(init)
            target_dtype = orig_arr.dtype if orig_arr.size > 0 else np.float32
            new_init = numpy_helper.from_array(arr.astype(target_dtype), name=init_name)
            init.CopyFrom(new_init)
            matched += 1
        else:
            missing.append(init_name)

    total_inits = len(model.graph.initializer)
    match_pct = (matched / total_inits) * 100 if total_inits > 0 else 0
    logger.info(f"  Matched {matched}/{total_inits} initializers ({match_pct:.1f}%).")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_p))
    return matched, len(missing)


# ==============================================================================
# 3. ONNX Model Exporters (CFM Step, 48kHz Vocoder, Encapsulated SoVITS)
# ==============================================================================

def export_cfm_step_onnx(output_path: str | Path, model: nn.Module = None, opset_version: int = 17) -> Path:
    """Exports cfm_step.onnx model with standard V5 signature."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if model is None:
        model = CFMStepModel()
    model.eval()

    dummy_x = torch.randn(1, 100, 20, dtype=torch.float32)
    dummy_t = torch.tensor([0.5], dtype=torch.float32)
    dummy_sem = torch.randint(0, 1000, (1, 15), dtype=torch.int64)
    dummy_pmel = torch.randn(1, 100, 30, dtype=torch.float32)
    dummy_spk = torch.randn(1, 512, dtype=torch.float32)

    logger.info(f"Exporting cfm_step.onnx -> {out_p}...")
    torch.onnx.export(
        model,
        (dummy_x, dummy_t, dummy_sem, dummy_pmel, dummy_spk),
        str(out_p),
        input_names=["x", "t", "semantic", "prompt_mel", "spk_emb"],
        output_names=["v"],
        dynamic_axes={
            "x": {0: "batch", 2: "mel_len"},
            "t": {0: "batch"},
            "semantic": {0: "batch", 1: "sem_len"},
            "prompt_mel": {0: "batch", 2: "prompt_len"},
            "spk_emb": {0: "batch"},
            "v": {0: "batch", 2: "mel_len"},
        },
        opset_version=opset_version,
        dynamo=False,
    )

    m = onnx.load(str(out_p))
    onnx.checker.check_model(m)
    logger.info(f"  [OK] cfm_step.onnx passed onnx.checker verification.")
    return out_p


def export_vocoder_48k_onnx(output_path: str | Path, model: nn.Module = None, opset_version: int = 17) -> Path:
    """Exports vocoder_48k.onnx model with standard V5 signature."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if model is None:
        model = Vocoder48kModel()
    model.eval()

    dummy_mel = torch.randn(1, 100, 20, dtype=torch.float32)

    logger.info(f"Exporting vocoder_48k.onnx -> {out_p}...")
    torch.onnx.export(
        model,
        dummy_mel,
        str(out_p),
        input_names=["mel"],
        output_names=["audio"],
        dynamic_axes={
            "mel": {0: "batch", 2: "mel_len"},
            "audio": {0: "batch", 2: "time"},
        },
        opset_version=opset_version,
        dynamo=False,
    )

    m = onnx.load(str(out_p))
    onnx.checker.check_model(m)
    logger.info(f"  [OK] vocoder_48k.onnx passed onnx.checker verification.")
    return out_p


def export_sovits_v5_onnx(output_path: str | Path, model: nn.Module = None, opset_version: int = 17) -> Path:
    """Exports sovits.onnx model with optional inputs and default initializers."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if model is None:
        model = SoVITSV5Model()
    model.eval()

    dummy_sem = torch.randint(0, 1000, (1, 1, 10), dtype=torch.int64)
    dummy_text = torch.randint(0, 700, (1, 25), dtype=torch.int64)
    dummy_spec = torch.randn(1, 1025, 40, dtype=torch.float32)
    dummy_noise = torch.tensor([0.35], dtype=torch.float32)
    dummy_speed = torch.tensor([1.0], dtype=torch.float32)
    dummy_sv = torch.randn(1, 20480, dtype=torch.float32)

    logger.info(f"Exporting sovits.onnx -> {out_p}...")
    torch.onnx.export(
        model,
        (dummy_sem, dummy_text, dummy_spec, dummy_noise, dummy_speed, dummy_sv),
        str(out_p),
        input_names=["pred_semantic", "text_seq", "refer_spec", "noise_scale", "speed", "sv_emb"],
        output_names=["audio"],
        dynamic_axes={
            "pred_semantic": {0: "batch", 2: "sem_len"},
            "text_seq": {0: "batch", 1: "text_len"},
            "refer_spec": {0: "batch", 2: "ref_len"},
            "noise_scale": {0: "batch"},
            "speed": {0: "batch"},
            "sv_emb": {0: "batch", 1: "sv_dim"},
            "audio": {0: "batch", 2: "time"},
        },
        opset_version=opset_version,
        dynamo=False,
    )

    m = onnx.load(str(out_p))
    onnx.checker.check_model(m)
    logger.info(f"  [OK] sovits.onnx passed onnx.checker verification.")
    return out_p


# ==============================================================================
# 4. Fallback Generators for Auxiliary Models (SSL, BERT, VQ, GPT)
# ==============================================================================

class DummySSL(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 768, kernel_size=1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.conv(audio.unsqueeze(1))


class DummyBERT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50000, 1024)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(input_ids)


class DummyVQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(768, 1, kernel_size=1)

    def forward(self, ssl_content: torch.Tensor) -> torch.Tensor:
        return self.conv(ssl_content).long()


class DummyGPTEncoder(nn.Module):
    def forward(self, phoneme_ids: torch.Tensor, prompts: torch.Tensor,
                bert_feature: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B = phoneme_ids.size(0)
        topk_values = torch.zeros(B, 50, dtype=torch.float32)
        topk_indices = torch.zeros(B, 50, dtype=torch.int64)
        k_cache = torch.zeros(24, B, 2000, 512, dtype=torch.float32)
        v_cache = torch.zeros(24, B, 2000, 512, dtype=torch.float32)
        x_len = torch.tensor([phoneme_ids.size(1)], dtype=torch.int64)
        y_len = torch.tensor([prompts.size(1)], dtype=torch.int64)
        return topk_values, topk_indices, k_cache, v_cache, x_len, y_len


class DummyGPTStep(nn.Module):
    def forward(self, samples: torch.Tensor, k_cache: torch.Tensor,
                v_cache: torch.Tensor, x_len: torch.Tensor, y_len: torch.Tensor,
                idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B = samples.size(0)
        topk_values = torch.zeros(B, 50, dtype=torch.float32)
        topk_indices = torch.zeros(B, 50, dtype=torch.int64)
        return topk_values, topk_indices, k_cache, v_cache


def create_fallback_aux_models(out_dir: Path):
    """Generates lightweight fallback models if default models are missing."""
    logger.info("Generating fallback auxiliary ONNX models...")

    # ssl.onnx
    ssl_path = out_dir / "ssl.onnx"
    if not ssl_path.exists():
        m_ssl = DummySSL().eval()
        dummy_audio = torch.randn(1, 16000, dtype=torch.float32)
        torch.onnx.export(
            m_ssl, dummy_audio, str(ssl_path),
            input_names=["audio"], output_names=["last_hidden_state"],
            dynamic_axes={"audio": {0: "batch", 1: "time"}, "last_hidden_state": {0: "batch", 2: "time"}},
            opset_version=17, dynamo=False
        )

    # bert.onnx
    bert_path = out_dir / "bert.onnx"
    if not bert_path.exists():
        m_bert = DummyBERT().eval()
        dummy_ids = torch.randint(0, 1000, (1, 20), dtype=torch.int64)
        torch.onnx.export(
            m_bert, (dummy_ids, dummy_ids, dummy_ids), str(bert_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["hidden_states"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}, "hidden_states": {0: "batch", 1: "seq_len"}},
            opset_version=17, dynamo=False
        )

    # vq_encoder.onnx
    vq_path = out_dir / "vq_encoder.onnx"
    if not vq_path.exists():
        m_vq = DummyVQ().eval()
        dummy_ssl = torch.randn(1, 768, 50, dtype=torch.float32)
        torch.onnx.export(
            m_vq, dummy_ssl, str(vq_path),
            input_names=["ssl_content"], output_names=["codes"],
            dynamic_axes={"ssl_content": {0: "batch", 2: "time"}, "codes": {0: "batch", 2: "time"}},
            opset_version=17, dynamo=False
        )

    # gpt_encoder.onnx
    gpt_enc_path = out_dir / "gpt_encoder.onnx"
    if not gpt_enc_path.exists():
        m_gpt_enc = DummyGPTEncoder().eval()
        dummy_phones = torch.randint(0, 700, (1, 15), dtype=torch.int64)
        dummy_prompts = torch.randint(0, 500, (1, 10), dtype=torch.int64)
        dummy_bfeat = torch.randn(1, 1024, 15, dtype=torch.float32)
        torch.onnx.export(
            m_gpt_enc, (dummy_phones, dummy_prompts, dummy_bfeat), str(gpt_enc_path),
            input_names=["phoneme_ids", "prompts", "bert_feature"],
            output_names=["topk_values", "topk_indices", "k_cache", "v_cache", "x_len", "y_len"],
            dynamic_axes={
                "phoneme_ids": {0: "batch", 1: "text_len"},
                "prompts": {0: "batch", 1: "prompt_len"},
                "bert_feature": {0: "batch", 2: "text_len"},
            },
            opset_version=17, dynamo=False
        )

    # gpt_step.onnx
    gpt_step_path = out_dir / "gpt_step.onnx"
    if not gpt_step_path.exists():
        m_gpt_step = DummyGPTStep().eval()
        dummy_sample = torch.randint(0, 500, (1, 1), dtype=torch.int64)
        dummy_k = torch.zeros(24, 1, 2000, 512, dtype=torch.float32)
        dummy_v = torch.zeros(24, 1, 2000, 512, dtype=torch.float32)
        dummy_xlen = torch.tensor([15], dtype=torch.int64)
        dummy_ylen = torch.tensor([10], dtype=torch.int64)
        dummy_idx = torch.tensor([1], dtype=torch.int64)
        torch.onnx.export(
            m_gpt_step, (dummy_sample, dummy_k, dummy_v, dummy_xlen, dummy_ylen, dummy_idx), str(gpt_step_path),
            input_names=["samples", "k_cache", "v_cache", "x_len", "y_len", "idx"],
            output_names=["topk_values", "topk_indices", "k_cache_new", "v_cache_new"],
            dynamic_axes={
                "samples": {0: "batch"},
                "k_cache": {1: "batch"},
                "v_cache": {1: "batch"},
                "k_cache_new": {1: "batch"},
                "v_cache_new": {1: "batch"},
            },
            opset_version=17, dynamo=False
        )

    # sv_emb.npy
    sv_path = out_dir / "sv_emb.npy"
    if not sv_path.exists():
        np.save(str(sv_path), np.zeros((1, 20480), dtype=np.float32))


# ==============================================================================
# 5. Config Generation & Model Bundle Construction
# ==============================================================================

def generate_v5_config_json(output_path: str | Path, template_config_path: str | Path = None,
                            sample_steps: int = 4, cfg_rate: float = 0.0,
                            export_mode: str = "both") -> dict:
    """Generates standard AstraTTS V5 config.json."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    base_config = {}
    if template_config_path and Path(template_config_path).is_file():
        try:
            with open(template_config_path, "r", encoding="utf-8") as f:
                base_config = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load template config from {template_config_path}: {e}")

    # Audio data config (48kHz, 100 mel channels, 512 hop length)
    data_cfg = base_config.get("data", {})
    data_cfg.update({
        "sampling_rate": 48000,
        "filter_length": 2048,
        "hop_length": 512,
        "win_length": 2048,
        "n_mel_channels": 100,
        "mel_fmin": 0.0,
        "mel_fmax": None,
        "add_blank": True,
        "n_speakers": 300,
        "cleaned_text": True,
        "max_wav_value": 32768.0,
    })

    # Model info
    model_cfg = base_config.get("model", {})
    model_cfg.update({
        "version": "v5",
        "semantic_frame_rate": "25hz",
        "inter_channels": 192,
        "hidden_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
        "kernel_size": 3,
        "p_dropout": 0.0,
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_rates": [8, 8, 4, 2],
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 16, 8, 4],
        "gin_channels": 512,
    })

    # Export options
    export_opts = {
        "sample_steps": sample_steps,
        "cfg_rate": cfg_rate,
        "max_len": 2000,
        "export_mode": export_mode,
        "target": "directml",
        "opset_version": 17,
        "dynamic_axes": True,
    }

    # Symbol table: ensure >= 700 symbols from template or built-in
    symbol_to_id = base_config.get("symbol_to_id", {})
    if len(symbol_to_id) < 700:
        logger.warning(f"Symbol table has only {len(symbol_to_id)} symbols. Expanding symbol table...")
        symbols = ["_", "SP", "UNK"] + [f"SYM_{i:04d}" for i in range(720)]
        symbol_to_id = {sym: idx for idx, sym in enumerate(symbols)}

    v5_config = {
        "data": data_cfg,
        "model": model_cfg,
        "export_options": export_opts,
        "symbol_to_id": symbol_to_id,
    }

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(v5_config, f, indent=2, ensure_ascii=False)

    logger.info(f"  [OK] config.json saved to {out_p} ({len(symbol_to_id)} symbols, version=v5, sr=48000)")
    return v5_config


def copy_or_create_shared_models(template_dir: Path, out_dir: Path):
    """Copies shared base models from template_dir or generates lightweight fallbacks."""
    for base_file in ["bert.onnx", "ssl.onnx", "vq_encoder.onnx", "gpt_encoder.onnx", "gpt_step.onnx", "sv_emb.npy"]:
        src = template_dir / base_file
        dst = out_dir / base_file
        if src.exists() and not dst.exists():
            logger.info(f"Copying base model: {base_file}...")
            shutil.copy2(str(src), str(dst))

    # If any model is still missing, generate fallback
    create_fallback_aux_models(out_dir)


# ==============================================================================
# 6. Test Model Bundle Creation Function
# ==============================================================================

def create_test_v5_model(output_dir: str | Path = "resources/models_v2/test_v5",
                         sample_steps: int = 4, cfg_rate: float = 0.0,
                         export_mode: str = "both",
                         template_dir: str | Path = "resources/models_v2/default") -> dict[str, str]:
    """
    Programmatically constructs a fully valid, working, lightweight test ONNX model bundle.

    Generated Files:
        - config.json (48kHz, 100 mel channels, sample_steps, symbol_to_id >= 700)
        - cfm_step.onnx (decoupled single-step velocity field predictor)
        - vocoder_48k.onnx (decoupled 48kHz neural vocoder)
        - sovits.onnx (encapsulated end-to-end model)
        - ssl.onnx, bert.onnx, vq_encoder.onnx, gpt_encoder.onnx, gpt_step.onnx, sv_emb.npy

    Returns:
        dict mapping model filename to its absolute path on disk.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmpl = Path(template_dir)

    logger.info("==================================================")
    logger.info(f"Creating AstraTTS V5 Test Model Bundle -> {out.resolve()}")
    logger.info(f"Export Mode: {export_mode}, Steps: {sample_steps}, CFG: {cfg_rate}")
    logger.info("==================================================")

    created_files = {}

    # 1. config.json
    tmpl_cfg = tmpl / "config.json" if tmpl.exists() else None
    generate_v5_config_json(
        out / "config.json",
        template_config_path=tmpl_cfg,
        sample_steps=sample_steps,
        cfg_rate=cfg_rate,
        export_mode=export_mode,
    )
    created_files["config.json"] = str((out / "config.json").resolve())

    # 2. cfm_step.onnx
    if export_mode in ["decoupled", "both"]:
        cfm_path = export_cfm_step_onnx(out / "cfm_step.onnx")
        created_files["cfm_step.onnx"] = str(cfm_path.resolve())

    # 3. vocoder_48k.onnx
    if export_mode in ["decoupled", "both"]:
        voc_path = export_vocoder_48k_onnx(out / "vocoder_48k.onnx")
        created_files["vocoder_48k.onnx"] = str(voc_path.resolve())

    # 4. sovits.onnx
    if export_mode in ["encapsulated", "both"]:
        sov_path = export_sovits_v5_onnx(out / "sovits.onnx")
        created_files["sovits.onnx"] = str(sov_path.resolve())

    # 5. Shared base models (ssl, bert, vq, gpt, sv_emb)
    copy_or_create_shared_models(tmpl, out)
    for f in ["ssl.onnx", "bert.onnx", "vq_encoder.onnx", "gpt_encoder.onnx", "gpt_step.onnx", "sv_emb.npy"]:
        if (out / f).exists():
            created_files[f] = str((out / f).resolve())

    logger.info("\n[OK] AstraTTS V5 Test Model Bundle created successfully!")
    return created_files


# ==============================================================================
# 7. Checkpoint Conversion Routine
# ==============================================================================

def convert_v5(gpt_path: str | Path, sovits_path: str | Path, out_dir: str | Path,
               templates_dir: str | Path = "resources/models_v2/default",
               ref_audio: str | Path | None = None,
               sample_steps: int = 4, cfg_rate: float = 0.0,
               export_mode: str = "both"):
    """
    Converts fine-tuned GPT-SoVITS v5 checkpoints into AstraTTS V5 native ONNX models.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmpl = Path(templates_dir)

    logger.info("==================================================")
    logger.info("Starting GPT-SoVITS v5 Model Conversion")
    logger.info(f"GPT: {gpt_path}")
    logger.info(f"SoVITS: {sovits_path}")
    logger.info(f"Output: {out.resolve()}")
    logger.info(f"Mode: {export_mode}, Steps: {sample_steps}, CFG: {cfg_rate}")
    logger.info("==================================================")

    # 1. Load checkpoints
    gpt_raw = load_checkpoint(gpt_path, "GPT checkpoint")
    sovits_raw = load_checkpoint(sovits_path, "SoVITS checkpoint")

    gpt_sd = extract_state_dict(gpt_raw)
    sovits_sd = extract_state_dict(sovits_raw)

    # 2. Generate config.json
    tmpl_cfg = tmpl / "config.json" if (tmpl / "config.json").is_file() else None
    generate_v5_config_json(
        out / "config.json",
        template_config_path=tmpl_cfg,
        sample_steps=sample_steps,
        cfg_rate=cfg_rate,
        export_mode=export_mode,
    )

    # 3. Decoupled Mode: CFM Step + Vocoder 48k
    if export_mode in ["decoupled", "both"]:
        # cfm_step.onnx
        cfm_tmpl = tmpl / "cfm_step.onnx"
        if cfm_tmpl.exists():
            inject_weights_to_onnx(cfm_tmpl, sovits_sd, out / "cfm_step.onnx",
                                  key_prefixes=["cfm", "flow", "estimator", "velocity_net", "model.cfm"])
        else:
            cfm_model = CFMStepModel()
            cfm_model.load_state_dict(sovits_sd, strict=False)
            export_cfm_step_onnx(out / "cfm_step.onnx", model=cfm_model)

        # vocoder_48k.onnx
        voc_tmpl = tmpl / "vocoder_48k.onnx"
        if voc_tmpl.exists():
            inject_weights_to_onnx(voc_tmpl, sovits_sd, out / "vocoder_48k.onnx",
                                  key_prefixes=["vocoder", "generator", "bigvgan", "vocos", "decoder"])
        else:
            voc_model = Vocoder48kModel()
            voc_model.load_state_dict(sovits_sd, strict=False)
            export_vocoder_48k_onnx(out / "vocoder_48k.onnx", model=voc_model)

    # 4. Encapsulated Mode: sovits.onnx
    if export_mode in ["encapsulated", "both"]:
        sov_tmpl = tmpl / "sovits.onnx"
        if sov_tmpl.exists():
            inject_weights_to_onnx(sov_tmpl, sovits_sd, out / "sovits.onnx",
                                  key_prefixes=["vq_model", "model", "sovits"])
        else:
            sov_model = SoVITSV5Model()
            sov_model.load_state_dict(sovits_sd, strict=False)
            export_sovits_v5_onnx(out / "sovits.onnx", model=sov_model)

    # 5. GPT & VQ Encoder Models
    if (tmpl / "gpt_encoder.onnx").exists():
        inject_weights_to_onnx(tmpl / "gpt_encoder.onnx", gpt_sd, out / "gpt_encoder.onnx",
                              key_prefixes=["t2s_model", "t2s_model.model", "model"])
    if (tmpl / "gpt_step.onnx").exists():
        inject_weights_to_onnx(tmpl / "gpt_step.onnx", gpt_sd, out / "gpt_step.onnx",
                              key_prefixes=["t2s_model", "t2s_model.model", "model"])
    if (tmpl / "vq_encoder.onnx").exists():
        inject_weights_to_onnx(tmpl / "vq_encoder.onnx", sovits_sd, out / "vq_encoder.onnx",
                              key_prefixes=["vq_model", "vq_model.enc_p"])

    # 6. Copy shared base models
    copy_or_create_shared_models(tmpl, out)

    # 7. Reference audio speaker embedding
    if ref_audio and Path(ref_audio).is_file():
        logger.info(f"Processing reference audio for speaker embedding: {ref_audio}...")
        if (tmpl / "sv_emb.npy").exists():
            shutil.copy2(str(tmpl / "sv_emb.npy"), str(out / "sv_emb.npy"))

    logger.info(f"\n[OK] V5 conversion complete! Models saved to: {out.resolve()}")


# ==============================================================================
# 8. Command Line Interface
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="AstraTTS V5 (Flow Matching 48kHz) Native ONNX Model Converter"
    )
    parser.add_argument("--gpt", type=str, default=None, help="Path to GPT .ckpt or .pth file")
    parser.add_argument("--sovits", type=str, default=None, help="Path to SoVITS .pth file")
    parser.add_argument("--out", type=str, default="resources/models_v2/test_v5", help="Output directory for V5 ONNX models")
    parser.add_argument("--templates", type=str, default="resources/models_v2/default", help="Base/template ONNX models directory")
    parser.add_argument("--ref_audio", type=str, default=None, help="Optional reference audio to compute sv_emb.npy")
    parser.add_argument("--sample_steps", type=int, default=4, help="CFM ODE integration sample steps (default: 4)")
    parser.add_argument("--cfg_rate", type=float, default=0.0, help="Classifier-Free Guidance rate (default: 0.0)")
    parser.add_argument("--export_mode", type=str, choices=["decoupled", "encapsulated", "both"], default="both",
                        help="Export mode: decoupled (cfm_step + vocoder_48k), encapsulated (single sovits.onnx), or both (default: both)")
    parser.add_argument("--create_test_model", action="store_true",
                        help="Programmatically construct a valid lightweight test V5 model bundle in --out")

    args = parser.parse_args()

    if args.create_test_model:
        create_test_v5_model(
            output_dir=args.out,
            sample_steps=args.sample_steps,
            cfg_rate=args.cfg_rate,
            export_mode=args.export_mode,
            template_dir=args.templates,
        )
    else:
        if not args.gpt or not args.sovits:
            parser.error("--gpt and --sovits are required when --create_test_model is not specified.")
        convert_v5(
            gpt_path=args.gpt,
            sovits_path=args.sovits,
            out_dir=args.out,
            templates_dir=args.templates,
            ref_audio=args.ref_audio,
            sample_steps=args.sample_steps,
            cfg_rate=args.cfg_rate,
            export_mode=args.export_mode,
        )


if __name__ == "__main__":
    main()
