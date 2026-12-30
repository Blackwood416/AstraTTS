"""
AstraTTS V5 (GPT-SoVITS v5turbo / v5dev) Real ONNX Exporter
===========================================================
Exports the *real* upstream GPT-SoVITS v5 SoVITS architecture (``SynthesizerTrnV3``
with ``version in {"v5dev","v5turbo"}``) plus the real 48 kHz ``Generator``
vocoder into AstraTTS V2-engine ONNX graphs.

Nothing in this module fabricates weights: every exported graph is instantiated
from the upstream module classes and populated with the checkpoint state dict.
Unmatched keys abort the conversion instead of silently keeping random values.

Produced graphs (all genuinely dynamic along the time axis):

``v5_frontend.onnx``
    input  ``wav`` float32 ``[1, N]`` @ 32 kHz
    output ``refer_spec`` float32 ``[1, 1025, Tr]``  linear magnitude spectrogram
           ``refer_mel``  float32 ``[1, 100, Tm]``   log-mel mapped to [-1, 1]

``vq_encoder.onnx``
    input  ``ssl_content`` float32 ``[1, 768, T]``
    output ``codes``       int64   ``[1, 1, T/2]``

``v5_encp.onnx``
    inputs ``prompt_semantic`` int64 ``[1, 1, Tp]``, ``prompt_phones`` int64 ``[1, Pp]``,
           ``target_semantic`` int64 ``[1, 1, Tt]``, ``target_phones`` int64 ``[1, Pt]``,
           ``refer_spec`` float32 ``[1, 1025, Tr]``
    outputs ``fea_ref`` float32 ``[1, 512, 4*Tp]``, ``fea_todo`` float32 ``[1, 512, 4*Tt]``,
            ``ge`` float32 ``[1, 512, 1]``

``cfm_step.onnx``
    inputs ``x`` float32 ``[1, 100, T]``, ``prompt_x`` float32 ``[1, 100, T]``,
           ``t`` float32 ``[1]``, ``condition`` float32 ``[1, T, 512]``
    output ``velocity`` float32 ``[1, 100, T]``

``vocoder_48k.onnx``
    input  ``mel`` float32 ``[1, 100, T]``
    output ``audio`` float32 ``[1, 1, 480*T]``

The CFG (classifier-free guidance) branch of the upstream CFM is reproduced by
calling ``cfm_step`` a second time with an all-zero ``prompt_x``; upstream
``drop_audio_cond=True`` only zeroes the prompt/cond half of the conditioner.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

log = logging.getLogger("v5_export")

V5_VERSIONS = {"v5dev", "v5turbo"}

# 导出精度策略：
#   ``fp32``          原始 fp32 权重（体积最大，CPU/DML 均可用）
#   ``fp16-weights``  权重以 fp16 存储 + 插 Cast 节点回到 fp32 计算（默认）
#                     → 文件约减半，图内算子和精度完全不变；OR T 加载时会常量折叠 Cast，
#                       因此需要 GraphOptimizationLevel >= 1（引擎侧已加校验告警）
PRECISION_CHOICES = ("fp32", "fp16-weights")
DEFAULT_PRECISION = "fp16-weights"
# 不参与 fp16 权重压缩的子图：
#   vocoder_48k      参数在 checkpoint 里本来就是 fp32，降精度会引入 1e-2 量级波形误差
#   v5_frontend      只有 0.3 MB，里面是 STFT 窗与 mel 滤波器组，不值得动
FP16_WEIGHT_SKIP = {"vocoder_48k.onnx", "v5_frontend.onnx"}
# FP16 安全转换阈值：
#   FP16_MAX_VALUE      超过 65504 的值在 fp16 中会饱和或溢出成 inf
#   FP16_MIN_SUBNORMAL  低于 5.96e-8 的非零值在 fp16 中会下溢或被清零
#   FP16_MIN_ELEMENTS   元素数小于该阈值的小常量（如 eps/缩放标量）保留 fp32
FP16_MAX_VALUE = float(np.finfo(np.float16).max)
FP16_MIN_SUBNORMAL = 5.96e-8
FP16_MIN_ELEMENTS = 16

# Upstream V5 constants (module/models_v5.py).
V5_TEMPERATURE = 0.875
V5_REFERENCE_FRAMES = 500
V5_ROLLING_TAIL_FRAMES = 32
V5_MAX_TARGET_CHUNK_FRAMES = 640
V5_TOTAL_CHUNK_FRAMES = 1000
SPEC_MIN = -12.0
SPEC_MAX = 2.0
SEMANTIC_FRAMES_PER_TOKEN = 4
VOCODER_UPSAMPLE = 480
REF_SR = 32000
OUT_SR = 48000


# ---------------------------------------------------------------------------
# upstream checkout plumbing
# ---------------------------------------------------------------------------
def find_upstream(explicit: str | None = None, *, strict: bool = False) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("GPT_SOVITS_UPSTREAM"):
        candidates.append(Path(os.environ["GPT_SOVITS_UPSTREAM"]))
    if not strict:
        for env_name in ("TEMP", "TMP", "TMPDIR"):
            base = os.environ.get(env_name)
            if base:
                candidates.append(Path(base) / "GPT-SoVITS-upstream")
        candidates.append(Path.cwd() / "GPT-SoVITS-upstream")

    for cand in candidates:
        if (cand / "GPT_SoVITS" / "module" / "models.py").is_file():
            return cand.resolve()
    if strict:
        raise FileNotFoundError(
            "找不到 GPT-SoVITS 上游 checkout（严格模式已禁用临时目录与当前目录自动探测）。"
            "请用 --upstream 指定，或设置 GPT_SOVITS_UPSTREAM 环境变量。"
        )
    raise FileNotFoundError(
        "找不到 GPT-SoVITS 上游 checkout。请用 --upstream 指定，或设置 GPT_SOVITS_UPSTREAM 环境变量。"
    )


def bootstrap_upstream(explicit: str | None = None, *, strict: bool = False) -> Path:
    repo = find_upstream(explicit, strict=strict)
    for p in (str(repo / "GPT_SoVITS"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo


def _import_upstream():
    import torch
    from module.models import Generator, SynthesizerTrnV3

    return {
        "torch": torch,
        "SynthesizerTrnV3": SynthesizerTrnV3,
        "Generator": Generator,
    }


# ---------------------------------------------------------------------------
# checkpoint loading / version detection
# ---------------------------------------------------------------------------
_STATE_DICT_KEY_PREFIXES = ("module.", "_orig_mod.")


def _strip_state_dict_key_prefixes(key: str) -> str:
    clean_k = key
    while True:
        for prefix in _STATE_DICT_KEY_PREFIXES:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]
                break
        else:
            return clean_k


def _normalize_sovits_state_dict(ckpt: object) -> dict:
    if isinstance(ckpt, dict):
        if "weight" in ckpt and isinstance(ckpt["weight"], dict):
            weights = ckpt["weight"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            weights = ckpt["state_dict"]
        else:
            weights = ckpt
    else:
        weights = ckpt

    if not isinstance(weights, dict):
        return {}

    cleaned: dict = {}
    for k, v in weights.items():
        clean_k = _strip_state_dict_key_prefixes(k) if isinstance(k, str) else k
        cleaned[clean_k] = v
    return cleaned


def _normalize_sovits_checkpoint(ckpt: object) -> dict:
    if isinstance(ckpt, dict):
        if "weight" in ckpt and isinstance(ckpt["weight"], dict):
            normalized = dict(ckpt)
            normalized["weight"] = _normalize_sovits_state_dict(ckpt)
            normalized.setdefault("config", {})
            return normalized
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            normalized = {k: v for k, v in ckpt.items() if k != "state_dict"}
            normalized["weight"] = _normalize_sovits_state_dict(ckpt)
            normalized.setdefault("config", {})
            return normalized
    return {"weight": _normalize_sovits_state_dict(ckpt), "config": {}}


def load_checkpoint(path: str, *, allow_unsafe_pickle: bool = False):
    from _safe_torch_load import safe_torch_load

    if not os.path.isfile(path):
        raise FileNotFoundError(f"SoVITS checkpoint 不存在: {path}")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    log.info("加载 SoVITS checkpoint: %s (%.1f MB)", os.path.basename(path), size_mb)
    ckpt = safe_torch_load(
        path,
        map_location="cpu",
        allow_unsafe_pickle=allow_unsafe_pickle,
        patch_pk_header=True,
        logger_obj=log,
        desc="SoVITS checkpoint",
    )
    return _normalize_sovits_checkpoint(ckpt)


class UnsupportedCheckpointVersionError(ValueError):
    """Raised when a checkpoint belongs to an explicitly unsupported model family (e.g. v3/v4)."""


def detect_version(ckpt: dict, explicit: str | None = None) -> str:
    """Decide v5turbo / v5dev from the checkpoint, refusing to guess silently."""
    sd = _normalize_sovits_state_dict(ckpt)
    proj_out = sd.get("cfm.estimator.proj_out.weight")
    has_v5_dit = (
        proj_out is not None
        and hasattr(proj_out, "shape")
        and tuple(proj_out.shape) == (100, 1024)
    )
    ssl_proj = sd.get("ssl_proj.weight")
    has_v5_ssl = (
        ssl_proj is not None
        and hasattr(ssl_proj, "shape")
        and tuple(ssl_proj.shape) == (768, 768, 2)
    )
    # v3/v4 share the same DiT backbone + CFM head, but they enable the step embedding
    # (``use_step_embedding=True``), which adds ``cfm.estimator.d_embed.*`` parameters.
    # v5 sets ``use_step_embedding=False`` so those keys are absent.
    is_v3v4 = any(isinstance(k, str) and k.startswith("cfm.estimator.d_embed.") for k in sd)
    declared = (ckpt.get("config") or {}).get("model", {}).get("version") if isinstance(ckpt, dict) else None

    if is_v3v4:
        raise UnsupportedCheckpointVersionError(
            "checkpoint 是 v3/v4 系列（含 cfm.estimator.d_embed.* step-embedding 参数），"
            "不是 v5。v5 使用 use_step_embedding=False 的 CFMV5；请使用对应的 v3/v4 转换流程。"
        )

    if explicit:
        if explicit not in V5_VERSIONS:
            raise ValueError(f"--model_version 必须是 {sorted(V5_VERSIONS)} 之一，收到 {explicit!r}")
        if not (has_v5_dit and has_v5_ssl):
            raise ValueError(
                f"显式指定 {explicit} 但 checkpoint 缺少 v5 结构特征 "
                f"(cfm.estimator.proj_out=[100,1024]={has_v5_dit}, "
                f"ssl_proj=[768,768,2]={has_v5_ssl})"
            )
        return explicit

    if not (has_v5_dit and has_v5_ssl):
        raise ValueError(
            "checkpoint 不是 v5 SoVITS（缺少 cfm.estimator.proj_out[100,1024] 或 "
            "ssl_proj[768,768,2]）。请用 v2 模板注入流程，或用 --model_version 显式声明。"
        )
    if declared in V5_VERSIONS:
        return declared
    # v5 checkpoint configs omit model.version; turbo and dev share the architecture.
    log.warning(
        "checkpoint 未声明 model.version，且脚本无法区分 v5turbo / v5dev；"
        "已按 v5turbo 处理（4 步 / CFG 0.0）。如需 v5dev 请显式传 --model_version v5dev。"
    )
    return "v5turbo"


def build_vits(ckpt: dict, version: str):
    """Instantiate the real upstream SynthesizerTrnV3 and load the weights strictly."""
    up = _import_upstream()
    torch = up["torch"]

    hps = ckpt.get("config") or {}
    for key in ("data", "model", "train"):
        if key not in hps:
            raise ValueError(f"checkpoint 缺少 config.{key}，无法重建模型结构")

    model_kwargs = dict(hps["model"])
    model_kwargs.pop("version", None)
    model_kwargs["version"] = version
    model_kwargs["semantic_frame_rate"] = model_kwargs.get("semantic_frame_rate") or "25hz"
    model_kwargs["freeze_quantizer"] = True

    vits = up["SynthesizerTrnV3"](
        hps["data"]["filter_length"] // 2 + 1,
        hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"],
        **model_kwargs,
    )

    sd = _normalize_sovits_state_dict(ckpt)
    missing, unexpected = vits.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "v5 权重与上游模块结构不匹配，拒绝导出 "
            f"(missing={len(missing)}, unexpected={len(unexpected)})\n"
            f"  missing[:10]={list(missing)[:10]}\n"
            f"  unexpected[:10]={list(unexpected)[:10]}"
        )
    vits.eval()
    for p in vits.parameters():
        p.requires_grad_(False)
    return vits, hps


def build_vocoder(vocoder_path: str, *, allow_unsafe_pickle: bool = False):
    """Real 48 kHz Generator: remove_weight_norm() first, then load the flat state dict."""
    from _safe_torch_load import safe_torch_load

    up = _import_upstream()

    if not os.path.isfile(vocoder_path):
        raise FileNotFoundError(f"vocoder checkpoint 不存在: {vocoder_path}")
    log.info("加载 vocoder: %s", os.path.basename(vocoder_path))
    sd = safe_torch_load(
        vocoder_path,
        map_location="cpu",
        allow_unsafe_pickle=allow_unsafe_pickle,
        patch_pk_header=False,
        logger_obj=log,
        desc="vocoder checkpoint",
    )
    if isinstance(sd, dict) and "weight" in sd and isinstance(sd["weight"], dict):
        sd = sd["weight"]

    gen = up["Generator"](
        initial_channel=100,
        resblock="1",
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 6, 2, 2, 2],
        upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4],
        gin_channels=0,
        is_bias=True,
    )
    gen.remove_weight_norm()
    gen.load_state_dict(sd)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


# ---------------------------------------------------------------------------
# ONNX-facing wrappers
# ---------------------------------------------------------------------------
def _make_wrappers():
    up = _import_upstream()
    torch = up["torch"]
    nn = torch.nn
    F = torch.nn.functional

    def ones_1d(x):
        """All-ones mask [1,1,T] for a [1,C,T] tensor (upstream lengths always equal T)."""
        return torch.ones_like(x[:, :1, :])

    class RefFrontend(nn.Module):
        """Linear spectrogram (v2/v5 ref_enc input) + v5 log-mel normalised to [-1, 1]."""

        def __init__(self):
            super().__init__()
            self.spec_n_fft, self.spec_hop, self.spec_win = 2048, 640, 2048
            self.mel_n_fft, self.mel_hop, self.mel_win = 1280, 320, 1280
            self.n_mels, self.sr = 100, REF_SR
            self.spec_min, self.spec_max = SPEC_MIN, SPEC_MAX
            self.register_buffer("win_spec", torch.hann_window(self.spec_win), persistent=False)
            self.register_buffer("win_mel", torch.hann_window(self.mel_win), persistent=False)
            from librosa.filters import mel as librosa_mel_fn

            mel = librosa_mel_fn(
                sr=self.sr, n_fft=self.mel_n_fft, n_mels=self.n_mels, fmin=0, fmax=None
            )
            self.register_buffer("mel_basis", torch.from_numpy(mel).float(), persistent=False)

        def _mag(self, wav, n_fft, hop, win, window):
            pad = int((n_fft - hop) / 2)
            y = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            spec = torch.stft(
                y, n_fft, hop_length=hop, win_length=win, window=window,
                center=False, pad_mode="reflect", normalized=False,
                onesided=True, return_complex=False,
            )
            return torch.sqrt(spec.pow(2).sum(-1) + 1e-8)

        def forward(self, wav):
            spec = self._mag(wav, self.spec_n_fft, self.spec_hop, self.spec_win, self.win_spec)
            mel = self._mag(wav, self.mel_n_fft, self.mel_hop, self.mel_win, self.win_mel)
            mel = torch.matmul(self.mel_basis, mel)
            mel = torch.log(torch.clamp(mel, min=1e-5))
            mel = (mel - self.spec_min) / (self.spec_max - self.spec_min) * 2 - 1
            return spec, mel

    class VqEncoder(nn.Module):
        """ssl_proj + RVQ encode (v5 weights), matching the existing vq_encoder contract."""

        def __init__(self, vits):
            super().__init__()
            self.ssl_proj = vits.ssl_proj
            self.quantizer = vits.quantizer

        def forward(self, ssl_content):
            ssl = self.ssl_proj(ssl_content)
            codes = self.quantizer(ssl)[1]
            return codes.transpose(0, 1)

    class EncpEncoder(nn.Module):
        """Real decode_encp() for reference and target, speed folded to 1.0."""

        def __init__(self, vits):
            super().__init__()
            self.ref_enc = vits.ref_enc
            self.quantizer = vits.quantizer
            self.enc_p = vits.enc_p
            self.bridge = vits.bridge
            self.wns1 = vits.wns1
            self.semantic_frame_rate = vits.semantic_frame_rate
            self.interp_scale = 2

        def _decode_encp(self, codes, text, ge):
            quantized = self.quantizer.decode(codes)
            if self.semantic_frame_rate == "25hz":
                quantized = F.interpolate(quantized, scale_factor=2, mode="nearest")
            m = self.enc_p
            y_mask = ones_1d(quantized)
            y = m.ssl_proj(quantized) * y_mask
            y = m.encoder_ssl(y, y_mask)
            text_mask = torch.ones_like(text[:, :1]).float().unsqueeze(1)
            text_mask = text_mask.expand(-1, 1, text.shape[1])
            t = m.text_embedding(text).transpose(1, 2)
            t = m.encoder_text(t * text_mask, text_mask)
            y = m.mrte(y, y_mask, t, text_mask, ge)
            y = m.encoder2(y, y_mask)
            fea = self.bridge(y)
            fea = F.interpolate(fea, scale_factor=self.interp_scale, mode="nearest")
            # y_lengths1 = codes * 4 + 1 >= fea length, so the wns1 mask is all ones.
            fea_mask = ones_1d(fea)
            fea = self.wns1.pre(fea) * fea_mask
            fea = self.wns1.enc(fea, fea_mask, g=ge)
            fea = self.wns1.proj(fea) * fea_mask
            return fea

        def forward(self, prompt_semantic, prompt_phones, target_semantic, target_phones, refer_spec):
            refer_mask = ones_1d(refer_spec)
            ge = self.ref_enc(refer_spec[:, :704] * refer_mask, refer_mask)
            fea_ref = self._decode_encp(prompt_semantic, prompt_phones, ge)
            fea_todo = self._decode_encp(target_semantic, target_phones, ge)
            return fea_ref, fea_todo, ge

    class CfmCond(nn.Module):
        """条件预计算（对应上游 ``DiT.prepare_static_cache``）。

        ``text_embed`` 里的 ConvNeXtV2 含 GRN（全局响应归一化，跨帧聚合），
        所以它必须用**真实长度**算一次，而不能随后面的 padding 一起拉伸；
        算出的 ``static`` 是逐帧张量，填充帧填 0 再 mask 掉就是精确的。
        """

        def __init__(self, dit):
            super().__init__()
            self.dit = dit

        def forward(self, prompt_x, condition):
            # prompt_x: [1, 100, T]；condition: [1, T, 512]
            dit = self.dit
            cond = prompt_x.transpose(2, 1)          # [1, T, 100]
            seq_len = cond.shape[1]
            text_embed = dit.text_embed(condition, seq_len, drop_text=False)
            proj = dit.input_embed.proj
            w = proj.weight[:, cond.shape[-1]:]
            static = torch.nn.functional.linear(
                torch.cat((cond, text_embed), dim=-1), w, proj.bias)
            negative = torch.nn.functional.linear(
                torch.cat((torch.zeros_like(cond), text_embed), dim=-1), w, proj.bias)
            return static, negative

    def _conv_pos_masked(conv_seq, x, mask):
        """掩码版 ConvPositionEmbedding：**两层 conv 之间也要清零**。

        上游原版只屏蔽输入与输出；但第一层 Conv1d 带 bias，填充区在中间层会变成
        非零，第二层 conv 会把它卷进真实帧的尾部（实测最后 ~15 帧全错，velocity rel 7e-2）。
        中间加一次逐位掩码后，分桶 padding 与不填充的差异降到 3e-7（浮点级）。
        """
        m = mask[..., None]
        x = x.masked_fill(~m, 0.0)
        c1, a1, c2, a2 = conv_seq[0], conv_seq[1], conv_seq[2], conv_seq[3]
        h = a1(c1(x.permute(0, 2, 1)))
        h = h.masked_fill(~m.permute(0, 2, 1), 0.0)
        h = a2(c2(h)).permute(0, 2, 1)
        return h.masked_fill(~m, 0.0)

    class CfmStep(nn.Module):
        """One Euler step of the real v5 DiT velocity field (use_step_embedding=False)."""

        def __init__(self, dit):
            super().__init__()
            self.dit = dit
            # freqs replicate x_transformers.RotaryEmbedding(use_xpos=False).forward_from_seq_len
            self.register_buffer("inv_freq", dit.rotary_embed.inv_freq.clone(), persistent=False)

        @staticmethod
        def _rotate_half(x):
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            return torch.stack((-x2, x1), dim=-1).flatten(-2)

        def _rope(self, seq_len):
            # x_transformers.RotaryEmbedding(use_xpos=False).forward_from_seq_len(seq_len)
            #   -> (freqs[1, seq_len, dim], 1.0) where the angles are duplicated pairwise.
            t = torch.arange(seq_len, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq)                    # [T, dim/2]
            freqs = torch.stack((freqs, freqs), dim=-1).flatten(-2)   # [T, dim]
            return (freqs.unsqueeze(0), 1.0)

        def forward(self, x, t, static):
            # x: [1, 100, T]；t: [1]；static: [1, T, dim]（CfmCond 产出）。
            # 与上游 static_cache 分支一致：
            #   h = F.linear(x, proj.weight[:, :mel_dim]) + static
            #   h = conv_pos_embed(h) + h
            # 注意：不要在这里加 mask —— 带 mask 的注意力路径会把 [1,heads,T,T] 的
            # 注意力矩阵送到 SDPA，实测整图慢 2.5×。定长桶需要时另导一个 masked 变体。
            dit = self.dit
            x_t = x.transpose(2, 1)          # [1, T, 100]
            seq_len = x_t.shape[1]

            emb = dit.time_embed(t)
            ie = dit.input_embed
            h = torch.nn.functional.linear(x_t, ie.proj.weight[:, :x_t.shape[-1]]) + static
            h = ie.conv_pos_embed(h) + h

            cos_sin_rope = self._rope(seq_len)

            for block in dit.transformer_blocks:
                h = block(h, emb, mask=None, rope=cos_sin_rope)

            h = dit.norm_out(h, emb)
            return dit.proj_out(h).transpose(2, 1)

    class VocoderGraph(nn.Module):
        def __init__(self, gen):
            super().__init__()
            self.gen = gen

        def forward(self, mel):
            return self.gen(mel)

    class CfmStepMasked(CfmStep):
        """带 padding mask 的单步图（定长桶专用）。

        只用 smooth 两种掩码：注意力 key-padding mask + conv_pos_embed 中间层掩码。
        注意：带 mask 的注意力会把 `[1,heads,T,T]` 送去 SDPA，CPU 上整图慢 ~2.5×，
        所以默认仍用 maskless 的 cfm_step.onnx；只有要填桶（DirectML）时才加载这张。
        """

        def forward(self, x, t, static, mask):
            dit = self.dit
            x_t = x.transpose(2, 1)
            seq_len = x_t.shape[1]
            key_mask = mask > 0.5

            emb = dit.time_embed(t)
            ie = dit.input_embed
            h = torch.nn.functional.linear(x_t, ie.proj.weight[:, :x_t.shape[-1]]) + static
            h = _conv_pos_masked(ie.conv_pos_embed.conv1d, h, key_mask) + h

            cos_sin_rope = self._rope(seq_len)
            for block in dit.transformer_blocks:
                h = block(h, emb, mask=key_mask, rope=cos_sin_rope)

            h = dit.norm_out(h, emb)
            return dit.proj_out(h).transpose(2, 1)

    return {
        "RefFrontend": RefFrontend,
        "VqEncoder": VqEncoder,
        "EncpEncoder": EncpEncoder,
        "CfmCond": CfmCond,
        "CfmStep": CfmStep,
        "CfmStepMasked": CfmStepMasked,
        "VocoderGraph": VocoderGraph,
        "torch": torch,
        "F": F,
    }


# ---------------------------------------------------------------------------
# export helpers
# ---------------------------------------------------------------------------
def _export(module, args, path, input_names, output_names, dynamic_axes, opset=17):
    import torch

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    module = module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            args,
            path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    log.info("  已导出 %s (%.1f MB)", os.path.basename(path), os.path.getsize(path) / 1048576)


def _ort_session(path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    # Disable graph optimisation so we validate *our* graph, not ORT's rewrites.
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def shrink_weights_to_fp16(path: str, min_elements: int = FP16_MIN_ELEMENTS) -> dict:
    """Store safe float32 initializers as fp16 and insert Cast(fp16)->fp32 producers.

    Every operator keeps computing in fp32 while the serialized file roughly halves.
    Initializers that would overflow (> 65504 / non-finite), underflow non-zero
    values (< 5.96e-8 or flushed to 0), or are small constants (< ``min_elements``)
    are kept in fp32 to prevent silent weight corruption.
    ORT constant-folds these Cast nodes at session init, which requires
    ``GraphOptimizationLevel >= 1``; callers must warn users on level 0.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    before = os.path.getsize(path)
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    cast_nodes = []
    initializers = []
    converted = 0
    skipped_small = 0
    skipped_overflow = 0
    skipped_underflow = 0

    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            initializers.append(init)  # int64 indices etc. must stay untouched
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elements:
            initializers.append(init)
            skipped_small += 1
            continue
        if not np.all(np.isfinite(arr)) or bool(np.any(np.abs(arr) > FP16_MAX_VALUE)):
            initializers.append(init)
            skipped_overflow += 1
            continue
        nonzero_mask = arr != 0
        if bool(np.any(nonzero_mask & (np.abs(arr) < FP16_MIN_SUBNORMAL))):
            initializers.append(init)
            skipped_underflow += 1
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            arr16 = arr.astype(np.float16)
        if not np.all(np.isfinite(arr16)):
            initializers.append(init)
            skipped_overflow += 1
            continue
        if bool(np.any(nonzero_mask & (arr16 == 0))):
            initializers.append(init)
            skipped_underflow += 1
            continue

        initializers.append(
            numpy_helper.from_array(arr16, name=init.name + "__fp16")
        )
        cast_nodes.append(
            helper.make_node(
                "Cast",
                [init.name + "__fp16"],
                [init.name],
                to=TensorProto.FLOAT,
                name="fp16w_cast_" + init.name.replace("/", "_").replace(".", "_"),
            )
        )
        converted += 1

    del graph.initializer[:]
    graph.initializer.extend(initializers)
    nodes = cast_nodes + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, path)
    after = os.path.getsize(path)
    skipped = skipped_small + skipped_overflow + skipped_underflow
    return {
        "converted": converted,
        "skipped": skipped,
        "skipped_reasons": {
            "small_constant": skipped_small,
            "overflow_or_nonfinite": skipped_overflow,
            "underflow": skipped_underflow,
        },
        "bytes_before": before,
        "bytes_after": after,
    }


def round_modules_to_fp16(*modules) -> None:
    """Round reference PyTorch weights to the same values now stored in the ONNX."""
    with_torch = _import_upstream()["torch"]
    for module in modules:
        for p in module.parameters():
            if p.dtype == with_torch.float32:
                p.data = p.data.half().float()
        for b in module.buffers():
            if b.dtype == with_torch.float32:
                b.data = b.data.half().float()


def _check(name, ref, got, tol=2e-3, subgraph=None, precision=None):
    import numpy as np

    if ref.shape != got.shape:
        target = f"{subgraph} ({name})" if subgraph else name
        raise AssertionError(f"{target}: 形状不匹配 torch{ref.shape} vs ort{got.shape}")
    denom = max(float(np.abs(ref).max()), 1e-6)
    err = float(np.abs(ref - got).max())
    rel = err / denom
    log.info("  %-14s shape=%-18s maxabs=%.3e rel=%.3e", name, str(ref.shape), err, rel)
    if not np.isfinite(rel) or rel > tol:
        target = f"{subgraph} ({name})" if subgraph else name
        msg = f"{target}: ORT 与 PyTorch 偏差过大 rel={rel:.3e} > {tol:.0e}"
        if precision == "fp16-weights":
            msg += "（fp16-weights 量化漂移超出容差，请改用 --precision fp32 重试）"
        raise AssertionError(msg)
    return rel


# ---------------------------------------------------------------------------
# custom GPT checkpoint validation, strict ONNX injection & ORT parity checks
# ---------------------------------------------------------------------------
EXPECTED_GPT_SYMBOL_COUNT = 732
GPT_KEY_PREFIXES = ("t2s_model", "t2s_model.model", "model")
GPT_LAYERS = 24
GPT_HIDDEN = 512
GPT_HEADS = 16
GPT_HEAD_DIM = 32
GPT_TOP_K = 50
GPT_PARITY_TOL = 5e-3
# INT8 dynamic per-channel quantized gpt_step.onnx (MatMulInteger + DynamicQuantizeLinear)
# compared against the FP32 PyTorch reference exhibits up to ~1.51e-1 max relative error
# across 24 layers while preserving >=0.998 cosine similarity and >=0.96 top-k index overlap.
# Pair a calibrated relative-error ceiling with cosine-similarity and top-k overlap gates so
# valid INT8 templates pass while broken injections or divergent checkpoints are rejected.
GPT_INT8_PARITY_TOL = 0.25
GPT_INT8_MIN_COSINE_SIM = 0.98
GPT_INT8_MIN_TOPK_OVERLAP = 0.70


def _load_gpt_checkpoint(path: str, *, allow_unsafe_pickle: bool = False) -> dict:
    from _safe_torch_load import safe_torch_load

    if not os.path.isfile(path):
        raise FileNotFoundError(f"GPT checkpoint file not found: {path}")

    size_mb = os.path.getsize(path) / (1024 * 1024)
    log.info("加载自定义 GPT checkpoint: %s (%.2f MB)", os.path.basename(path), size_mb)

    ckpt = safe_torch_load(
        path,
        map_location="cpu",
        allow_unsafe_pickle=allow_unsafe_pickle,
        patch_pk_header=True,
        logger_obj=log,
        desc="GPT checkpoint",
    )

    if not isinstance(ckpt, dict):
        raise ValueError(f"GPT checkpoint 格式无效（期望 dict，收到 {type(ckpt).__name__}）: {path}")
    return ckpt


def _extract_gpt_state_dict(ckpt: dict) -> dict:
    import torch

    if "weight" in ckpt and isinstance(ckpt["weight"], dict):
        weights = ckpt["weight"]
    elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        weights = ckpt["state_dict"]
    else:
        weights = ckpt

    if not isinstance(weights, dict):
        raise ValueError(f"GPT checkpoint 权重字典格式无效（{type(weights).__name__}）")

    cleaned = {}
    for k, v in weights.items():
        if isinstance(v, torch.Tensor):
            clean_k = _strip_state_dict_key_prefixes(k) if isinstance(k, str) else k
            cleaned[clean_k] = v.detach().cpu()

    if not cleaned:
        raise ValueError("GPT checkpoint 中未找到任何有效的张量权重（state_dict 为空）")
    return cleaned


def _extract_symbol_to_id(obj: object) -> dict | None:
    if not isinstance(obj, dict):
        return None
    sym = obj.get("symbol_to_id")
    if isinstance(sym, dict):
        return sym
    cfg = obj.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("symbol_to_id"), dict):
        return cfg["symbol_to_id"]
    return None


def _validate_gpt_symbols_against_ref(gpt_symbols: dict, ref_symbols: dict | None, ref_label: str) -> None:
    if len(gpt_symbols) != EXPECTED_GPT_SYMBOL_COUNT:
        raise ValueError(
            f"GPT checkpoint 的 symbol_to_id 条目数不兼容：期望 {EXPECTED_GPT_SYMBOL_COUNT}，"
            f"实际 {len(gpt_symbols)}（V5 要求与 732 条符号表一致）"
        )
    if ref_symbols is None:
        return
    if len(ref_symbols) != EXPECTED_GPT_SYMBOL_COUNT:
        raise ValueError(
            f"{ref_label} 的 symbol_to_id 条目数异常：期望 {EXPECTED_GPT_SYMBOL_COUNT}，"
            f"实际 {len(ref_symbols)}"
        )
    if gpt_symbols != ref_symbols:
        missing_keys = sorted(set(ref_symbols) - set(gpt_symbols))[:5]
        extra_keys = sorted(set(gpt_symbols) - set(ref_symbols))[:5]
        mismatched = [
            k for k in ref_symbols
            if k in gpt_symbols and gpt_symbols[k] != ref_symbols[k]
        ][:5]
        raise ValueError(
            f"GPT checkpoint 的 symbol_to_id 与 {ref_label} 不一致"
            f"（缺失={missing_keys}，多余={extra_keys}，ID不同={mismatched}）"
        )


def _validate_gpt_symbols(gpt_raw: dict, sovits_ckpt: dict | None, templates: Path) -> dict | None:
    gpt_symbols = _extract_symbol_to_id(gpt_raw)
    if gpt_symbols is None:
        return None

    _validate_gpt_symbols_against_ref(gpt_symbols, None, "V5 732-entry table")

    tmpl_cfg_path = templates / "config.json"
    if tmpl_cfg_path.is_file():
        with open(tmpl_cfg_path, "r", encoding="utf-8") as fh:
            tmpl_cfg = json.load(fh)
        tmpl_symbols = _extract_symbol_to_id(tmpl_cfg)
        if tmpl_symbols is not None:
            _validate_gpt_symbols_against_ref(gpt_symbols, tmpl_symbols, str(tmpl_cfg_path))

    sovits_symbols = _extract_symbol_to_id(sovits_ckpt)
    if sovits_symbols is not None:
        _validate_gpt_symbols_against_ref(gpt_symbols, sovits_symbols, "SoVITS checkpoint")

    return gpt_symbols


def prepare_custom_gpt(
    gpt_path: str,
    templates_dir: str | None,
    sovits_ckpt: dict | None = None,
    *,
    allow_unsafe_pickle: bool = False,
) -> dict:
    """Validate custom GPT checkpoint and inject weights into template graphs in memory."""
    from _onnx_weight_injector import inject_weights_into_model

    if not templates_dir:
        raise ValueError("使用 --gpt 注入自定义 GPT 权重时必须提供 --templates（包含 gpt_encoder.onnx / gpt_step.onnx）")

    templates = Path(templates_dir)
    if not templates.is_dir():
        raise FileNotFoundError(f"共享模型目录不存在: {templates}")

    gpt_raw = _load_gpt_checkpoint(gpt_path, allow_unsafe_pickle=allow_unsafe_pickle)
    gpt_sd = _extract_gpt_state_dict(gpt_raw)
    gpt_symbols = _validate_gpt_symbols(gpt_raw, sovits_ckpt, templates)

    enc_model, enc_stats = inject_weights_into_model(
        templates / "gpt_encoder.onnx",
        gpt_sd,
        key_prefixes=GPT_KEY_PREFIXES,
        graph_kind="gpt_encoder",
        reject_quantized=True,
    )
    log.info(
        "  自定义 GPT 注入校验 gpt_encoder.onnx: 匹配 %d/%d (100.0%%, anonymous=%d)",
        enc_stats["matched"],
        enc_stats["total"],
        enc_stats["anonymous_matched"],
    )
    step_model, step_stats = inject_weights_into_model(
        templates / "gpt_step.onnx",
        gpt_sd,
        key_prefixes=GPT_KEY_PREFIXES,
        graph_kind="gpt_step",
        reject_quantized=False,
    )
    log.info(
        "  自定义 GPT 注入校验 gpt_step.onnx: 匹配 %d/%d (100.0%%, anonymous=%d, quantized=%d)",
        step_stats["matched"],
        step_stats["total"],
        step_stats["anonymous_matched"],
        step_stats["quantized_matched"],
    )
    return {
        "gpt_path": gpt_path,
        "gpt_symbols": gpt_symbols,
        "gpt_sd": gpt_sd,
        "encoder_model": enc_model,
        "step_model": step_model,
        "encoder_stats": enc_stats,
        "step_stats": step_stats,
    }


def _gpt_sinusoidal_position_table(max_pos: int, hidden: int = GPT_HIDDEN):
    import math
    import torch

    position = torch.arange(0, max_pos, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden)
    )
    pe = torch.zeros(max_pos, hidden, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def _require_gpt_tensor(gpt_sd: dict, key: str):
    import torch
    from _onnx_weight_injector import _lookup_state_dict

    _found, val = _lookup_state_dict(gpt_sd, key, GPT_KEY_PREFIXES)
    if val is None:
        raise ValueError(f"GPT checkpoint 缺少 PyTorch 参考推理所需权重: {key!r}")
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().to(dtype=torch.float32)
    return torch.as_tensor(val, dtype=torch.float32)


def _gpt_pytorch_reference_encoder(gpt_sd: dict, phoneme_ids, prompts, bert_feature):
    """Pure PyTorch FP32 reference forward pass for gpt_encoder.onnx."""
    import math
    import torch
    import torch.nn.functional as F

    t_len = int(phoneme_ids.shape[1])
    p_len = int(prompts.shape[1])
    total_len = t_len + p_len
    pe = _gpt_sinusoidal_position_table(max(t_len, p_len, 16), GPT_HIDDEN)

    text_alpha = _require_gpt_tensor(gpt_sd, "ar_text_position.alpha")
    audio_alpha = _require_gpt_tensor(gpt_sd, "ar_audio_position.alpha")
    text_emb_w = _require_gpt_tensor(gpt_sd, "ar_text_embedding.word_embeddings.weight")
    audio_emb_w = _require_gpt_tensor(gpt_sd, "ar_audio_embedding.word_embeddings.weight")
    bert_proj_w = _require_gpt_tensor(gpt_sd, "bert_proj.weight")
    bert_proj_b = _require_gpt_tensor(gpt_sd, "bert_proj.bias")
    predict_w = _require_gpt_tensor(gpt_sd, "ar_predict_layer.weight")

    text_h = (
        F.embedding(phoneme_ids, text_emb_w)
        + F.linear(bert_feature.transpose(1, 2), bert_proj_w, bert_proj_b)
        + text_alpha * pe[:t_len].unsqueeze(0)
    )
    audio_h = (
        F.embedding(prompts, audio_emb_w)
        + audio_alpha * pe[:p_len].unsqueeze(0)
    )
    h = torch.cat([text_h, audio_h], dim=1)  # [1, L, 512]

    # Mask: text queries [0..T-1] attend to text keys [0..T-1];
    # audio queries [T..L-1] attend causally to [0..q].
    attn_mask = torch.full((total_len, total_len), float("-inf"), dtype=torch.float32)
    attn_mask[:t_len, :t_len] = 0.0
    for q_idx in range(t_len, total_len):
        attn_mask[q_idx, : q_idx + 1] = 0.0

    scale = 1.0 / math.sqrt(GPT_HEAD_DIM)
    k_layers = []
    v_layers = []

    for n in range(GPT_LAYERS):
        base = f"h.layers.{n}"
        in_proj_w = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.in_proj_weight")
        in_proj_b = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.in_proj_bias")
        out_proj_w = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.out_proj.weight")
        out_proj_b = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.out_proj.bias")
        lin1_w = _require_gpt_tensor(gpt_sd, f"{base}.linear1.weight")
        lin1_b = _require_gpt_tensor(gpt_sd, f"{base}.linear1.bias")
        lin2_w = _require_gpt_tensor(gpt_sd, f"{base}.linear2.weight")
        lin2_b = _require_gpt_tensor(gpt_sd, f"{base}.linear2.bias")
        norm1_w = _require_gpt_tensor(gpt_sd, f"{base}.norm1.weight")
        norm1_b = _require_gpt_tensor(gpt_sd, f"{base}.norm1.bias")
        norm2_w = _require_gpt_tensor(gpt_sd, f"{base}.norm2.weight")
        norm2_b = _require_gpt_tensor(gpt_sd, f"{base}.norm2.bias")

        qkv = F.linear(h, in_proj_w, in_proj_b)
        q, k, v = qkv.split(GPT_HIDDEN, dim=-1)
        k_layers.append(k)
        v_layers.append(v)

        qh = q.view(1, total_len, GPT_HEADS, GPT_HEAD_DIM).transpose(1, 2)
        kh = k.view(1, total_len, GPT_HEADS, GPT_HEAD_DIM).transpose(1, 2)
        vh = v.view(1, total_len, GPT_HEADS, GPT_HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale + attn_mask
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, vh).transpose(1, 2).contiguous().view(1, total_len, GPT_HIDDEN)

        h = F.layer_norm(h + F.linear(attn, out_proj_w, out_proj_b), (GPT_HIDDEN,), norm1_w, norm1_b, eps=1e-5)
        ff = F.linear(F.relu(F.linear(h, lin1_w, lin1_b)), lin2_w, lin2_b)
        h = F.layer_norm(h + ff, (GPT_HIDDEN,), norm2_w, norm2_b, eps=1e-5)

    logits = F.linear(h[:, -1, :], predict_w)
    topk_vals, topk_idx = torch.topk(logits, k=GPT_TOP_K, dim=-1)
    k_cache = torch.stack(k_layers, dim=0)  # [24, 1, L, 512]
    v_cache = torch.stack(v_layers, dim=0)  # [24, 1, L, 512]
    return topk_vals, topk_idx, k_cache, v_cache


def _gpt_pytorch_reference_step(gpt_sd: dict, samples, k_cache, v_cache, x_len: int, y_len: int, idx: int):
    """Pure PyTorch FP32 reference forward pass for one autoregressive gpt_step.onnx step."""
    import math
    import torch
    import torch.nn.functional as F

    pos = int(y_len) + int(idx)
    write_pos = int(x_len) + int(y_len) + int(idx)
    pe = _gpt_sinusoidal_position_table(pos + 2, GPT_HIDDEN)

    audio_alpha = _require_gpt_tensor(gpt_sd, "ar_audio_position.alpha")
    audio_emb_w = _require_gpt_tensor(gpt_sd, "ar_audio_embedding.word_embeddings.weight")
    predict_w = _require_gpt_tensor(gpt_sd, "ar_predict_layer.weight")

    h = F.embedding(samples, audio_emb_w) + audio_alpha * pe[pos : pos + 1].unsqueeze(0)  # [1, 1, 512]

    scale = 1.0 / math.sqrt(GPT_HEAD_DIM)
    k_new_layers = []
    v_new_layers = []

    for n in range(GPT_LAYERS):
        base = f"h.layers.{n}"
        in_proj_w = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.in_proj_weight")
        in_proj_b = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.in_proj_bias")
        out_proj_w = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.out_proj.weight")
        out_proj_b = _require_gpt_tensor(gpt_sd, f"{base}.self_attn.out_proj.bias")
        lin1_w = _require_gpt_tensor(gpt_sd, f"{base}.linear1.weight")
        lin1_b = _require_gpt_tensor(gpt_sd, f"{base}.linear1.bias")
        lin2_w = _require_gpt_tensor(gpt_sd, f"{base}.linear2.weight")
        lin2_b = _require_gpt_tensor(gpt_sd, f"{base}.linear2.bias")
        norm1_w = _require_gpt_tensor(gpt_sd, f"{base}.norm1.weight")
        norm1_b = _require_gpt_tensor(gpt_sd, f"{base}.norm1.bias")
        norm2_w = _require_gpt_tensor(gpt_sd, f"{base}.norm2.weight")
        norm2_b = _require_gpt_tensor(gpt_sd, f"{base}.norm2.bias")

        qkv = F.linear(h, in_proj_w, in_proj_b)
        q, k_new, v_new = qkv.split(GPT_HIDDEN, dim=-1)
        k_new_layers.append(k_new[:, 0, :])
        v_new_layers.append(v_new[:, 0, :])

        k_full = torch.cat([k_cache[n, :, :write_pos, :], k_new], dim=1)
        v_full = torch.cat([v_cache[n, :, :write_pos, :], v_new], dim=1)
        valid_len = write_pos + 1

        qh = q.view(1, 1, GPT_HEADS, GPT_HEAD_DIM).transpose(1, 2)
        kh = k_full.view(1, valid_len, GPT_HEADS, GPT_HEAD_DIM).transpose(1, 2)
        vh = v_full.view(1, valid_len, GPT_HEADS, GPT_HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, vh).transpose(1, 2).contiguous().view(1, 1, GPT_HIDDEN)

        h = F.layer_norm(h + F.linear(attn, out_proj_w, out_proj_b), (GPT_HIDDEN,), norm1_w, norm1_b, eps=1e-5)
        ff = F.linear(F.relu(F.linear(h, lin1_w, lin1_b)), lin2_w, lin2_b)
        h = F.layer_norm(h + ff, (GPT_HIDDEN,), norm2_w, norm2_b, eps=1e-5)

    logits = F.linear(h[:, 0, :], predict_w)
    topk_vals, topk_idx = torch.topk(logits, k=GPT_TOP_K, dim=-1)
    k_new_all = torch.stack(k_new_layers, dim=0)  # [24, 1, 512]
    v_new_all = torch.stack(v_new_layers, dim=0)  # [24, 1, 512]
    return topk_vals, topk_idx, k_new_all, v_new_all


def _onnx_graph_has_matmul_integer(model_path: Path | str) -> bool:
    """Return True if the ONNX graph contains at least one MatMulInteger operator."""
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    return any(node.op_type == "MatMulInteger" for node in model.graph.node)


def _check_cosine_similarity(
    name: str,
    ref,
    got,
    *,
    min_sim: float = GPT_INT8_MIN_COSINE_SIM,
    subgraph: str | None = None,
) -> float:
    import numpy as np

    if ref.shape != got.shape:
        target = f"{subgraph} ({name})" if subgraph else name
        raise AssertionError(f"{target}: 形状不匹配 torch{ref.shape} vs ort{got.shape}")
    a = np.asarray(ref, dtype=np.float64).reshape(-1)
    b = np.asarray(got, dtype=np.float64).reshape(-1)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 and norm_b == 0.0:
        sim = 1.0
    elif norm_a == 0.0 or norm_b == 0.0:
        sim = 0.0
    else:
        sim = float(np.dot(a, b) / (norm_a * norm_b))
    log.info("  %-14s shape=%-18s cosine=%.6f (min=%.3f)", name, str(ref.shape), sim, min_sim)
    if not np.isfinite(sim) or sim < min_sim:
        target = f"{subgraph} ({name})" if subgraph else name
        raise AssertionError(
            f"{target}: INT8 余弦相似度不足 cosine={sim:.6f} < {min_sim:.3f}"
        )
    return sim


def _check_topk_index_overlap(
    name: str,
    ref_idx,
    got_idx,
    *,
    min_overlap: float = GPT_INT8_MIN_TOPK_OVERLAP,
    subgraph: str | None = None,
) -> float:
    import numpy as np

    ref_flat = np.asarray(ref_idx, dtype=np.int64).reshape(-1)
    got_flat = np.asarray(got_idx, dtype=np.int64).reshape(-1)
    if ref_flat.size == 0 or ref_flat.size != got_flat.size:
        target = f"{subgraph} ({name})" if subgraph else name
        raise AssertionError(
            f"{target}: top-k 索引尺寸不匹配 torch{tuple(np.asarray(ref_idx).shape)} "
            f"vs ort{tuple(np.asarray(got_idx).shape)}"
        )
    ref_set = set(ref_flat.tolist())
    got_set = set(got_flat.tolist())
    overlap = len(ref_set & got_set) / float(len(ref_set))
    log.info(
        "  %-14s k=%-18d topk_overlap=%.4f (min=%.3f)",
        name,
        len(ref_set),
        overlap,
        min_overlap,
    )
    if not np.isfinite(overlap) or overlap < min_overlap:
        target = f"{subgraph} ({name})" if subgraph else name
        raise AssertionError(
            f"{target}: INT8 top-k 索引重合度不足 overlap={overlap:.4f} < {min_overlap:.3f}"
        )
    return overlap


def _verify_custom_gpt_ort_parity(
    enc_path: Path | str,
    step_path: Path | str,
    gpt_sd: dict,
    reports: dict,
    *,
    precision: str = "fp32",
    step_stats: dict | None = None,
    similarity_reports: dict | None = None,
) -> dict[str, float]:
    """Run ONNX Runtime parity checks on custom gpt_encoder.onnx and gpt_step.onnx against PyTorch."""
    import numpy as np
    import torch

    has_matmul_integer = _onnx_graph_has_matmul_integer(step_path)
    step_is_quantized = has_matmul_integer and (
        step_stats is None or int(step_stats.get("quantized_matched", 0)) > 0
    )
    if step_is_quantized:
        log.info(
            "自定义 GPT (gpt_encoder.onnx [FP32] / gpt_step.onnx [INT8 MatMulInteger]) ORT / PyTorch 数值对齐检查"
        )
    else:
        log.info("自定义 GPT (gpt_encoder.onnx / gpt_step.onnx) ORT / PyTorch 数值对齐检查")
    rng = np.random.default_rng(1234)
    t_len = 6
    p_len = 4
    total_len = t_len + p_len

    phoneme_ids_np = np.array([[1, 17, 42, 105, 312, 700]], dtype=np.int64)
    prompts_np = np.array([[3, 25, 128, 512]], dtype=np.int64)
    bert_np = (rng.standard_normal((1, 1024, t_len)).astype(np.float32)) * 0.25

    enc_sess = _ort_session(str(enc_path))
    enc_raw = enc_sess.run(
        None,
        {
            "phoneme_ids": phoneme_ids_np,
            "prompts": prompts_np,
            "bert_feature": bert_np,
        },
    )
    enc_out = {out.name: val for out, val in zip(enc_sess.get_outputs(), enc_raw)}
    for required_out in ("topk_values", "k_cache", "v_cache"):
        if required_out not in enc_out:
            raise AssertionError(f"gpt_encoder.onnx 缺少必需输出: {required_out!r}")

    with torch.inference_mode():
        ref_enc_topk, _ref_enc_idx, ref_k_cache, ref_v_cache = _gpt_pytorch_reference_encoder(
            gpt_sd,
            torch.from_numpy(phoneme_ids_np),
            torch.from_numpy(prompts_np),
            torch.from_numpy(bert_np),
        )

    got_enc_topk = np.asarray(enc_out["topk_values"], dtype=np.float32)
    ref_enc_topk_np = ref_enc_topk.numpy()
    if ref_enc_topk_np.size == got_enc_topk.size and ref_enc_topk_np.shape != got_enc_topk.shape:
        ref_enc_topk_np = ref_enc_topk_np.reshape(got_enc_topk.shape)
    reports["gpt_encoder_topk_values"] = _check(
        "gpt_enc_topk",
        ref_enc_topk_np,
        got_enc_topk,
        tol=GPT_PARITY_TOL,
        subgraph="gpt_encoder.onnx",
        precision=precision,
    )

    got_enc_k = np.asarray(enc_out["k_cache"], dtype=np.float32)[:, :, :total_len, :]
    got_enc_v = np.asarray(enc_out["v_cache"], dtype=np.float32)[:, :, :total_len, :]
    reports["gpt_encoder_k_cache"] = _check(
        "gpt_enc_k",
        ref_k_cache.numpy(),
        got_enc_k,
        tol=GPT_PARITY_TOL,
        subgraph="gpt_encoder.onnx",
        precision=precision,
    )
    reports["gpt_encoder_v_cache"] = _check(
        "gpt_enc_v",
        ref_v_cache.numpy(),
        got_enc_v,
        tol=GPT_PARITY_TOL,
        subgraph="gpt_encoder.onnx",
        precision=precision,
    )

    step_sess = _ort_session(str(step_path))
    cache_len = int(enc_out["k_cache"].shape[2])
    for inp in step_sess.get_inputs():
        if inp.name == "k_cache" and len(inp.shape) >= 3 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
            cache_len = inp.shape[2]
            break
    if cache_len <= total_len:
        cache_len = total_len + 4

    k_in = np.zeros((GPT_LAYERS, 1, cache_len, GPT_HIDDEN), dtype=np.float32)
    v_in = np.zeros((GPT_LAYERS, 1, cache_len, GPT_HIDDEN), dtype=np.float32)
    k_in[:, :, :total_len, :] = ref_k_cache.numpy()
    v_in[:, :, :total_len, :] = ref_v_cache.numpy()

    samples_np = np.array([[42]], dtype=np.int64)
    x_len_np = np.array([t_len], dtype=np.int64)
    y_len_np = np.array([p_len], dtype=np.int64)
    idx_np = np.array([0], dtype=np.int64)

    step_raw = step_sess.run(
        None,
        {
            "samples": samples_np,
            "k_cache": k_in,
            "v_cache": v_in,
            "x_len": x_len_np,
            "y_len": y_len_np,
            "idx": idx_np,
        },
    )
    step_out = {out.name: val for out, val in zip(step_sess.get_outputs(), step_raw)}
    if "topk_values" not in step_out:
        raise AssertionError("gpt_step.onnx 缺少必需输出: 'topk_values'")

    with torch.inference_mode():
        ref_step_topk, ref_step_idx, ref_k_new, ref_v_new = _gpt_pytorch_reference_step(
            gpt_sd,
            torch.from_numpy(samples_np),
            torch.from_numpy(k_in),
            torch.from_numpy(v_in),
            t_len,
            p_len,
            0,
        )

    step_tol = GPT_INT8_PARITY_TOL if step_is_quantized else GPT_PARITY_TOL

    got_step_topk = np.asarray(step_out["topk_values"], dtype=np.float32)
    ref_step_topk_np = ref_step_topk.numpy()
    if ref_step_topk_np.size == got_step_topk.size and ref_step_topk_np.shape != got_step_topk.shape:
        ref_step_topk_np = ref_step_topk_np.reshape(got_step_topk.shape)
    reports["gpt_step_topk_values"] = _check(
        "gpt_step_topk",
        ref_step_topk_np,
        got_step_topk,
        tol=step_tol,
        subgraph="gpt_step.onnx",
        precision=precision,
    )

    if "k_new" in step_out and "v_new" in step_out:
        got_k_new = np.asarray(step_out["k_new"], dtype=np.float32)
        got_v_new = np.asarray(step_out["v_new"], dtype=np.float32)
    elif "k_cache_new" in step_out and "v_cache_new" in step_out:
        got_k_new = np.asarray(step_out["k_cache_new"], dtype=np.float32)[:, :, total_len, :]
        got_v_new = np.asarray(step_out["v_cache_new"], dtype=np.float32)[:, :, total_len, :]
    else:
        raise AssertionError("gpt_step.onnx 缺少必需的 K/V 输出（k_new/v_new 或 k_cache_new/v_cache_new）")

    ref_k_new_np = ref_k_new.numpy()
    ref_v_new_np = ref_v_new.numpy()
    reports["gpt_step_k_new"] = _check(
        "gpt_step_k",
        ref_k_new_np,
        got_k_new,
        tol=step_tol,
        subgraph="gpt_step.onnx",
        precision=precision,
    )
    reports["gpt_step_v_new"] = _check(
        "gpt_step_v",
        ref_v_new_np,
        got_v_new,
        tol=step_tol,
        subgraph="gpt_step.onnx",
        precision=precision,
    )

    sim_metrics: dict[str, float] = {}
    if step_is_quantized:
        if "topk_indices" not in step_out:
            raise AssertionError("量化 gpt_step.onnx 缺少必需输出: 'topk_indices'")
        sim_metrics["gpt_step_topk_values_cosine"] = _check_cosine_similarity(
            "gpt_step_topk",
            ref_step_topk_np,
            got_step_topk,
            min_sim=GPT_INT8_MIN_COSINE_SIM,
            subgraph="gpt_step.onnx",
        )
        sim_metrics["gpt_step_k_new_cosine"] = _check_cosine_similarity(
            "gpt_step_k",
            ref_k_new_np,
            got_k_new,
            min_sim=GPT_INT8_MIN_COSINE_SIM,
            subgraph="gpt_step.onnx",
        )
        sim_metrics["gpt_step_v_new_cosine"] = _check_cosine_similarity(
            "gpt_step_v",
            ref_v_new_np,
            got_v_new,
            min_sim=GPT_INT8_MIN_COSINE_SIM,
            subgraph="gpt_step.onnx",
        )
        sim_metrics["gpt_step_topk_indices_overlap"] = _check_topk_index_overlap(
            "gpt_step_idx",
            ref_step_idx.numpy(),
            step_out["topk_indices"],
            min_overlap=GPT_INT8_MIN_TOPK_OVERLAP,
            subgraph="gpt_step.onnx",
        )
        if similarity_reports is not None:
            similarity_reports.update(sim_metrics)

    return sim_metrics


# ---------------------------------------------------------------------------
# output / template path guard
# ---------------------------------------------------------------------------
def _normalize_canonical_path(path: str | Path) -> str:
    """Resolve symlinks and normalize path case on case-insensitive platforms."""
    resolved = os.path.realpath(os.path.abspath(os.fspath(path)))
    normalized = os.path.normcase(resolved)
    if sys.platform == "darwin":
        normalized = normalized.casefold()
    return normalized


def is_same_directory_path(path_a: str | Path | None, path_b: str | Path | None) -> bool:
    """Return True when two directory paths resolve to the same canonical target."""
    if not path_a or not path_b:
        return False
    real_a = os.path.realpath(os.path.abspath(os.fspath(path_a)))
    real_b = os.path.realpath(os.path.abspath(os.fspath(path_b)))
    if os.path.exists(real_a) and os.path.exists(real_b):
        try:
            if os.path.samefile(real_a, real_b):
                return True
        except OSError:
            pass
    return _normalize_canonical_path(real_a) == _normalize_canonical_path(real_b)


def ensure_output_not_templates_dir(out_dir: str | Path, templates_dir: str | Path | None) -> None:
    """Reject conversions whose output directory resolves to the shared template directory."""
    if templates_dir and is_same_directory_path(out_dir, templates_dir):
        raise ValueError(
            f"输出目录 ({out_dir}) 不能与共享模板目录 ({templates_dir}) 相同，"
            "请指定其他输出目录以免覆盖共享基础模型。"
        )


def _create_sibling_stage_dir(out_dir: Path) -> tuple[Path, list[Path]]:
    """Create a temporary staging directory next to ``out_dir`` on the same filesystem.

    Returns ``(stage_dir, created_parents)`` where ``created_parents`` lists any
    previously non-existent ancestor directories created to host the staging dir,
    ordered deepest-first so they can be pruned if export fails before publish.
    """
    out_abs = Path(os.path.abspath(os.fspath(out_dir)))
    if out_abs.exists():
        resolved_out = out_abs.resolve()
        stage_parent = resolved_out.parent
        stage_base = resolved_out.name or "v5"
    else:
        stage_parent = out_abs.parent
        stage_base = out_abs.name or "v5"

    created_parents: list[Path] = []
    if not stage_parent.exists():
        missing: list[Path] = []
        cursor = stage_parent
        while not cursor.exists():
            missing.append(cursor)
            if cursor.parent == cursor:
                break
            cursor = cursor.parent
        stage_parent.mkdir(parents=True, exist_ok=True)
        created_parents = missing

    stage_dir = Path(tempfile.mkdtemp(prefix=f".{stage_base}.staging_", dir=str(stage_parent)))
    return stage_dir, created_parents


# Known managed V2 and V5 artifacts eligible for stale-file cleanup on re-export.
# Unrelated user files in out_dir (reference audio, notes, custom files, etc.) are never removed.
MANAGED_SAFETENSORS_FILES: frozenset[str] = frozenset(
    {
        "ssl.safetensors",
        "bert.safetensors",
        "vq_encoder.safetensors",
        "gpt_encoder.safetensors",
        "gpt_step.safetensors",
        "sovits.safetensors",
        "v5_frontend.safetensors",
        "cfm_cond.safetensors",
        "cfm_step.safetensors",
        "v5_encp.safetensors",
        "vocoder.safetensors",
    }
)

MANAGED_CROSS_FORMAT_ONNX_FILES: frozenset[str] = frozenset(
    {
        # V2-specific ONNX
        "sovits.onnx",
        # V5-specific ONNX
        "v5_frontend.onnx",
        "v5_encp.onnx",
        "cfm_cond.onnx",
        "cfm_step.onnx",
        "cfm_step_masked.onnx",
        "vocoder_48k.onnx",
    }
)

_STALE_MANAGED_ARTIFACTS: frozenset[str] = MANAGED_SAFETENSORS_FILES | MANAGED_CROSS_FORMAT_ONNX_FILES


def _publish_staged_files(stage_dir: Path, out_dir: Path) -> None:
    """Publish all staged files into ``out_dir`` using ``os.replace``.

    Before replacing ``config.json``, removes any pre-existing managed ``.safetensors``
    files and obsolete cross-format ONNX files in ``out_dir`` that are not part of
    the new staged set. Unrelated user files are never touched.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    staged_files = [src for src in stage_dir.iterdir() if src.is_file()]
    staged_names = {src.name for src in staged_files}

    config_src: Path | None = None
    non_config_files: list[Path] = []
    for src in staged_files:
        if src.name == "config.json":
            config_src = src
        else:
            non_config_files.append(src)
    non_config_files.sort(key=lambda p: p.name)

    for src in non_config_files:
        os.replace(src, out_dir / src.name)

    for stale_name in sorted(_STALE_MANAGED_ARTIFACTS - staged_names):
        stale_path = out_dir / stale_name
        if stale_path.is_symlink() or stale_path.is_file():
            stale_path.unlink(missing_ok=True)

    # Publish config.json last as the commit point so a mid-publish failure never leaves a
    # config.json describing a partially-updated model directory.
    if config_src is not None:
        os.replace(config_src, out_dir / config_src.name)


# ---------------------------------------------------------------------------
# main conversion
# ---------------------------------------------------------------------------
def export_v5(
    sovits_path: str,
    vocoder_path: str,
    out_dir: str,
    model_version: str | None = None,
    templates_dir: str | None = None,
    upstream_dir: str | None = None,
    verify: bool = True,
    ckpt: dict | None = None,
    precision: str = DEFAULT_PRECISION,
    gpt_path: str | None = None,
    strict_upstream: bool = False,
    allow_unsafe_pickle: bool = False,
) -> dict:
    ensure_output_not_templates_dir(out_dir, templates_dir)
    if precision not in PRECISION_CHOICES:
        raise ValueError(f"precision 必须是 {PRECISION_CHOICES} 之一，收到 {precision!r}")
    if templates_dir is not None and not Path(templates_dir).is_dir():
        raise FileNotFoundError(f"共享模型目录不存在: {templates_dir}")

    gpt_path = gpt_path.strip() if isinstance(gpt_path, str) and gpt_path.strip() else None
    prepared_gpt = None
    if gpt_path is not None:
        prepared_gpt = prepare_custom_gpt(
            gpt_path,
            templates_dir,
            sovits_ckpt=ckpt,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    repo = bootstrap_upstream(upstream_dir, strict=strict_upstream)
    log.info("上游 checkout: %s", repo)

    out = Path(out_dir)

    if ckpt is None:
        ckpt = load_checkpoint(sovits_path, allow_unsafe_pickle=allow_unsafe_pickle)
        if prepared_gpt is not None and prepared_gpt["gpt_symbols"] is not None:
            sovits_symbols = _extract_symbol_to_id(ckpt)
            if sovits_symbols is not None:
                _validate_gpt_symbols_against_ref(
                    prepared_gpt["gpt_symbols"], sovits_symbols, "SoVITS checkpoint"
                )
    version = detect_version(ckpt, model_version)
    log.info("模型版本: %s（精度策略: %s）", version, precision)

    vits, hps = build_vits(ckpt, version)
    log.info("SynthesizerTrnV3 加载完成 (%.1fM 参数)", sum(p.numel() for p in vits.parameters()) / 1e6)
    gen = build_vocoder(vocoder_path, allow_unsafe_pickle=allow_unsafe_pickle)

    # 保持 PyTorch 参考模型为原始 FP32，不提前就地舍入权重，
    # 以便后续等价性校验与 ORT 数值门禁能真实反映 fp16-weights 压缩引入的量化漂移。

    W = _make_wrappers()
    torch = W["torch"]
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    torch.manual_seed(1234)

    reports = {}
    wrapper_reports = {}

    stage_dir, created_parents = _create_sibling_stage_dir(out)
    published = False
    try:
        # ---------------- 1. reference frontend ----------------
        log.info("[1/5] 导出 v5_frontend.onnx")
        fe = W["RefFrontend"]().eval()
        n_wav = REF_SR * 2
        wav = (torch.randn(1, n_wav) * 0.1).clamp(-1, 1)
        fe_path = str(stage_dir / "v5_frontend.onnx")
        _export(
            fe, (wav,), fe_path,
            ["wav"], ["refer_spec", "refer_mel"],
            {"wav": {1: "n_samples"},
             "refer_spec": {2: "spec_len"},
             "refer_mel": {2: "mel_len"}},
        )

        # ---------------- 2. VQ encoder ----------------
        log.info("[2/5] 导出 vq_encoder.onnx")
        vq = W["VqEncoder"](vits).eval()
        ssl = torch.randn(1, 768, 200)
        vq_path = str(stage_dir / "vq_encoder.onnx")
        _export(
            vq, (ssl,), vq_path,
            ["ssl_content"], ["codes"],
            {"ssl_content": {2: "ssl_time"}, "codes": {2: "time"}},
        )

        # ---------------- 3. encp / condition encoder ----------------
        log.info("[3/5] 导出 v5_encp.onnx")
        encp = W["EncpEncoder"](vits).eval()
        ps = torch.randint(0, 700, (1, 1, 40), dtype=torch.long)
        pp = torch.randint(0, 700, (1, 30), dtype=torch.long)
        ts = torch.randint(0, 700, (1, 1, 55), dtype=torch.long)
        tp = torch.randint(0, 700, (1, 45), dtype=torch.long)
        rspec = torch.rand(1, 1025, 50) * 3
        encp_path = str(stage_dir / "v5_encp.onnx")
        _export(
            encp, (ps, pp, ts, tp, rspec), encp_path,
            ["prompt_semantic", "prompt_phones", "target_semantic", "target_phones", "refer_spec"],
            ["fea_ref", "fea_todo", "ge"],
            {
                "prompt_semantic": {2: "prompt_sem_len"},
                "prompt_phones": {1: "prompt_text_len"},
                "target_semantic": {2: "target_sem_len"},
                "target_phones": {1: "target_text_len"},
                "refer_spec": {2: "ref_len"},
                "fea_ref": {2: "fea_ref_len"},
                "fea_todo": {2: "fea_todo_len"},
            },
        )

        # ---------------- 4. CFM 条件预计算 + 单步 ----------------
        log.info("[4/5] 导出 cfm_cond.onnx / cfm_step.onnx")
        cond_net = W["CfmCond"](vits.cfm.estimator).eval()
        cfm = W["CfmStep"](vits.cfm.estimator).eval()
        T = 80
        x0 = torch.randn(1, 100, T)
        px0 = torch.randn(1, 100, T)
        tt0 = torch.full((1,), 0.25)
        cond0 = torch.randn(1, T, 512)
        m0 = torch.ones(1, T)
        st0, nst0 = cond_net(px0, cond0)
        cond_path = str(stage_dir / "cfm_cond.onnx")
        _export(
            cond_net, (px0, cond0), cond_path,
            ["prompt_x", "condition"], ["static", "negative_static"],
            {
                "prompt_x": {2: "frames"},
                "condition": {1: "frames"},
                "static": {1: "frames"},
                "negative_static": {1: "frames"},
            },
            opset=18,
        )

        cfm_path = str(stage_dir / "cfm_step.onnx")
        _export(
            cfm, (x0, tt0, st0), cfm_path,
            ["x", "t", "static"], ["velocity"],
            {
                "x": {2: "frames"},
                "static": {1: "frames"},
                "velocity": {2: "frames"},
            },
            opset=18,
        )

        # ---------------- CFG / static-cache 等价性门禁 ----------------
        _assert_cfm_step_matches_upstream(vits, cond_net, cfm, W["torch"], wrapper_reports)

        # ---------------- 4b. 带 padding mask 的变体（定长桶专用） ----------------
        cfm_masked = W["CfmStepMasked"](vits.cfm.estimator).eval()
        cfm_masked_path = str(stage_dir / "cfm_step_masked.onnx")
        _export(
            cfm_masked, (x0, tt0, st0, m0), cfm_masked_path,
            ["x", "t", "static", "mask"], ["velocity"],
            {
                "x": {2: "frames"},
                "static": {1: "frames"},
                "mask": {1: "frames"},
                "velocity": {2: "frames"},
            },
            opset=18,
        )
        _assert_masked_equals_padded(cfm, cfm_masked, W["torch"], wrapper_reports)

        # ---------------- 5. 48 kHz vocoder ----------------
        log.info("[5/5] 导出 vocoder_48k.onnx")
        voc = W["VocoderGraph"](gen).eval()
        mel0 = torch.randn(1, 100, 60) * 2
        voc_path = str(stage_dir / "vocoder_48k.onnx")
        _export(
            voc, (mel0,), voc_path,
            ["mel"], ["audio"],
            {"mel": {2: "mel_frames"}, "audio": {2: "n_samples"}},
        )

        # ---------------- 精度压缩（权重 fp16 + fp32 计算）----------------
        fp16_summary = {}
        if precision == "fp16-weights":
            total_before = sum(os.path.getsize(stage_dir / n) for n in (
                "vq_encoder.onnx", "v5_encp.onnx", "cfm_step.onnx", "cfm_step_masked.onnx",
                "cfm_cond.onnx", "vocoder_48k.onnx", "v5_frontend.onnx"))
            for name in ("vq_encoder.onnx", "v5_encp.onnx", "cfm_step.onnx", "cfm_step_masked.onnx", "cfm_cond.onnx"):
                if name in FP16_WEIGHT_SKIP:
                    continue
                src = stage_dir / name
                stats = shrink_weights_to_fp16(str(src))
                fp16_summary[name] = stats
                log.info(
                    "  %-18s fp16 权重: 转换 %d 个, 跳过 %d 个 (保留 fp32), %.1f -> %.1f MB",
                    name,
                    stats["converted"],
                    stats["skipped"],
                    stats["bytes_before"] / 1048576,
                    stats["bytes_after"] / 1048576,
                )
            total_after = sum(os.path.getsize(stage_dir / n) for n in (
                "vq_encoder.onnx", "v5_encp.onnx", "cfm_step.onnx", "cfm_step_masked.onnx",
                "cfm_cond.onnx", "vocoder_48k.onnx", "v5_frontend.onnx"))
            log.info("  子图总体积: %.1f -> %.1f MB", total_before / 1048576, total_after / 1048576)

        # ---------------- custom GPT ONNX (saved before ORT verification) ----------------
        gpt_enc_out = None
        gpt_step_out = None
        if prepared_gpt is not None:
            import onnx

            gpt_enc_out = stage_dir / "gpt_encoder.onnx"
            gpt_step_out = stage_dir / "gpt_step.onnx"
            onnx.save(prepared_gpt["encoder_model"], str(gpt_enc_out))
            onnx.save(prepared_gpt["step_model"], str(gpt_step_out))
            log.info("已写入自定义 GPT 子图: %s, %s", gpt_enc_out.name, gpt_step_out.name)

        # ---------------- numeric verification against PyTorch ----------------
        gpt_step_int8_similarity: dict[str, float] = {}
        if verify:
            log.info("ORT / PyTorch 数值对齐检查")
            with torch.inference_mode():
                fe_sess = _ort_session(fe_path)
                for n in (REF_SR, int(REF_SR * 1.37)):
                    w = (torch.randn(1, n) * 0.1).clamp(-1, 1)
                    ref_s, ref_m = fe(w)
                    got = fe_sess.run(None, {"wav": w.numpy()})
                    reports["v5_frontend_%d" % n] = max(
                        _check("refer_spec", ref_s.numpy(), got[0], subgraph="v5_frontend.onnx", precision=precision),
                        _check("refer_mel", ref_m.numpy(), got[1], subgraph="v5_frontend.onnx", precision=precision),
                    )
                del fe_sess

                vq_sess = _ort_session(vq_path)
                for n in (200, 333):
                    s = torch.randn(1, 768, n)
                    ref_c = vq(s)
                    got_c = vq_sess.run(None, {"ssl_content": s.numpy()})[0]
                    if not (ref_c.numpy() == got_c).all():
                        msg = "vq_encoder.onnx (codes): codes 与 PyTorch 不一致"
                        if precision == "fp16-weights":
                            msg += "（fp16-weights 量化漂移导致离散码不一致，请改用 --precision fp32 重试）"
                        raise AssertionError(msg)
                    reports[f"vq_encoder_{n}"] = 0.0
                    log.info("  %-14s shape=%-18s codes 完全一致", "codes", str(ref_c.shape))
                del vq_sess

                encp_sess = _ort_session(encp_path)
                for (p_tok, p_txt, t_tok, t_txt, r_len) in (
                    (40, 30, 55, 45, 50),
                    (17, 13, 96, 71, 137),
                ):
                    a = torch.randint(0, 700, (1, 1, p_tok), dtype=torch.long)
                    b = torch.randint(0, 700, (1, p_txt), dtype=torch.long)
                    c = torch.randint(0, 700, (1, 1, t_tok), dtype=torch.long)
                    d = torch.randint(0, 700, (1, t_txt), dtype=torch.long)
                    e = torch.rand(1, 1025, r_len) * 3
                    refs = encp(a, b, c, d, e)
                    gots = encp_sess.run(None, {
                        "prompt_semantic": a.numpy(), "prompt_phones": b.numpy(),
                        "target_semantic": c.numpy(), "target_phones": d.numpy(),
                        "refer_spec": e.numpy(),
                    })
                    tag = f"ref_len{r_len}"
                    reports["encp_fearef_" + tag] = _check(
                        "fea_ref", refs[0].numpy(), gots[0], subgraph="v5_encp.onnx", precision=precision)
                    reports["encp_featodo_" + tag] = _check(
                        "fea_todo", refs[1].numpy(), gots[1], subgraph="v5_encp.onnx", precision=precision)
                    reports["encp_ge_" + tag] = _check(
                        "ge", refs[2].numpy(), gots[2], subgraph="v5_encp.onnx", precision=precision)
                del encp_sess

                cfm_sess = _ort_session(cfm_path)
                cfm_masked_sess = _ort_session(cfm_masked_path)
                cond_sess = _ort_session(cond_path)
                for frames, pad_to in ((80, 128), (173, 192)):
                    xx = torch.randn(1, 100, frames)
                    pxx = torch.randn(1, 100, frames)
                    pxx[..., 33:] = 0
                    tv = torch.full((1,), 0.5)
                    cc = torch.randn(1, frames, 512)
                    st, nst = cond_net(pxx, cc)
                    rv = cfm(xx, tv, st)
                    gst, gnst = cond_sess.run(None, {"prompt_x": pxx.numpy(), "condition": cc.numpy()})
                    reports[f"cfm_cond_{frames}"] = _check(
                        "static", st.numpy(), gst, tol=5e-3, subgraph="cfm_cond.onnx", precision=precision)
                    reports[f"cfm_cond_neg_{frames}"] = _check(
                        "negative_static", nst.numpy(), gnst, tol=5e-3, subgraph="cfm_cond.onnx", precision=precision)
                    gv = cfm_sess.run(None, {
                        "x": xx.numpy(), "t": tv.numpy(), "static": gst,
                    })[0]
                    reports[f"cfm_step_{frames}"] = _check(
                        "velocity", rv.numpy(), gv, subgraph="cfm_step.onnx", precision=precision)

                    ones = np.ones((1, frames), dtype=np.float32)
                    gm_ones = cfm_masked_sess.run(None, {
                        "x": xx.numpy(), "t": tv.numpy(), "static": gst, "mask": ones,
                    })[0]
                    reports[f"cfm_step_masked_ones_{frames}"] = _check(
                        "velocity", rv.numpy(), gm_ones, subgraph="cfm_step_masked.onnx", precision=precision)

                    xp = np.zeros((1, 100, pad_to), dtype=np.float32)
                    xp[..., :frames] = xx.numpy()
                    sp = np.zeros((1, pad_to, gst.shape[-1]), dtype=np.float32)
                    sp[:, :frames] = gst
                    mp = np.zeros((1, pad_to), dtype=np.float32)
                    mp[:, :frames] = 1.0
                    gm_pad = cfm_masked_sess.run(None, {
                        "x": xp, "t": tv.numpy(), "static": sp, "mask": mp,
                    })[0][..., :frames]
                    reports[f"cfm_step_masked_pad_{frames}_to_{pad_to}"] = _check(
                        "velocity", rv.numpy(), gm_pad, subgraph="cfm_step_masked.onnx", precision=precision)
                del cfm_sess, cfm_masked_sess, cond_sess

                voc_sess = _ort_session(voc_path)
                for frames in (60, 131):
                    mm = torch.randn(1, 100, frames) * 2
                    ra = voc(mm)
                    ga = voc_sess.run(None, {"mel": mm.numpy()})[0]
                    reports[f"vocoder_{frames}"] = _check(
                        "audio", ra.numpy(), ga, tol=5e-3, subgraph="vocoder_48k.onnx", precision=precision)
                del voc_sess

            if prepared_gpt is not None and gpt_enc_out is not None and gpt_step_out is not None:
                _verify_custom_gpt_ort_parity(
                    gpt_enc_out,
                    gpt_step_out,
                    prepared_gpt["gpt_sd"],
                    reports,
                    precision=precision,
                    step_stats=prepared_gpt["step_stats"],
                    similarity_reports=gpt_step_int8_similarity,
                )

        # ---------------- config.json ----------------
        gpt_injection_stats = (
            {
                "gpt_encoder": prepared_gpt["encoder_stats"],
                "gpt_step": prepared_gpt["step_stats"],
            }
            if prepared_gpt is not None
            else None
        )
        write_config(
            stage_dir,
            ckpt,
            hps,
            version,
            sovits_path,
            vocoder_path,
            reports,
            precision,
            fp16_summary=fp16_summary,
            gpt_path=gpt_path,
            verify=verify,
            wrapper_reports=wrapper_reports,
            gpt_injection_stats=gpt_injection_stats,
            gpt_step_int8_similarity=gpt_step_int8_similarity or None,
        )

        # ---------------- shared base models ----------------
        if templates_dir:
            copy_shared_models(Path(templates_dir), stage_dir, include_gpt=(prepared_gpt is None))

        # ---------------- atomic publish ----------------
        _publish_staged_files(stage_dir, out)
        published = True
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if not published:
            for parent in created_parents:
                try:
                    parent.rmdir()
                except OSError:
                    break

    log.info("\n✅ V5 真实模型导出完成: %s", out.resolve())
    return {
        "version": version,
        "out_dir": str(out),
        "verified": bool(verify),
        "reports": reports,
        "wrapper_reports": wrapper_reports,
    }


def _assert_masked_equals_padded(cfm, cfm_masked, torch, reports) -> None:
    """masked 变体必须满足：全 1 mask == maskless；而填充分桶 == 不填充（关键）。"""
    log.info("CFM masked 变体：全 1 等价 + 分桶填充等价性校验")
    static_dim = 1024
    dit = getattr(cfm, "dit", None)
    if dit is not None and hasattr(dit, "proj_out") and hasattr(dit.proj_out, "weight"):
        static_dim = int(dit.proj_out.weight.shape[1])
    with torch.inference_mode():
        for frames, pad_to in ((80, 128), (173, 192), (173, 256), (440, 512)):
            torch.manual_seed(11 + frames)
            x = torch.randn(1, 100, frames)
            static = torch.randn(1, frames, static_dim)
            t = torch.full((1,), 0.5)
            base = cfm(x, t, static)

            ones = torch.ones(1, frames)
            reports[f"cfm_masked_ones_{frames}"] = _check(
                "velocity", base.numpy(), cfm_masked(x, t, static, ones).numpy())

            xp = torch.zeros(1, 100, pad_to); xp[..., :frames] = x
            sp = torch.zeros(1, pad_to, static_dim); sp[:, :frames] = static
            mp = torch.zeros(1, pad_to); mp[:, :frames] = 1.0
            padded = cfm_masked(xp, t, sp, mp)[..., :frames]
            reports[f"cfm_pad_{frames}_to_{pad_to}"] = _check(
                "velocity", base.numpy(), padded.numpy())


def _assert_cfm_step_matches_upstream(vits, cond_net, cfm_wrapper, torch, reports) -> None:
    """Prove CfmCond+CfmStep == DiT(static_cache, drop_audio_cond=False/True) exactly.

    The negative (CFG) branch uses ``negative_static`` from CfmCond, so both branches
    are gated here.
    """
    dit = vits.cfm.estimator
    log.info("CFM 条件预计算 + 单步 / 上游 DiT static_cache 等价性校验")
    with torch.inference_mode():
        for frames, prompt_len, t_val, drop in (
            (80, 20, 0.25, False),
            (80, 20, 0.25, True),
            (173, 61, 0.75, False),
            (173, 61, 0.75, True),
        ):
            torch.manual_seed(7 + frames + prompt_len)
            x = torch.randn(1, 100, frames)
            prompt = torch.randn(1, 100, frames)
            prompt[..., prompt_len:] = 0
            condition = torch.randn(1, frames, 512)
            t_batch = torch.full((1,), t_val)
            x_lens = torch.full((1,), frames, dtype=torch.long)

            # Upstream DiT/``prepare_static_cache`` expect ``text0`` as [b, 512, T]; the
            # CFM passes ``mu.transpose(2, 1)``. ``condition`` here is the [1, T, 512] view.
            text0 = condition.transpose(2, 1)
            cache = dit.prepare_static_cache(prompt, x_lens, text0)
            ref, _, _ = dit(
                x, prompt, x_lens, t_batch, None, text0,
                drop_audio_cond=drop, drop_text=False,
                static_cache=cache, infer=True, text_cache=None,
            )
            ref = ref.transpose(2, 1)

            static, negative = cond_net(prompt, condition)
            got = cfm_wrapper(x, t_batch, negative if drop else static)
            key = f"cfm_upstream_eq_{frames}_{'neg' if drop else 'pos'}"
            reports[key] = _check("velocity", ref.numpy(), got.numpy())



# v5 metadata mirrored by AstraTTS.Core.Config.V2ModelConfig.V5Config
V5_META = {
    "temperature": V5_TEMPERATURE,
    "reference_frames": V5_REFERENCE_FRAMES,
    "rolling_tail_frames": V5_ROLLING_TAIL_FRAMES,
    "max_target_chunk_frames": V5_MAX_TARGET_CHUNK_FRAMES,
    "total_chunk_frames": V5_TOTAL_CHUNK_FRAMES,
    "semantic_frames_per_token": SEMANTIC_FRAMES_PER_TOKEN,
    "spec_min": SPEC_MIN,
    "spec_max": SPEC_MAX,
    "refer_sampling_rate": REF_SR,
    "refer_filter_length": 2048,
    "refer_hop_length": 640,
    "refer_win_length": 2048,
    "refer_spec_channels": 1025,
    "refer_style_channels": 704,
    "mel_filter_length": 1280,
    "mel_hop_length": 320,
    "mel_win_length": 1280,
    "mel_channels": 100,
    "vocoder_upsample": VOCODER_UPSAMPLE,
    "output_sampling_rate": OUT_SR,
    # 窗口式流式（上游 TTS.py 默认值：2.0s / 0.12s / 0.04s / 0.5s）
    "stream_core_frames": 200,
    "stream_lookahead_frames": 12,
    "stream_overlap_frames": 4,
    "stream_holdback_frames": 50,
    "stream_left_context_frames": 24,
}


def write_config(out: Path, ckpt: dict, hps: dict, version: str, sovits_path: str,
                 vocoder_path: str, reports: dict, precision: str = "fp32",
                 fp16_summary: dict | None = None, gpt_path: str | None = None,
                 verify: bool = True, wrapper_reports: dict | None = None,
                 gpt_injection_stats: dict | None = None,
                 gpt_step_int8_similarity: dict | None = None) -> dict:
    import hashlib

    def sha256(path, limit=None):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1 << 22)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    cfg = {}
    for key, value in hps.items():
        cfg[key] = value
    cfg.setdefault("data", {})
    cfg.setdefault("model", {})
    cfg["model"]["version"] = version
    cfg["model"]["semantic_frame_rate"] = "25hz"
    cfg["model"]["freeze_quantizer"] = True

    if "symbol_to_id" in ckpt:
        cfg["symbol_to_id"] = ckpt["symbol_to_id"]

    sample_steps = 4 if version == "v5turbo" else 32
    cfg_rate = 0.0 if version == "v5turbo" else 1.30
    cfg["export_options"] = {
        "max_len": 2000,
        "dynamic_axes": True,
        "opset_version": 18,
        "sample_steps": sample_steps,
        "cfg_rate": cfg_rate,
        "export_mode": "cfm",
        "target": "directml",
        # fp16-weights: 权重以 fp16 存储、计算仍为 fp32；
        # 要求 ORT GraphOptimizationLevel >= 1，否则 Cast 节点会在每次推理时展开。
        "precision": precision,
        "graphs": {
            "frontend": "v5_frontend.onnx",
            "vq_encoder": "vq_encoder.onnx",
            "encp": "v5_encp.onnx",
            "cfm_step": "cfm_step.onnx",
            "cfm_step_masked": "cfm_step_masked.onnx",
            "cfm_cond": "cfm_cond.onnx",
            "vocoder": "vocoder_48k.onnx",
        },
        "weights": {
            "sovits": os.path.basename(sovits_path),
            "sovits_sha256": sha256(sovits_path),
            "vocoder": os.path.basename(vocoder_path),
            "vocoder_sha256": sha256(vocoder_path),
            **(
                {
                    "gpt_source": "custom",
                    "gpt": os.path.basename(gpt_path),
                    "gpt_sha256": sha256(gpt_path),
                    **(
                        {
                            "gpt_injected_tensors": {
                                comp: {
                                    "matched": int(st.get("matched", 0)),
                                    "total": int(st.get("total", 0)),
                                    "anonymous_matched": int(st.get("anonymous_matched", 0)),
                                    **(
                                        {"quantized_matched": int(st["quantized_matched"])}
                                        if "quantized_matched" in st
                                        else {}
                                    ),
                                }
                                for comp, st in gpt_injection_stats.items()
                                if isinstance(st, dict)
                            }
                        }
                        if gpt_injection_stats
                        else {}
                    ),
                }
                if gpt_path
                else {"gpt_source": "shared_template"}
            ),
        },
        "verified": bool(verify),
        "numeric_check": {k: float(v) for k, v in reports.items()},
    }
    if gpt_step_int8_similarity:
        cfg["export_options"]["gpt_step_int8_similarity"] = {
            k: float(v) for k, v in gpt_step_int8_similarity.items()
        }
    if wrapper_reports is not None:
        cfg["export_options"]["wrapper_check"] = {k: float(v) for k, v in wrapper_reports.items()}
    if fp16_summary:
        cfg["export_options"]["fp16_weights_summary"] = fp16_summary
    cfg["v5"] = dict(V5_META)

    path = out / "config.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
    log.info("已写入 %s", path)
    return cfg


SHARED_MODELS = ["bert.onnx", "ssl.onnx", "gpt_encoder.onnx", "gpt_step.onnx", "sv_emb.npy"]
GPT_SHARED_MODELS = ("gpt_encoder.onnx", "gpt_step.onnx")


def copy_shared_models(templates: Path, out: Path, include_gpt: bool = True) -> None:
    if not templates.is_dir():
        raise FileNotFoundError(f"共享模型目录不存在: {templates}")
    names = SHARED_MODELS if include_gpt else [n for n in SHARED_MODELS if n not in GPT_SHARED_MODELS]
    for name in names:
        src = templates / name
        dst = out / name
        overwrite = include_gpt and name in GPT_SHARED_MODELS
        if src.is_file() and (overwrite or not dst.exists()):
            log.info("复制共享模型: %s", name)
            shutil.copy2(src, dst)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="AstraTTS V5 (GPT-SoVITS v5turbo/v5dev) 真实 ONNX 导出器"
    )
    parser.add_argument("--sovits", required=True, help="v5 SoVITS checkpoint (例如 s2Gv5turbo.pth)")
    parser.add_argument("--vocoder", required=True, help="v5 48kHz 声码器 checkpoint (vocoder.pth)")
    parser.add_argument("--gpt", default=None, help="可选：自定义 GPT .ckpt 权重（留空则复用共享模板 GPT）")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--model_version", default=None, choices=sorted(V5_VERSIONS),
                        help="显式声明 v5turbo / v5dev（checkpoint 通常不声明）")
    parser.add_argument("--templates", default=None,
                        help="共享基础模型目录（默认 resources/models_v2/default 存在时使用）")
    parser.add_argument("--upstream", default=None, help="GPT-SoVITS 上游 checkout 路径")
    parser.add_argument("--strict-upstream", action="store_true",
                        help="严格上游模式：禁用 TEMP/TMP/TMPDIR 与当前目录的自动探测")
    parser.add_argument("--allow-unsafe-pickle", action="store_true",
                        help="（仅限受信任的 CLI 离线场景）在 weights_only=True 失败时允许回退 weights_only=False")
    parser.add_argument("--no_verify", action="store_true", help="跳过 ORT/PyTorch 数值对齐")
    parser.add_argument("--precision", default=DEFAULT_PRECISION, choices=list(PRECISION_CHOICES),
                        help="导出精度：fp16-weights（默认，权重存 fp16、计算 fp32，体积约减半）"
                             " 或 fp32")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    templates = args.templates
    if templates is None:
        default = Path("resources/models_v2/default")
        templates = str(default) if default.is_dir() else None

    if templates is not None and is_same_directory_path(args.out, templates):
        parser.error(
            f"输出目录 (--out) 不能与共享模板目录 (--templates) 相同: {templates}。"
            "请指定其他输出目录以免覆盖共享基础模型。"
        )

    export_v5(
        sovits_path=args.sovits,
        vocoder_path=args.vocoder,
        out_dir=args.out,
        model_version=args.model_version,
        templates_dir=templates,
        upstream_dir=args.upstream,
        verify=not args.no_verify,
        precision=args.precision,
        gpt_path=args.gpt,
        strict_upstream=args.strict_upstream,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
