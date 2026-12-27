"""v5 工具共用的 ONNX Runtime CFM 执行器。

对应 ``tools/converter/v5_export.py`` 导出的拆分图契约：
- ``cfm_cond.onnx``: ``(prompt_x, condition) -> (static, negative_static)``
- ``cfm_step.onnx``: ``(x, t, static) -> (velocity)``
- ``cfm_step_masked.onnx``: ``(x, t, static, mask) -> (velocity)``

与 ``AstraTTS.Core/Core/InferenceEngineV2.cs::RunV5CfmInference`` 保持逐步一致：
- 每个 chunk 在 Euler 循环前调用一次 ``cfm_cond.onnx`` 预计算 ``static`` 与 ``negative_static``；
- 初始噪声乘以温度 ``0.875``，并在循环前与每一步后将 prompt 区域清零；
- 当 ``cfg > 1e-5`` 时以 ``negative_static`` 执行负分支并按 ``v + cfg * (v - vneg)`` 混合。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

V5_TEMPERATURE = 0.875
V5_MEL_CHANNELS = 100
CFG_EPSILON = 1e-5

CFM_COND_INPUTS = ("prompt_x", "condition")
CFM_COND_OUTPUTS = ("static", "negative_static")
CFM_STEP_INPUTS = ("x", "t", "static")
CFM_STEP_MASKED_INPUTS = ("x", "t", "static", "mask")
CFM_STEP_OUTPUTS = ("velocity",)


def _session_input_names(session) -> tuple[str, ...]:
    return tuple(inp.name for inp in session.get_inputs())


def _session_output_names(session) -> tuple[str, ...]:
    return tuple(out.name for out in session.get_outputs())


def cfm_needs_mask(session) -> bool:
    """判断 cfm_step 会话是否需要 ``mask`` 输入（即 ``cfm_step_masked.onnx``）。"""
    return "mask" in _session_input_names(session)


class V5CfmRunner:
    """共享的 V5 拆分 CFM（``cfm_cond`` + ``cfm_step``）ONNX Runtime 执行器。"""

    def __init__(
        self,
        cond_session,
        step_session,
        *,
        temperature: float = V5_TEMPERATURE,
        mel_channels: int = V5_MEL_CHANNELS,
    ) -> None:
        cond_inputs = _session_input_names(cond_session)
        if set(cond_inputs) != set(CFM_COND_INPUTS):
            raise ValueError(
                f"cfm_cond.onnx 输入签名不匹配: got {list(cond_inputs)}, "
                f"expected {list(CFM_COND_INPUTS)}"
            )
        cond_outputs = _session_output_names(cond_session)
        if cond_outputs != CFM_COND_OUTPUTS:
            raise ValueError(
                f"cfm_cond.onnx 输出签名不匹配: got {list(cond_outputs)}, "
                f"expected {list(CFM_COND_OUTPUTS)}"
            )

        step_inputs = _session_input_names(step_session)
        step_input_set = set(step_inputs)
        if step_input_set == set(CFM_STEP_INPUTS):
            self.uses_mask = False
        elif step_input_set == set(CFM_STEP_MASKED_INPUTS):
            self.uses_mask = True
        else:
            raise ValueError(
                f"cfm_step 输入签名不匹配: got {list(step_inputs)}, "
                f"expected {list(CFM_STEP_INPUTS)} or {list(CFM_STEP_MASKED_INPUTS)}"
            )
        step_outputs = _session_output_names(step_session)
        if step_outputs != CFM_STEP_OUTPUTS:
            raise ValueError(
                f"cfm_step 输出签名不匹配: got {list(step_outputs)}, "
                f"expected {list(CFM_STEP_OUTPUTS)}"
            )

        self.cond_session = cond_session
        self.step_session = step_session
        self.temperature = float(temperature)
        self.mel_channels = int(mel_channels)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        step_model: str = "cfm_step.onnx",
        cond_model: str = "cfm_cond.onnx",
        session_options=None,
        providers: Sequence[str] | None = None,
        temperature: float = V5_TEMPERATURE,
        mel_channels: int = V5_MEL_CHANNELS,
    ) -> V5CfmRunner:
        """从导出模型目录加载 ``cfm_cond.onnx`` 与 ``cfm_step*.onnx``。"""
        base = Path(model_dir)
        cond_path = base / cond_model
        step_path = base / step_model
        if not cond_path.is_file():
            raise FileNotFoundError(
                f"缺少 {cond_model}，无法运行拆分 CFM: {cond_path}"
            )
        if not step_path.is_file():
            raise FileNotFoundError(
                f"缺少 {step_model}，无法运行拆分 CFM: {step_path}"
            )

        import onnxruntime as ort

        if session_options is None:
            session_options = ort.SessionOptions()
            session_options.log_severity_level = 3
        provider_list = list(providers) if providers is not None else ["CPUExecutionProvider"]

        cond_sess = ort.InferenceSession(str(cond_path), session_options, providers=provider_list)
        step_sess = ort.InferenceSession(str(step_path), session_options, providers=provider_list)
        return cls(
            cond_sess,
            step_sess,
            temperature=temperature,
            mel_channels=mel_channels,
        )

    def compute_static(
        self,
        prompt_x: np.ndarray,
        condition: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """运行 ``cfm_cond.onnx`` 一次，返回 ``(static, negative_static)``。"""
        feed = {
            "prompt_x": np.ascontiguousarray(prompt_x, dtype=np.float32),
            "condition": np.ascontiguousarray(condition, dtype=np.float32),
        }
        static, negative_static = self.cond_session.run(None, feed)
        return (
            np.ascontiguousarray(static, dtype=np.float32),
            np.ascontiguousarray(negative_static, dtype=np.float32),
        )

    def step(
        self,
        x: np.ndarray,
        t: float | np.ndarray,
        static: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """运行单步 ``cfm_step*.onnx``，返回 ``velocity`` ``[1, mel_ch, T]``。"""
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        t_arr = np.asarray(t, dtype=np.float32).reshape(1)
        feed = {
            "x": x_arr,
            "t": t_arr,
            "static": np.ascontiguousarray(static, dtype=np.float32),
        }
        if self.uses_mask:
            frames = x_arr.shape[-1]
            if mask is None:
                mask_arr = np.ones((1, frames), dtype=np.float32)
            else:
                mask_arr = np.ascontiguousarray(mask, dtype=np.float32)
                if mask_arr.ndim == 1:
                    mask_arr = mask_arr.reshape(1, -1)
                if mask_arr.shape != (1, frames):
                    raise ValueError(
                        f"mask 形状不匹配: got {mask_arr.shape}, expected (1, {frames})"
                    )
            feed["mask"] = mask_arr
        elif mask is not None:
            raise ValueError(
                "提供了 mask，但当前 cfm_step 会话不包含 'mask' 输入（请加载 cfm_step_masked.onnx）"
            )

        velocity = self.step_session.run(None, feed)[0]
        return np.ascontiguousarray(velocity, dtype=np.float32)

    def run(
        self,
        condition: np.ndarray,
        prompt: np.ndarray,
        *,
        steps: int,
        cfg: float = 0.0,
        noise: np.ndarray,
        mask: np.ndarray | None = None,
        slice_prompt: bool = True,
    ) -> np.ndarray:
        """执行单个 chunk 的完整 V5 CFM Euler ODE 积分。

        参数:
            condition: ``[1, T, 512]``（或 ``[T, 512]``）条件特征。
            prompt: ``[1, mel_ch, P]``（或 ``[mel_ch, P]``）参考 mel。
            steps: Euler 积分步数（必须 > 0）。
            cfg: CFG 系数；仅当 ``cfg > 1e-5`` 时运行负分支。
            noise: ``[1, mel_ch, T]`` 或 ``[mel_ch, T]`` 的标准正态噪声（未乘温度）。
            mask: 可选 ``[1, T]``（或 ``[T]``）掩码，仅用于 ``cfm_step_masked.onnx``。
            slice_prompt: 为 True 时返回去掉 prompt 后的 ``[1, mel_ch, T - P]``；
                为 False 时返回完整 ``[1, mel_ch, T]``。
        """
        if steps <= 0:
            raise ValueError(f"steps 必须为正整数: got {steps}")

        cond_arr = np.ascontiguousarray(condition, dtype=np.float32)
        if cond_arr.ndim == 2:
            cond_arr = cond_arr[None]
        if cond_arr.ndim != 3 or cond_arr.shape[0] != 1:
            raise ValueError(f"condition 形状非法: got {cond_arr.shape}, expected (1, T, C)")
        frames = cond_arr.shape[1]

        prompt_arr = np.ascontiguousarray(prompt, dtype=np.float32)
        if prompt_arr.ndim == 2:
            prompt_arr = prompt_arr[None]
        if (
            prompt_arr.ndim != 3
            or prompt_arr.shape[0] != 1
            or prompt_arr.shape[1] != self.mel_channels
        ):
            raise ValueError(
                f"prompt 形状非法: got {prompt_arr.shape}, "
                f"expected (1, {self.mel_channels}, P)"
            )
        prompt_len = prompt_arr.shape[2]
        if prompt_len > frames:
            raise ValueError(
                f"prompt 长度 ({prompt_len}) 超过 condition 帧数 ({frames})"
            )

        noise_arr = np.asarray(noise, dtype=np.float32)
        if noise_arr.ndim == 2:
            noise_arr = noise_arr[None]
        if noise_arr.shape != (1, self.mel_channels, frames):
            raise ValueError(
                f"noise 形状不匹配: got {noise_arr.shape}, "
                f"expected (1, {self.mel_channels}, {frames})"
            )

        prompt_x = np.zeros((1, self.mel_channels, frames), dtype=np.float32)
        if prompt_len > 0:
            prompt_x[:, :, :prompt_len] = prompt_arr
        static, negative_static = self.compute_static(prompt_x, cond_arr)

        x = np.array(noise_arr, dtype=np.float32, copy=True) * np.float32(self.temperature)
        if prompt_len > 0:
            x[:, :, :prompt_len] = 0.0

        step_size = np.float32(1.0 / steps)
        cfg_rate = np.float32(cfg)
        use_cfg = float(cfg) > CFG_EPSILON

        for idx in range(steps):
            t = np.float32(idx) * step_size
            velocity = self.step(x, t, static, mask=mask)
            if use_cfg:
                vneg = self.step(x, t, negative_static, mask=mask)
                velocity = velocity + cfg_rate * (velocity - vneg)
            x = x + step_size * velocity
            if prompt_len > 0:
                x[:, :, :prompt_len] = 0.0

        if slice_prompt:
            return np.ascontiguousarray(x[:, :, prompt_len:], dtype=np.float32)
        return np.ascontiguousarray(x, dtype=np.float32)
