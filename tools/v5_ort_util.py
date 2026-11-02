"""v5 工具之间共用的 ORT 小工具（仅为兼容带/不带 mask 输入的 cfm_step）。

新导出的 ``cfm_step.onnx`` 多一个 ``mask`` 输入（float32 ``[1, T]``，1=真实帧）：
它是"定长桶 padding"能成立的依据——填充帧被上游 Attention 的 bool attn_mask 屏蔽，
结果与不填充等价。老模型没有该输入，这里按会话自动判断。
"""

from __future__ import annotations

import numpy as np

_MASK_CACHE: dict = {}


def cfm_needs_mask(session) -> bool:
    key = id(session)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = any(i.name == "mask" for i in session.get_inputs())
    return _MASK_CACHE[key]


def cfm_feed(session, x, prompt_x, t, condition, mask=None):
    """构造 cfm_step 的输入字典；带 mask 的模型自动补全（默认全 1）。"""
    feed = {"x": x, "prompt_x": prompt_x, "t": t, "condition": condition}
    if cfm_needs_mask(session):
        frames = np.asarray(x).shape[-1]
        feed["mask"] = (np.ones((1, frames), np.float32) if mask is None else mask)
    return feed
