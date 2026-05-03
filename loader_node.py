"""
Vates Rust 并行批量载入图片 → 恒定 9 路 IMAGE 输出（RunningHub `OUTPUT_NODE`）。
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import folder_paths
import numpy as np
import torch

logger = logging.getLogger(__name__)

_BATCH_ROOT = Path(__file__).resolve().parent
_DCT_CORE = _BATCH_ROOT / "dct-core"
if _DCT_CORE.is_dir() and str(_DCT_CORE) not in sys.path:
    sys.path.insert(0, str(_DCT_CORE))


def _pick_vates_core():
    """从本插件内 `dct-core` 对齐目录加载 `vates_core`（与同目录下的 `dct-core/install.py` 对齐产物一致）。"""
    import importlib.util

    for cand in ("vates_core.pyd", "vates_core.so"):
        p = _DCT_CORE / cand
        if not p.is_file():
            continue
        spec = importlib.util.spec_from_file_location("vates_batch_vates_core_ext", p)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    if str(_DCT_CORE) not in sys.path:
        sys.path.insert(0, str(_DCT_CORE))
    import vates_core as vc  # type: ignore

    return vc


try:
    vates_core = _pick_vates_core()
except ImportError:
    vates_core = None  # type: ignore[misc, assignment]


def _input_roots() -> list[Path]:
    try:
        raw = folder_paths.folder_names_and_paths["input"][0]
    except (KeyError, IndexError):
        return []
    return [Path(p).expanduser().resolve() for p in raw if isinstance(p, (str, os.PathLike)) and str(p)]


def _flatten_upload(upload_batch: Any) -> list[str]:
    """将工作台上传字段规整为至多 9 条（相对 input 文件名或磁盘路径）；超额即拒绝。"""
    if upload_batch is None:
        return []
    parts: list[str] = []

    def gather(v: Any) -> None:
        if v is None:
            return
        if isinstance(v, (list, tuple, set)):
            for x in v:
                gather(x)
            return
        s = str(v).strip()
        if not s:
            return
        if "," in s and "\n" not in s:
            chunks = [t.strip() for t in s.split(",") if t.strip()]
            if len(chunks) > 1:
                parts.extend(chunks)
                return
        for line in s.splitlines():
            t = line.strip()
            if t:
                parts.append(t)

    gather(upload_batch)

    uniq: list[str] = []
    seen: set[str] = set()
    for p in parts:
        norm = os.path.normpath(str(p))
        low = norm.lower()
        if low in seen:
            continue
        seen.add(low)
        uniq.append(norm)
    if len(uniq) > 9:
        raise ValueError(
            "上传条目超过硬性上限 9 —— BatchLoader 已拒绝执行，与工作流/UI 防爆策略一致。"
        )
    return uniq


def resolve_disk_paths(names: list[str]) -> list[Path]:
    roots = _input_roots()
    resolved: list[Path] = []
    for raw in names:
        pth = Path(os.path.expandvars(os.path.expanduser(raw)))
        if pth.exists() and pth.is_file():
            resolved.append(pth.resolve())
            continue
        hits: list[Path] = []
        for base in roots:
            bp = base / raw
            if bp.is_file():
                hits.append(bp.resolve())
                break
        if not hits:
            raise FileNotFoundError(f"找不到图像：`{raw}`（已遍历 ComfyUI input 目录）。")
        resolved.append(hits[0])
    return resolved


def _empty_slot() -> torch.Tensor:
    return torch.zeros((1, 1, 1, 3), dtype=torch.float32)


class VatesBatchImageLoader:
    """Rust (**Rayon** + **`BufReader`**) 解码缩放；恒定 **9** 槽 IMAGE；占位张量 **1×1×3**。

    **`torch.from_numpy`** 直接从 Rust 下发的 contiguous **`float32`** 缓冲构造张量以实现与 PyTorch 的缓冲共享。
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict:  # noqa: N802
        return {
            "required": {
                "image_count": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 9,
                        "step": 1,
                        "tooltip": "本条图使用张数上限（硬编码 1–9）；应与实际上传一并考虑，取更小者。",
                    },
                ),
                "width": (
                    "INT",
                    {
                        "default": 512,
                        "min": 1,
                        "max": 8192,
                        "tooltip": "对齐缩放目标宽（Rust / Triangle）",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 512,
                        "min": 1,
                        "max": 8192,
                        "tooltip": "对齐缩放目标高",
                    },
                ),
            },
            "optional": {
                "upload_batch": (
                    [],
                    {
                        "image_upload_batch": True,
                        "tooltip": "批量上传控件（RunningHub / 工作台）。最多采纳 9 条。",
                    },
                ),
            },
        }

    RETURN_TYPES = (
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
    )
    RETURN_NAMES = ("img_1", "img_2", "img_3", "img_4", "img_5", "img_6", "img_7", "img_8", "img_9")
    FUNCTION = "process_batch"
    OUTPUT_NODE = True
    CATEGORY = "Vates/Batch"

    def process_batch(
        self,
        image_count: int,
        width: int,
        height: int,
        upload_batch: Any = None,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        if vates_core is None:
            raise RuntimeError(
                f"原生扩展不可用。请在 {_DCT_CORE} 目录执行：`python install.py`，然后重启 ComfyUI。"
            )

        raw_names = _flatten_upload(upload_batch)
        if not raw_names:
            raise RuntimeError("未检测到上传图像：`upload_batch` 为空（需要 1–9 张）。")

        ic = max(1, min(9, int(image_count)))
        n_take = min(ic, len(raw_names), 9)
        subset = raw_names[:n_take]

        disks = resolve_disk_paths(subset)
        str_paths = [str(p) for p in disks]

        arr_f = vates_core.load_images_batch_normalized(
            str_paths,
            max(1, int(height)),
            max(1, int(width)),
        )
        stack = np.ascontiguousarray(arr_f, dtype=np.float32)

        n_loaded = stack.shape[0]
        assert n_loaded == len(str_paths)

        outs: list[torch.Tensor] = []
        for i in range(9):
            if i < n_take and i < stack.shape[0]:
                slab = np.ascontiguousarray(stack[i], dtype=np.float32)
                tens = torch.from_numpy(slab).unsqueeze(0)
                outs.append(tens.contiguous())
                continue

            outs.append(_empty_slot())

        if ic > len(raw_names):
            logger.info(
                "`image_count=%s` 大于实际上传 `%s`，已仅载入前 `%s` 张。",
                ic,
                len(raw_names),
                n_take,
            )

        return tuple(outs)


__all__ = ["VatesBatchImageLoader"]
