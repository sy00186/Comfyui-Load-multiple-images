"""
ComfyUI-Vates-BatchLoader：Rust (`dct-core`/PyO3) 驱动的至多 9 张批量图像载入节点。
"""

from __future__ import annotations

from .loader_node import VatesBatchImageLoader

NODE_CLASS_MAPPINGS = {
    "VatesBatchImageLoader": VatesBatchImageLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VatesBatchImageLoader": "Vates · Batch Image Loader (Rust / 9 slots)",
}


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
