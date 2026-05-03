# ComfyUI-Vates-BatchLoader

面向 **RunningHub / ComfyUI 工作台**的 **Rust 驱动**批量图像载入扩展。所有实现被限制在本仓库目录树内——包括一份独立的 **`dct-core`** 源码副本，以便于构建与原版 Vates `.dct` 管线 **并行共存**。

## 设计要点

### 硬核 9 张上限（防爆）

- **前端**：`image_count` 为 `INT`，**`min=1`**、**`max=9`**，ComfyUI 侧无法通过滑块绕过。
- **Python**：解析 `upload_batch` 时一旦发现 **多于 9 条**有效条目立即 **`ValueError` 拒绝**，避免显存与工作流过载。
- **Rust**：并行解码入口再次校验 **`1 ≤ N ≤ 9`**。
- **输出拓扑**：恒定 **9 路 `IMAGE`** 接线端（`RETURN_TYPES` / `RETURN_NAMES` 写死）；未使用的路由返回 **\(1×1×3)** 的全零占位张量，降低下游显存压力。

### 性能路径

| 层级 | 行为 |
|------|------|
| **I/O** | 每张图为 `BufReader` + `ImageReader`，流式解码再 Resize。 |
| **并行** | 使用 **Rayon** 对索引 `0..N`（`IndexedParallelIterator`）并行解码；输出顺序与原路径序列一致。 |
| **缩放 / 归一化** | `image`/`imageops::resize`，`Triangle` 滤波 → **RGB**，线性缩放到 **`[0,1]`**，布局 **NHWC** `float32`。 |
| **Python / PyTorch** | PyO3 一次性返还 **C 连续** `numpy.ndarray` **`(N,H,W,3)`**；节点内 `torch.from_numpy(...)` **共享缓冲区**映射为 `torch`，避免额外整块 `memcpy`。 |

### RunningHub / 工作台兼容

节点类 **`VatesBatchImageLoader`** 设置：

- `OUTPUT_NODE = True` —— 可直接挂作 **输出预览**；
- **`RETURN_TYPES` × 9**：`IMAGE`；
- **`RETURN_NAMES`**：`img_1` … `img_9`；
- `CATEGORY = "Vates/Batch"`，`FUNCTION = "process_batch"`。

可选输入 **`upload_batch`** 附带 `{"image_upload_batch": True}` 元数据，留给托管端挂载批量控件；仍可识别逗号/换行分割的 **`STRING`**式路径列表。

---

## 安装

1. 安装 [**Rust toolchain**](https://rustup.rs/)。
2. 在本扩展下的 **`dct-core`** 目录执行：

   ```bash
   python install.py
   ```

   这会 **release 编译并**将对齐后的 `vates_core` 原生二进制复制到 `dct-core` 根目录，供 Python `import`。

3. 重启 **ComfyUI**。

---

## 与上游 `dct-core` 的关系

此处 **`dct-core`** 为上游仓库的快照拷贝，Cargo / `pyproject` 版本在副本内升为 **`0.1.2`**，并新增 **`load_images_batch_normalized`**（见 `python_binding.rs`）。

若你已单独安装原版 `vates_core==0.1.1`，本扩展通过 **插件内路径**加载自身 **`0.1.2`** 模块与符号，避免覆盖全局安装（具体行为取决于 `PYTHONPATH` /导入顺序）。

---

## 开源许可

与原项目一致：**MIT OR Apache-2.0**（见副本内 `dct-core/README.md`、`Cargo.toml`、`pyproject.toml`）。
