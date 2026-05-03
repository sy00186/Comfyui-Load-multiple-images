//! 并行解码 + Resize + 线性归一化至 HWC **`[0,1]`** f32，打包为 **`NHWC`** 一块连续缓冲区。
//! 每张图：`BufReader` 流式读文件；并行索引 `0..N` → 输出顺序与原路径顺序一致。
//!
//! 说明：**「零拷贝至 PyTorch」** 需在 Python 侧对返回的 contiguous `numpy` 缓冲执行
//! `torch.from_numpy(ndarray)`，由 PyTorch 直接映射缓冲区（不写回则避免 `detach().clone()` 破坏共享）。

use image::ImageReader;
use image::imageops::{self, FilterType};
use rayon::prelude::*;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

#[inline]
fn map_io(e: std::io::Error) -> String {
    format!("I/O：{e}")
}

#[inline]
fn map_img(e: image::ImageError) -> String {
    format!("图像解码：{e}")
}

pub fn load_one_hwc_normalized(path: &Path, oh: u32, ow: u32) -> Result<Vec<f32>, String> {
    let f = File::open(path).map_err(map_io)?;
    let reader = BufReader::new(f);
    let dyn_img = ImageReader::new(reader)
        .with_guessed_format()
        .map_err(|e| map_io(e))?
        .decode()
        .map_err(map_img)?;
    let rgb = dyn_img.to_rgb8();
    let resized = imageops::resize(&rgb, ow, oh, FilterType::Triangle);

    let h = resized.height() as usize;
    let w = resized.width() as usize;
    let scale = 1.0_f32 / 255.0_f32;
    let mut out = vec![0.0_f32; h * w * 3];
    for (i, pix) in resized.pixels().enumerate() {
        let base = i * 3;
        let p = pix.0;
        out[base] = p[0] as f32 * scale;
        out[base + 1] = p[1] as f32 * scale;
        out[base + 2] = p[2] as f32 * scale;
    }
    Ok(out)
}

/// `1 <= paths.len() <= 9`。返回 **`flatten(NHWC)`** 连续 f32，`N = paths.len()`。
pub fn load_batch_packed_nhwc(paths: &[PathBuf], oh: u32, ow: u32) -> Result<Vec<f32>, String> {
    let npaths = paths.len();
    if npaths == 0 {
        return Err(String::from("路径列表不能为空"));
    }
    if npaths > 9 {
        return Err(format!("至多 9 张图片，收到 {npaths}"));
    }

    let h_us = oh as usize;
    let w_us = ow as usize;
    let slab = h_us
        .checked_mul(w_us)
        .and_then(|x| x.checked_mul(3))
        .ok_or_else(|| String::from("H*W*3 乘法溢出 usize"))?;

    let row_results: Vec<Result<Vec<f32>, String>> = (0usize..npaths)
        .into_par_iter()
        .map(|idx| load_one_hwc_normalized(paths[idx].as_path(), oh, ow))
        .collect();

    let rows: Vec<Vec<f32>> = row_results.into_iter().collect::<Result<Vec<_>, String>>()?;

    let total = slab
        .checked_mul(rows.len())
        .ok_or_else(|| String::from("N*H*W*3 溢出 usize"))?;

    let mut out = vec![0.0_f32; total];
    let mut pos = 0usize;
    for v in rows {
        if v.len() != slab {
            return Err(String::from("解码行尺寸与对齐目标不一致"));
        }
        let end = pos + slab;
        out[pos..end].copy_from_slice(&v);
        pos = end;
    }

    Ok(out)
}
