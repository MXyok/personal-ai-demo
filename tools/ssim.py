"""SSIM（结构相似度）计算工具：纯 numpy 实现，无 scikit-image / opencv 依赖。

对外提供三件事：

* :func:`ssim_image` —— 两张同尺寸图片的 SSIM（灰度，或 RGB 三通道取平均）；
* :func:`score_many` —— 参考图 vs 一批图片的批量打分（支持多进程 + 进度回调）；
* :func:`write_scores_csv` / :func:`read_scores_csv` —— 打分结果 CSV 读写。

实现与 skimage.metrics.structural_similarity(gaussian_weights=True) 对齐：
11×11 高斯窗、sigma=1.5、总体协方差（非无偏）、data_range=255，实测误差 < 1e-5。

``tools/lock_filter.py``（锁屏筛选）复用本模块，保证全项目只有一套 SSIM 实现。
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, Sequence

# 多进程 + numpy/BLAS 的关键设置：每个工作进程只允许 1 个 BLAS 线程。
# 否则 8 个进程会各自拉起 16 个 OpenBLAS 线程（共 128 个）在 16 核上自旋争抢，
# 实测会让整批计算慢 20 倍以上。必须在 import numpy 之前设置。
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from PIL import Image  # noqa: E402

SUPPORTED_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 工作进程内的只读共享状态（由 _init_worker 初始化；fork 下写时复制，几乎零开销）
_REF: np.ndarray | None = None
_KERNEL: np.ndarray | None = None
_COLOR: bool = False
_SCALE: float = 1.0


# ---------------------------------------------------------------------------
# 基础实现
# ---------------------------------------------------------------------------
def gaussian_kernel(window: int = 11, sigma: float = 1.5) -> np.ndarray:
    """一维高斯核（已归一化）；二维核由横、纵两次可分离卷积等价得到。"""
    if window < 3 or window % 2 == 0:
        raise ValueError("window 必须是 >=3 的奇数")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0")
    x = np.arange(window, dtype=np.float32) - (window - 1) / 2.0
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return (kernel / kernel.sum()).astype(np.float32)


def _conv_rows(a: np.ndarray, kernel: np.ndarray, block: int = 128) -> np.ndarray:
    """沿 axis=1 做可分离卷积；按行分块，避免滑动窗口一次占满内存。"""
    pad = kernel.size // 2
    padded = np.pad(a, ((0, 0), (pad, pad)), mode="reflect")
    out = np.empty_like(a)
    for start in range(0, a.shape[0], block):
        window = sliding_window_view(padded[start:start + block], kernel.size, axis=1)
        out[start:start + block] = np.tensordot(window, kernel, axes=([-1], [0]))
    return out


def _conv_axis(a: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    if axis == 1:
        return _conv_rows(a, kernel)
    # 沿行方向卷积：转置后复用按行实现
    return np.ascontiguousarray(_conv_rows(np.ascontiguousarray(a.T), kernel).T)


def gaussian_blur(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """二维高斯模糊（先横后纵），等价于 window×window 的二维高斯核。"""
    return _conv_axis(_conv_axis(a, kernel, 1), kernel, 0)


def ssim_gray(a: np.ndarray, b: np.ndarray, kernel: np.ndarray,
              data_range: float = 255.0) -> float:
    """单通道 SSIM（Wang et al. 2004 定义，总体协方差）。"""
    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)

    mu_a = gaussian_blur(a, kernel)
    mu_b = gaussian_blur(b, kernel)
    sigma_aa = gaussian_blur(a * a, kernel) - mu_a * mu_a
    sigma_bb = gaussian_blur(b * b, kernel) - mu_b * mu_b
    sigma_ab = gaussian_blur(a * b, kernel) - mu_a * mu_b

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_aa + sigma_bb + c2)
    return float(np.mean(numerator / denominator))


def ssim_image(a: np.ndarray, b: np.ndarray, kernel: np.ndarray,
               color: bool = False) -> float:
    """同尺寸图片的 SSIM：灰度单通道；彩色取 R/G/B 三通道平均。"""
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"尺寸不一致：{a.shape[:2]} vs {b.shape[:2]}")
    if not color:
        return ssim_gray(a, b, kernel)
    return float(np.mean([ssim_gray(a[..., c], b[..., c], kernel) for c in range(3)]))


# ---------------------------------------------------------------------------
# 读图
# ---------------------------------------------------------------------------
def load_image(path: str | Path, scale: float = 1.0, color: bool = False) -> np.ndarray:
    """统一读图口径：转灰度/彩色，按 scale 缩放，返回 uint8 数组（H×W 或 H×W×3）。"""
    with Image.open(path) as im:
        im = im.convert("RGB" if color else "L")
        if scale != 1.0:
            size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
            im = im.resize(size, Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def resize_array(arr: np.ndarray, width: int, height: int, color: bool) -> np.ndarray:
    """尺寸与参考图不一致时，缩放到参考图尺寸（Lanczos）。"""
    im = Image.fromarray(arr, mode="RGB" if color else "L")
    im = im.resize((width, height), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 单张打分（工作进程入口）
# ---------------------------------------------------------------------------
def init_worker(reference: str, scale: float, color: bool,
                window: int, sigma: float) -> None:
    global _REF, _KERNEL, _COLOR, _SCALE
    _REF = load_image(reference, scale, color)
    _KERNEL = gaussian_kernel(window, sigma)
    _COLOR = color
    _SCALE = scale


def score_one(path: str) -> dict:
    """计算单张图与参考图的 SSIM；异常收敛为 error 字段，绝不中断整批。"""
    try:
        arr = load_image(path, _SCALE, _COLOR)
        height, width = arr.shape[:2]
        resized = False
        if arr.shape[:2] != _REF.shape[:2]:
            arr = resize_array(arr, _REF.shape[1], _REF.shape[0], _COLOR)
            resized = True
        score = ssim_image(arr, _REF, _KERNEL, _COLOR)
        return {"path": path, "ssim": score, "width": width, "height": height,
                "resized": resized, "error": None}
    except Exception as exc:  # noqa: BLE001 - 单张坏图不影响整批
        return {"path": path, "ssim": None, "width": 0, "height": 0,
                "resized": False, "error": f"{type(exc).__name__}: {exc}"}


def score_image(reference: str | Path, image: str | Path, *,
                scale: float = 1.0, color: bool = False,
                window: int = 11, sigma: float = 1.5) -> float:
    """单进程计算两张图的 SSIM（调试/测试用）。"""
    ref = load_image(reference, scale, color)
    arr = load_image(image, scale, color)
    if arr.shape[:2] != ref.shape[:2]:
        arr = resize_array(arr, ref.shape[1], ref.shape[0], color)
    return ssim_image(arr, ref, gaussian_kernel(window, sigma), color)


# ---------------------------------------------------------------------------
# 批量打分
# ---------------------------------------------------------------------------
def score_many(reference: str | Path,
               paths: Sequence[str | Path],
               *,
               scale: float = 1.0,
               color: bool = False,
               window: int = 11,
               sigma: float = 1.5,
               jobs: int = 1,
               on_result: Callable[[dict], None] | None = None) -> list[dict]:
    """参考图 vs 一批图片，返回与 ``paths`` 等长的结果列表。

    ``on_result`` 每完成一张回调一次（主进程线程内），用于实时进度显示。
    ``jobs`` 为工作进程数；1 表示当前进程顺序计算。
    """
    items = [str(p) for p in paths]
    if not items:
        return []

    results: list[dict] = []
    if jobs <= 1:
        init_worker(str(reference), scale, color, window, sigma)
        for path in items:
            result = score_one(path)
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results

    methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork") if "fork" in methods else mp.get_context()
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=ctx,
        initializer=init_worker,
        initargs=(str(reference), scale, color, window, sigma),
    ) as pool:
        futures = [pool.submit(score_one, path) for path in items]
        try:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                if on_result is not None:
                    on_result(result)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            raise
    return results


# ---------------------------------------------------------------------------
# 分数 CSV
# ---------------------------------------------------------------------------
SCORE_FIELDS = ["path", "ssim", "resized", "width", "height", "error"]


def write_scores_csv(path: str | Path, results: Iterable[dict]) -> Path:
    """写打分 CSV（UTF-8-SIG，Excel 直接打开不乱码）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(SCORE_FIELDS)
        for item in results:
            writer.writerow([
                item["path"],
                "" if item["ssim"] is None else f"{item['ssim']:.6f}",
                int(item["resized"]),
                item["width"],
                item["height"],
                item["error"] or "",
            ])
    return target


def read_scores_csv(path: str | Path) -> dict[str, float]:
    """读打分 CSV，返回 ``{绝对路径: ssim}``；坏行/无分数行自动跳过。"""
    target = Path(path)
    scores: dict[str, float] = {}
    if not target.is_file():
        return scores
    with target.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            value = (row.get("ssim") or "").strip()
            key = (row.get("path") or "").strip()
            if not key or not value:
                continue
            try:
                scores[key] = float(value)
            except ValueError:
                continue
    return scores
