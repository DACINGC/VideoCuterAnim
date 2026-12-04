"""写出 PNG 序列帧与精灵表。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def save_png(path: str | Path, rgba: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(
        path, format="PNG", compress_level=9, optimize=False
    )


def save_gif(path: str | Path, frames: list[np.ndarray], fps: float) -> None:
    """把统一尺寸的 RGBA 帧写成循环播放、透明背景的 GIF。"""
    if not frames:
        raise ValueError("没有可导出的帧")
    images = [_rgba_to_gif_frame(frame) for frame in frames]
    duration = max(20, int(round(1000 / max(float(fps), 0.1))))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
        disposal=2,
        transparency=255,
        optimize=False,
    )


def _rgba_to_gif_frame(rgba: np.ndarray) -> Image.Image:
    image = Image.fromarray(np.ascontiguousarray(rgba), "RGBA")
    alpha = image.getchannel("A")
    # GIF 只有 1 位透明，半透明收成硬边。255 号调色板留给透明。
    paletted = image.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=255)
    transparent = Image.eval(alpha, lambda a: 255 if a < 128 else 0)
    paletted.paste(255, transparent)
    paletted.info["transparency"] = 255
    paletted.info["disposal"] = 2
    return paletted


def export_sequence(
    frames: list[np.ndarray],
    out_dir: str | Path,
    stem: str,
    fps: float,
    export_gif: bool = True,
) -> Path:
    root = Path(out_dir) / stem
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("没有可导出的帧")
    # 上一次导出的帧可能更多，先清掉，否则会和 sheet.json 的帧数对不上
    for old in frames_dir.glob("frame_*.png"):
        old.unlink(missing_ok=True)
    h, w = frames[0].shape[:2]
    for i, frame in enumerate(frames):
        if frame.shape[0] != h or frame.shape[1] != w:
            raise ValueError("序列帧尺寸不一致")
        save_png(frames_dir / f"frame_{i:04d}.png", frame)
    sheet, cols, rows = pack_sheet(frames)
    save_png(root / "sheet.png", sheet)
    if export_gif:
        save_gif(root / "preview.gif", frames, fps)
    else:
        (root / "preview.gif").unlink(missing_ok=True)
    meta = {
        "image": "sheet.png",
        "frame_width": w,
        "frame_height": h,
        "count": len(frames),
        "columns": cols,
        "rows": rows,
        "fps": float(fps),
    }
    if export_gif:
        meta["gif"] = "preview.gif"
    (root / "sheet.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return root


def pack_sheet(frames: list[np.ndarray]) -> tuple[np.ndarray, int, int]:
    n = len(frames)
    h, w = frames[0].shape[:2]
    cols = min(n, max(1, math.ceil(math.sqrt(n))))
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * h, cols * w, 4), dtype=np.uint8)
    for i, frame in enumerate(frames):
        r, c = divmod(i, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = frame
    return sheet, cols, rows
