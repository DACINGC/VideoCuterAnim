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


def export_sequence(
    frames: list[np.ndarray],
    out_dir: str | Path,
    stem: str,
    fps: float,
) -> Path:
    root = Path(out_dir) / stem
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("没有可导出的帧")
    h, w = frames[0].shape[:2]
    for i, frame in enumerate(frames):
        if frame.shape[0] != h or frame.shape[1] != w:
            raise ValueError("序列帧尺寸不一致")
        save_png(frames_dir / f"frame_{i:04d}.png", frame)
    sheet, cols, rows = pack_sheet(frames)
    save_png(root / "sheet.png", sheet)
    meta = {
        "image": "sheet.png",
        "frame_width": w,
        "frame_height": h,
        "count": len(frames),
        "columns": cols,
        "rows": rows,
        "fps": float(fps),
    }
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
