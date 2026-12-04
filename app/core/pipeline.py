"""预览单帧与整段导出。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Callable, Literal

import cv2
import numpy as np

from app.core.ai_matte import DEFAULT_MODEL, ai_matte
from app.core.chroma import (
    chroma_matte,
    estimate_key_color,
    remove_green_pixels,
    suppress_spill,
)
from app.core.export import export_sequence
from app.core.frames import (
    AlignMode,
    BBox,
    apply_crop,
    canvas_spec,
    clean_alpha,
    feather_alpha,
    opaque_bbox,
    add_outline,
    denoise_sprite,
    fit_export_height,
    pixelate_rgba,
    place_on_canvas,
    resize_max,
)
from app.core.reader import VideoSource

ProgressFn = Callable[[int, int, str], None]
MatteMode = Literal["chroma", "ai"]


@dataclass
class Settings:
    matte_mode: MatteMode = "ai"
    chroma_color: tuple[int, int, int] = (0, 177, 64)
    hue_tol: int = 18
    sat_tol: int = 80
    val_tol: int = 80
    feather: int = 2
    ai_model: str = DEFAULT_MODEL
    target_fps: float = 12.0
    crop_rect: BBox | None = None
    align: AlignMode = "keep_position"
    padding: int = 4
    pixelate: bool = True
    target_height: int = 128
    palette_colors: int = 24
    hard_alpha: bool = True
    min_alpha: int = 16
    despeckle: int = 1
    spill_strength: int = 80
    choke: int = 1
    strip_green: bool = False
    strip_green_strength: int = 70
    denoise_pixels: int = 0
    denoise_color: int = 0
    frame_scale: int = 100
    outline: bool = False
    outline_color: tuple[int, int, int] = (0, 0, 0)
    outline_width: float = 2.0
    outline_opacity: float = 100.0
    outline_gradient: float = 70.0
    manual_key: bool = False
    export_gif: bool = True
    max_frames: int = 0


def resolve_key(bgr: np.ndarray, settings: Settings) -> tuple[int, int, int]:
    if settings.matte_mode == "chroma" or settings.manual_key:
        return settings.chroma_color
    return estimate_key_color(bgr)


def matte_frame(bgr: np.ndarray, settings: Settings) -> tuple[np.ndarray, tuple[int, int, int]]:
    cropped = apply_crop(bgr, settings.crop_rect)
    key = resolve_key(cropped, settings)
    if settings.matte_mode == "chroma":
        rgba = chroma_matte(
            cropped,
            key_rgb=key,
            hue_tol=settings.hue_tol,
            sat_tol=settings.sat_tol,
            val_tol=settings.val_tol,
            feather=0,
        )
    else:
        rgba = ai_matte(cropped, settings.ai_model)
    rgba = suppress_spill(rgba, key, settings.spill_strength, settings.choke)
    rgba = feather_alpha(rgba, settings.feather)
    rgba = clean_alpha(
        rgba,
        int(np.clip(settings.min_alpha, 0, 128)),
        int(np.clip(settings.despeckle, 0, 6)),
    )
    if settings.strip_green:
        rgba = remove_green_pixels(rgba, settings.strip_green_strength)
    return rgba, key


def compose_frames(
    mattes: list[np.ndarray],
    keys: list[tuple[int, int, int]],
    settings: Settings,
) -> list[np.ndarray]:
    bboxes = [opaque_bbox(m) for m in mattes]
    fh, fw = mattes[0].shape[:2]
    cw, ch, union = canvas_spec(bboxes, settings.padding, settings.align, (fw, fh))
    placed: list[np.ndarray] = []
    for matte, bbox, key in zip(mattes, bboxes, keys):
        canvas = place_on_canvas(
            matte, bbox, cw, ch, settings.align, settings.padding, union
        )
        placed.append(style_placed(canvas, key, settings))
    return placed


def process_single(
    bgr: np.ndarray,
    settings: Settings,
    canvas_wh: tuple[int, int] | None = None,
    union: BBox | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]:
    """返回 (抠像RGBA, 裁切后的原分辨率, 最终画面, 幕布色)。"""
    rgba, key = matte_frame(bgr, settings)
    bbox = opaque_bbox(rgba)
    h, w = rgba.shape[:2]
    if canvas_wh is None:
        cw, ch, union = canvas_spec([bbox], settings.padding, settings.align, (w, h))
    else:
        cw, ch = canvas_wh
    placed = place_on_canvas(
        rgba, bbox, cw, ch, settings.align, settings.padding, union
    )
    return rgba, placed, style_placed(placed, key, settings), key


def output_height(source_height: int, settings: Settings) -> int:
    """按缩放比例得到这一帧的目标高度。100% 就是当前处理结果的大小。"""
    if settings.pixelate:
        base = settings.target_height if settings.target_height > 0 else source_height
    else:
        base = source_height
    return max(1, int(round(base * max(settings.frame_scale, 1) / 100)))


def style_placed(
    placed: np.ndarray,
    key: tuple[int, int, int],
    settings: Settings,
) -> np.ndarray:
    """从已经裁好的一帧生成最终画面。改缩放时只走这一步，不用重新抠像。"""
    height = output_height(placed.shape[0], settings)
    if settings.pixelate:
        image = pixelate_rgba(
            placed,
            height,
            settings.palette_colors,
            settings.hard_alpha,
        )
        image = suppress_spill(image, key, settings.spill_strength, 0)
    elif height != placed.shape[0]:
        image = fit_export_height(placed, height, False)
    else:
        image = placed
    image = denoise_sprite(
        image,
        int(np.clip(settings.denoise_pixels, 0, 48)),
        settings.denoise_color,
    )
    if settings.strip_green:
        image = remove_green_pixels(image, settings.strip_green_strength)
    if settings.outline:
        image = add_outline(
            image,
            settings.outline_color,
            settings.outline_width,
            settings.outline_opacity,
            settings.outline_gradient,
        )
    return image


def export_video(
    video_path: str | Path,
    settings: Settings,
    out_dir: str | Path,
    cancel: Event | None = None,
    progress: ProgressFn | None = None,
    stem: str | None = None,
) -> Path:
    """导出单个视频。stem 用来指定输出文件夹名，批量导出时避免同名互相覆盖。"""
    def report(cur: int, total: int, msg: str) -> None:
        if progress:
            progress(cur, total, msg)

    def cancelled() -> bool:
        return bool(cancel and cancel.is_set())

    source = VideoSource(video_path)
    try:
        indices = source.sample_indices(settings.target_fps, settings.max_frames)
        mattes, keys = _read_mattes(
            source, indices, settings, cancelled, report, len(indices) * 3, "抠像"
        )
        if cancelled():
            raise InterruptedError("已取消")
        total = max(1, len(indices) * 3)
        report(len(indices), total, "计算统一画布")
        placed = compose_frames(mattes, keys, settings)
        report(len(indices) * 2, total, "写出 PNG 和 GIF" if settings.export_gif else "写出 PNG")
        root = export_sequence(
            placed,
            out_dir,
            stem or Path(source.path).stem,
            settings.target_fps,
            export_gif=settings.export_gif,
        )
        report(total, total, "完成")
        return root
    finally:
        source.close()


def _read_mattes(
    source: VideoSource,
    indices: list[int],
    settings: Settings,
    cancelled: Callable[[], bool],
    report: ProgressFn,
    total: int,
    label: str,
) -> tuple[list[np.ndarray], list[tuple[int, int, int]]]:
    mattes: list[np.ndarray] = []
    keys: list[tuple[int, int, int]] = []

    def take(i: int, bgr: np.ndarray) -> None:
        report(i, total, f"{label} {i + 1}/{len(indices)}")
        rgba, key = matte_frame(bgr, settings)
        mattes.append(rgba)
        keys.append(key)

    for i, (_idx, bgr) in enumerate(source.iter_sampled(indices)):
        if cancelled():
            raise InterruptedError("已取消")
        take(i, bgr)
    if len(mattes) != len(indices):
        mattes.clear()
        keys.clear()
        for i, idx in enumerate(indices):
            if cancelled():
                raise InterruptedError("已取消")
            take(i, source.read_frame(idx))
    if not mattes:
        raise RuntimeError("没有读到任何帧")
    return mattes, keys


def measure_layout(
    video_path: str | Path,
    settings: Settings,
    cancel: Event | None = None,
    progress: ProgressFn | None = None,
) -> tuple[tuple[int, int], BBox | None]:
    """算出全片共用的裁切框。预览和导出都用它，避免每帧各自缩放。"""

    def report(cur: int, total: int, msg: str) -> None:
        if progress:
            progress(cur, total, msg)

    def cancelled() -> bool:
        return bool(cancel and cancel.is_set())

    source = VideoSource(video_path)
    try:
        indices = source.sample_indices(settings.target_fps, settings.max_frames)
        bboxes: list[BBox | None] = []
        fw = fh = 0
        total = len(indices)

        def take(i: int, bgr: np.ndarray) -> None:
            nonlocal fw, fh
            report(i, total, f"统一裁切 {i + 1}/{total}")
            rgba, _key = matte_frame(bgr, settings)
            fh, fw = rgba.shape[:2]
            bboxes.append(opaque_bbox(rgba))

        for i, (_idx, bgr) in enumerate(source.iter_sampled(indices)):
            if cancelled():
                raise InterruptedError("已取消")
            take(i, bgr)
        if len(bboxes) != len(indices):
            bboxes.clear()
            for i, idx in enumerate(indices):
                if cancelled():
                    raise InterruptedError("已取消")
                take(i, source.read_frame(idx))
        if not bboxes:
            raise RuntimeError("没有读到任何帧")
        cw, ch, union = canvas_spec(bboxes, settings.padding, settings.align, (fw, fh))
        return (cw, ch), union
    finally:
        source.close()


def render_preview(
    video_path: str | Path,
    settings: Settings,
    cancel: Event | None = None,
    progress: ProgressFn | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """返回播放用的 (原片 RGB, 抠像 RGBA, 导出帧)。原片和抠像已缩小。"""

    def report(cur: int, total: int, msg: str) -> None:
        if progress:
            progress(cur, total, msg)

    def cancelled() -> bool:
        return bool(cancel and cancel.is_set())

    source = VideoSource(video_path)
    try:
        indices = source.sample_indices(settings.target_fps, settings.max_frames)
        total = max(1, len(indices) * 2)
        origs: list[np.ndarray] = []
        mattes: list[np.ndarray] = []
        keys: list[tuple[int, int, int]] = []

        def take(i: int, bgr: np.ndarray) -> None:
            report(i, total, f"准备动画 {i + 1}/{len(indices)}")
            origs.append(resize_max(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 480))
            rgba, key = matte_frame(bgr, settings)
            mattes.append(rgba)
            keys.append(key)

        for i, (_idx, bgr) in enumerate(source.iter_sampled(indices)):
            if cancelled():
                raise InterruptedError("已取消")
            take(i, bgr)
        if len(mattes) != len(indices):
            origs.clear()
            mattes.clear()
            keys.clear()
            for i, idx in enumerate(indices):
                if cancelled():
                    raise InterruptedError("已取消")
                take(i, source.read_frame(idx))
        if not mattes:
            raise RuntimeError("没有读到任何帧")
        report(len(indices), total, "对齐画布")
        pixels = compose_frames(mattes, keys, settings)
        display = [resize_max(m, 480) for m in mattes]
        report(total, total, "可以播放")
        return origs, display, pixels
    finally:
        source.close()
