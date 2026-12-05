"""批量队列：扫描视频、探测信息、逐个导出。

界面层只负责显示状态，真正的循环在这里跑，这样批量导出和单个导出走同一条路。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from typing import Callable, Iterable

import cv2
import numpy as np

from app.core.frames import BBox, resize_max
from app.core.pipeline import Settings, export_video
from app.core.reader import VideoSource

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
SKIPPED = "skipped"


@dataclass
class BatchItem:
    """队列里的一条任务。裁切框和幕布色按视频各存一份，其余参数全队列共用。"""

    path: str
    name: str
    checked: bool = True
    status: str = PENDING
    message: str = ""
    progress: int = 0
    out_root: str = ""
    crop_rect: BBox | None = None
    crop_enabled: bool = False
    chroma_color: tuple[int, int, int] = (0, 177, 64)
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    frame_count: int = 0
    thumb: np.ndarray | None = None
    error: str = ""
    prep_state: str = ""
    prep_progress: int = 0
    baked_crop_rect: BBox | None = None
    baked_crop_enabled: bool = False
    baked_chroma: tuple[int, int, int] | None = None

    @property
    def probed(self) -> bool:
        return self.width > 0 and self.height > 0

    def info_text(self) -> str:
        if not self.probed:
            return "读取中…" if not self.error else "无法打开"
        return f"{self.width}×{self.height} · {self.fps:.0f}fps · {self.duration:.1f}s"


@dataclass
class BatchSummary:
    total: int = 0
    done: int = 0
    failed: int = 0
    skipped: int = 0
    cancelled: int = 0

    def text(self) -> str:
        parts = [f"完成 {self.done}/{self.total}"]
        if self.failed:
            parts.append(f"失败 {self.failed}")
        if self.skipped:
            parts.append(f"跳过 {self.skipped}")
        if self.cancelled:
            parts.append(f"取消 {self.cancelled}")
        return " · ".join(parts)


def scan_paths(paths: Iterable[str | Path]) -> list[str]:
    """把文件和文件夹展开成去重后的视频路径列表。文件夹会递归扫描。"""
    found: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = sorted(p for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            candidates = [path]
        else:
            continue
        for candidate in candidates:
            if candidate.suffix.lower() not in VIDEO_EXTS:
                continue
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            key = str(resolved).casefold()
            if key in seen:
                continue
            seen.add(key)
            found.append(str(resolved))
    return found


def probe_item(item: BatchItem, thumb_side: int = 96) -> BatchItem:
    """读出尺寸、时长，并取中间一帧当缩略图。打不开时把原因写进 item。"""
    source = VideoSource(item.path)
    try:
        item.width = source.width
        item.height = source.height
        item.fps = source.fps
        item.duration = source.duration
        item.frame_count = source.frame_count
        try:
            frame = source.read_frame(max(0, source.frame_count // 2))
            item.thumb = resize_max(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), thumb_side)
        except Exception:
            item.thumb = None
    finally:
        source.close()
    return item


def unique_stem(stem: str, used: set[str]) -> str:
    """同名视频分到不同文件夹，避免后一个把前一个的导出结果盖掉。"""
    if stem not in used:
        used.add(stem)
        return stem
    index = 2
    while f"{stem}_{index}" in used:
        index += 1
    name = f"{stem}_{index}"
    used.add(name)
    return name


def item_settings(base: Settings, item: BatchItem) -> Settings:
    """全队列共用的参数 + 这条视频整理时用的裁切框和幕布色。

    界面上改过但还没重新整理的裁切和取色不参与导出，这样导出和画面一致。
    """
    if item.baked_chroma is not None:
        chroma = tuple(int(channel) for channel in item.baked_chroma)
        crop = item.baked_crop_rect if item.baked_crop_enabled else None
    else:
        chroma = tuple(int(channel) for channel in item.chroma_color)
        crop = item.crop_rect if item.crop_enabled else None
    return replace(base, crop_rect=crop, chroma_color=chroma)


def export_items(
    items: list[BatchItem],
    base: Settings,
    out_dir: str | Path,
    cancel: Event | None = None,
    skip_done: bool = False,
    on_start: Callable[[int], None] | None = None,
    on_progress: Callable[[int, int, int, str], None] | None = None,
    on_done: Callable[[int], None] | None = None,
) -> BatchSummary:
    """按顺序导出。一个失败不影响后面的继续跑。"""
    summary = BatchSummary(total=len(items))
    used: set[str] = set()
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    def stopped() -> bool:
        return bool(cancel and cancel.is_set())

    for index, item in enumerate(items):
        if stopped():
            if item.status in (PENDING, RUNNING):
                item.status = CANCELLED
                item.message = "已取消"
                summary.cancelled += 1
                if on_done:
                    on_done(index)
            continue

        if (
            skip_done
            and item.status == DONE
            and item.out_root
            and Path(item.out_root).is_dir()
        ):
            item.status = SKIPPED
            item.message = "已导出，跳过"
            item.progress = 100
            summary.skipped += 1
            if on_done:
                on_done(index)
            continue

        item.status = RUNNING
        item.progress = 0
        item.message = ""
        item.error = ""
        if on_start:
            on_start(index)

        stem = unique_stem(Path(item.path).stem, used)
        try:
            root = export_video(
                item.path,
                item_settings(base, item),
                out_dir,
                cancel=cancel,
                progress=(
                    (lambda cur, total, msg, i=index: on_progress(i, cur, total, msg))
                    if on_progress
                    else None
                ),
                stem=stem,
            )
            if stopped():
                item.status = CANCELLED
                item.message = "已取消"
                summary.cancelled += 1
            else:
                item.status = DONE
                item.progress = 100
                item.out_root = str(root)
                item.message = "完成"
                summary.done += 1
        except InterruptedError:
            item.status = CANCELLED
            item.message = "已取消"
            summary.cancelled += 1
        except Exception as exc:  # noqa: BLE001 - 单个失败不能中断整批
            item.status = FAILED
            item.error = str(exc)
            item.message = str(exc)
            summary.failed += 1
        if on_done:
            on_done(index)
    return summary
