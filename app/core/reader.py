"""视频抽帧。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float

    @property
    def stem(self) -> str:
        return Path(self.path).stem


class VideoSource:
    def __init__(self, path: str | Path) -> None:
        self.path = str(Path(path).resolve())
        if not Path(self.path).is_file():
            raise FileNotFoundError(f"找不到视频：{self.path}")
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开视频：{self.path}")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if fps > 1e-3 else 24.0
        self.frame_count = max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if self.frame_count <= 0:
            self.frame_count = 1
        self.duration = self.frame_count / self.fps

    @property
    def info(self) -> VideoInfo:
        return VideoInfo(
            path=self.path,
            width=self.width,
            height=self.height,
            fps=self.fps,
            frame_count=self.frame_count,
            duration=self.duration,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def sample_indices(self, target_fps: float, max_frames: int = 0) -> list[int]:
        fps = max(0.1, float(target_fps or self.fps))
        step = self.fps / fps
        if step < 1:
            step = 1.0
        indices: list[int] = []
        t = 0.0
        while t < self.frame_count:
            idx = int(round(t))
            if idx >= self.frame_count:
                idx = self.frame_count - 1
            if not indices or indices[-1] != idx:
                indices.append(idx)
            t += step
        if not indices:
            indices = [0]
        if max_frames and max_frames > 0:
            indices = indices[:max_frames]
        return indices

    def read_frame(self, index: int) -> np.ndarray:
        """返回 BGR uint8。"""
        index = int(np.clip(index, 0, max(0, self.frame_count - 1)))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for i in range(index + 1):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"读取第 {index} 帧失败")
                if i == index:
                    break
        return frame

    def iter_sampled(self, indices: list[int]):
        """按时间顺序顺序解码，避免关键帧寻址偏差。"""
        want = set(indices)
        if not want:
            return
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{self.path}")
        try:
            i = 0
            remaining = set(want)
            while remaining:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if i in remaining:
                    remaining.remove(i)
                    yield i, frame
                i += 1
        finally:
            cap.release()


def sample_indices(info: VideoInfo, target_fps: float, max_frames: int = 0) -> list[int]:
    dummy = VideoSource.__new__(VideoSource)
    dummy.fps = info.fps
    dummy.frame_count = info.frame_count
    return VideoSource.sample_indices(dummy, target_fps, max_frames)
