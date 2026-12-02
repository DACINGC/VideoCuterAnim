"""AI 去背景（rembg）。"""

from __future__ import annotations

import os
import ssl
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

_LOCK = threading.Lock()
_SESSIONS: dict[str, object] = {}


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    label: str
    scene: str
    size_mb: int
    urls: tuple[str, ...]


def _gh(filename: str) -> str:
    return f"https://github.com/danielgatis/rembg/releases/download/v0.0.0/{filename}"


def _hf(filename: str) -> tuple[str, str]:
    base = filename
    return (
        f"https://hf-mirror.com/fofr/comfyui/resolve/main/rembg/{base}",
        f"https://huggingface.co/fofr/comfyui/resolve/main/rembg/{base}",
    )


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "isnet-anime",
        "ISNet Anime · 动漫 / 立绘 / 游戏角色",
        "适合二次元、立绘、绿幕上的卡通角色。头发缝里不容易把幕布认成身体。处理这类视频时优先用它。",
        168,
        (*_hf("isnet-anime.onnx"), _gh("isnet-anime.onnx")),
    ),
    ModelSpec(
        "isnet-general-use",
        "ISNet 通用 · 照片 / 实物",
        "适合真实照片、商品、风景中的主体。不针对绿幕动漫：头发缝里会留下幕布色，需要配合「去溢色」，或改用 ISNet Anime。",
        170,
        (
            "https://hf-mirror.com/skillsafe-ai/isnet-general-use/resolve/main/isnet-general-use.onnx",
            "https://huggingface.co/skillsafe-ai/isnet-general-use/resolve/main/isnet-general-use.onnx",
            _gh("isnet-general-use.onnx"),
        ),
    ),
    ModelSpec(
        "u2net",
        "U2Net · 通用，速度均衡",
        "适合普通照片和物体，速度和质量比较均衡。卡通绿幕不是它的强项。",
        168,
        (*_hf("u2net.onnx"), _gh("u2net.onnx")),
    ),
    ModelSpec(
        "u2net_human_seg",
        "U2Net 人像 · 真人",
        "适合真人出镜。不要用于立绘或卡通角色，轮廓会抠坏。",
        168,
        (*_hf("u2net_human_seg.onnx"), _gh("u2net_human_seg.onnx")),
    ),
    ModelSpec(
        "u2netp",
        "U2Net 轻量 · 快速预览",
        "模型只有约 4MB，适合先快速看构图。边缘较粗，正式导出建议换上面的模型。",
        4,
        (*_hf("u2netp.onnx"), _gh("u2netp.onnx")),
    ),
    ModelSpec(
        "birefnet-general-lite",
        "BiRefNet Lite · 精细边缘",
        "适合发丝、薄纱这类细边缘。约 220MB，逐帧比 ISNet 慢，绿幕溢色仍要用「去溢色」清掉。镜像上没有这份权重，会从 GitHub 下载。",
        220,
        (
            "https://ghfast.top/https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
            "https://gh-proxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
            _gh("BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"),
        ),
    ),
)

DEFAULT_MODEL = "isnet-anime"


def model_spec(model_id: str) -> ModelSpec:
    for spec in MODELS:
        if spec.model_id == model_id:
            return spec
    return MODELS[0]


def models_dir() -> Path:
    root = Path(__file__).resolve().parents[2]
    path = root / ".models"
    path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("U2NET_HOME", str(path))
    return path


class AIMatteError(RuntimeError):
    pass


@dataclass
class DownloadState:
    seq: int = 0
    active: bool = False
    message: str = ""
    done: int = 0
    total: int = 0


_STATUS_LOCK = threading.Lock()
_STATUS = DownloadState()


def download_state() -> DownloadState:
    with _STATUS_LOCK:
        return DownloadState(
            _STATUS.seq, _STATUS.active, _STATUS.message, _STATUS.done, _STATUS.total
        )


def _publish(message: str, done: int = 0, total: int = 0, active: bool = True) -> None:
    global _STATUS
    with _STATUS_LOCK:
        _STATUS = DownloadState(_STATUS.seq + 1, active, message, done, total)
    print(message, flush=True)


def _model_path(name: str) -> Path:
    return models_dir() / "models" / name / f"{name}.onnx"


def _http_download(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    host = urlparse(url).netloc or url
    last_error: Exception | None = None
    for unverified in (False, True):
        try:
            ctx = (
                ssl._create_unverified_context()
                if unverified
                else ssl.create_default_context()
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "VideoCuterAnim/1.0"}
            )
            _publish(f"正在连接 {host}，下载 {label}…")
            with urllib.request.urlopen(req, context=ctx, timeout=20) as resp, tmp.open(
                "wb"
            ) as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_note = 0.0
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if now - last_note >= 0.4:
                        last_note = now
                        _publish(_progress_text(label, host, done, total), done, total)
            size = tmp.stat().st_size if tmp.exists() else 0
            if size < 1_000_000:
                raise AIMatteError(f"模型文件过小：{size} 字节")
            tmp.replace(dest)
            _publish(f"{label} 下载完成", size, size or total, active=False)
            return
        except Exception as exc:
            last_error = exc
            _publish(f"{host} 下载失败，尝试下一个地址", active=False)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise AIMatteError(f"下载模型失败：{last_error}") from last_error


def _progress_text(label: str, host: str, done: int, total: int) -> str:
    done_mb = done / (1024 * 1024)
    if total > 0:
        total_mb = total / (1024 * 1024)
        pct = min(100, int(done * 100 / total))
        return f"正在下载 {label}：{done_mb:.1f} / {total_mb:.1f} MB（{pct}%）· {host}"
    return f"正在下载 {label}：{done_mb:.1f} MB · {host}"


def model_ready(name: str) -> bool:
    path = _model_path(name)
    return path.is_file() and path.stat().st_size > 1_000_000


def ensure_model(name: str) -> Path:
    path = _model_path(name)
    if model_ready(name):
        return path
    spec = model_spec(name) if any(m.model_id == name for m in MODELS) else None
    urls = spec.urls if spec else ()
    label = spec.label.split("·")[0].strip() if spec else name
    last_error: Exception | None = None
    for url in urls:
        try:
            _http_download(url, path, label)
            return path
        except Exception as exc:
            last_error = exc
    raise AIMatteError(f"无法下载 AI 模型 {name}。{last_error}") from last_error


def get_session(model: str = DEFAULT_MODEL):
    models_dir()
    name = model or DEFAULT_MODEL
    with _LOCK:
        session = _SESSIONS.get(name)
        if session is not None:
            return session
        try:
            from rembg import new_session
        except Exception as exc:  # pragma: no cover - 环境问题
            raise AIMatteError(
                "未安装 rembg。请先运行：pip install -r requirements.txt"
            ) from exc
        try:
            ensure_model(name)
            session = new_session(name)
        except AIMatteError:
            raise
        except Exception as exc:
            raise AIMatteError(
                f"无法加载 AI 模型 {name}。首次使用需联网下载（约 170MB）。\n{exc}"
            ) from exc
        _SESSIONS[name] = session
        return session


def ai_matte(bgr: np.ndarray, model: str = DEFAULT_MODEL) -> np.ndarray:
    """返回 RGBA。"""
    from rembg import remove

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    session = get_session(model)
    with _LOCK:
        out = remove(rgb, session=session)
    if isinstance(out, np.ndarray):
        arr = out
    else:
        arr = np.array(out)
    if arr.ndim != 3:
        raise AIMatteError("AI 抠像输出异常")
    if arr.shape[2] == 3:
        rgba = np.dstack([arr, np.full(arr.shape[:2], 255, dtype=np.uint8)])
        return rgba
    if arr.shape[2] == 4:
        return arr
    raise AIMatteError(f"不支持的通道数：{arr.shape[2]}")
