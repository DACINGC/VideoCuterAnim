"""主窗口：预览、参数、预设与后台导出。"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app.core.ai_matte import MODELS, download_state, model_ready, model_spec
from app.core.batch import (
    DONE,
    FAILED,
    PENDING,
    BatchItem,
    BatchSummary,
    export_items,
    probe_item,
    scan_paths,
)
from app.core.frames import BBox, composite_checker, magnify_pixels
from app.core.profiles import (
    clean_profile_name,
    coerce_settings,
    default_output_dir,
    load_store,
    save_store,
)
from app.core.pipeline import (
    Settings,
    measure_layout,
    process_single,
    render_preview,
    style_placed,
)
from app.core.reader import VideoSource
from app.ui.queue_panel import QueuePanel

VIDEO_FILTER = "视频 (*.mp4 *.mov *.avi *.mkv *.webm *.m4v);;所有文件 (*.*)"

STYLESHEET = """
QMainWindow, QWidget { background: #1e1f22; color: #e8e8ea; font-size: 13px; }
QLabel { color: #e8e8ea; }
QGroupBox {
    border: 1px solid #3a3d42; border-radius: 6px;
    margin-top: 10px; padding: 10px 8px 8px 8px; font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #c5c8ce; }
QPushButton {
    background: #3d4553; border: none; padding: 7px 12px; border-radius: 5px; color: #f2f2f4;
}
QPushButton:hover { background: #4d586a; }
QPushButton:pressed { background: #323946; }
QPushButton:disabled { background: #2a2d33; color: #777; }
QPushButton#exportBtn {
    background: #2f7fd1; font-weight: 700; padding: 10px; font-size: 14px;
}
QPushButton#exportBtn:hover { background: #3b8fe6; }
QPushButton#presetBtn { background: #355a4a; padding: 6px 8px; }
QPushButton#presetBtn:hover { background: #3f6d59; }
QLabel#degree { font-weight: 700; min-width: 36px; }
QPushButton#playBtn { background: #2f7d4a; font-weight: 700; padding: 8px 18px; }
QPushButton#playBtn:hover { background: #3c9a5d; }
QPushButton#modeAi, QPushButton#modeChroma {
    padding: 10px 8px; font-size: 14px; font-weight: 700; border: 2px solid #3a3d42;
}
QPushButton#modeAi:checked {
    background: #1d6cbd; color: white; border: 2px solid #8ec5ff;
}
QPushButton#modeChroma:checked {
    background: #1f8a4c; color: white; border: 2px solid #7dffb2;
}
QLineEdit, QComboBox {
    background: #2b2e33; border: 1px solid #454a52; border-radius: 4px;
    padding: 4px 6px; color: #f0f0f2; min-height: 22px;
}
QSpinBox, QDoubleSpinBox {
    background: #2b2e33; border: 1px solid #454a52; border-radius: 4px;
    padding: 2px 20px 2px 6px; color: #f0f0f2; min-height: 24px;
}
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid #454a52;
    background: #3a404a;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border-left: 1px solid #454a52;
    border-top: 1px solid #454a52;
    background: #3a404a;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background: #4d586a;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid #d5d7dc;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #d5d7dc;
}
QSlider::groove:horizontal { height: 6px; background: #3a3d42; border-radius: 3px; }
QSlider::handle:horizontal {
    width: 14px; height: 14px; margin: -5px 0; background: #6ea8e8; border-radius: 7px;
}
QProgressBar {
    background: #2b2e33; border: 1px solid #454a52; border-radius: 4px;
    text-align: center; height: 18px;
}
QProgressBar::chunk { background: #2f7fd1; border-radius: 3px; }
QScrollArea { border: none; }
QStatusBar { background: #18191c; color: #aaa; }
QTreeWidget {
    background: #24262b; border: 1px solid #3a3d42; border-radius: 5px;
    alternate-background-color: #282b30; outline: none;
}
QTreeWidget::item { padding: 4px 2px; border-bottom: 1px solid #2e3136; }
QTreeWidget::item:selected { background: #2c4a6e; }
QTreeWidget::item:hover { background: #2b3038; }
QHeaderView::section {
    background: #2b2e33; color: #b8bcc4; border: none;
    border-bottom: 1px solid #3a3d42; padding: 4px 6px; font-weight: 600;
}
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    width: 15px; height: 15px; border: 1px solid #5a606b; border-radius: 3px;
    background: #2b2e33;
}
QCheckBox::indicator:checked { background: #2f7fd1; border-color: #6ea8e8; }
QPushButton#dangerBtn { background: #5a3a3a; }
QPushButton#dangerBtn:hover { background: #6e4646; }
"""


class PanelInputGuard(QObject):
    """滚轮只滚动设置栏。在数字上按住左右拖可以改值。"""

    def __init__(self, scroll: QScrollArea) -> None:
        super().__init__(scroll)
        self._scroll = scroll
        self._drag: QAbstractSpinBox | None = None
        self._origin_x = 0.0
        self._origin_value = 0.0
        self._dragging = False

    def eventFilter(self, watched, event) -> bool:  # noqa: ANN001
        kind = event.type()
        if kind == QEvent.Type.Wheel and isinstance(watched, (QAbstractSpinBox, QComboBox, QSlider)):
            QApplication.sendEvent(self._scroll.viewport(), event)
            return True
        if not isinstance(watched, QAbstractSpinBox):
            return False
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            if event.position().x() >= watched.width() - 20:
                return False
            self._drag = watched
            self._origin_x = event.globalPosition().x()
            self._origin_value = float(watched.value())
            self._dragging = False
            return False
        if (
            kind == QEvent.Type.MouseMove
            and self._drag is watched
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            delta = event.globalPosition().x() - self._origin_x
            if abs(delta) < 5:
                return False
            self._dragging = True
            step = float(watched.singleStep()) or 1.0
            watched.setValue(self._origin_value + (delta / 8.0) * step)
            return True
        if kind == QEvent.Type.MouseButtonRelease and self._drag is watched:
            consumed = self._dragging
            self._drag = None
            self._dragging = False
            return consumed
        return False


def numpy_to_qimage(arr: np.ndarray) -> QImage:
    """转成 Qt 自己持有的图。RGB 行宽不对齐时，Windows 上直接绘制会闪退。"""
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        gray = np.ascontiguousarray(arr)
        image = QImage(gray.data, w, h, int(gray.strides[0]), QImage.Format.Format_Grayscale8)
        return image.copy()
    if arr.shape[2] == 3:
        rgba = np.dstack([arr, np.full((h, w), 255, np.uint8)])
    else:
        rgba = arr[:, :, :4]
    rgba = np.ascontiguousarray(rgba)
    image = QImage(
        rgba.data, w, h, int(rgba.strides[0]), QImage.Format.Format_RGBA8888
    )
    return image.copy()


class ImageView(QWidget):
    colorPicked = Signal(int, int, int)
    cropCommitted = Signal(object)

    def __init__(self, title: str, interactive: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._title = title
        self._interactive = interactive
        self._rgb: np.ndarray | None = None
        self._placeholder = "等待视频"
        self.pick_mode = False
        self.crop_mode = False
        self.crop_rect: BBox | None = None
        self._drag_start: tuple[int, int] | None = None
        self._drag_end: tuple[int, int] | None = None
        self._dst = QRect()
        self.setMinimumSize(220, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        if interactive:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self._rgb = None
        self.update()

    def set_image(self, rgb: np.ndarray | None) -> None:
        self._rgb = None if rgb is None else np.ascontiguousarray(rgb)
        self.update()

    def set_crop_rect(self, rect: BBox | None) -> None:
        self.crop_rect = rect
        self.update()

    def set_title(self, title: str) -> None:
        self._title = title
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(420, 280)

    def _map_to_image(self, pos: QPoint) -> tuple[int, int] | None:
        if self._rgb is None or self._dst.isEmpty():
            return None
        x = pos.x() - self._dst.x()
        y = pos.y() - self._dst.y()
        if x < 0 or y < 0 or x >= self._dst.width() or y >= self._dst.height():
            return None
        ih, iw = self._rgb.shape[:2]
        ix = int(x * iw / self._dst.width())
        iy = int(y * ih / self._dst.height())
        ix = min(max(ix, 0), iw - 1)
        iy = min(max(iy, 0), ih - 1)
        return ix, iy

    def paintEvent(self, event) -> None:  # noqa: ANN001
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 25, 28))
        painter.setPen(QColor(90, 94, 102))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        painter.setPen(QColor(160, 164, 172))
        painter.drawText(10, 18, self._title)

        if self._rgb is None:
            painter.setPen(QColor(120, 124, 130))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        ih, iw = self._rgb.shape[:2]
        avail = self.rect().adjusted(8, 24, -8, -8)
        if avail.width() <= 1 or avail.height() <= 1:
            return
        scale = min(avail.width() / iw, avail.height() / ih)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        x = avail.x() + (avail.width() - dw) // 2
        y = avail.y() + (avail.height() - dh) // 2
        self._dst = QRect(x, y, dw, dh)
        pix = QPixmap.fromImage(numpy_to_qimage(self._rgb))
        painter.drawPixmap(self._dst, pix)

        def draw_box(rect: BBox, color: QColor) -> None:
            rx, ry, rw, rh = rect
            sx = self._dst.x() + rx * self._dst.width() / iw
            sy = self._dst.y() + ry * self._dst.height() / ih
            sw = rw * self._dst.width() / iw
            sh = rh * self._dst.height() / ih
            painter.setPen(QPen(color, 2))
            painter.drawRect(QRect(int(sx), int(sy), int(sw), int(sh)))

        if self.crop_rect:
            draw_box(self.crop_rect, QColor(80, 220, 120))
        if self._drag_start and self._drag_end:
            x0, y0 = self._drag_start
            x1, y1 = self._drag_end
            box = (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
            draw_box(box, QColor(240, 200, 70))

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if not self._interactive or event.button() != Qt.MouseButton.LeftButton:
            return
        mapped = self._map_to_image(event.position().toPoint())
        if mapped is None:
            return
        if self.pick_mode:
            ix, iy = mapped
            rgb = self._rgb[iy, ix]
            self.colorPicked.emit(int(rgb[0]), int(rgb[1]), int(rgb[2]))
            return
        if self.crop_mode:
            self._drag_start = mapped
            self._drag_end = mapped
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001
        if not self._drag_start:
            return
        mapped = self._map_to_image(event.position().toPoint())
        if mapped:
            self._drag_end = mapped
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001
        if not self._drag_start or not self._drag_end:
            self._drag_start = None
            return
        x0, y0 = self._drag_start
        x1, y1 = self._drag_end
        self._drag_start = None
        self._drag_end = None
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w < 4 or h < 4:
            self.update()
            return
        rect = (min(x0, x1), min(y0, y1), w, h)
        self.crop_rect = rect
        self.cropCommitted.emit(rect)
        self.update()


class BatchWorker(QThread):
    """按顺序导出整批视频。单个失败不影响后面的。"""

    itemStarted = Signal(int)
    itemProgress = Signal(int, int, int, str)
    itemFinished = Signal(int)
    allFinished = Signal(object)

    def __init__(
        self,
        items: list[BatchItem],
        settings: Settings,
        out_dir: str,
        skip_done: bool,
    ) -> None:
        super().__init__()
        self.items = items
        self.settings = settings
        self.out_dir = out_dir
        self.skip_done = skip_done
        self._cancel = Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            summary = export_items(
                self.items,
                self.settings,
                self.out_dir,
                cancel=self._cancel,
                skip_done=self.skip_done,
                on_start=lambda i: self.itemStarted.emit(i),
                on_progress=lambda i, c, t, m: self.itemProgress.emit(i, c, t, m),
                on_done=lambda i: self.itemFinished.emit(i),
            )
        except Exception as exc:  # noqa: BLE001 - 兜底，不能让线程静默死掉
            summary = BatchSummary(total=len(self.items), failed=len(self.items))
            for item in self.items:
                if item.status not in (DONE, FAILED):
                    item.status = FAILED
                    item.message = str(exc)
                    item.error = str(exc)
        self.allFinished.emit(summary)


class ProbeWorker(QThread):
    """后台读每个视频的尺寸、时长和缩略图，避免导入大文件夹时卡住界面。"""

    probed = Signal(int)

    def __init__(self, items: list[tuple[int, BatchItem]]) -> None:
        super().__init__()
        self._jobs = items
        self._cancel = Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        for index, item in self._jobs:
            if self._cancel.is_set():
                return
            try:
                probe_item(item)
            except Exception as exc:  # noqa: BLE001
                item.error = str(exc)
                item.status = FAILED
                item.message = f"无法打开：{exc}"
            self.probed.emit(index)


class PreviewWorker(QThread):
    ready = Signal(int, object, object, object)
    failed = Signal(int, str)

    def __init__(
        self,
        gen: int,
        bgr: np.ndarray,
        settings: Settings,
        orig_rgb: np.ndarray,
        layout: tuple | None = None,
    ) -> None:
        super().__init__()
        self.gen = gen
        self.bgr = bgr
        self.settings = settings
        self.orig_rgb = orig_rgb
        self.layout = layout
        self.placed: np.ndarray | None = None
        self.key_color = (0, 0, 0)

    def run(self) -> None:
        try:
            if self.layout:
                canvas_wh, union = self.layout
                matted, placed, pix, key_color = process_single(
                    self.bgr, self.settings, canvas_wh, union
                )
            else:
                matted, placed, pix, key_color = process_single(self.bgr, self.settings)
            self.placed = placed
            self.key_color = key_color
            self.ready.emit(self.gen, self.orig_rgb, matted, pix)
        except Exception as exc:
            self.failed.emit(self.gen, str(exc))


class LayoutWorker(QThread):
    ready = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, video_path: str, settings: Settings, key: tuple) -> None:
        super().__init__()
        self.video_path = video_path
        self.settings = settings
        self.key = key
        self._cancel = Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            canvas_wh, union = measure_layout(
                self.video_path, self.settings, cancel=self._cancel
            )
            if self._cancel.is_set():
                return
            self.ready.emit(self.key, canvas_wh, union)
        except InterruptedError:
            return
        except Exception as exc:
            self.failed.emit(str(exc))


class PlaybackWorker(QThread):
    progressed = Signal(int, int, str)
    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, video_path: str, settings: Settings, key: tuple = ()) -> None:
        super().__init__()
        self.video_path = video_path
        self.settings = settings
        self.key = key
        self._cancel = Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            clip = render_preview(
                self.video_path,
                self.settings,
                cancel=self._cancel,
                progress=lambda c, t, m: self.progressed.emit(c, t, m),
            )
            if self._cancel.is_set():
                return
            self.ready.emit(clip)
        except InterruptedError:
            return
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("视频抠像裁剪 · 批量序列帧导出")
        self.resize(1600, 900)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLESHEET)

        self._video: VideoSource | None = None
        self._indices: list[int] = []
        self._items: list[BatchItem] = []
        self._current: BatchItem | None = None
        self._batch: BatchWorker | None = None
        self._batch_rows: list[int] = []
        self._batch_done = 0
        self._probe: ProbeWorker | None = None
        self._preview: PreviewWorker | None = None
        self._preview_gen = 0
        self._crop: BBox | None = None
        self._chroma = (0, 177, 64)
        self._pick_armed = False
        self._clip: tuple | None = None
        self._clip_key: tuple | None = None
        self._prep_key: tuple | None = None
        self._playing = False
        self._preparing = False
        self._prep_auto = False
        self._prep: PlaybackWorker | None = None
        self._clip_cache: dict[str, tuple[tuple, tuple]] = {}
        self._prep_queue: list[str] = []
        self._interrupted_path: str | None = None
        self._baked: dict[str, object] | None = None
        self._applying_config = False
        self._prep_forced = False
        self._layout: tuple | None = None
        self._saved_layout_key: tuple | None = None
        self._layout_worker: LayoutWorker | None = None
        self._retired_threads: list[QThread] = []
        self._base_frame: np.ndarray | None = None
        self._base_color: tuple[int, int, int] | None = None
        self._base_index = -1
        self._base_matte_key: tuple | None = None

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._run_preview)
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._pump_prep)
        self._resume_timer = QTimer(self)
        self._resume_timer.setSingleShot(True)
        self._resume_timer.timeout.connect(self._resume_interrupted)
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._play_tick)
        self._download_seq = 0
        self._download_timer = QTimer(self)
        self._download_timer.timeout.connect(self._poll_download)
        self._download_timer.start(400)
        self._store = load_store()
        self._profile_timer = QTimer(self)
        self._profile_timer.setSingleShot(True)
        self._profile_timer.timeout.connect(self._persist_last)

        self._build_ui()
        self._applying_config = True
        if self._store.last:
            self._apply_snapshot(self._store.last)
            self._status("已恢复上次的设置。将视频拖入窗口，或点击打开")
        else:
            self._apply_preset("pixel")
        self._applying_config = False
        self._baked = self._processing_snapshot()
        self._refresh_config_banner()
        self._persist_last()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        # 左：批量队列 + 批量导出
        self.queue = QueuePanel()
        self.queue.setMinimumWidth(330)
        self.queue.setMaximumWidth(460)
        self.queue.out_dir.setText(default_output_dir())
        self.queue.addFilesRequested.connect(self._open_dialog)
        self.queue.addFolderRequested.connect(self._open_folder_dialog)
        self.queue.removeRequested.connect(self._remove_selected)
        self.queue.clearRequested.connect(self._clear_queue)
        self.queue.currentChanged.connect(self._on_queue_current)
        self.queue.exportRequested.connect(self._start_batch_export)
        self.queue.cancelRequested.connect(self._cancel_export)
        self.queue.browseOutRequested.connect(self._browse_out)
        splitter.addWidget(self.queue)

        # 中：预览
        center = QWidget()
        center_l = QVBoxLayout(center)
        center_l.setContentsMargins(0, 0, 0, 0)
        self.mode_banner = QLabel("当前模式")
        self.mode_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mode_banner.setFixedHeight(40)
        center_l.addWidget(self.mode_banner)
        self.info_label = QLabel("未加载视频")
        self.info_label.setStyleSheet("color:#9aa0a8;")
        center_l.addWidget(self.info_label)
        self.config_bar = QWidget()
        self.config_bar.setObjectName("configBar")
        self.config_bar.setVisible(False)
        self.config_bar.setStyleSheet(
            "QWidget#configBar { background:#3a2f14; border:1px solid #e2b15a; border-radius:6px; }"
        )
        config_l = QHBoxLayout(self.config_bar)
        config_l.setContentsMargins(10, 6, 8, 6)
        config_l.setSpacing(8)
        self.config_note = QLabel("参数已改，画面和导出仍用上次整理的配置")
        self.config_note.setWordWrap(True)
        self.config_note.setStyleSheet("color:#f3ddb0; font-weight:600; background:transparent;")
        self.reprocess_btn = QPushButton("按当前配置重新整理")
        self.reprocess_btn.setToolTip("用右边现在的参数，把队列里的视频全部重新整理")
        self.reprocess_btn.clicked.connect(self._reprocess_with_current)
        self.restore_btn = QPushButton("恢复旧配置")
        self.restore_btn.setToolTip("把参数改回上次整理时用的配置，画面保持不变")
        self.restore_btn.clicked.connect(self._restore_baked_config)
        config_l.addWidget(self.config_note, 1)
        config_l.addWidget(self.reprocess_btn, 0)
        config_l.addWidget(self.restore_btn, 0)
        center_l.addWidget(self.config_bar)
        top_row = QHBoxLayout()
        self.view_orig = ImageView("原片", interactive=True)
        self.view_matte = ImageView("抠像")
        self.view_orig.colorPicked.connect(self._on_color_picked)
        self.view_orig.cropCommitted.connect(self._on_crop)
        top_row.addWidget(self.view_orig, 1)
        top_row.addWidget(self.view_matte, 1)
        center_l.addLayout(top_row, 2)
        self.view_pix = ImageView("像素化（最近邻放大预览）")
        center_l.addWidget(self.view_pix, 3)

        time_row = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(lambda _v: self._schedule_preview())
        self.slider.sliderPressed.connect(self._pause_for_scrub)
        self.frame_label = QLabel("0 / 0")
        time_row.addWidget(self.slider, 1)
        time_row.addWidget(self.frame_label)
        center_l.addLayout(time_row)
        play_row = QHBoxLayout()
        self.play_btn = QPushButton("播放")
        self.play_btn.setObjectName("playBtn")
        self.play_btn.clicked.connect(self._toggle_play)
        self.auto_prep_chk = QCheckBox("导入后自动整理")
        self.auto_prep_chk.setChecked(True)
        self.auto_prep_chk.setToolTip(
            "每导入一个视频就按当前设置排队整理，不用点进该视频。\n"
            "整理结果会留在这条视频上，切走再点回来直接播放。\n"
            "改了参数后，对不上的结果会失效；重新勾选会把还没整理好的视频再排队。\n"
            "关闭时只在点「播放」后整理当前视频。"
        )
        self.loop_chk = QCheckBox("循环")
        self.loop_chk.setChecked(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("总进度 %p%")
        self.progress.setFixedWidth(220)
        self.progress.setToolTip("队列里所有视频的整理总进度。每条视频自己的进度在左边队列里。")
        play_row.addWidget(self.play_btn)
        play_row.addWidget(self.auto_prep_chk)
        play_row.addWidget(self.loop_chk)
        self.auto_prep_chk.toggled.connect(self._on_auto_prep_toggled)
        play_row.addStretch(1)
        play_row.addWidget(self.progress)
        center_l.addLayout(play_row)
        splitter.addWidget(center)

        # 右：参数
        panel = self._build_panel()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        self._input_guard = PanelInputGuard(scroll)
        for box in panel.findChildren(QAbstractSpinBox):
            box.installEventFilter(self._input_guard)
            box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for box in panel.findChildren(QComboBox):
            box.installEventFilter(self._input_guard)
            box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for box in panel.findChildren(QSlider):
            box.installEventFilter(self._input_guard)
        scroll.setMinimumWidth(330)
        scroll.setMaximumWidth(420)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([360, 840, 380])

        bar = QStatusBar()
        self.setStatusBar(bar)
        self._status("把视频或文件夹拖进窗口，或在左侧点「添加视频」")

    def _build_panel(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setSpacing(8)

        preset_box = QGroupBox("一键预设")
        preset_grid = QGridLayout(preset_box)
        preset_grid.setSpacing(6)
        scene_presets = (
            ("像素角色", "pixel"),
            ("小像素", "tiny"),
            ("高清序列", "clean"),
            ("绿幕去边", "chroma"),
            ("快速预览", "fast"),
            ("真人照片", "photo"),
        )
        for i, (label, key) in enumerate(scene_presets):
            btn = QPushButton(label)
            btn.setObjectName("presetBtn")
            btn.setToolTip(self._preset_tip(key))
            btn.clicked.connect(lambda _checked=False, name=key: self._apply_preset(name))
            preset_grid.addWidget(btn, i // 2, i % 2)
        preset_note = QLabel("点一次会写入下面的全部参数。数值旁会标出当前是弱、标准还是强。")
        preset_note.setWordWrap(True)
        preset_note.setStyleSheet("color:#9aa0a8; font-weight:400;")
        preset_grid.addWidget(preset_note, 3, 0, 1, 2)
        v.addWidget(preset_box)

        config_box = QGroupBox("设置配置")
        config_l = QVBoxLayout(config_box)
        self.profile_combo = QComboBox()
        self.profile_combo.setPlaceholderText("选择已保存的配置")
        self.profile_combo.setToolTip("选择一份以前保存的参数。选中后点「加载」才会写到下面。")
        self.profile_combo.currentIndexChanged.connect(lambda _i: self._sync_profile_buttons())
        config_l.addWidget(self.profile_combo)
        config_row = QHBoxLayout()
        self.profile_save_btn = QPushButton("保存")
        self.profile_save_btn.setToolTip("把当前参数存成一份可以命名的配置")
        self.profile_save_btn.clicked.connect(self._save_named_profile)
        self.profile_load_btn = QPushButton("加载")
        self.profile_load_btn.setToolTip("把列表里选中的配置写到下面的参数")
        self.profile_load_btn.clicked.connect(self._load_named_profile)
        config_row.addWidget(self.profile_save_btn)
        config_row.addWidget(self.profile_load_btn)
        config_l.addLayout(config_row)
        config_row2 = QHBoxLayout()
        self.profile_delete_btn = QPushButton("删除")
        self.profile_delete_btn.setToolTip("删除列表里选中的配置")
        self.profile_delete_btn.clicked.connect(self._delete_named_profile)
        self.profile_reset_btn = QPushButton("恢复默认")
        self.profile_reset_btn.setToolTip(
            "回到推荐的像素角色参数。已保存的配置和导出目录会保留。"
        )
        self.profile_reset_btn.clicked.connect(self._restore_recommended)
        config_row2.addWidget(self.profile_delete_btn)
        config_row2.addWidget(self.profile_reset_btn)
        config_l.addLayout(config_row2)
        config_note = QLabel(
            "关闭窗口会记住当前参数。保存后可以留下多份，下次从列表加载。恢复默认回到推荐的像素角色参数。"
        )
        config_note.setWordWrap(True)
        config_note.setStyleSheet("color:#9aa0a8; font-weight:400;")
        config_l.addWidget(config_note)
        v.addWidget(config_box)
        self._reload_profile_combo()

        self.matte_g = QGroupBox("抠像")
        mf = QVBoxLayout(self.matte_g)
        mode_row = QHBoxLayout()
        self.btn_ai = QPushButton("AI 抠像")
        self.btn_chroma = QPushButton("色键抠像")
        self.btn_ai.setObjectName("modeAi")
        self.btn_chroma.setObjectName("modeChroma")
        self.btn_ai.setCheckable(True)
        self.btn_chroma.setCheckable(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.btn_ai)
        self.mode_group.addButton(self.btn_chroma)
        self.btn_ai.toggled.connect(self._on_mode)
        mode_row.addWidget(self.btn_ai)
        mode_row.addWidget(self.btn_chroma)
        mf.addLayout(mode_row)

        self.ai_box = QWidget()
        ai_l = QVBoxLayout(self.ai_box)
        ai_l.setContentsMargins(0, 6, 0, 0)
        self.model_combo = QComboBox()
        for spec in MODELS:
            self.model_combo.addItem(spec.label, spec.model_id)
        self.model_combo.currentIndexChanged.connect(self._on_model)
        ai_l.addWidget(self.model_combo)
        self.model_hint = QLabel("")
        self.model_hint.setWordWrap(True)
        self.model_hint.setStyleSheet("color:#c5d4c8; font-weight:400;")
        ai_l.addWidget(self.model_hint)
        mf.addWidget(self.ai_box)

        self.chroma_box = QWidget()
        chroma_form = QFormLayout(self.chroma_box)
        chroma_form.setContentsMargins(0, 6, 0, 0)
        self.hue_tol = QSpinBox()
        self.hue_tol.setRange(1, 90)
        self.hue_tol.setValue(22)
        self.sat_tol = QSpinBox()
        self.sat_tol.setRange(0, 255)
        self.sat_tol.setValue(80)
        self.val_tol = QSpinBox()
        self.val_tol.setRange(0, 255)
        self.val_tol.setValue(80)
        self.hue_degree = self._degree_label("色相容差越大，抠得越强")
        self.sat_degree = self._degree_label("饱和容差越大，越容易把相近颜色抠掉")
        self.val_degree = self._degree_label("明度容差越大，越容易把相近明暗抠掉")
        chroma_form.addRow("色相容差", self._spin_row(self.hue_tol, self.hue_degree))
        chroma_form.addRow("饱和容差", self._spin_row(self.sat_tol, self.sat_degree))
        chroma_form.addRow("明度容差", self._spin_row(self.val_tol, self.val_degree))
        mf.addWidget(self.chroma_box)

        color_row = QHBoxLayout()
        self.color_caption = QLabel("幕布取色")
        self.pick_btn = QPushButton("吸管")
        self.pick_btn.setCheckable(True)
        self.pick_btn.toggled.connect(self._toggle_pick)
        self.swatch = QPushButton()
        self.swatch.setFixedSize(36, 28)
        self.swatch.clicked.connect(self._pick_dialog)
        self._update_swatch()
        self.key_all_btn = QPushButton("用到全部")
        self.key_all_btn.setToolTip("把当前颜色应用到队列里的所有视频")
        self.key_all_btn.clicked.connect(self._apply_key_to_all)
        color_row.addWidget(self.color_caption)
        color_row.addWidget(self.pick_btn)
        color_row.addWidget(self.swatch)
        color_row.addWidget(self.key_all_btn)
        color_row.addStretch()
        mf.addLayout(color_row)
        self.manual_key = QCheckBox("AI 去溢色时使用吸取的颜色（否则自动取画面边缘）")
        self.manual_key.setStyleSheet("font-weight:400;")
        mf.addWidget(self.manual_key)

        edge_form = QFormLayout()
        self.feather = QSpinBox()
        self.feather.setRange(0, 12)
        self.feather.setValue(1)
        self.spill = QSpinBox()
        self.spill.setRange(0, 100)
        self.spill.setValue(80)
        self.choke = QSpinBox()
        self.choke.setRange(0, 6)
        self.choke.setValue(1)
        self.feather_degree = self._degree_label("羽化越大，边缘越柔")
        self.spill_degree = self._degree_label("去溢色越大，幕布色清得越狠")
        self.choke_degree = self._degree_label("收缩越大，边缘吃进去越多")
        edge_form.addRow("羽化", self._spin_row(self.feather, self.feather_degree))
        edge_form.addRow("去溢色", self._spin_row(self.spill, self.spill_degree))
        edge_form.addRow("边缘收缩", self._spin_row(self.choke, self.choke_degree))
        mf.addLayout(edge_form)
        self.strip_green = QCheckBox("去除残留绿色")
        self.strip_green.setToolTip(
            "勾选后，按消除强度把偏绿的像素变成透明。强度越高，角色身上的绿色也越容易被去掉。"
        )
        self.strip_green.toggled.connect(self._sync_green_strength)
        mf.addWidget(self.strip_green)
        self.green_strength = QSpinBox()
        self.green_strength.setRange(0, 100)
        self.green_strength.setValue(70)
        self.green_degree = self._degree_label(
            "0 只去掉很纯的绿。70 与以前勾选后的强度相同。100 会去掉所有偏绿的像素，灰色不会受影响。"
        )
        green_form = QFormLayout()
        green_form.setContentsMargins(0, 0, 0, 0)
        green_form.addRow("消除强度", self._spin_row(self.green_strength, self.green_degree))
        mf.addLayout(green_form)
        self._sync_green_strength()
        v.addWidget(self.matte_g)

        noise_g = QGroupBox("消除噪点")
        nf = QFormLayout(noise_g)
        noise_note = QLabel("淡边和蒙版碎点作用在抠像上，会参与裁切。成片碎点和颜色强度作用在最终画面上。")
        noise_note.setWordWrap(True)
        noise_note.setStyleSheet("color:#9aa0a8; font-weight:400;")
        nf.addRow(noise_note)
        self.min_alpha = QSpinBox()
        self.min_alpha.setRange(0, 128)
        self.min_alpha.setValue(16)
        self.min_alpha_degree = self._degree_label("低于这个透明度的像素会先变成全透明。数值越大，越淡的边缘越容易被清掉。")
        self.despeckle = QSpinBox()
        self.despeckle.setRange(0, 6)
        self.despeckle.setValue(1)
        self.despeckle_degree = self._degree_label(
            "清掉抠像蒙版上的细碎点和小孔。0 关闭。1 与以前的默认清理相同。再加大会多吃掉一圈细边。"
        )
        self.denoise_pixels = QSpinBox()
        self.denoise_pixels.setRange(0, 48)
        self.denoise_pixels.setValue(0)
        self.denoise_pixels_degree = self._degree_label(
            "删掉最终画面上不超过这个像素数的孤立小块，并补上同样大小的封闭小孔。"
            "0 关闭。1 只处理单像素。过大时，分开的细小部位也会被清掉。"
        )
        self.denoise_color = QSpinBox()
        self.denoise_color.setRange(0, 100)
        self.denoise_color.setValue(0)
        self.denoise_color_degree = self._degree_label(
            "把四周没有相近颜色、又和周围差很多的单点改成周围的颜色。"
            "0 关闭。细线、棋盘格和成块的颜色会保留。单像素的高光也可能被改掉。"
        )
        nf.addRow("淡边阈值", self._spin_row(self.min_alpha, self.min_alpha_degree))
        nf.addRow("蒙版碎点", self._spin_row(self.despeckle, self.despeckle_degree))
        nf.addRow("成片碎点", self._spin_row(self.denoise_pixels, self.denoise_pixels_degree))
        nf.addRow("颜色强度", self._spin_row(self.denoise_color, self.denoise_color_degree))
        v.addWidget(noise_g)

        crop_g = QGroupBox("裁切与对齐")
        cf = QFormLayout(crop_g)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setDecimals(1)
        self.fps.setValue(12)
        self.fps.valueChanged.connect(self._rebuild_timeline)
        self.fps_degree = self._degree_label("帧率越高，抽得越密")
        cf.addRow("抽帧 FPS", self._spin_row(self.fps, self.fps_degree))
        crop_row = QHBoxLayout()
        self.crop_chk = QCheckBox("手动裁切框")
        self.crop_chk.toggled.connect(self._toggle_crop)
        clear_crop = QPushButton("清除")
        clear_crop.clicked.connect(self._clear_crop)
        crop_row.addWidget(self.crop_chk)
        crop_row.addWidget(clear_crop)
        cf.addRow(crop_row)
        self.align = QComboBox()
        self.align.addItem("保持原位", "keep_position")
        self.align.addItem("底边居中", "bottom_center")
        self.align.addItem("居中", "center")
        self.align.setToolTip(
            "保持原位：全片共用同一块裁切，角色停在原片里的位置。\n"
            "底边居中和居中会按每一帧的轮廓重新摆放，原地动作会看起来在前后移动。"
        )
        cf.addRow("对齐", self.align)
        self.padding = QSpinBox()
        self.padding.setRange(0, 64)
        self.padding.setValue(4)
        cf.addRow("边距", self.padding)
        v.addWidget(crop_g)

        pix_g = QGroupBox("像素化")
        pf = QFormLayout(pix_g)
        self.pixelate = QCheckBox("启用图形压缩 / 像素化")
        self.pixelate.setChecked(True)
        pf.addRow(self.pixelate)
        self.target_h = QSpinBox()
        self.target_h.setRange(16, 1024)
        self.target_h.setValue(128)
        self.height_degree = self._degree_label("高度越低，像素化越强")
        pf.addRow("目标高度", self._spin_row(self.target_h, self.height_degree))
        self.colors = QSpinBox()
        self.colors.setRange(2, 64)
        self.colors.setValue(24)
        self.color_degree = self._degree_label("色数越少，压缩越强")
        pf.addRow("色数", self._spin_row(self.colors, self.color_degree))
        self.hard_alpha = QCheckBox("硬边透明")
        self.hard_alpha.setChecked(True)
        pf.addRow(self.hard_alpha)
        v.addWidget(pix_g)

        size_g = QGroupBox("画面大小")
        size_l = QVBoxLayout(size_g)
        self.frame_size_label = QLabel("当前每帧：尚未生成")
        self.frame_size_label.setWordWrap(True)
        size_l.addWidget(self.frame_size_label)
        scale_row = QHBoxLayout()
        self.frame_scale = QSlider(Qt.Orientation.Horizontal)
        self.frame_scale.setRange(10, 400)
        self.frame_scale.setValue(100)
        self.frame_scale.setSingleStep(5)
        self.frame_scale.setPageStep(25)
        self.frame_scale.setToolTip(
            "相对当前每帧大小等比放大或缩小。100% 是预设算出的尺寸。"
            "放大时会按更高分辨率重绘，精细度会提高；缩小则会变粗。"
        )
        self.frame_scale.valueChanged.connect(self._on_frame_scale)
        self.frame_scale_label = QLabel("100%")
        self.frame_scale_label.setMinimumWidth(48)
        scale_row.addWidget(self.frame_scale, 1)
        scale_row.addWidget(self.frame_scale_label)
        size_l.addLayout(scale_row)
        v.addWidget(size_g)

        post_g = QGroupBox("后处理")
        post = QVBoxLayout(post_g)
        self.outline = QCheckBox("边缘描边")
        self.outline.setToolTip("处理完成后再沿角色外侧描一圈，用来压住残留边缘、让轮廓更清楚。")
        post.addWidget(self.outline)
        outline_form = QFormLayout()
        color_row = QHBoxLayout()
        self.outline_swatch = QPushButton()
        self.outline_swatch.setFixedSize(36, 28)
        self.outline_swatch.clicked.connect(self._pick_outline_color)
        self._outline = (0, 0, 0)
        self._update_outline_swatch()
        color_row.addWidget(self.outline_swatch)
        color_row.addStretch(1)
        outline_form.addRow("描边颜色", color_row)
        self.outline_width = QDoubleSpinBox()
        self.outline_width.setRange(0.1, 32.0)
        self.outline_width.setDecimals(1)
        self.outline_width.setSingleStep(0.1)
        self.outline_width.setValue(2.0)
        outline_form.addRow("粗细", self.outline_width)
        self.outline_opacity = QDoubleSpinBox()
        self.outline_opacity.setRange(0.0, 100.0)
        self.outline_opacity.setDecimals(1)
        self.outline_opacity.setSingleStep(1.0)
        self.outline_opacity.setValue(100.0)
        self.outline_opacity.setSuffix(" %")
        outline_form.addRow("不透明度", self.outline_opacity)
        self.outline_gradient = QDoubleSpinBox()
        self.outline_gradient.setRange(0.0, 100.0)
        self.outline_gradient.setDecimals(1)
        self.outline_gradient.setSingleStep(1.0)
        self.outline_gradient.setValue(70.0)
        self.outline_gradient.setSuffix(" %")
        self.outline_gradient.setToolTip("0 是实心描边。数值越大，外圈越淡，厚度感越明显。")
        outline_form.addRow("渐变", self.outline_gradient)
        post.addLayout(outline_form)
        v.addWidget(post_g)

        note = QLabel("以上参数对队列里的所有视频生效。裁切框和幕布色按视频各存一份。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#9aa0a8;")
        v.addWidget(note)
        v.addStretch()

        for w in (
            self.hue_tol,
            self.sat_tol,
            self.val_tol,
            self.feather,
            self.spill,
            self.choke,
            self.strip_green,
            self.green_strength,
            self.min_alpha,
            self.despeckle,
            self.denoise_pixels,
            self.denoise_color,
            self.manual_key,
            self.align,
            self.padding,
            self.pixelate,
            self.target_h,
            self.colors,
            self.hard_alpha,
            self.outline,
            self.outline_width,
            self.outline_opacity,
            self.outline_gradient,
        ):
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(lambda _i: self._schedule_preview())
            elif isinstance(w, QCheckBox):
                w.toggled.connect(lambda _v: self._schedule_preview())
            else:
                w.valueChanged.connect(lambda _v: self._schedule_preview())
        self._track_degree(self.hue_tol, self.hue_degree, 16, 28)
        self._track_degree(self.sat_tol, self.sat_degree, 70, 95)
        self._track_degree(self.val_tol, self.val_degree, 70, 95)
        self._track_degree(self.feather, self.feather_degree, 0, 1)
        self._track_degree(self.spill, self.spill_degree, 45, 82)
        self._track_degree(self.choke, self.choke_degree, 0, 1)
        self._track_degree(self.green_strength, self.green_degree, 40, 75)
        self._track_degree(self.min_alpha, self.min_alpha_degree, 8, 24)
        self._track_degree(self.despeckle, self.despeckle_degree, 0, 1)
        self._track_degree(self.denoise_pixels, self.denoise_pixels_degree, 0, 8)
        self._track_degree(self.denoise_color, self.denoise_color_degree, 0, 40)
        self._track_degree(self.fps, self.fps_degree, 8, 15)
        self._track_degree(self.target_h, self.height_degree, 48, 128, invert=True)
        self._track_degree(self.colors, self.color_degree, 16, 24, invert=True)
        for widget in (
            self.hue_tol,
            self.sat_tol,
            self.val_tol,
            self.feather,
            self.spill,
            self.choke,
            self.strip_green,
            self.green_strength,
            self.min_alpha,
            self.despeckle,
            self.denoise_pixels,
            self.denoise_color,
            self.manual_key,
            self.align,
            self.padding,
            self.pixelate,
            self.target_h,
            self.colors,
            self.hard_alpha,
            self.outline,
            self.outline_width,
            self.outline_opacity,
            self.outline_gradient,
            self.fps,
            self.frame_scale,
            self.queue.export_gif,
            self.queue.out_dir,
            self.loop_chk,
            self.auto_prep_chk,
            self.model_combo,
        ):
            self._watch_profile(widget)
        return panel

    def _status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    @property
    def out_dir(self) -> QLineEdit:
        return self.queue.out_dir

    @property
    def export_gif(self) -> QCheckBox:
        return self.queue.export_gif

    def _on_frame_scale(self, value: int) -> None:
        self.frame_scale_label.setText(f"{value}%")
        if self._applying_config:
            return
        self._refresh_config_banner()
        if self._config_dirty():
            return
        if not self._rescale_current():
            self._schedule_preview()

    def _rescale_current(self) -> bool:
        if (
            self._base_frame is None
            or self._base_color is None
            or self._base_index != self.slider.value()
            or self._base_matte_key != self._layout_key()
        ):
            return False
        pix = style_placed(self._base_frame, self._base_color, self.collect_settings())
        shown = magnify_pixels(pix, 280)
        self.view_pix.set_image(composite_checker(shown, 8))
        self._set_frame_size_label(pix)
        self._clip = None
        self._clip_key = None
        return True

    def _remember_base(self, placed: np.ndarray, key_color: tuple[int, int, int]) -> None:
        self._base_frame = placed
        self._base_color = key_color
        self._base_index = self.slider.value()
        self._base_matte_key = self._layout_key()

    def _set_frame_size_label(self, image: np.ndarray) -> None:
        height, width = image.shape[:2]
        self.frame_size_label.setText(
            f"当前每帧：{width}×{height}    缩放 {self.frame_scale.value()}%"
        )

    def _update_outline_swatch(self) -> None:
        r, g, b = self._outline
        self.outline_swatch.setStyleSheet(
            f"background: rgb({r},{g},{b}); border: 1px solid #888; border-radius: 4px;"
        )

    def _pick_outline_color(self) -> None:
        color = QColorDialog.getColor(QColor(*self._outline), self, "描边颜色")
        if not color.isValid():
            return
        self._outline = (color.red(), color.green(), color.blue())
        self._update_outline_swatch()
        self._touch_profiles()
        self._schedule_preview()

    def _update_swatch(self) -> None:
        r, g, b = self._chroma
        self.swatch.setStyleSheet(
            f"background: rgb({r},{g},{b}); border: 1px solid #888; border-radius: 4px;"
        )

    def _sync_green_strength(self, *_args) -> None:
        self.green_strength.setEnabled(self.strip_green.isChecked())

    def _degree_label(self, tip: str) -> QLabel:
        label = QLabel("标准")
        label.setObjectName("degree")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setToolTip(tip)
        return label

    def _spin_row(self, editor: QWidget, degree: QLabel) -> QWidget:
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(editor, 1)
        row.addWidget(degree)
        return host

    def _track_degree(
        self,
        spin: QSpinBox | QDoubleSpinBox,
        label: QLabel,
        weak_max: float,
        standard_max: float,
        invert: bool = False,
    ) -> None:
        colors = {"弱": "#8eb4d4", "标准": "#9ddeaf", "强": "#e2b15a"}

        def refresh(*_args) -> None:
            value = float(spin.value())
            if invert:
                if value <= weak_max:
                    text = "强"
                elif value <= standard_max:
                    text = "标准"
                else:
                    text = "弱"
            elif value <= weak_max:
                text = "弱"
            elif value <= standard_max:
                text = "标准"
            else:
                text = "强"
            label.setText(text)
            label.setStyleSheet(f"color:{colors[text]}; font-weight:700;")

        spin.valueChanged.connect(refresh)
        refresh()

    def _preset_tip(self, name: str) -> str:
        tips = {
            "pixel": "AI 动漫模型，12 FPS，高度 128，24 色。适合绿幕角色序列帧。",
            "tiny": "更小的像素图：8 FPS，高度 48，16 色。适合图标或小精灵。",
            "clean": "不像素化，保留抠像后的清晰边缘。适合要再手工处理的序列。",
            "chroma": "绿幕色键，容差标准，去溢色强，边缘收缩 2。",
            "fast": "轻量模型，8 FPS，高度 64。先看构图，边缘较粗。",
            "photo": "真人模型，不像素化，轻度去溢色。不要用于卡通角色。",
        }
        return tips.get(name, "")

    def _watch_profile(self, widget: QWidget) -> None:
        if isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(lambda _i: self._touch_profiles())
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(lambda _v: self._touch_profiles())
        elif isinstance(widget, QLineEdit):
            widget.textChanged.connect(lambda _t: self._touch_profiles())
        else:
            widget.valueChanged.connect(lambda _v: self._touch_profiles())

    def _touch_profiles(self, *_args) -> None:
        timer = getattr(self, "_profile_timer", None)
        if timer is not None:
            timer.start(700)

    def _capture_snapshot(self) -> dict[str, object]:
        return {
            "mode": "chroma" if self.btn_chroma.isChecked() else "ai",
            "model": str(self.model_combo.currentData() or "isnet-anime"),
            "chroma": [int(channel) for channel in self._chroma],
            "hue": self.hue_tol.value(),
            "sat": self.sat_tol.value(),
            "val": self.val_tol.value(),
            "feather": self.feather.value(),
            "spill": self.spill.value(),
            "choke": self.choke.value(),
            "fps": float(self.fps.value()),
            "align": str(self.align.currentData() or "keep_position"),
            "padding": self.padding.value(),
            "pixelate": self.pixelate.isChecked(),
            "height": self.target_h.value(),
            "colors": self.colors.value(),
            "hard_alpha": self.hard_alpha.isChecked(),
            "manual_key": self.manual_key.isChecked(),
            "strip_green": self.strip_green.isChecked(),
            "strip_green_strength": self.green_strength.value(),
            "min_alpha": self.min_alpha.value(),
            "despeckle": self.despeckle.value(),
            "denoise_pixels": self.denoise_pixels.value(),
            "denoise_color": self.denoise_color.value(),
            "frame_scale": self.frame_scale.value(),
            "outline": self.outline.isChecked(),
            "outline_color": [int(channel) for channel in self._outline],
            "outline_width": float(self.outline_width.value()),
            "outline_opacity": float(self.outline_opacity.value()),
            "outline_gradient": float(self.outline_gradient.value()),
            "export_gif": self.export_gif.isChecked(),
            "loop": self.loop_chk.isChecked(),
            "auto_prepare": self.auto_prep_chk.isChecked(),
            "out_dir": self.out_dir.text().strip(),
        }

    def _apply_snapshot(self, raw: dict[str, object]) -> None:
        snap = coerce_settings(raw)
        if snap is None:
            return
        self._chroma = tuple(int(channel) for channel in snap["chroma"])  # type: ignore[arg-type]
        self._outline = tuple(int(channel) for channel in snap["outline_color"])  # type: ignore[arg-type]
        self._update_swatch()
        self._update_outline_swatch()
        if snap["mode"] == "chroma":
            self.btn_chroma.setChecked(True)
        else:
            self.btn_ai.setChecked(True)
        model = str(snap["model"])
        if self.model_combo.findData(model) < 0:
            model = "isnet-anime"
        self._select_model(model)
        self.hue_tol.setValue(int(snap["hue"]))  # type: ignore[arg-type]
        self.sat_tol.setValue(int(snap["sat"]))  # type: ignore[arg-type]
        self.val_tol.setValue(int(snap["val"]))  # type: ignore[arg-type]
        self.feather.setValue(int(snap["feather"]))  # type: ignore[arg-type]
        self.spill.setValue(int(snap["spill"]))  # type: ignore[arg-type]
        self.choke.setValue(int(snap["choke"]))  # type: ignore[arg-type]
        self.fps.setValue(float(snap["fps"]))  # type: ignore[arg-type]
        align_index = self.align.findData(snap["align"])
        if align_index >= 0:
            self.align.setCurrentIndex(align_index)
        self.padding.setValue(int(snap["padding"]))  # type: ignore[arg-type]
        self.pixelate.setChecked(bool(snap["pixelate"]))
        self.target_h.setValue(int(snap["height"]))  # type: ignore[arg-type]
        self.colors.setValue(int(snap["colors"]))  # type: ignore[arg-type]
        self.hard_alpha.setChecked(bool(snap["hard_alpha"]))
        self.manual_key.setChecked(bool(snap["manual_key"]))
        self.strip_green.setChecked(bool(snap["strip_green"]))
        self.green_strength.setValue(int(snap["strip_green_strength"]))  # type: ignore[arg-type]
        self.min_alpha.setValue(int(snap["min_alpha"]))  # type: ignore[arg-type]
        self.despeckle.setValue(int(snap["despeckle"]))  # type: ignore[arg-type]
        self.denoise_pixels.setValue(int(snap["denoise_pixels"]))  # type: ignore[arg-type]
        self.denoise_color.setValue(int(snap["denoise_color"]))  # type: ignore[arg-type]
        self.frame_scale.setValue(int(snap["frame_scale"]))  # type: ignore[arg-type]
        self.outline.setChecked(bool(snap["outline"]))
        self.outline_width.setValue(float(snap["outline_width"]))  # type: ignore[arg-type]
        self.outline_opacity.setValue(float(snap["outline_opacity"]))  # type: ignore[arg-type]
        self.outline_gradient.setValue(float(snap["outline_gradient"]))  # type: ignore[arg-type]
        self.export_gif.setChecked(bool(snap["export_gif"]))
        self.loop_chk.setChecked(bool(snap["loop"]))
        self.auto_prep_chk.setChecked(bool(snap["auto_prepare"]))
        self.out_dir.setText(str(snap["out_dir"]))
        self._sync_green_strength()
        self._on_mode()

    def _persist_last(self) -> bool:
        try:
            self._store.last = self._capture_snapshot()
            save_store(self._store)
        except OSError:
            self._status("当前设置没能保存到磁盘")
            return False
        return True

    def _reload_profile_combo(self, select: str | None = None) -> None:
        box = self.profile_combo
        box.blockSignals(True)
        box.clear()
        for name in self._store.names():
            box.addItem(name, name)
        if select:
            index = box.findData(select)
            box.setCurrentIndex(index if index >= 0 else -1)
        else:
            box.setCurrentIndex(-1)
        box.blockSignals(False)
        self._sync_profile_buttons()

    def _sync_profile_buttons(self, *_args) -> None:
        selected = self.profile_combo.currentData()
        has_profile = isinstance(selected, str) and bool(selected)
        self.profile_load_btn.setEnabled(has_profile)
        self.profile_delete_btn.setEnabled(has_profile)

    def _save_named_profile(self) -> None:
        current = self.profile_combo.currentData()
        suggested = current if isinstance(current, str) else ""
        name, ok = QInputDialog.getText(self, "保存设置", "配置名称：", text=suggested)
        if not ok:
            return
        if not str(name).strip():
            QMessageBox.warning(self, "保存设置", "请填写名称。")
            return
        if len(str(name).strip()) > 40:
            QMessageBox.warning(self, "保存设置", "名称最多 40 个字。")
            return
        clean = clean_profile_name(name)
        if clean is None:
            QMessageBox.warning(self, "保存设置", "名称里不要使用 \\ / : * ? \" < > | 。")
            return
        if self._store.get(clean) is not None:
            answer = QMessageBox.question(
                self,
                "保存设置",
                f"「{clean}」已经存在，要覆盖吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._store_named_profile(clean)

    def _store_named_profile(self, name: str) -> None:
        previous = self._store.get(name)
        self._store.put(name, self._capture_snapshot())
        if not self._persist_last():
            if previous is None:
                self._store.remove(name)
            else:
                self._store.put(name, previous)
            return
        self._reload_profile_combo(name)
        self._status(f"已保存配置「{name}」")

    def _load_named_profile(self) -> None:
        name = self.profile_combo.currentData()
        if not isinstance(name, str) or not name:
            self._status("先在列表里选择一个配置")
            return
        settings = self._store.get(name)
        if settings is None:
            self._status("这份配置已经不在了")
            self._reload_profile_combo()
            return
        self._apply_snapshot(settings)
        if self._persist_last():
            self._status(f"已加载配置「{name}」")

    def _delete_named_profile(self) -> None:
        name = self.profile_combo.currentData()
        if not isinstance(name, str) or not name:
            self._status("先在列表里选择一个配置")
            return
        answer = QMessageBox.question(
            self,
            "删除配置",
            f"删除配置「{name}」？当前参数不会改。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        previous = self._store.get(name)
        self._store.remove(name)
        if not self._persist_last():
            if previous is not None:
                self._store.put(name, previous)
            return
        self._reload_profile_combo()
        self._status(f"已删除配置「{name}」")

    def _restore_recommended(self) -> None:
        answer = QMessageBox.question(
            self,
            "恢复默认",
            "要把当前参数恢复成推荐的像素角色设置吗？\n已保存的配置和导出目录会保留。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._apply_recommended()

    def _apply_recommended(self) -> None:
        kept_dir = self.out_dir.text()
        self._chroma = (0, 177, 64)
        self._update_swatch()
        self._apply_preset("pixel")
        self.export_gif.setChecked(True)
        self.loop_chk.setChecked(True)
        self.out_dir.setText(kept_dir)
        self.profile_combo.setCurrentIndex(-1)
        self._sync_profile_buttons()
        if self._persist_last():
            self._status("已恢复推荐设置：像素角色")

    def _select_model(self, model_id: str) -> None:
        idx = self.model_combo.findData(model_id)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)

    def _apply_preset(self, name: str) -> None:
        spec = {
            "mode": "ai",
            "model": "isnet-anime",
            "hue": 22,
            "sat": 80,
            "val": 80,
            "feather": 1,
            "spill": 80,
            "choke": 1,
            "fps": 12.0,
            "align": 0,
            "padding": 4,
            "pixel": True,
            "height": 128,
            "colors": 24,
        }
        spec.update(
            {
                "tiny": {"fps": 8.0, "height": 48, "colors": 16},
                "clean": {"pixel": False, "spill": 70},
                "fast": {
                    "model": "u2netp",
                    "spill": 60,
                    "feather": 0,
                    "fps": 8.0,
                    "height": 64,
                    "colors": 16,
                },
                "photo": {
                    "model": "u2net_human_seg",
                    "spill": 40,
                    "choke": 0,
                    "pixel": False,
                },
                "chroma": {"mode": "chroma", "spill": 85, "choke": 2},
            }.get(name, {})
        )
        self.manual_key.setChecked(False)
        self.strip_green.setChecked(False)
        self.green_strength.setValue(70)
        self.min_alpha.setValue(16)
        self.despeckle.setValue(1)
        self.denoise_pixels.setValue(0)
        self.denoise_color.setValue(0)
        self.outline.setChecked(False)
        self.outline_width.setValue(2)
        self.outline_opacity.setValue(100)
        self.outline_gradient.setValue(70)
        self._outline = (0, 0, 0)
        self._update_outline_swatch()
        self.frame_scale.setValue(100)
        self.hard_alpha.setChecked(True)
        if spec["mode"] == "chroma":
            self.btn_chroma.setChecked(True)
            self._chroma = (0, 177, 64)
            self._update_swatch()
        else:
            self.btn_ai.setChecked(True)
            self._select_model(str(spec["model"]))
        self.hue_tol.setValue(int(spec["hue"]))
        self.sat_tol.setValue(int(spec["sat"]))
        self.val_tol.setValue(int(spec["val"]))
        self.feather.setValue(int(spec["feather"]))
        self.spill.setValue(int(spec["spill"]))
        self.choke.setValue(int(spec["choke"]))
        self.fps.setValue(float(spec["fps"]))
        self.align.setCurrentIndex(int(spec["align"]))
        self.padding.setValue(int(spec["padding"]))
        self.pixelate.setChecked(bool(spec["pixel"]))
        self.target_h.setValue(int(spec["height"]))
        self.colors.setValue(int(spec["colors"]))
        self._on_mode()
        self._schedule_preview()

    def _on_model(self, *_args) -> None:
        self._refresh_mode_banner()
        self._schedule_preview()

    def _on_mode(self, *_args) -> None:
        chroma = self.btn_chroma.isChecked()
        self.chroma_box.setVisible(chroma)
        self.ai_box.setVisible(not chroma)
        self.manual_key.setVisible(not chroma)
        self.color_caption.setText("幕布取色" if chroma else "溢色参考色")
        self.matte_g.setTitle("抠像 · 色键" if chroma else "抠像 · AI")
        self._refresh_mode_banner()
        self._touch_profiles()
        self._schedule_preview()

    def _refresh_mode_banner(self) -> None:
        if not hasattr(self, "mode_banner"):
            return
        if self.btn_chroma.isChecked():
            text = "当前模式：色键抠像"
            style = (
                "background:#143d28; color:#d8ffe8; border:2px solid #3dce7a;"
                "border-radius:6px; font-size:16px; font-weight:700;"
            )
            self.view_matte.set_title("抠像结果 · 色键")
        else:
            model_id = self.model_combo.currentData() or "isnet-anime"
            spec = model_spec(str(model_id))
            short = spec.label.split("·")[0].strip()
            text = f"当前模式：AI 抠像 · {short}"
            style = (
                "background:#13283f; color:#e5f1ff; border:2px solid #3b8fe6;"
                "border-radius:6px; font-size:16px; font-weight:700;"
            )
            self.view_matte.set_title("抠像结果 · AI")
            state = "模型已在本地" if model_ready(spec.model_id) else f"首次使用会下载约 {spec.size_mb}MB"
            self.model_hint.setText(f"{spec.scene}\n（{state}）")
        self.mode_banner.setText(text)
        self.mode_banner.setStyleSheet(style)

    def _toggle_pick(self, on: bool) -> None:
        self._pick_armed = on
        self.view_orig.pick_mode = on
        self.view_orig.crop_mode = (not on) and self.crop_chk.isChecked()
        self.view_orig.setCursor(
            Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor
        )
        if on:
            self._status("点击原片拾取背景色")

    def _pick_dialog(self) -> None:
        color = QColorDialog.getColor(QColor(*self._chroma), self, "背景色")
        if color.isValid():
            self._set_key_color((color.red(), color.green(), color.blue()))

    def _on_color_picked(self, r: int, g: int, b: int) -> None:
        self.pick_btn.setChecked(False)
        self._set_key_color((r, g, b))
        self._status(f"已取色 RGB({r}, {g}, {b})")

    def _set_key_color(self, color: tuple[int, int, int]) -> None:
        self._chroma = color
        if self._current is not None:
            self._current.chroma_color = color
        self._update_swatch()
        self._touch_profiles()
        self._schedule_preview()

    def _apply_key_to_all(self) -> None:
        if not self._items:
            self._status("队列是空的")
            return
        for item in self._items:
            item.chroma_color = self._chroma
        self._refresh_config_banner()
        self._status(f"已把 RGB{tuple(self._chroma)} 用到 {len(self._items)} 个视频。要更新画面请点「按当前配置重新整理」")

    def _toggle_crop(self, on: bool) -> None:
        self.view_orig.crop_mode = on and not self.pick_btn.isChecked()
        if on:
            self._status("在原片上拖拽框选角色区域")
        if self._current is not None:
            self._current.crop_enabled = on
        self._schedule_preview()

    def _on_crop(self, rect: object) -> None:
        self._crop = rect if self.crop_chk.isChecked() else None
        if self._current is not None:
            self._current.crop_rect = self._crop  # type: ignore[assignment]
            self._current.crop_enabled = self.crop_chk.isChecked()
        self.view_orig.set_crop_rect(self._crop)
        self._schedule_preview()

    def _clear_crop(self) -> None:
        self._crop = None
        self.crop_chk.setChecked(False)
        if self._current is not None:
            self._current.crop_rect = None
            self._current.crop_enabled = False
        self.view_orig.set_crop_rect(None)
        self._schedule_preview()

    def _browse_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "导出目录", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    # ---- 队列 ----

    def _open_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "添加视频（可多选）", "", VIDEO_FILTER)
        if paths:
            self._add_paths(paths)

    def _open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "添加文件夹", "")
        if folder:
            self._add_paths([folder])

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        if not self._add_paths(paths):
            self._status("没有找到支持的视频文件")

    def _add_paths(self, paths: list[str]) -> bool:
        """把文件或文件夹加入队列。返回是否真的加了东西。"""
        if self._batch and self._batch.isRunning():
            self._status("批量导出进行中，先取消或等它跑完")
            return False
        found = scan_paths(paths)
        if not found:
            return False
        known = {item.path.casefold() for item in self._items}
        added: list[tuple[int, BatchItem]] = []
        for path in found:
            if path.casefold() in known:
                continue
            known.add(path.casefold())
            item = BatchItem(
                path=path,
                name=Path(path).name,
                chroma_color=tuple(self._chroma),  # type: ignore[arg-type]
                baked_chroma=tuple(self._chroma),  # type: ignore[arg-type]
            )
            self._items.append(item)
            added.append((len(self._items) - 1, item))
        if not added:
            self._status("这些视频已经在队列里了")
            return False
        # 已经在看某个视频时，不要跳到新行，否则会把正在整理的那条掐掉
        previous = self.queue.current_index()
        keep = previous if 0 <= previous < len(self._items) else added[0][0]
        self.queue.set_items(self._items, keep_current=keep)
        self._restart_probe()
        if self._auto_prep_enabled():
            self._enqueue_prep([item.path for _, item in added])
        skipped = len(found) - len(added)
        text = f"已加入 {len(added)} 个视频"
        if self._auto_prep_enabled():
            text += "，已按上次确定的配置排队整理"
        if skipped:
            text += f"，{skipped} 个已在队列中"
        self._status(text)
        return True

    def _restart_probe(self) -> None:
        """给还没读过的视频补上尺寸和缩略图。队列变动后重跑一遍。"""
        if self._probe and self._probe.isRunning():
            self._probe.cancel()
            self._retire_thread(self._probe)
            self._probe = None
        jobs = [
            (index, item)
            for index, item in enumerate(self._items)
            if not item.probed and not item.error
        ]
        if not jobs:
            return
        self._probe = ProbeWorker(jobs)
        self._probe.probed.connect(self._on_probed)
        self._probe.start()

    def _on_probed(self, index: int) -> None:
        if self.sender() is not self._probe:
            return
        if not (0 <= index < len(self._items)):
            return
        item = self._items[index]
        if item.thumb is not None:
            pixmap = QPixmap.fromImage(numpy_to_qimage(item.thumb))
            self.queue.set_thumb(index, pixmap)
        self.queue.refresh_row(index)
        if item is self._current:
            self._update_info_label()

    def _remove_selected(self) -> None:
        if self._batch and self._batch.isRunning():
            self._status("批量导出进行中，不能移除")
            return
        rows = self.queue.selected_indices()
        if not rows:
            self._status("先在队列里选中要移除的行")
            return
        removed = [self._items[index] for index in rows if 0 <= index < len(self._items)]
        removed_paths = {item.path.casefold() for item in removed}
        for item in removed:
            self._clip_cache.pop(item.path.casefold(), None)
        self._prep_queue = [path for path in self._prep_queue if path.casefold() not in removed_paths]
        if self._prep and self._prep.video_path.casefold() in removed_paths:
            self._cancel_prepare(refresh=False)
        for index in sorted(rows, reverse=True):
            if 0 <= index < len(self._items):
                self._items.pop(index)
        self._unload_video()
        self.queue.set_items(self._items, keep_current=0 if self._items else -1)
        self._restart_probe()
        self._pump_prep()
        self._refresh_overall_progress()
        self._status(f"已移除 {len(rows)} 个视频")

    def _clear_queue(self) -> None:
        if self._batch and self._batch.isRunning():
            self._status("批量导出进行中，不能清空")
            return
        if not self._items:
            return
        answer = QMessageBox.question(
            self,
            "清空队列",
            f"要把 {len(self._items)} 个视频移出队列吗？\n已导出的文件不会删除。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._prep_queue.clear()
        self._prep_forced = False
        self._clip_cache.clear()
        self._interrupted_path = None
        self._resume_timer.stop()
        self._cancel_prepare(refresh=False)
        self._items.clear()
        self._unload_video()
        self.queue.set_items(self._items)
        self._restart_probe()
        self._refresh_overall_progress()
        self._status("队列已清空")

    def _unload_video(self) -> None:
        self._save_item_state()
        self._set_playing(False)
        # 切走或清空选择时，不要停掉别的视频正在做的整理
        self._current = None
        self._clip = None
        self._clip_key = None
        self._layout = None
        self._saved_layout_key = None
        self._crop = None
        if self._layout_worker and self._layout_worker.isRunning():
            self._layout_worker.cancel()
        if self._video:
            self._video.close()
            self._video = None
        self._indices = []
        self.slider.setEnabled(False)
        self.view_orig.set_image(None)
        self.view_orig.set_crop_rect(None)
        self.view_matte.set_placeholder("等待视频")
        self.view_pix.set_placeholder("等待视频")
        self.info_label.setText("未加载视频")
        self._update_frame_label()

    def _on_queue_current(self, index: int) -> None:
        if not (0 <= index < len(self._items)):
            self._unload_video()
            return
        item = self._items[index]
        if item is self._current and self._video is not None:
            return
        self._load_item(item)

    def load_video(self, path: str) -> None:
        """加入队列并选中这个视频。保留给外部调用和拖放。"""
        if not self._add_paths([path]):
            for index, item in enumerate(self._items):
                if item.path.casefold() == str(Path(path).resolve()).casefold():
                    self.queue.set_current(index)
                    return

    def _save_item_state(self) -> None:
        """把界面上按视频保存的两项写回当前任务。"""
        item = self._current
        if item is None:
            return
        item.crop_enabled = self.crop_chk.isChecked()
        item.crop_rect = self._crop
        item.chroma_color = tuple(self._chroma)  # type: ignore[assignment]

    def _load_item(self, item: BatchItem) -> None:
        self._save_item_state()
        self._set_playing(False)
        self._clip = None
        self._clip_key = None
        self._layout = None
        self._saved_layout_key = None
        if self._layout_worker and self._layout_worker.isRunning():
            self._layout_worker.cancel()
        try:
            if self._video:
                self._video.close()
            self._video = VideoSource(item.path)
        except Exception as exc:
            self._video = None
            item.status = FAILED
            item.error = str(exc)
            item.message = str(exc)
            self.queue.refresh_row(self._items.index(item))
            self.view_orig.set_placeholder("无法打开")
            self.view_matte.set_placeholder("无法打开")
            self.view_pix.set_placeholder("无法打开")
            self.info_label.setText(f"{item.name} · 无法打开：{exc}")
            self._status(f"无法打开 {item.name}：{exc}")
            self._current = item
            return
        self._current = item
        self._chroma = tuple(item.chroma_color)  # type: ignore[assignment]
        self._update_swatch()
        self._crop = item.crop_rect if item.crop_enabled else None
        self.crop_chk.blockSignals(True)
        self.crop_chk.setChecked(item.crop_enabled)
        self.crop_chk.blockSignals(False)
        self.view_orig.set_crop_rect(self._crop)
        self.view_orig.crop_mode = item.crop_enabled and not self.pick_btn.isChecked()
        self._reset_timeline_slider()
        self._update_info_label()
        self.slider.setEnabled(True)
        self._reveal_current()

    def _update_info_label(self) -> None:
        item = self._current
        if item is None or self._video is None:
            self.info_label.setText("未加载视频")
            return
        info = self._video.info
        self.info_label.setText(
            f"{item.name} · {info.width}×{info.height} · {info.fps:.2f} fps · "
            f"{info.duration:.2f}s · {info.frame_count} 帧"
        )

    def _rebuild_timeline(self) -> None:
        if not self._video or self._applying_config:
            return
        self._refresh_config_banner()
        if (
            self._current is not None
            and self._clip is not None
            and self._clip_key == self._item_key(self._current)
        ):
            return
        self._set_playing(False)
        self._clip = None
        self._clip_key = None
        self._reset_timeline_slider()
        self._schedule_preview()

    def _reset_timeline_slider(self) -> None:
        if not self._video:
            return
        self._indices = self._video.sample_indices(self._active_fps())
        self.slider.blockSignals(True)
        self.slider.setMinimum(0)
        self.slider.setMaximum(max(0, len(self._indices) - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._update_frame_label()

    def _update_frame_label(self) -> None:
        n = len(self._indices)
        self.frame_label.setText(f"{self.slider.value() + 1 if n else 0} / {n}")

    def collect_settings(self) -> Settings:
        crop = self._crop if self.crop_chk.isChecked() else None
        return Settings(
            matte_mode="chroma" if self.btn_chroma.isChecked() else "ai",
            chroma_color=self._chroma,
            hue_tol=self.hue_tol.value(),
            sat_tol=self.sat_tol.value(),
            val_tol=self.val_tol.value(),
            feather=self.feather.value(),
            spill_strength=self.spill.value(),
            choke=self.choke.value(),
            strip_green=self.strip_green.isChecked(),
            strip_green_strength=self.green_strength.value(),
            min_alpha=self.min_alpha.value(),
            despeckle=self.despeckle.value(),
            denoise_pixels=self.denoise_pixels.value(),
            denoise_color=self.denoise_color.value(),
            manual_key=self.manual_key.isChecked(),
            ai_model=str(self.model_combo.currentData() or "isnet-anime"),
            target_fps=float(self.fps.value()),
            crop_rect=crop,
            align=self.align.currentData(),
            padding=self.padding.value(),
            pixelate=self.pixelate.isChecked(),
            target_height=self.target_h.value(),
            palette_colors=self.colors.value(),
            hard_alpha=self.hard_alpha.isChecked(),
            export_gif=self.export_gif.isChecked(),
            frame_scale=self.frame_scale.value(),
            outline=self.outline.isChecked(),
            outline_color=self._outline,
            outline_width=self.outline_width.value(),
            outline_opacity=self.outline_opacity.value(),
            outline_gradient=self.outline_gradient.value(),
        )

    _PROCESS_KEYS = (
        "mode",
        "model",
        "hue",
        "sat",
        "val",
        "feather",
        "spill",
        "choke",
        "fps",
        "align",
        "padding",
        "pixelate",
        "height",
        "colors",
        "hard_alpha",
        "manual_key",
        "strip_green",
        "strip_green_strength",
        "min_alpha",
        "despeckle",
        "denoise_pixels",
        "denoise_color",
        "frame_scale",
        "outline",
        "outline_color",
        "outline_width",
        "outline_opacity",
        "outline_gradient",
    )

    def _processing_snapshot(self) -> dict[str, object]:
        """会影响整理画面的参数。幕布色和裁切框按视频另存。"""
        src = self._capture_snapshot()
        snap: dict[str, object] = {}
        for key in self._PROCESS_KEYS:
            value = src[key]
            snap[key] = list(value) if isinstance(value, list) else value
        return snap

    def _active_fps(self) -> float:
        if self._baked is not None:
            return max(1.0, float(self._baked["fps"]))  # type: ignore[arg-type]
        return max(1.0, float(self.fps.value()))

    def _bake_item(self, item: BatchItem) -> None:
        item.baked_crop_enabled = bool(item.crop_enabled)
        item.baked_crop_rect = item.crop_rect
        item.baked_chroma = tuple(int(channel) for channel in item.chroma_color)

    def _item_config_dirty(self, item: BatchItem) -> bool:
        live_crop = item.crop_rect if item.crop_enabled else None
        baked_crop = item.baked_crop_rect if item.baked_crop_enabled else None
        if live_crop != baked_crop or bool(item.crop_enabled) != bool(item.baked_crop_enabled):
            return True
        if item.baked_chroma is None:
            return False
        live = tuple(int(channel) for channel in item.chroma_color)
        baked = tuple(int(channel) for channel in item.baked_chroma)
        return live != baked

    def _config_dirty(self) -> bool:
        if self._baked is None or self._applying_config:
            return False
        self._save_item_state()
        if self._processing_snapshot() != self._baked:
            return True
        return any(self._item_config_dirty(item) for item in self._items)

    def _refresh_config_banner(self) -> None:
        bar = getattr(self, "config_bar", None)
        if bar is None:
            return
        bar.setVisible(self._config_dirty())

    def _settings_from_baked(self, item: BatchItem | None) -> Settings:
        snap = self._baked if self._baked is not None else self._processing_snapshot()
        chroma = tuple(int(channel) for channel in self._chroma)
        crop = None
        if item is not None and item.baked_chroma is not None:
            chroma = tuple(int(channel) for channel in item.baked_chroma)
            crop = item.baked_crop_rect if item.baked_crop_enabled else None
        elif item is not None:
            chroma = tuple(int(channel) for channel in item.chroma_color)
            crop = item.crop_rect if item.crop_enabled else None
        outline = snap["outline_color"]
        outline_color = (
            tuple(int(channel) for channel in outline)  # type: ignore[union-attr]
            if isinstance(outline, (list, tuple))
            else (0, 0, 0)
        )
        return Settings(
            matte_mode="chroma" if snap["mode"] == "chroma" else "ai",  # type: ignore[arg-type]
            chroma_color=chroma,  # type: ignore[arg-type]
            hue_tol=int(snap["hue"]),  # type: ignore[arg-type]
            sat_tol=int(snap["sat"]),  # type: ignore[arg-type]
            val_tol=int(snap["val"]),  # type: ignore[arg-type]
            feather=int(snap["feather"]),  # type: ignore[arg-type]
            spill_strength=int(snap["spill"]),  # type: ignore[arg-type]
            choke=int(snap["choke"]),  # type: ignore[arg-type]
            strip_green=bool(snap["strip_green"]),
            strip_green_strength=int(snap["strip_green_strength"]),  # type: ignore[arg-type]
            min_alpha=int(snap["min_alpha"]),  # type: ignore[arg-type]
            despeckle=int(snap["despeckle"]),  # type: ignore[arg-type]
            denoise_pixels=int(snap["denoise_pixels"]),  # type: ignore[arg-type]
            denoise_color=int(snap["denoise_color"]),  # type: ignore[arg-type]
            manual_key=bool(snap["manual_key"]),
            ai_model=str(snap["model"]),
            target_fps=float(snap["fps"]),  # type: ignore[arg-type]
            crop_rect=crop,
            align=str(snap["align"]),  # type: ignore[arg-type]
            padding=int(snap["padding"]),  # type: ignore[arg-type]
            pixelate=bool(snap["pixelate"]),
            target_height=int(snap["height"]),  # type: ignore[arg-type]
            palette_colors=int(snap["colors"]),  # type: ignore[arg-type]
            hard_alpha=bool(snap["hard_alpha"]),
            export_gif=self.export_gif.isChecked(),
            frame_scale=int(snap["frame_scale"]),  # type: ignore[arg-type]
            outline=bool(snap["outline"]),
            outline_color=outline_color,  # type: ignore[arg-type]
            outline_width=float(snap["outline_width"]),  # type: ignore[arg-type]
            outline_opacity=float(snap["outline_opacity"]),  # type: ignore[arg-type]
            outline_gradient=float(snap["outline_gradient"]),  # type: ignore[arg-type]
        )

    def _restore_items_from_bake(self) -> None:
        for item in self._items:
            item.crop_enabled = bool(item.baked_crop_enabled)
            item.crop_rect = item.baked_crop_rect
            if item.baked_chroma is not None:
                item.chroma_color = tuple(int(channel) for channel in item.baked_chroma)
        if self._current is None:
            return
        self._chroma = tuple(int(channel) for channel in self._current.chroma_color)
        self._update_swatch()
        self._crop = self._current.crop_rect if self._current.crop_enabled else None
        self.crop_chk.blockSignals(True)
        self.crop_chk.setChecked(self._current.crop_enabled)
        self.crop_chk.blockSignals(False)
        self.view_orig.set_crop_rect(self._crop)
        self.view_orig.crop_mode = self._current.crop_enabled and not self.pick_btn.isChecked()

    def _restore_baked_config(self) -> None:
        if not self._baked:
            self._status("还没有可恢复的配置")
            return
        merged = self._capture_snapshot()
        merged.update(self._baked)
        self._applying_config = True
        try:
            self._apply_snapshot(merged)
            self._restore_items_from_bake()
        finally:
            self._applying_config = False
        self._refresh_config_banner()
        self._status("已恢复到上次整理的配置，画面保持不变")

    def _reprocess_with_current(self) -> None:
        if self._batch and self._batch.isRunning():
            self._status("批量导出进行中，请稍后再整理")
            return
        self._save_item_state()
        self._baked = self._processing_snapshot()
        for item in self._items:
            self._bake_item(item)
        self._set_playing(False)
        self._clip_cache.clear()
        self._clip = None
        self._clip_key = None
        self._prep_queue.clear()
        self._resume_timer.stop()
        self._interrupted_path = None
        if self._prep is not None:
            running = self._item_by_path(self._prep.video_path)
            if running is not None:
                self._mark_prep(running, "")
            self._cancel_prepare(refresh=False)
        for item in self._items:
            item.prep_state = ""
            item.prep_progress = 0
        if self._items:
            self.queue.refresh_all()
        self._refresh_overall_progress()
        if self._video is not None:
            self._reset_timeline_slider()
        self._refresh_config_banner()
        self._prep_forced = True
        self._enqueue_prep([item.path for item in self._items], forced=True)
        if self._current is not None and self._video is not None:
            self._reveal_current()
        self._status("已按当前配置重新整理")

    def _settings_for_item(self, item: BatchItem) -> Settings:
        """整理和导出都用上次确定的配置，不用界面上还没确认的草稿。"""
        return self._settings_from_baked(item)

    def _item_key(self, item: BatchItem) -> tuple:
        settings = self._settings_for_item(item)
        return (
            item.path,
            round(float(settings.target_fps), 3),
            settings.matte_mode,
            settings.chroma_color,
            settings.manual_key,
            settings.hue_tol,
            settings.sat_tol,
            settings.val_tol,
            settings.feather,
            settings.spill_strength,
            settings.choke,
            settings.strip_green,
            settings.strip_green_strength if settings.strip_green else 0,
            settings.ai_model,
            settings.crop_rect,
            settings.align,
            settings.padding,
            settings.pixelate,
            settings.target_height,
            settings.palette_colors,
            settings.hard_alpha,
            settings.frame_scale,
            settings.outline,
            settings.outline_color,
            settings.outline_width,
            settings.outline_opacity,
            settings.outline_gradient,
            settings.min_alpha,
            settings.despeckle,
            settings.denoise_pixels,
            settings.denoise_color,
        )

    def _settings_key(self) -> tuple:
        if self._current is not None:
            return self._item_key(self._current)
        return ("",)

    def _same_path(self, left: str, right: str) -> bool:
        return left.casefold() == right.casefold()

    def _item_by_path(self, path: str) -> BatchItem | None:
        folded = path.casefold()
        for item in self._items:
            if item.path.casefold() == folded:
                return item
        return None

    def _mark_prep(self, item: BatchItem, state: str) -> None:
        progress = item.prep_progress
        if state == "ready":
            progress = 100
        elif state != "running":
            progress = 0
        if item.prep_state == state and item.prep_progress == progress:
            return
        item.prep_state = state
        item.prep_progress = progress
        try:
            index = self._items.index(item)
        except ValueError:
            return
        self.queue.refresh_row(index)
        self._refresh_overall_progress()

    def _refresh_overall_progress(self) -> None:
        """右下角是整批整理进度。每条视频的进度在左边自己的进度条上。"""
        if not self._items:
            self.progress.setValue(0)
            return
        total = 0
        for item in self._items:
            if item.prep_state == "ready":
                total += 100
            else:
                total += max(0, min(100, int(item.prep_progress)))
        self.progress.setValue(int(total / len(self._items)))

    def _cached_clip(self, item: BatchItem) -> tuple | None:
        found = self._clip_cache.get(item.path.casefold())
        if not found:
            return None
        key, clip = found
        if key != self._item_key(item):
            return None
        return clip

    def _remember_clip(self, item: BatchItem, key: tuple, clip: tuple) -> None:
        self._clip_cache[item.path.casefold()] = (key, clip)
        self._mark_prep(item, "ready")

    def _schedule_preview(self) -> None:
        if self._applying_config:
            return
        self._update_frame_label()
        self._refresh_config_banner()
        if not self._video or self._current is None:
            return
        key = self._item_key(self._current)
        if self._playing and self._clip and key == self._clip_key:
            return
        if self._clip and key == self._clip_key:
            self._show_clip_frame(min(self.slider.value(), len(self._clip[2]) - 1))
            return
        self._timer.start(160)

    def _prep_targets_current(self) -> bool:
        return bool(
            self._preparing
            and self._prep is not None
            and self._current is not None
            and self._same_path(self._prep.video_path, self._current.path)
        )

    def _resume_interrupted(self) -> None:
        path = self._interrupted_path
        self._interrupted_path = None
        if path and self._auto_prep_enabled():
            self._enqueue_prep([path], front=True)
            return
        self._pump_prep()

    def _auto_prep_enabled(self) -> bool:
        chk = getattr(self, "auto_prep_chk", None)
        return bool(chk is not None and chk.isChecked())

    def _on_auto_prep_toggled(self, on: bool) -> None:
        self._touch_profiles()
        if not on:
            self._auto_timer.stop()
            self._resume_timer.stop()
            self._interrupted_path = None
            self._prep_queue.clear()
            self._prep_forced = False
            for item in self._items:
                if item.prep_state in ("queued", "running"):
                    self._mark_prep(item, "ready" if self._cached_clip(item) else "")
            if self._preparing and self._prep_auto:
                self._cancel_prepare()
                self._status("已关闭自动整理")
                return
            if self._clip is not None:
                self._set_playing(False)
                self._clip = None
                self._clip_key = None
                if self._video:
                    self._timer.start(120)
                self._status("已关闭自动整理：点「播放」才会整理当前视频")
            return
        self._enqueue_prep([item.path for item in self._items])
        if self._current is not None and self._cached_clip(self._current) is not None:
            self._reveal_current()
        self._status("已开启自动整理：导入的视频会排队整理，切回来直接播放")

    def _schedule_auto_prepare(self, delay: int = 800) -> None:
        """等一下再接着跑整理队列。队列是否真的启动由 _pump_prep 判断。"""
        if not self._auto_prep_enabled():
            self._auto_timer.stop()
            return
        self._auto_timer.start(delay)

    def _enqueue_prep(self, paths: list[str], *, front: bool = False, forced: bool = False) -> None:
        if forced:
            self._prep_forced = True
        if not self._auto_prep_enabled() and not self._prep_forced:
            return
        ordered = list(reversed(paths)) if front else paths
        for path in ordered:
            item = self._item_by_path(path)
            if item is None:
                continue
            if self._cached_clip(item) is not None:
                self._mark_prep(item, "ready")
                continue
            if (
                self._prep is not None
                and self._prep.isRunning()
                and self._same_path(self._prep.video_path, item.path)
                and self._prep.key == self._item_key(item)
            ):
                self._mark_prep(item, "running")
                continue
            self._prep_queue = [
                queued for queued in self._prep_queue if not self._same_path(queued, item.path)
            ]
            if front:
                self._prep_queue.insert(0, item.path)
            else:
                self._prep_queue.append(item.path)
            self._mark_prep(item, "queued")
        self._pump_prep()

    def _pump_prep(self) -> None:
        if not self._auto_prep_enabled() and not self._prep_forced:
            return
        if self._batch and self._batch.isRunning():
            return
        if self._preparing or (self._prep is not None and self._prep.isRunning()):
            return
        if download_state().active:
            return
        if self._preview is not None and self._preview.isRunning():
            self._auto_timer.start(300)
            return
        while self._prep_queue:
            path = self._prep_queue.pop(0)
            item = self._item_by_path(path)
            if item is None:
                continue
            if self._cached_clip(item) is not None:
                self._mark_prep(item, "ready")
                continue
            self._start_prepare_item(item, auto=True, steal=False)
            return
        self._prep_forced = False

    def _reveal_current(self) -> None:
        """切到一条视频时：有结果就直接播，没有就排队，不把别的视频的整理停掉。"""
        item = self._current
        if item is None or self._video is None:
            return
        cached = self._cached_clip(item)
        if cached is not None:
            self._adopt_clip(cached, self._item_key(item), autoplay=self._auto_prep_enabled())
            self._status(f"已加载 {item.name} · 直接播放已整理的 {len(cached[2])} 帧")
            return
        if self._prep_targets_current():
            self.play_btn.setText("停止整理")
            self.view_matte.set_placeholder("按当前设置整理中…")
            self.view_pix.set_placeholder("按当前设置整理中…")
            self._status(f"正在整理 {item.name}")
            self._schedule_preview()
            return
        if self._auto_prep_enabled():
            self._enqueue_prep([item.path], front=True)
            self._show_waiting_placeholder(item)
            if not self._prep_targets_current():
                self.play_btn.setText("播放")
            self._status(f"已加载 {item.name} · {self.view_pix._placeholder}")
        else:
            self.play_btn.setText("播放")
            self._status(f"已加载 {item.name}")
        self._schedule_preview()

    def _show_waiting_placeholder(self, item: BatchItem) -> None:
        ahead = 0
        if (
            self._preparing
            and self._prep is not None
            and not self._same_path(self._prep.video_path, item.path)
        ):
            ahead += 1
        for path in self._prep_queue:
            if self._same_path(path, item.path):
                break
            ahead += 1
        text = "按当前设置整理中…" if ahead <= 0 else f"排队整理中，前面还有 {ahead} 个"
        self.view_matte.set_placeholder(text)
        self.view_pix.set_placeholder(text)

    def _adopt_clip(self, clip: tuple, key: tuple, *, autoplay: bool) -> None:
        self._clip = clip
        self._clip_key = key
        self._refresh_overall_progress()
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._show_clip_frame(0)
        if autoplay:
            self._set_playing(True)
        elif not self._preparing:
            self._set_playing(False)

    def _run_preview(self) -> None:
        if self._batch and self._batch.isRunning():
            # 批量导出时不再跑单帧抠像，免得两处抢模型和内存
            return
        if not self._video or not self._indices:
            return
        idx = self._indices[min(self.slider.value(), len(self._indices) - 1)]
        try:
            bgr = self._video.read_frame(idx)
        except Exception as exc:
            self._status(f"读帧失败：{exc}")
            return
        orig = bgr[:, :, ::-1].copy()
        self.view_orig.set_image(orig)
        self.view_orig.set_crop_rect(self._crop if self.crop_chk.isChecked() else None)
        waiting = self._preparing or self._auto_timer.isActive()
        if self._current is not None:
            waiting = waiting or any(
                self._same_path(path, self._current.path) for path in self._prep_queue
            )
        if waiting:
            # 整段整理会自己抠每一帧，这里只留原片，避免同一模型跑两遍
            return
        settings = self._settings_from_baked(self._current)
        self._preview_gen += 1
        gen = self._preview_gen
        layout = self._shared_layout()
        if settings.matte_mode == "chroma":
            try:
                self._show_frame_preview(orig, bgr, settings, layout)
            except Exception as exc:
                self._status(str(exc))
                return
            if layout is None and not self._full_pass_running():
                self._ensure_layout()
            return
        if self._preview and self._preview.isRunning():
            return
        if not model_ready(settings.ai_model):
            spec = model_spec(settings.ai_model)
            text = f"正在下载 {spec.label.split('·')[0].strip()}（约 {spec.size_mb} MB）…"
            self._set_wait_text(text)
            self._status(text)
        elif self.view_matte._rgb is None:
            self._set_wait_text("AI 抠像中…")
        self._preview = PreviewWorker(gen, bgr, settings, orig, layout)
        self._preview.ready.connect(self._on_preview_ready)
        self._preview.failed.connect(self._on_preview_failed)
        self._preview.start()

    def _show_frame_preview(
        self,
        orig: np.ndarray,
        bgr: np.ndarray,
        settings: Settings,
        layout: tuple | None,
    ) -> None:
        if layout is None:
            matted, placed, pix, key_color = process_single(bgr, settings)
        else:
            canvas_wh, union = layout
            matted, placed, pix, key_color = process_single(bgr, settings, canvas_wh, union)
        self._remember_base(placed, key_color)
        self._show_preview(orig, matted, pix)

    def _layout_key(self) -> tuple:
        settings = self._settings_from_baked(self._current)
        return (
            self._video.path if self._video else "",
            tuple(self._indices),
            settings.matte_mode,
            settings.chroma_color,
            settings.manual_key,
            settings.hue_tol,
            settings.sat_tol,
            settings.val_tol,
            settings.feather,
            settings.spill_strength,
            settings.choke,
            settings.strip_green,
            settings.strip_green_strength if settings.strip_green else 0,
            settings.ai_model,
            settings.crop_rect,
            settings.align,
            settings.padding,
            settings.min_alpha,
            settings.despeckle,
        )

    def _shared_layout(self) -> tuple | None:
        if self._video and self._layout and self._saved_layout_key == self._layout_key():
            return self._layout
        return None

    def _set_wait_text(self, text: str) -> None:
        if self.view_matte._rgb is None:
            self.view_matte.set_placeholder(text)
        if self.view_pix._rgb is None:
            self.view_pix.set_placeholder(text)

    def _full_pass_running(self) -> bool:
        preparing = self._preparing or bool(self._prep and self._prep.isRunning())
        exporting = bool(self._batch and self._batch.isRunning())
        return preparing or exporting

    def _retire_thread(self, thread: QThread) -> None:
        """运行中的线程不能立刻丢掉，否则窗口会闪退。"""
        self._retired_threads.append(thread)
        thread.finished.connect(lambda t=thread: self._retired_threads.remove(t) if t in self._retired_threads else None)

    def _ensure_layout(self) -> None:
        if not self._video:
            return
        if self._auto_prep_enabled() and not self._playing:
            # 自动整理会自己算统一画布，不必再单独跑一遍全片
            return
        if self._preparing:
            return
        key = self._layout_key()
        if self._saved_layout_key == key and self._layout:
            return
        if (
            self._layout_worker
            and self._layout_worker.isRunning()
            and self._layout_worker.key == key
        ):
            return
        if self._layout_worker and self._layout_worker.isRunning():
            self._layout_worker.cancel()
            self._retire_thread(self._layout_worker)
        self._status("正在计算全片共用的裁切框")
        self._layout_worker = LayoutWorker(
            self._video.path, self._settings_from_baked(self._current), key
        )
        self._layout_worker.ready.connect(self._on_layout_ready)
        self._layout_worker.failed.connect(self._on_layout_failed)
        self._layout_worker.start()

    def _on_layout_ready(self, key: object, canvas_wh: object, union: object) -> None:
        if key != self._layout_key():
            return
        self._saved_layout_key = key if isinstance(key, tuple) else None
        self._layout = (canvas_wh, union)  # type: ignore[assignment]
        self._status("已按全片统一裁切")
        self._schedule_preview()

    def _on_layout_failed(self, message: str) -> None:
        self.view_pix.set_placeholder(message)
        self._status(message)

    def _on_preview_ready(self, gen: int, orig, matted, pix) -> None:  # noqa: ANN001
        if gen != self._preview_gen or self._preparing or (self._playing and self._clip):
            if gen != self._preview_gen and not self._preparing and not self._playing:
                self._timer.start(40)
            return
        worker = self.sender()
        if isinstance(worker, PreviewWorker):
            self._remember_base(worker.placed, worker.key_color)
        self._show_preview(orig, matted, pix)
        if self._shared_layout() is None and not self._full_pass_running():
            self._ensure_layout()

    def _on_preview_failed(self, gen: int, message: str) -> None:
        if gen != self._preview_gen:
            self._timer.start(40)
            return
        self.view_matte.set_placeholder(message)
        self.view_pix.set_placeholder("抠像失败")
        self._status(message)

    def _poll_download(self) -> None:
        state = download_state()
        if state.seq == self._download_seq or not state.message:
            return
        self._download_seq = state.seq
        self._status(state.message)
        if self._preview and self._preview.isRunning() and not self._playing:
            self.view_matte.set_placeholder(state.message)
            self.view_pix.set_placeholder(state.message)
        if not state.active:
            self._pump_prep()

    def _show_preview(self, orig: np.ndarray, matted: np.ndarray, pix: np.ndarray) -> None:
        self.view_orig.set_image(orig)
        self.view_orig.set_crop_rect(self._crop if self.crop_chk.isChecked() else None)
        self.view_matte.set_image(composite_checker(matted, 10))
        shown = magnify_pixels(pix, 280)
        self.view_pix.set_image(composite_checker(shown, 8))
        self._set_frame_size_label(pix)

    def _start_batch_export(self) -> None:
        if self._batch and self._batch.isRunning():
            self._status("批量导出已经在跑了")
            return
        rows = self.queue.checked_indices()
        if not rows:
            QMessageBox.information(self, "提示", "先在队列里勾选要导出的视频")
            return
        out = self.out_dir.text().strip()
        if not out:
            QMessageBox.information(self, "提示", "请先选择导出目录")
            return
        try:
            Path(out).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "导出目录不可用", str(exc))
            return

        self._set_playing(False)
        self._prep_queue.clear()
        self._prep_forced = False
        self._resume_timer.stop()
        self._interrupted_path = None
        if self._prep is not None:
            running = self._item_by_path(self._prep.video_path)
            if running is not None and running.prep_state == "running":
                self._mark_prep(running, "")
        self._cancel_prepare(refresh=False)
        if self._layout_worker and self._layout_worker.isRunning():
            self._layout_worker.cancel()
        self._save_item_state()

        settings = self._settings_from_baked(None)
        skip_done = self.queue.skip_done.isChecked()
        note = " · 按上次整理的配置，与当前画面一致" if self._config_dirty() else ""
        jobs: list[BatchItem] = []
        for row in rows:
            item = self._items[row]
            if (
                skip_done
                and item.status == DONE
                and item.out_root
                and Path(item.out_root).is_dir()
            ):
                pass  # 保持完成状态，交给导出线程标记为跳过
            else:
                item.status = PENDING
                item.progress = 0
                item.message = ""
                item.error = ""
            jobs.append(item)
        self.queue.refresh_all()
        self._batch_rows = rows
        self._batch_done = 0
        if settings.matte_mode == "ai" and not model_ready(settings.ai_model):
            spec = model_spec(settings.ai_model)
            self._status(
                f"开始批量导出 {len(jobs)} 个视频 · 首次使用会先下载 {spec.label.split('·')[0].strip()}"
                f"（约 {spec.size_mb}MB）{note}"
            )
        else:
            self._status(f"开始批量导出 {len(jobs)} 个视频{note}")
        self.queue.set_busy(True)
        self.queue.set_progress(0, f"准备导出 {len(jobs)} 个视频…")
        self._set_panel_enabled(False)
        self._batch = BatchWorker(jobs, settings, out, skip_done)
        self._batch.itemStarted.connect(self._on_batch_item_started)
        self._batch.itemProgress.connect(self._on_batch_item_progress)
        self._batch.itemFinished.connect(self._on_batch_item_finished)
        self._batch.allFinished.connect(self._on_batch_finished)
        self._batch.start()

    def _cancel_export(self) -> None:
        if self._batch and self._batch.isRunning():
            self._batch.cancel()
            self.queue.set_progress(self.queue.progress.value(), "正在取消…")
            self._status("正在取消…")

    def _on_batch_item_started(self, index: int) -> None:
        row = self._batch_rows[index]
        item = self._items[row]
        self.queue.refresh_row(row)
        self.queue.set_progress(
            self._overall_percent(index, 0.0),
            f"[{index + 1}/{len(self._batch_rows)}] {item.name}",
        )
        self._status(f"[{index + 1}/{len(self._batch_rows)}] 正在导出 {item.name}")

    def _on_batch_item_progress(self, index: int, cur: int, total: int, msg: str) -> None:
        row = self._batch_rows[index]
        item = self._items[row]
        total = max(total, 1)
        item.progress = int(cur * 100 / total)
        self.queue.refresh_row(row)
        self.queue.set_progress(
            self._overall_percent(index, cur / total),
            f"[{index + 1}/{len(self._batch_rows)}] {item.name} · {msg}",
        )
        self._status(f"[{index + 1}/{len(self._batch_rows)}] {item.name} · {msg}")

    def _on_batch_item_finished(self, index: int) -> None:
        row = self._batch_rows[index]
        item = self._items[row]
        self.queue.refresh_row(row)
        if item.status == DONE:
            self._status(f"已导出 {item.name} → {item.out_root}")

    def _on_batch_finished(self, summary: object) -> None:
        self.queue.set_busy(False)
        self._set_panel_enabled(True)
        self.queue.refresh_all()
        if not isinstance(summary, BatchSummary):
            summary = BatchSummary(total=len(self._batch_rows))
        self.queue.set_progress(100 if summary.done or summary.skipped else 0, summary.text())
        self._status(f"批量导出结束 · {summary.text()}")
        if self._auto_prep_enabled():
            self._enqueue_prep([item.path for item in self._items])
            self._schedule_auto_prepare(600)
        failed = [
            self._items[row]
            for row in self._batch_rows
            if 0 <= row < len(self._items)
            and self._items[row].status == FAILED
            and self._items[row].error
        ]
        if failed:
            lines = "\n".join(f"· {item.name}：{item.error[:80]}" for item in failed[:8])
            more = f"\n… 另有 {len(failed) - 8} 个失败" if len(failed) > 8 else ""
            QMessageBox.warning(
                self, "批量导出有失败项", f"{len(failed)} 个视频导出失败：\n{lines}{more}"
            )

    def _overall_percent(self, index: int, fraction: float) -> int:
        total = max(1, len(self._batch_rows))
        return int(min(100, (index + max(0.0, min(1.0, fraction))) * 100 / total))

    def _set_panel_enabled(self, enabled: bool) -> None:
        """导出时锁住参数和队列，避免中途改设置导致结果对不上。"""
        for widget in (
            self.btn_ai,
            self.btn_chroma,
            self.model_combo,
            self.pick_btn,
            self.swatch,
            self.key_all_btn,
            self.crop_chk,
            self.slider,
            self.play_btn,
            self.auto_prep_chk,
            self.loop_chk,
            self.reprocess_btn,
            self.restore_btn,
        ):
            widget.setEnabled(enabled)
        if enabled:
            self.slider.setEnabled(self._video is not None)
            self.play_btn.setEnabled(self._video is not None)
        self.queue.list.setEnabled(enabled)
        panel = self.centralWidget().findChild(QScrollArea)
        if panel is not None:
            panel.setEnabled(enabled)

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        if self.sender() is not self._prep or self._prep is None:
            return
        total = max(total, 1)
        percent = int(cur * 100 / total)
        item = self._item_by_path(self._prep.video_path)
        if item is not None:
            item.prep_progress = percent
            if item.prep_state != "running":
                item.prep_state = "running"
            try:
                self.queue.refresh_row(self._items.index(item))
            except ValueError:
                pass
        self._refresh_overall_progress()
        name = Path(self._prep.video_path).name
        self._status(f"正在整理 {name} · {msg}")

    def _toggle_play(self) -> None:
        if not self._video or self._current is None:
            self._status("请先在队列里选一个视频")
            return
        if self._batch and self._batch.isRunning():
            self._status("批量导出进行中，请稍后再播放")
            return
        if self._prep_targets_current():
            self._prep_queue = [
                path for path in self._prep_queue if not self._same_path(path, self._current.path)
            ]
            self._mark_prep(self._current, "")
            self._cancel_prepare()
            self._status("已停止整理")
            return
        if self._playing:
            self._set_playing(False)
            self._status("已暂停")
            return
        cached = self._cached_clip(self._current)
        if cached is not None:
            self._adopt_clip(cached, self._item_key(self._current), autoplay=True)
            self._status(f"播放中 · {len(cached[2])} 帧 · 统一画布")
            return
        key = self._item_key(self._current)
        if self._clip and self._clip_key == key:
            self._set_playing(True)
            self._status(f"播放中 · {len(self._clip[2])} 帧 · 统一画布")
            return
        self._start_prepare_item(self._current, auto=False, steal=True)

    def _start_prepare_item(self, item: BatchItem, *, auto: bool, steal: bool) -> None:
        key = self._item_key(item)
        if self._prep is not None and self._prep.isRunning():
            if self._same_path(self._prep.video_path, item.path) and self._prep.key == key:
                self._mark_prep(item, "running")
                return
            if not steal:
                return
            other = self._prep.video_path
            self._cancel_prepare(refresh=False)
            if not self._same_path(other, item.path):
                other_item = self._item_by_path(other)
                if other_item is not None:
                    self._prep_queue = [
                        path for path in self._prep_queue if not self._same_path(path, other)
                    ]
                    self._prep_queue.insert(0, other_item.path)
                    self._mark_prep(other_item, "queued")
        self._prep_queue = [
            path for path in self._prep_queue if not self._same_path(path, item.path)
        ]
        if item is self._current and self._layout_worker and self._layout_worker.isRunning():
            self._layout_worker.cancel()
        self._auto_timer.stop()
        self._preparing = True
        self._prep_auto = auto
        self._prep_key = key
        self._mark_prep(item, "running")
        if item is self._current and not self._playing:
            self.play_btn.setText("停止整理")
            self.view_matte.set_placeholder("按当前设置整理中…")
            self.view_pix.set_placeholder("按当前设置整理中…")
        settings = self._settings_for_item(item)
        if settings.matte_mode == "ai" and not model_ready(settings.ai_model):
            spec = model_spec(settings.ai_model)
            self._status(f"正在下载 {spec.label}（约 {spec.size_mb}MB），完成后整理 {item.name}")
        elif item is self._current:
            self._status(f"正在整理 {item.name}，完成后直接播放")
        else:
            self._status(f"正在整理 {item.name}")
        self._prep = PlaybackWorker(item.path, settings, key)
        self._prep.progressed.connect(self._on_progress)
        self._prep.ready.connect(self._on_clip_ready)
        self._prep.failed.connect(self._on_clip_failed)
        self._prep.start()

    def _release_prep(self, worker: QThread | None) -> None:
        """放下对整理线程的引用。线程还在跑就先挂到 retired，避免析构运行中的 QThread。"""
        self._prep = None
        if worker is None or worker.isFinished():
            return
        self._retire_thread(worker)

    def _cancel_prepare(self, refresh: bool = True) -> None:
        self._preparing = False
        self._prep_key = None
        self._prep_auto = False
        self._auto_timer.stop()
        worker = self._prep
        if worker is not None:
            worker.cancel()
            # 取消的线程还可能把 ready/failed 发出来，先断开，免得它覆盖新的整理结果
            try:
                worker.progressed.disconnect()
                worker.ready.disconnect()
                worker.failed.disconnect()
            except (RuntimeError, TypeError):
                pass
        self._release_prep(worker)
        if not self._playing:
            self.play_btn.setText("播放")
            if refresh and self._video and not (self._batch and self._batch.isRunning()):
                # 停掉整理后补一张单帧预览，不让画面卡在「整理中」
                self._timer.start(200)

    def _on_clip_ready(self, clip: object) -> None:
        worker = self.sender()
        if worker is not self._prep or not isinstance(worker, PlaybackWorker):
            return
        auto = self._prep_auto
        path = worker.video_path
        key = worker.key
        self._preparing = False
        self._prep_auto = False
        self._prep_key = None
        self._release_prep(worker)
        item = self._item_by_path(path)
        usable = (
            item is not None
            and key == self._item_key(item)
            and isinstance(clip, tuple)
            and len(clip) == 3
            and bool(clip[2])
        )
        if usable and item is not None and isinstance(clip, tuple):
            self._remember_clip(item, key, clip)
            if self._current is item:
                self._adopt_clip(clip, key, autoplay=True)
                prefix = "自动整理完成" if auto else "播放中"
                self._status(f"{prefix} · {item.name} · {len(clip[2])} 帧")
            else:
                self._status(f"{item.name} 已整理完 · {len(clip[2])} 帧，点它可直接播放")
        else:
            if item is not None and item.prep_state == "running":
                self._mark_prep(item, "")
            if self._current is item:
                self.play_btn.setText("播放")
                self._status("没有可播放的帧")
            elif item is not None and self._auto_prep_enabled():
                self._interrupted_path = item.path
                self._resume_timer.start(900)
        self._pump_prep()

    def _on_clip_failed(self, message: str) -> None:
        worker = self.sender()
        if worker is not self._prep:
            return
        auto = self._prep_auto
        path = worker.video_path if isinstance(worker, PlaybackWorker) else ""
        self._preparing = False
        self._prep_auto = False
        self._prep_key = None
        self._release_prep(worker if isinstance(worker, QThread) else None)
        item = self._item_by_path(path) if path else None
        if item is not None:
            self._mark_prep(item, "")
        if self._current is not None and item is self._current:
            self.play_btn.setText("播放")
            self._status(message)
            self.view_pix.set_placeholder(message)
            self._set_wait_text(message)
            if not auto:
                QMessageBox.critical(self, "无法播放", message)
        else:
            name = item.name if item is not None else path
            self._status(f"{name} 整理失败：{message}")
        self._pump_prep()

    def _set_playing(self, on: bool) -> None:
        self._playing = on
        if on:
            fps = self._active_fps()
            self._play_timer.start(max(15, int(1000 / fps)))
            self.play_btn.setText("暂停")
            self.view_pix.set_title("序列帧播放")
        else:
            self._play_timer.stop()
            self.play_btn.setText("停止整理" if self._prep_targets_current() else "播放")
            if not self._prep_targets_current():
                self.view_pix.set_title("像素化（最近邻放大预览）")

    def _play_tick(self) -> None:
        if not self._clip:
            self._set_playing(False)
            return
        n = len(self._clip[2])
        if n <= 0:
            self._set_playing(False)
            return
        i = self.slider.value() + 1
        if i >= n:
            if self.loop_chk.isChecked():
                i = 0
            else:
                self._set_playing(False)
                self._status("播放结束")
                return
        self.slider.blockSignals(True)
        self.slider.setValue(i)
        self.slider.blockSignals(False)
        self._update_frame_label()
        self._show_clip_frame(i)

    def _show_clip_frame(self, index: int) -> None:
        if not self._clip:
            return
        origs, mattes, pixels = self._clip
        index = max(0, min(index, len(pixels) - 1))
        self.view_orig.set_image(origs[index])
        self.view_orig.set_crop_rect(None)
        self.view_matte.set_image(composite_checker(mattes[index], 10))
        shown = magnify_pixels(pixels[index], 280)
        self.view_pix.set_image(composite_checker(shown, 8))
        self._set_frame_size_label(pixels[index])
        self._update_frame_label()

    def _pause_for_scrub(self) -> None:
        if self._playing:
            self._set_playing(False)

    def closeEvent(self, event) -> None:  # noqa: ANN001
        try:
            if getattr(self, "_profile_timer", None) is not None:
                self._profile_timer.stop()
            self._persist_last()
        except Exception:
            pass
        self._set_playing(False)
        self._auto_timer.stop()
        self._resume_timer.stop()
        if self._layout_worker and self._layout_worker.isRunning():
            self._layout_worker.cancel()
            self._layout_worker.wait(2000)
        if self._prep and self._prep.isRunning():
            self._prep.cancel()
            self._prep.wait(2000)
        for thread in list(self._retired_threads):
            if thread.isRunning():
                thread.wait(2000)
        if self._batch and self._batch.isRunning():
            self._batch.cancel()
            self._batch.wait(3000)
        if self._probe and self._probe.isRunning():
            self._probe.cancel()
            self._probe.wait(2000)
        if self._preview and self._preview.isRunning():
            self._preview.wait(500)
        if self._video:
            self._video.close()
        super().closeEvent(event)
