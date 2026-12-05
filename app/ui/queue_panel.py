"""左侧批量队列：导入、列表、勾选、批量导出控制。"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.core.batch import (
    CANCELLED,
    DONE,
    FAILED,
    PENDING,
    RUNNING,
    SKIPPED,
    BatchItem,
)

STATUS_TEXT = {
    PENDING: "待处理",
    RUNNING: "处理中",
    DONE: "完成",
    FAILED: "失败",
    CANCELLED: "已取消",
    SKIPPED: "跳过",
}
STATUS_COLOR = {
    PENDING: "#9aa0a8",
    RUNNING: "#7fb8f5",
    DONE: "#7ddc9c",
    FAILED: "#f08a7a",
    CANCELLED: "#d9b06a",
    SKIPPED: "#9aa0a8",
}

ROW_HEIGHT = 78
THUMB_W, THUMB_H = 72, 42


class QueueRow(QWidget):
    """一行任务：勾选框 + 缩略图 + 名称 / 信息与状态。"""

    def __init__(self, item: BatchItem, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(8)

        self.check = QCheckBox()
        self.check.setChecked(item.checked)
        self.check.setToolTip("勾选后参与批量导出")
        layout.addWidget(self.check, 0, Qt.AlignmentFlag.AlignVCenter)

        self.thumb = QLabel()
        self.thumb.setFixedSize(THUMB_W, THUMB_H)
        self.thumb.setStyleSheet(
            "background:#1b1c1f; border:1px solid #3a3d42; border-radius:3px;"
        )
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.thumb, 0, Qt.AlignmentFlag.AlignVCenter)

        text_box = QVBoxLayout()
        text_box.setContentsMargins(0, 0, 0, 0)
        text_box.setSpacing(2)
        self._name_text = item.name
        self._info_text = item.info_text()
        self.name = QLabel(item.name)
        self.name.setToolTip(item.path)
        self.name.setStyleSheet("font-weight:600;")
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        text_box.addWidget(self.name)

        sub = QHBoxLayout()
        sub.setContentsMargins(0, 0, 0, 0)
        sub.setSpacing(6)
        self.info = QLabel(self._info_text)
        self.info.setStyleSheet("color:#9aa0a8; font-size:12px;")
        self.info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status = QLabel("")
        self.status.setStyleSheet("font-size:12px; font-weight:600;")
        sub.addWidget(self.info, 1)
        sub.addWidget(self.status, 0)
        text_box.addLayout(sub)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.setVisible(False)
        text_box.addWidget(self.bar)

        prep_row = QHBoxLayout()
        prep_row.setContentsMargins(0, 0, 0, 0)
        prep_row.setSpacing(6)
        self.prep_label = QLabel("整理中")
        self.prep_label.setMinimumWidth(48)
        self.prep_label.setToolTip("这条视频的整理进度")
        self.prep_bar = QProgressBar()
        self.prep_bar.setRange(0, 100)
        self.prep_bar.setValue(0)
        self.prep_bar.setTextVisible(False)
        self.prep_bar.setFixedHeight(8)
        self.prep_bar.setToolTip("这条视频的整理进度")
        prep_row.addWidget(self.prep_label, 0)
        prep_row.addWidget(self.prep_bar, 1)
        text_box.addLayout(prep_row)

        layout.addLayout(text_box, 1)

        # 除勾选框外都把鼠标事件交给列表，点哪一行都能选中
        for widget in (self.thumb, self.name, self.info, self.status, self.bar, self.prep_label, self.prep_bar):
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def update_from(self, item: BatchItem) -> None:
        self.check.setChecked(item.checked)
        self._name_text = item.name
        self._info_text = item.info_text()
        self.info.setToolTip(self._info_text)
        status = STATUS_TEXT.get(item.status, item.status)
        if item.status == RUNNING:
            status = f"{status} {item.progress}%"
        self.status.setText(status)
        self.status.setStyleSheet(
            f"font-size:12px; font-weight:600; color:{STATUS_COLOR.get(item.status, '#9aa0a8')};"
        )
        tip = item.error or item.message or status
        self.status.setToolTip(tip)
        self.name.setToolTip(item.path)
        running = item.status == RUNNING
        self.bar.setVisible(running)
        if running:
            self.bar.setValue(item.progress)
        done = item.prep_state == "ready"
        self.prep_label.setText("完成" if done else "整理中")
        color = "#7ddc9c" if done else "#e2b15a"
        self.prep_label.setStyleSheet(f"font-size:12px; font-weight:700; color:{color};")
        self.prep_bar.setValue(100 if done else max(0, min(100, int(item.prep_progress))))
        self.prep_bar.setStyleSheet(
            "QProgressBar { background:#2b2e33; border:none; border-radius:3px; }"
            f"QProgressBar::chunk {{ background:{color}; border-radius:3px; }}"
        )
        self._elide()

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        """宽度不够时截断文字，不让长文件名把整行撑出可视区。"""
        for label, text in ((self.name, self._name_text), (self.info, self._info_text)):
            width = label.width()
            if width <= 8:
                continue
            label.setText(
                label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)
            )

    def set_thumb(self, pixmap: QPixmap) -> None:
        self.thumb.setPixmap(
            pixmap.scaled(
                THUMB_W,
                THUMB_H,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class QueuePanel(QWidget):
    """视频队列 + 批量导出。选中一行就在中间预览它。"""

    addFilesRequested = Signal()
    addFolderRequested = Signal()
    removeRequested = Signal()
    clearRequested = Signal()
    currentChanged = Signal(int)
    checkedChanged = Signal()
    exportRequested = Signal()
    cancelRequested = Signal()
    browseOutRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[BatchItem] = []
        self._rows: list[QueueRow] = []
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        queue_box = QGroupBox("批量队列")
        ql = QVBoxLayout(queue_box)
        ql.setSpacing(6)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.add_files_btn = QPushButton("添加视频…")
        self.add_files_btn.setToolTip("一次可以选多个视频文件")
        self.add_folder_btn = QPushButton("添加文件夹…")
        self.add_folder_btn.setToolTip("递归扫描文件夹里所有视频")
        self.remove_btn = QPushButton("移除")
        self.remove_btn.setToolTip("把选中的行移出队列")
        self.clear_btn = QPushButton("清空")
        for btn in (self.add_files_btn, self.add_folder_btn, self.remove_btn, self.clear_btn):
            btn_row.addWidget(btn)
        ql.addLayout(btn_row)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setUniformItemSizes(True)
        self.list.setMinimumHeight(220)
        self.list.setStyleSheet(
            "QListWidget { background:#24262b; border:1px solid #3a3d42; border-radius:5px; }"
            "QListWidget::item { border-bottom:1px solid #2e3136; }"
            "QListWidget::item:selected { background:#2c4a6e; }"
            "QListWidget::item:hover { background:#2b3038; }"
        )
        self.list.currentRowChanged.connect(self._on_current_changed)
        ql.addWidget(self.list, 1)

        self.empty_hint = QLabel("把视频或文件夹拖进窗口，\n或点上面的按钮添加。")
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setStyleSheet("color:#8a9099; padding:10px;")
        ql.addWidget(self.empty_hint)

        sel_row = QHBoxLayout()
        sel_row.setSpacing(6)
        self.select_all_btn = QPushButton("全选")
        self.select_none_btn = QPushButton("全不选")
        self.count_label = QLabel("队列为空")
        self.count_label.setStyleSheet("color:#9aa0a8;")
        sel_row.addWidget(self.select_all_btn)
        sel_row.addWidget(self.select_none_btn)
        sel_row.addStretch(1)
        sel_row.addWidget(self.count_label)
        ql.addLayout(sel_row)
        root.addWidget(queue_box, 1)

        export_box = QGroupBox("批量导出")
        el = QVBoxLayout(export_box)
        el.setSpacing(6)
        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)
        self.out_dir = QLineEdit()
        self.out_dir.setPlaceholderText("导出目录")
        self.browse_btn = QPushButton("…")
        self.browse_btn.setFixedWidth(34)
        self.browse_btn.setToolTip("选择导出目录")
        dir_row.addWidget(self.out_dir, 1)
        dir_row.addWidget(self.browse_btn)
        el.addLayout(dir_row)

        opt_row = QHBoxLayout()
        self.export_gif = QCheckBox("同时导出 GIF")
        self.export_gif.setChecked(True)
        self.export_gif.setToolTip("和序列帧放在同一目录，文件名为 preview.gif")
        self.skip_done = QCheckBox("跳过已导出")
        self.skip_done.setToolTip("上次已经导出成功的视频不再重跑")
        opt_row.addWidget(self.export_gif)
        opt_row.addWidget(self.skip_done)
        opt_row.addStretch(1)
        el.addLayout(opt_row)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.export_btn = QPushButton("导出勾选的视频")
        self.export_btn.setObjectName("exportBtn")
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        act_row.addWidget(self.export_btn, 2)
        act_row.addWidget(self.cancel_btn, 1)
        el.addLayout(act_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        el.addWidget(self.progress)
        self.summary_label = QLabel("尚未导出")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color:#9aa0a8;")
        el.addWidget(self.summary_label)
        root.addWidget(export_box)

        self.add_files_btn.clicked.connect(self.addFilesRequested)
        self.add_folder_btn.clicked.connect(self.addFolderRequested)
        self.remove_btn.clicked.connect(self.removeRequested)
        self.clear_btn.clicked.connect(self.clearRequested)
        self.select_all_btn.clicked.connect(lambda: self._set_all_checked(True))
        self.select_none_btn.clicked.connect(lambda: self._set_all_checked(False))
        self.export_btn.clicked.connect(self.exportRequested)
        self.cancel_btn.clicked.connect(self.cancelRequested)
        self.browse_btn.clicked.connect(self.browseOutRequested)

        self._sync_buttons()

    # ---- 队列内容 ----

    def set_items(self, items: list[BatchItem], keep_current: int = -1) -> None:
        """整表重建。增删队列后调用。"""
        self._items = items
        self._updating = True
        self.list.clear()
        self._rows = []
        for index, item in enumerate(items):
            row = QueueRow(item)
            row.check.toggled.connect(
                lambda checked, i=index: self._on_check_toggled(i, checked)
            )
            list_item = QListWidgetItem(self.list)
            list_item.setSizeHint(QSize(0, ROW_HEIGHT))
            list_item.setToolTip(item.path)
            self.list.setItemWidget(list_item, row)
            self._rows.append(row)
            row.update_from(item)
        self._updating = False
        self.empty_hint.setVisible(not items)
        self.list.setVisible(bool(items))
        if 0 <= keep_current < len(items):
            self.set_current(keep_current)
        else:
            self.currentChanged.emit(-1)
        self._sync_buttons()

    def refresh_row(self, index: int) -> None:
        if 0 <= index < len(self._rows):
            self._rows[index].update_from(self._items[index])

    def refresh_all(self) -> None:
        for index in range(len(self._rows)):
            self.refresh_row(index)
        self._sync_buttons()

    def set_thumb(self, index: int, pixmap: QPixmap) -> None:
        if 0 <= index < len(self._rows):
            self._rows[index].set_thumb(pixmap)

    # ---- 选择与勾选 ----

    def current_index(self) -> int:
        return self.list.currentRow()

    def set_current(self, index: int) -> None:
        if 0 <= index < len(self._rows):
            self.list.setCurrentRow(index)
        else:
            self.list.clearSelection()
            self.list.setCurrentRow(-1)

    def checked_indices(self) -> list[int]:
        return [i for i, item in enumerate(self._items) if item.checked]

    def selected_indices(self) -> list[int]:
        return sorted(i.row() for i in self.list.selectedIndexes())

    def _set_all_checked(self, checked: bool) -> None:
        self._updating = True
        for index, row in enumerate(self._rows):
            row.check.setChecked(checked)
            self._items[index].checked = checked
        self._updating = False
        self._sync_buttons()
        self.checkedChanged.emit()

    def _on_check_toggled(self, index: int, checked: bool) -> None:
        if self._updating or not (0 <= index < len(self._items)):
            return
        self._items[index].checked = checked
        self._sync_buttons()
        self.checkedChanged.emit()

    def _on_current_changed(self, row: int) -> None:
        if self._updating:
            return
        self.currentChanged.emit(row if 0 <= row < len(self._items) else -1)

    def _sync_buttons(self) -> None:
        total = len(self._items)
        checked = len(self.checked_indices())
        busy = self.cancel_btn.isEnabled()
        self.count_label.setText("队列为空" if total == 0 else f"已勾选 {checked} / {total}")
        self.export_btn.setText(
            f"导出勾选的 {checked} 个视频" if checked else "导出勾选的视频"
        )
        self.export_btn.setEnabled(checked > 0 and not busy)
        self.remove_btn.setEnabled(total > 0 and not busy)
        self.clear_btn.setEnabled(total > 0 and not busy)
        self.add_files_btn.setEnabled(not busy)
        self.add_folder_btn.setEnabled(not busy)
        self.select_all_btn.setEnabled(total > 0)
        self.select_none_btn.setEnabled(total > 0)
        self.out_dir.setEnabled(not busy)
        self.browse_btn.setEnabled(not busy)
        self.export_gif.setEnabled(not busy)
        self.skip_done.setEnabled(not busy)

    # ---- 导出状态 ----

    def set_busy(self, busy: bool) -> None:
        self.cancel_btn.setEnabled(busy)
        self._sync_buttons()

    def set_progress(self, value: int, text: str | None = None) -> None:
        self.progress.setValue(max(0, min(100, int(value))))
        if text is not None:
            self.summary_label.setText(text)
