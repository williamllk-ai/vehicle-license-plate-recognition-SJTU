"""PySide6 desktop interface with asynchronous inference and per-plate inspection."""
from datetime import datetime
import json
from pathlib import Path
import uuid

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout,
    QHeaderView, QLabel, QMainWindow, QMessageBox, QPushButton, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from plate_system import PlateSystem, ROOT, annotate, export_results, read_image


class ImagePanel(QLabel):
    def __init__(self, text=''):
        super().__init__(text)
        self.pixmap_source = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(80, 45)
        self.setStyleSheet('background:#edf3f7; border-radius:8px; color:#718296;')

    def show_image(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        h, w = rgb.shape[:2]
        self.pixmap_source = QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy())
        self.update_image()

    def update_image(self):
        if self.pixmap_source is not None:
            self.setPixmap(self.pixmap_source.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self.update_image()
        super().resizeEvent(event)

    def clear_image(self, text=''):
        self.pixmap_source = None
        self.clear()
        self.setText(text)


class InferenceWorker(QThread):
    completed = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, path, system, factory=PlateSystem):
        super().__init__()
        self.path, self.system = path, system
        self.factory = factory

    def run(self):
        try:
            if self.system is None:
                self.system = self.factory()
            image = read_image(self.path)
            plates, timings = self.system.process(image)
            self.completed.emit(image, plates, timings)
        except Exception as error:
            self.failed.emit(str(error))


class MainWindow(QMainWindow):
    run_finished = Signal()

    def __init__(self, profiles=None):
        super().__init__()
        self.setWindowTitle('车牌识别系统 · 视频多媒体检索实践')
        self.resize(1200, 850)
        self.setMinimumSize(1000, 760)
        self.system = None
        self.profiles = profiles or {}
        self.worker = None
        self.image, self.plates, self.timings = None, [], {}
        self.path = None
        self.last_error = ''
        self.setAcceptDrops(True)
        self.setStyleSheet('''
            QMainWindow { background:#f5f7fa; }
            QWidget { font-family:"Microsoft YaHei"; font-size:13px; color:#253c50; }
            QPushButton { background:#167f88; color:white; border:0; border-radius:6px; padding:9px 20px; }
            QPushButton:hover { background:#116c75; }
            QPushButton:disabled { background:#b7c8d0; }
            QTableWidget { background:white; border:0; gridline-color:#e4ebef; selection-background-color:#d6eeef; selection-color:#173c53; }
            QHeaderView::section { background:#eaf0f4; padding:8px 4px; border:0; font-weight:bold; }
            QFrame#card { background:white; border-radius:10px; }
        ''')
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(24, 20, 24, 16)
        header = QHBoxLayout()
        title = QLabel('车牌识别系统')
        title.setStyleSheet('font-size:27px; font-weight:bold; color:#173c53;')
        header.addWidget(title)
        header.addStretch()
        self.mode = QComboBox()
        if self.profiles:
            self.setWindowTitle('车牌识别系统 · 研究版')
            self.mode.addItems(list(self.profiles))
            self.mode.setAccessibleName('识别模式')
            self.mode.setStyleSheet('QComboBox { background:white; padding:7px 9px; border:1px solid #cddbe4; border-radius:5px; }')
            self.mode.currentIndexChanged.connect(self.change_profile)
            header.addWidget(QLabel('识别模式'))
            header.addWidget(self.mode)
        self.open_button = QPushButton('打开图片')
        self.open_button.clicked.connect(self.choose_file)
        self.export_button = QPushButton('导出结果')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.choose_export)
        header.addWidget(self.open_button)
        header.addWidget(self.export_button)
        outer.addLayout(header)
        caption = QLabel('定位  /  透视校正  /  字符分割与检索  /  颜色与文字识别')
        caption.setStyleSheet('color:#758898; padding:2px 0 10px;')
        outer.addWidget(caption)
        main = QSplitter(Qt.Horizontal)
        left = self.card()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.heading('01   原图与定位'))
        self.canvas = ImagePanel('点击“打开图片”，或将图片拖入窗口')
        left_layout.addWidget(self.canvas, 1)
        self.file_label = QLabel('支持 JPG / PNG / BMP / WEBP / TIFF')
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet('font-size:11px; color:#758898;')
        left_layout.addWidget(self.file_label)
        main.addWidget(left)
        right = self.card()
        layout = QVBoxLayout(right)
        layout.addWidget(self.heading('02   识别结果'))
        self.summary = QLabel('等待图片')
        self.summary.setStyleSheet('font-size:17px; color:#167f88; font-weight:bold;')
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['编号', '车牌号码', '颜色', '字数'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMaximumHeight(165)
        self.table.itemSelectionChanged.connect(self.select_plate)
        layout.addWidget(self.table)
        layout.addWidget(self.heading('03   校正车牌与二值图'))
        self.crop = ImagePanel('校正车牌')
        self.crop.setMinimumHeight(95)
        self.binary = ImagePanel('字符二值图')
        self.binary.setMinimumHeight(72)
        layout.addWidget(self.crop)
        layout.addWidget(self.binary)
        layout.addWidget(self.heading('04   字符分割 · 字符库 Top-3'))
        self.characters = ImagePanel('逐字分割结果')
        self.characters.setMinimumHeight(83)
        layout.addWidget(self.characters)
        self.matches = QLabel('选择结果行后查看各字符的检索候选。')
        self.matches.setWordWrap(True)
        self.matches.setStyleSheet('font-size:11px; line-height:140%; color:#597282;')
        layout.addWidget(self.matches)
        self.detail = QLabel('')
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet('color:#758898; font-size:11px;')
        layout.addWidget(self.detail)
        layout.addStretch()
        main.addWidget(right)
        main.setSizes([640, 510])
        main.setChildrenCollapsible(False)
        outer.addWidget(main, 1)
        self.status = QLabel('离线运行  ·  首次识别需要加载模型')
        self.status.setStyleSheet('font-size:12px; color:#758898; padding-top:8px;')
        outer.addWidget(self.status)

    @staticmethod
    def card():
        frame = QFrame()
        frame.setObjectName('card')
        return frame

    @staticmethod
    def heading(text):
        label = QLabel(text)
        label.setStyleSheet('font-size:14px; font-weight:bold; padding:8px 0 5px; color:#254d67;')
        return label

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择图片', str(ROOT / 'samples'),
            '图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;所有文件 (*)')
        if path:
            self.open_path(path)

    def change_profile(self):
        self.system = None
        if self.path is not None:
            self.open_path(self.path)

    def open_path(self, path):
        if self.worker and self.worker.isRunning():
            return
        self.path = Path(path)
        self.image, self.plates, self.timings = None, [], {}
        self.table.setRowCount(0)
        for panel in (self.canvas, self.crop, self.binary, self.characters):
            panel.clear_image('处理中…')
        self.summary.setText('正在识别…')
        self.matches.setText('')
        self.detail.setText('')
        self.last_error = ''
        self.file_label.setText(self.path.name)
        self.open_button.setEnabled(False)
        self.mode.setEnabled(False)
        self.export_button.setEnabled(False)
        self.status.setText('正在读取图片并运行模型…')
        factory = self.profiles.get(self.mode.currentText(), PlateSystem)
        self.worker = InferenceWorker(self.path, self.system, factory)
        self.worker.completed.connect(self.show_result)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def show_result(self, image, plates, timings):
        self.image, self.plates, self.timings = image, plates, timings
        if self.profiles:
            self.timings['profile'] = self.mode.currentText()
        self.system = self.worker.system
        self.canvas.show_image(annotate(image, plates))
        self.summary.setText(f'检测到 {len(plates)} 张车牌' if plates else '未检测到车牌')
        self.table.setRowCount(len(plates))
        for row, plate in enumerate(plates):
            for column, value in enumerate((row + 1, plate.text or '未读出', plate.color, len(plate.text))):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, column, item)
        if plates:
            self.table.selectRow(0)
        else:
            for panel in (self.crop, self.binary, self.characters):
                panel.clear_image('无车牌')
        self.file_label.setText(f'{self.path.name}  ·  {image.shape[1]} × {image.shape[0]} px')
        self.status.setText(f'识别完成  ·  {timings["total_ms"]:.1f} ms  ·  点击结果行可切换车牌')
        self.export_button.setEnabled(True)

    def select_plate(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.plates):
            return
        plate = self.plates[row]
        self.crop.show_image(plate.crop)
        self.binary.show_image(plate.binary)
        gutter = np.zeros((48, 5), np.uint8)
        strip = np.hstack([np.hstack((character, gutter)) for character in plate.characters])
        self.characters.show_image(strip)
        lines = [f'{i + 1}. ' + ' / '.join(f'{m["char"]} {m["similarity"]:.2f}' for m in candidates)
                 for i, candidates in enumerate(plate.matches)]
        self.matches.setText('    '.join(lines))
        library_text = ''.join(m[0]['char'] for m in plate.matches)
        self.detail.setText(f'序列识别 {plate.text}   ·   字符库匹配 {library_text}\n'
            f'识别置信度 {plate.confidence:.1%}   ·   {"双层" if plate.double else "单层"}车牌')

    def show_error(self, message):
        self.last_error = message
        self.summary.setText('图片无法处理')
        self.status.setText(message)
        for panel in (self.canvas, self.crop, self.binary, self.characters):
            panel.clear_image('请选择其他图片')
        # Inline errors leave the picker usable and avoid repeated modal dialogs.

    def worker_finished(self):
        self.open_button.setEnabled(True)
        self.mode.setEnabled(True)
        self.run_finished.emit()

    def choose_export(self):
        parent = QFileDialog.getExistingDirectory(self, '选择导出位置')
        if not parent:
            return
        target = Path(parent) / ('识别结果_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        self.save_output(target)

    def save_output(self, target):
        try:
            export_results(target, self.image, self.plates, self.timings)
            self.status.setText(f'已导出至 {target}')
        except OSError as error:
            self.status.setText(f'导出失败，请检查保存位置。{error}')

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.open_button.isEnabled():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self.open_path(urls[0].toLocalFile())

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.status.setText('正在完成当前识别，请稍后关闭。')
            event.ignore()
            return
        super().closeEvent(event)


def launch(image=None, self_test=None):
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont('Microsoft YaHei', 10))
    window = MainWindow()
    window.show()
    if self_test:
        run_gui_checks(app, window, Path(self_test))
    elif image:
        QTimer.singleShot(150, lambda: window.open_path(image))
    return app.exec()


def run_gui_checks(app, window, directory):
    """Exercise the same GUI entry point and save actual rendered windows."""
    directory.mkdir(parents=True, exist_ok=True)
    cases = [('blue', ROOT / 'samples/special/single_blue.jpg'),
             ('green', ROOT / 'samples/special/single_green.jpg'),
             ('multi', ROOT / 'samples/functional/multi.png'),
             ('negative', ROOT / 'samples/ccpd/ccpd_np/112.jpg'),
             ('invalid', ROOT / 'readme.md'),
             ('corrupt', ROOT / 'samples/functional/corrupt.jpg')]
    records, current = [], [0]

    def next_case():
        if current[0] == len(cases):
            (directory / 'gui_checks.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), 'utf-8')
            app.quit()
            return
        name, path = cases[current[0]]
        window.open_path(path)

    def completed():
        QTimer.singleShot(300, capture)

    def capture():
        name, path = cases[current[0]]
        window.grab().save(str(directory / f'gui_{name}.png'))
        records.append({'case': name, 'file': str(path), 'plates': [p.record() for p in window.plates],
                        'error': window.last_error, 'open_enabled': window.open_button.isEnabled(),
                        'export_enabled': window.export_button.isEnabled()})
        current[0] += 1
        QTimer.singleShot(100, next_case)

    window.run_finished.connect(completed)
    QTimer.singleShot(200, next_case)
    QTimer.singleShot(120_000, app.quit)
