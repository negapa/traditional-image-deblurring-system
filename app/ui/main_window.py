import numpy as np
import cv2
import time
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QFrame, QLabel, QPushButton, QComboBox,
    QFileDialog, QMessageBox, QProgressBar, QGroupBox,
    QSizePolicy, QCheckBox
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QDragEnterEvent, QDropEvent

from .styles import COLORS
from .image_viewer import ImageViewer, ComparisonViewer
from .parameter_panel import ParameterPanel
from .psf_viewer import PSFViewer

from methods.deblur_methods import DeblurEngine, DeblurMethod
from common.io import ImageUtils


class DeblurWorker(QThread):
    finished = Signal(object)
    progress = Signal(int)
    error = Signal(str)
    
    def __init__(self, engine: DeblurEngine, image: np.ndarray, 
                 method: DeblurMethod, params: dict, psf: np.ndarray):
        super().__init__()
        self.engine = engine
        self.image = image
        self.method = method
        self.params = params
        self.psf = psf
    
    def run(self):
        try:
            self.engine.set_progress_callback(lambda p: self.progress.emit(p))
            result = self.engine.deblur(self.image, self.method, self.params, self.psf)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# Simplified stylesheet - dark mode with rounded corners
SIMPLE_STYLE = f"""
QMainWindow, QWidget {{
    background-color: {COLORS['background']};
    color: {COLORS['text_primary']};
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}}
QGroupBox {{
    background-color: {COLORS['surface']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    margin-top: 8px;
    padding: 6px;
    padding-top: 16px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
    color: {COLORS['text_secondary']};
    font-size: 10px;
    font-weight: 600;
}}
QPushButton {{
    background-color: {COLORS['surface']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 4px 8px;
}}
QPushButton:hover {{
    background-color: {COLORS['surface_hover']};
}}
QComboBox {{
    background-color: {COLORS['surface']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 4px 8px;
    padding-right: 24px;
}}
QComboBox::drop-down {{
    border: 0px;
    background: transparent;
    width: 20px;
}}
QComboBox::down-arrow {{
    image: none;
    border-style: solid;
    border-width: 5px 4px 0 4px;
    border-color: {COLORS['text_secondary']} transparent transparent transparent;
}}
QComboBox QAbstractItemView {{
    background-color: {COLORS['surface']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    selection-background-color: {COLORS['accent_subtle']};
    outline: none;
}}
QSlider::groove:horizontal {{
    background: {COLORS['background_light']};
    height: 4px;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {COLORS['text_secondary']};
    width: 10px;
    height: 10px;
    margin: -3px 0;
    border-radius: 5px;
}}
QSlider::handle:horizontal:hover {{
    background: {COLORS['accent']};
}}
QSlider::sub-page:horizontal {{
    background: {COLORS['accent']};
    border-radius: 2px;
}}
QCheckBox {{
    color: {COLORS['text_primary']};
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {COLORS['border']};
    border-radius: 3px;
    background: {COLORS['background_light']};
}}
QCheckBox::indicator:checked {{
    background: {COLORS['accent']};
    border-color: {COLORS['accent']};
}}
QProgressBar {{
    background: {COLORS['background_light']};
    border: none;
    border-radius: 2px;
    height: 3px;
}}
QProgressBar::chunk {{
    background: {COLORS['accent']};
    border-radius: 2px;
}}
QSpinBox, QDoubleSpinBox {{
    background-color: {COLORS['background_light']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 3px;
    padding: 2px;
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QSplitter::handle {{
    background: {COLORS['border']};
}}
QSplitter::handle:horizontal {{
    width: 2px;
}}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("Image Deblurring Studio")
        self.setMinimumSize(900, 550)
        self.resize(1000, 650)
        
        self.engine = DeblurEngine()
        self.current_image = None
        self.deblurred_image = None
        self.worker = None
        self.live_preview_enabled = True
        self.preview_timer = QTimer()
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self._do_live_preview)
        
        self.setStyleSheet(SIMPLE_STYLE)
        self._setup_ui()
        self.setAcceptDrops(True)
        self._on_method_changed(0)
    
    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(2)
        
        # Center: Image Comparison with Choose button
        self.comparison_viewer = ComparisonViewer(open_callback=self._open_image)
        self.comparison_viewer.sync_zoom(True)
        splitter.addWidget(self.comparison_viewer)
        
        # Right Panel: Controls
        right_panel = QFrame()
        right_panel.setStyleSheet(f"background-color: {COLORS['background']};")
        right_panel.setFixedWidth(260)
        
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(4)
        
        # Deblur Method Group
        method_group = QGroupBox("Deblur Method")
        method_layout = QVBoxLayout(method_group)
        method_layout.setContentsMargins(6, 4, 6, 4)
        method_layout.setSpacing(4)
        
        self.method_combo = QComboBox()
        self.method_combo.setFixedHeight(26)
        for method in DeblurMethod:
            info = DeblurEngine.METHOD_INFO.get(method, {})
            self.method_combo.addItem(info.get('name', method.value), method)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        method_layout.addWidget(self.method_combo)
        
        right_layout.addWidget(method_group)
        
        # PSF Viewer (blur kernel controls)
        self.psf_viewer = PSFViewer()
        self.psf_viewer.psf_changed.connect(self._on_psf_changed)
        right_layout.addWidget(self.psf_viewer)
        
        # Parameters Group
        params_group = QGroupBox("Parameters")
        params_layout = QVBoxLayout(params_group)
        params_layout.setContentsMargins(6, 4, 6, 4)
        params_layout.setSpacing(4)
        
        self.parameter_panel = ParameterPanel()
        self.parameter_panel.parameters_changed.connect(self._on_params_changed)
        params_layout.addWidget(self.parameter_panel)
        
        right_layout.addWidget(params_group, 1)
        
        # Bottom controls - compact
        bottom_frame = QFrame()
        bottom_frame.setStyleSheet(f"background-color: {COLORS['surface']}; border-radius: 4px;")
        bottom_layout = QVBoxLayout(bottom_frame)
        bottom_layout.setContentsMargins(6, 6, 6, 6)
        bottom_layout.setSpacing(4)
        
        # Live Preview checkbox
        self.live_preview_checkbox = QCheckBox("Live Preview")
        self.live_preview_checkbox.setChecked(True)
        self.live_preview_checkbox.toggled.connect(self._toggle_live_preview)
        bottom_layout.addWidget(self.live_preview_checkbox)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(3)
        bottom_layout.addWidget(self.progress_bar)
        
        # Buttons - compact
        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setFixedHeight(24)
        self.apply_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['accent']};
                color: {COLORS['background_dark']};
                border: none;
                border-radius: 4px;
                font-weight: 600;
            }}
            QPushButton:hover {{ background-color: {COLORS['accent_hover']}; }}
            QPushButton:disabled {{ background-color: {COLORS['border']}; color: {COLORS['text_muted']}; }}
        """)
        self.apply_btn.clicked.connect(self._apply_deblurring)
        btn_row.addWidget(self.apply_btn)
        
        self.save_btn = QPushButton("Save")
        self.save_btn.setFixedHeight(24)
        self.save_btn.clicked.connect(self._save_result)
        btn_row.addWidget(self.save_btn)
        
        bottom_layout.addLayout(btn_row)
        right_layout.addWidget(bottom_frame)
        
        splitter.addWidget(right_panel)
        splitter.setSizes([700, 260])
        main_layout.addWidget(splitter)
    
    def _on_method_changed(self, index: int):
        method = self.method_combo.itemData(index)
        if method is None:
            return
        self.engine.set_method(method)
        param_defs = self.engine.get_param_definitions(method)
        self.parameter_panel.set_parameters(param_defs)
        self._schedule_preview()
    
    def _on_params_changed(self, params: dict):
        self.engine.set_params(params)
        self._schedule_preview()
    
    def _on_psf_changed(self, psf: np.ndarray):
        self.engine.set_psf(psf)
        self._schedule_preview()
    
    def _schedule_preview(self):
        if self.live_preview_enabled and self.current_image is not None:
            self.preview_timer.start(200)
    
    def _do_live_preview(self):
        if self.current_image is None:
            return
        try:
            h, w = self.current_image.shape[:2]
            max_size = 400
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                preview_image = cv2.resize(self.current_image, None, fx=scale, fy=scale)
            else:
                preview_image = self.current_image.copy()
            
            psf = self.psf_viewer.get_psf()
            if psf is None:
                return

            if max(h, w) > max_size:
                # The preview image is smaller, so the blur in it is smaller too:
                # shrink the kernel by the same factor (keeping odd sizes and sum 1).
                kh, kw = psf.shape
                nh = max(1, int(round(kh * scale))) | 1
                nw = max(1, int(round(kw * scale))) | 1
                psf = cv2.resize(psf.astype(np.float64), (nw, nh), interpolation=cv2.INTER_AREA)
                if psf.sum() > 0:
                    psf = psf / psf.sum()

            result = self.engine.deblur(preview_image, psf=psf)
            if result is None:
                return
            
            if max(h, w) > max_size:
                result = cv2.resize(result, (w, h))
            
            self.deblurred_image = result.copy()
            self.comparison_viewer.set_output_image(self.deblurred_image)
        except Exception as e:
            print(f"Live preview error: {e}")
    
    def _apply_deblurring(self):
        if self.current_image is None:
            QMessageBox.warning(self, "No Image", "Please choose an image first.")
            return
        
        self.apply_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        psf = self.psf_viewer.get_psf()
        params = self.parameter_panel.get_parameters()
        method = self.engine.current_method
        
        self.worker = DeblurWorker(self.engine, self.current_image, method, params, psf)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_deblur_finished)
        self.worker.error.connect(self._on_deblur_error)
        self.worker.start()
    
    def _on_progress(self, value: int):
        self.progress_bar.setValue(value)
    
    def _on_deblur_finished(self, result: np.ndarray):
        self.deblurred_image = result
        self.comparison_viewer.set_output_image(result)
        self.progress_bar.setVisible(False)
        self.apply_btn.setEnabled(True)
        
        estimated_psf = self.engine.get_estimated_psf()
        if estimated_psf is not None:
            self.psf_viewer.set_psf(estimated_psf)
    
    def _on_deblur_error(self, error: str):
        self.progress_bar.setVisible(False)
        self.apply_btn.setEnabled(True)
        QMessageBox.critical(self, "Error", f"Deblurring failed:\n{error}")
    
    def _toggle_live_preview(self, enabled: bool):
        self.live_preview_enabled = enabled
        if enabled:
            self._schedule_preview()
    
    def _open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp);;All Files (*)"
        )
        if file_path:
            self._load_image(file_path)
    
    def _load_image(self, path: str):
        try:
            image = ImageUtils.load_image(path)
            if image is not None:
                self.current_image = image
                self.comparison_viewer.set_input_image(image)
                self.comparison_viewer.set_output_image(None)
                QTimer.singleShot(100, self.comparison_viewer.fit_both)
                self.setWindowTitle(f"Image Deblurring Studio - {Path(path).name}")
                self._schedule_preview()
            else:
                QMessageBox.critical(self, "Error", f"Failed to load image:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load image:\n{path}\n\nError: {str(e)}")
    
    def _save_result(self):
        if self.deblurred_image is None:
            QMessageBox.warning(self, "No Result", "No deblurred image to save.")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Result", "deblurred.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;TIFF (*.tiff *.tif);;All Files (*)"
        )
        if file_path:
            success = ImageUtils.save_image(self.deblurred_image, file_path)
            if not success:
                QMessageBox.critical(self, "Error", f"Failed to save image:\n{file_path}")
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].isLocalFile():
                path = urls[0].toLocalFile()
                if Path(path).suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp']:
                    event.acceptProposedAction()
    
    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            self._load_image(path)
