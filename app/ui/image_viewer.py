import numpy as np
import cv2
from PySide6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout, 
    QScrollArea, QFrame, QSizePolicy, QPushButton
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QWheelEvent

from .styles import COLORS


class ImageViewer(QWidget):
    image_loaded = Signal(object)
    zoom_changed = Signal(float)
    
    def __init__(self, title: str = "Image", parent=None, open_callback=None):
        super().__init__(parent)
        self.title = title
        self.image = None
        self.pixmap = None
        self.zoom_level = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 10.0
        self.open_callback = open_callback
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Header
        header = QFrame()
        header.setFixedHeight(24)
        header.setStyleSheet(f"background-color: {COLORS['background_dark']};")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(8, 0, 8, 0)
        
        self.title_label = QLabel(self.title.upper())
        self.title_label.setStyleSheet(f"font-size: 10px; font-weight: 600; color: {COLORS['text_secondary']};")
        header_layout.addWidget(self.title_label, alignment=Qt.AlignCenter)
        
        layout.addWidget(header)
        
        # Image display area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setStyleSheet(f"background-color: {COLORS['background_dark']}; border: none;")
        
        # Container for image and placeholder
        self.container = QWidget()
        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)
        self.container_layout.setAlignment(Qt.AlignCenter)
        
        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background: transparent;")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.container_layout.addWidget(self.image_label)
        
        # Choose button (placeholder)
        self.choose_btn = QPushButton("Choose")
        self.choose_btn.setFixedSize(80, 28)
        self.choose_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['surface']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['surface_hover']};
                border-color: {COLORS['accent']};
            }}
        """)
        if self.open_callback:
            self.choose_btn.clicked.connect(self.open_callback)
        self.container_layout.addWidget(self.choose_btn, alignment=Qt.AlignCenter)
        
        self.scroll_area.setWidget(self.container)
        layout.addWidget(self.scroll_area)
        
        self._show_placeholder()
    
    def _show_placeholder(self):
        self.image_label.hide()
        if self.open_callback:
            self.choose_btn.show()
        else:
            self.choose_btn.hide()
    
    def set_image(self, image: np.ndarray):
        if image is None:
            self._show_placeholder()
            return
        
        try:
            self.image = image.copy()
            self.choose_btn.hide()
            self.image_label.show()
            
            if len(image.shape) == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            if rgb_image.dtype != np.uint8:
                rgb_image = np.clip(rgb_image * 255, 0, 255).astype(np.uint8)
            
            self._display_data = np.ascontiguousarray(rgb_image)
            h, w = self._display_data.shape[:2]
            bytes_per_line = 3 * w
            
            q_image = QImage(self._display_data.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.pixmap = QPixmap.fromImage(q_image.copy())
            self._update_display()
            self.image_loaded.emit(image)
        except Exception as e:
            print(f"Error setting image: {e}")
    
    def _update_display(self):
        if self.pixmap is None:
            return
        scaled_pixmap = self.pixmap.scaled(
            self.pixmap.size() * self.zoom_level,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.setStyleSheet("background: transparent;")
    
    def set_zoom(self, zoom: float):
        new_zoom = max(self.min_zoom, min(self.max_zoom, zoom))
        if abs(new_zoom - self.zoom_level) < 0.001:
            return
        self.zoom_level = new_zoom
        self._update_display()
        self.zoom_changed.emit(self.zoom_level)
    
    def zoom_in(self):
        self.set_zoom(self.zoom_level * 1.25)
    
    def zoom_out(self):
        self.set_zoom(self.zoom_level / 1.25)
    
    def fit_to_view(self):
        if self.pixmap is None:
            return
        try:
            view_size = self.scroll_area.viewport().size()
            img_size = self.pixmap.size()
            if img_size.width() <= 0 or img_size.height() <= 0:
                return
            if view_size.width() <= 0 or view_size.height() <= 0:
                return
            scale_w = view_size.width() / img_size.width()
            scale_h = view_size.height() / img_size.height()
            self.set_zoom(min(scale_w, scale_h) * 0.95)
        except Exception as e:
            print(f"Error in fit_to_view: {e}")
    
    def wheelEvent(self, event: QWheelEvent):
        if event.modifiers() == Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_in()
            else:
                self.zoom_out()
            event.accept()
        else:
            super().wheelEvent(event)
    
    def get_image(self) -> np.ndarray:
        return self.image
    
    def clear(self):
        self.image = None
        self.pixmap = None
        self._show_placeholder()


class ComparisonViewer(QWidget):
    def __init__(self, parent=None, open_callback=None):
        super().__init__(parent)
        self.open_callback = open_callback
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setSpacing(2)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.input_viewer = ImageViewer("Input", self, open_callback=self.open_callback)
        self.output_viewer = ImageViewer("Output", self)
        
        layout.addWidget(self.input_viewer, 1)
        layout.addWidget(self.output_viewer, 1)
    
    def set_input_image(self, image: np.ndarray):
        self.input_viewer.set_image(image)
    
    def set_output_image(self, image: np.ndarray):
        self.output_viewer.set_image(image)
    
    def sync_zoom(self, enabled: bool = True):
        if enabled:
            self.input_viewer.zoom_changed.connect(self.output_viewer.set_zoom)
            self.output_viewer.zoom_changed.connect(self.input_viewer.set_zoom)
        else:
            try:
                self.input_viewer.zoom_changed.disconnect(self.output_viewer.set_zoom)
                self.output_viewer.zoom_changed.disconnect(self.input_viewer.set_zoom)
            except:
                pass
    
    def fit_both(self):
        self.input_viewer.fit_to_view()
        self.output_viewer.fit_to_view()
