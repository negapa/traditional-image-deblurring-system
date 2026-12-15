import numpy as np
import cv2
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QComboBox, QPushButton, QSlider, QSpinBox,
    QDoubleSpinBox, QGroupBox, QFileDialog, QGridLayout
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap

from .styles import COLORS
from common.psf import PSFGenerator


class PSFViewer(QWidget):
    psf_changed = Signal(object)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.psf = None
        self.psf_type = "motion"
        self._setup_ui()
        self._generate_psf()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        
        # Blur Kernel type selector
        type_group = QGroupBox("Blur Kernel")
        type_layout = QVBoxLayout(type_group)
        type_layout.setContentsMargins(6, 4, 6, 4)
        type_layout.setSpacing(4)
        
        self.type_combo = QComboBox()
        self.type_combo.setFixedHeight(24)
        self.type_combo.addItems([
            "Motion Blur",
            "Gaussian Blur", 
            "Defocus (Circular)",
            "Custom (Load Image)"
        ])
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        type_layout.addWidget(self.type_combo)
        
        layout.addWidget(type_group)
        
        # Kernel Settings
        self.params_group = QGroupBox("Kernel Settings")
        self.params_layout = QGridLayout(self.params_group)
        self.params_layout.setContentsMargins(6, 4, 6, 4)
        self.params_layout.setSpacing(4)
        self.params_layout.setVerticalSpacing(4)
        
        # Size slider (odd values only: 3, 5, 7, ..., 151)
        self.params_layout.addWidget(QLabel("Size:"), 0, 0)
        self.size_slider = QSlider(Qt.Horizontal)
        self.size_slider.setRange(1, 75)  # Maps to 3, 5, 7, ..., 151
        self.size_slider.setValue(7)  # 15
        self.size_slider.setFixedHeight(16)
        self.size_slider.valueChanged.connect(self._on_size_slider_changed)
        self.params_layout.addWidget(self.size_slider, 0, 1)
        
        self.size_label = QLabel("15")
        self.size_label.setFixedWidth(30)
        self.size_label.setAlignment(Qt.AlignCenter)
        self.size_label.setStyleSheet(f"color: {COLORS['text_primary']}; font-size: 11px;")
        self.params_layout.addWidget(self.size_label, 0, 2)
        
        # Motion blur: angle
        self.angle_label = QLabel("Angle:")
        self.params_layout.addWidget(self.angle_label, 1, 0)
        self.angle_slider = QSlider(Qt.Horizontal)
        self.angle_slider.setRange(0, 360)
        self.angle_slider.setValue(45)
        self.angle_slider.setFixedHeight(16)
        self.angle_slider.valueChanged.connect(self._generate_psf)
        self.params_layout.addWidget(self.angle_slider, 1, 1)
        self.angle_value = QLabel("45")
        self.angle_value.setFixedWidth(30)
        self.angle_value.setAlignment(Qt.AlignCenter)
        self.angle_slider.valueChanged.connect(lambda v: self.angle_value.setText(str(v)))
        self.params_layout.addWidget(self.angle_value, 1, 2)
        
        # Motion blur: length
        self.length_label = QLabel("Length:")
        self.params_layout.addWidget(self.length_label, 2, 0)
        self.length_slider = QSlider(Qt.Horizontal)
        self.length_slider.setRange(1, 100)
        self.length_slider.setValue(10)
        self.length_slider.setFixedHeight(16)
        self.length_slider.valueChanged.connect(self._generate_psf)
        self.params_layout.addWidget(self.length_slider, 2, 1)
        self.length_value = QLabel("10")
        self.length_value.setFixedWidth(30)
        self.length_value.setAlignment(Qt.AlignCenter)
        self.length_slider.valueChanged.connect(lambda v: self.length_value.setText(str(v)))
        self.params_layout.addWidget(self.length_value, 2, 2)
        
        # Gaussian/Defocus: sigma/radius
        self.sigma_label = QLabel("Sigma:")
        self.params_layout.addWidget(self.sigma_label, 3, 0)
        self.sigma_slider = QSlider(Qt.Horizontal)
        self.sigma_slider.setRange(1, 500)  # 0.1 to 50.0
        self.sigma_slider.setValue(30)
        self.sigma_slider.setFixedHeight(16)
        self.sigma_slider.valueChanged.connect(self._generate_psf)
        self.params_layout.addWidget(self.sigma_slider, 3, 1)
        self.sigma_value = QLabel("3.0")
        self.sigma_value.setFixedWidth(30)
        self.sigma_value.setAlignment(Qt.AlignCenter)
        self.sigma_slider.valueChanged.connect(lambda v: self.sigma_value.setText(f"{v/10:.1f}"))
        self.params_layout.addWidget(self.sigma_value, 3, 2)
        
        # Load custom button
        self.load_btn = QPushButton("Load Kernel...")
        self.load_btn.setFixedHeight(24)
        self.load_btn.clicked.connect(self._load_custom_psf)
        self.load_btn.hide()
        self.params_layout.addWidget(self.load_btn, 4, 0, 1, 3)
        
        layout.addWidget(self.params_group)
        
        # Preview - smaller and centered
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.setContentsMargins(4, 4, 4, 4)
        preview_layout.setAlignment(Qt.AlignCenter)
        
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedSize(64, 64)
        self.preview_label.setStyleSheet(f"background-color: {COLORS['background_dark']}; border: 1px solid {COLORS['border']};")
        preview_layout.addWidget(self.preview_label, alignment=Qt.AlignCenter)
        
        layout.addWidget(preview_group)
        layout.addStretch()
        
        self._update_param_visibility()
    
    def _on_size_slider_changed(self, value):
        size = value * 2 + 1  # Convert to odd: 1->3, 2->5, ..., 75->151
        self.size_label.setText(str(size))
        self._generate_psf()
    
    def _get_size(self):
        return self.size_slider.value() * 2 + 1
    
    def _on_type_changed(self, text: str):
        type_map = {
            "Motion Blur": "motion",
            "Gaussian Blur": "gaussian",
            "Defocus (Circular)": "defocus",
            "Custom (Load Image)": "custom"
        }
        self.psf_type = type_map.get(text, "motion")
        self._update_param_visibility()
        if self.psf_type != "custom":
            self._generate_psf()
    
    def _update_param_visibility(self):
        # Hide all first
        for w in [self.angle_label, self.angle_slider, self.angle_value,
                  self.length_label, self.length_slider, self.length_value,
                  self.sigma_label, self.sigma_slider, self.sigma_value, self.load_btn]:
            w.hide()
        
        if self.psf_type == "motion":
            self.angle_label.show()
            self.angle_slider.show()
            self.angle_value.show()
            self.length_label.show()
            self.length_slider.show()
            self.length_value.show()
        elif self.psf_type == "gaussian":
            self.sigma_label.setText("Sigma:")
            self.sigma_label.show()
            self.sigma_slider.show()
            self.sigma_value.show()
        elif self.psf_type == "defocus":
            self.sigma_label.setText("Radius:")
            self.sigma_label.show()
            self.sigma_slider.show()
            self.sigma_value.show()
        elif self.psf_type == "custom":
            self.load_btn.show()
    
    def _generate_psf(self):
        size = self._get_size()
        
        if self.psf_type == "motion":
            angle = self.angle_slider.value()
            length = self.length_slider.value()
            self.psf = PSFGenerator.motion_blur(size, angle, length)
        elif self.psf_type == "gaussian":
            sigma = self.sigma_slider.value() / 10.0
            self.psf = PSFGenerator.gaussian_blur(size, sigma)
        elif self.psf_type == "defocus":
            radius = (self.sigma_slider.value() / 100.0) * (size // 2)
            radius = max(1, radius)
            self.psf = PSFGenerator.defocus_blur(size, radius)
        elif self.psf_type == "box":
            self.psf = PSFGenerator.box_blur(size)
        
        self._update_preview()
        self.psf_changed.emit(self.psf)
    
    def _load_custom_psf(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Kernel Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        if file_path:
            image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.psf = PSFGenerator.custom_from_image(image)
                self._update_preview()
                self.psf_changed.emit(self.psf)
    
    def _update_preview(self):
        if self.psf is None:
            return
        try:
            vis = PSFGenerator.visualize_kernel(self.psf, display_size=64)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            self._preview_data = np.ascontiguousarray(vis_rgb)
            h, w, ch = self._preview_data.shape
            q_image = QImage(self._preview_data.data, w, h, ch * w, QImage.Format_RGB888)
            self.preview_label.setPixmap(QPixmap.fromImage(q_image.copy()))
        except Exception as e:
            print(f"Error updating PSF preview: {e}")
    
    def get_psf(self) -> np.ndarray:
        return self.psf
    
    def set_psf(self, psf: np.ndarray):
        self.psf = psf.astype(np.float64)
        psf_sum = np.sum(self.psf)
        if psf_sum > 0:
            self.psf /= psf_sum
        self._update_preview()
        self.psf_changed.emit(self.psf)
    
    def get_parameters(self) -> dict:
        return {
            'type': self.psf_type,
            'size': self._get_size(),
            'angle': self.angle_slider.value(),
            'length': self.length_slider.value(),
            'sigma': self.sigma_slider.value() / 10.0
        }
