from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QSlider, QDoubleSpinBox, QSpinBox, QComboBox,
    QCheckBox, QSizePolicy
)
from PySide6.QtCore import Qt, Signal
from typing import Dict, Any

from .styles import COLORS


class ParameterSlider(QWidget):
    value_changed = Signal(float)
    
    def __init__(self, name: str, param_type: str, min_val: float, max_val: float,
                 default: float, step: float, tooltip: str = "", parent=None):
        super().__init__(parent)
        self.param_type = param_type
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        self._updating = False
        self._setup_ui(name, tooltip, default)
    
    def _setup_ui(self, name: str, tooltip: str, default: float):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 2)
        layout.setSpacing(2)
        
        # Label row
        label_row = QHBoxLayout()
        label_row.setSpacing(4)
        
        self.name_label = QLabel(name)
        self.name_label.setStyleSheet(f"color: {COLORS['text_primary']}; font-size: 11px;")
        label_row.addWidget(self.name_label)
        label_row.addStretch()
        
        # Value display
        if self.param_type == 'float':
            self.spinbox = QDoubleSpinBox()
            self.spinbox.setDecimals(4)
            self.spinbox.setSingleStep(self.step)
        else:
            self.spinbox = QSpinBox()
        
        self.spinbox.setRange(self.min_val, self.max_val)
        self.spinbox.setValue(default)
        self.spinbox.setFixedWidth(65)
        self.spinbox.setFixedHeight(20)
        self.spinbox.setToolTip(tooltip)
        label_row.addWidget(self.spinbox)
        layout.addLayout(label_row)
        
        # Slider
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setFixedHeight(14)
        
        if self.param_type == 'float':
            self.slider_scale = 1000
            self.slider.setRange(int(self.min_val * self.slider_scale), int(self.max_val * self.slider_scale))
            self.slider.setValue(int(default * self.slider_scale))
        else:
            self.slider.setRange(int(self.min_val), int(self.max_val))
            self.slider.setValue(int(default))
        
        self.slider.setToolTip(tooltip)
        layout.addWidget(self.slider)
        
        self.slider.valueChanged.connect(self._slider_changed)
        self.spinbox.valueChanged.connect(self._spinbox_changed)
    
    def _slider_changed(self, value):
        if self._updating:
            return
        self._updating = True
        if self.param_type == 'float':
            self.spinbox.setValue(value / self.slider_scale)
        else:
            self.spinbox.setValue(value)
        self._updating = False
        self.value_changed.emit(self.value())
    
    def _spinbox_changed(self, value):
        if self._updating:
            return
        self._updating = True
        if self.param_type == 'float':
            self.slider.setValue(int(value * self.slider_scale))
        else:
            self.slider.setValue(int(value))
        self._updating = False
        self.value_changed.emit(self.value())
    
    def value(self) -> float:
        return self.spinbox.value()
    
    def set_value(self, value: float):
        self._updating = True
        self.spinbox.setValue(value)
        if self.param_type == 'float':
            self.slider.setValue(int(value * self.slider_scale))
        else:
            self.slider.setValue(int(value))
        self._updating = False


class ParameterPanel(QWidget):
    parameters_changed = Signal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.param_widgets = {}
        self.current_params = {}
        self._setup_ui()
    
    def _setup_ui(self):
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(4)
        
        # Placeholder
        self.placeholder = QLabel("Select a method")
        self.placeholder.setStyleSheet(f"color: {COLORS['text_muted']}; padding: 8px;")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.placeholder)
        self.layout.addStretch()
    
    def set_parameters(self, param_definitions: Dict[str, Dict]):
        self._clear_widgets()
        
        if not param_definitions:
            self.placeholder.show()
            return
        
        self.placeholder.hide()
        
        for key, definition in param_definitions.items():
            widget = self._create_param_widget(key, definition)
            if widget:
                self.param_widgets[key] = widget
                self.layout.insertWidget(self.layout.count() - 1, widget)
                self.current_params[key] = definition.get('default')
    
    def _create_param_widget(self, key: str, definition: Dict) -> QWidget:
        param_type = definition.get('type', 'float')
        name = definition.get('name', key)
        tooltip = definition.get('tooltip', '')
        default = definition.get('default')
        
        if param_type in ['float', 'int']:
            widget = ParameterSlider(
                name=name,
                param_type=param_type,
                min_val=definition.get('min', 0),
                max_val=definition.get('max', 1),
                default=default,
                step=definition.get('step', 0.01),
                tooltip=tooltip
            )
            widget.value_changed.connect(lambda v, k=key: self._on_param_changed(k, v))
            return widget
        
        elif param_type == 'choice':
            container = QWidget()
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 4)
            layout.setSpacing(2)
            
            label = QLabel(name)
            label.setStyleSheet(f"color: {COLORS['text_primary']}; font-size: 11px;")
            layout.addWidget(label)
            
            combo = QComboBox()
            combo.setFixedHeight(22)
            combo.addItems(definition.get('options', []))
            combo.setCurrentText(str(default))
            combo.setToolTip(tooltip)
            combo.currentTextChanged.connect(lambda v, k=key: self._on_param_changed(k, v))
            layout.addWidget(combo)
            
            container.combo = combo
            return container
        
        elif param_type == 'bool':
            checkbox = QCheckBox(name)
            checkbox.setChecked(default)
            checkbox.setToolTip(tooltip)
            checkbox.toggled.connect(lambda v, k=key: self._on_param_changed(k, v))
            return checkbox
        
        return None
    
    def _on_param_changed(self, key: str, value: Any):
        self.current_params[key] = value
        self.parameters_changed.emit(self.current_params.copy())
    
    def _clear_widgets(self):
        for widget in self.param_widgets.values():
            widget.setParent(None)
            widget.deleteLater()
        self.param_widgets.clear()
        self.current_params.clear()
    
    def get_parameters(self) -> Dict[str, Any]:
        return self.current_params.copy()
    
    def set_values(self, values: Dict[str, Any]):
        for key, value in values.items():
            if key in self.param_widgets:
                widget = self.param_widgets[key]
                if isinstance(widget, ParameterSlider):
                    widget.set_value(value)
                elif hasattr(widget, 'combo'):
                    widget.combo.setCurrentText(str(value))
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(value)
                self.current_params[key] = value
