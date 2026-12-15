from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QTextEdit,
    QFrame, QScrollArea
)
from PySide6.QtCore import Qt

from .styles import COLORS


class GuidancePanel(QWidget):

    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Header
        header = QFrame()
        header.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['background_dark']};
                border-bottom: 1px solid {COLORS['border']};
            }}
        """)
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        
        title = QLabel("💡 Tips & Guidance")
        title.setStyleSheet(f"""
            font-size: 14px;
            font-weight: 600;
            color: {COLORS['text_primary']};
        """)
        header_layout.addWidget(title)
        
        layout.addWidget(header)
        
        # Content area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet(f"""
            QScrollArea {{
                background: {COLORS['surface']};
                border: none;
            }}
        """)
        
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(16, 16, 16, 16)
        
        self.guidance_text = QLabel()
        self.guidance_text.setWordWrap(True)
        self.guidance_text.setAlignment(Qt.AlignTop)
        self.guidance_text.setStyleSheet(f"""
            QLabel {{
                color: {COLORS['text_secondary']};
                font-size: 13px;
                line-height: 1.5;
            }}
        """)
        self.guidance_text.setTextFormat(Qt.RichText)
        content_layout.addWidget(self.guidance_text)
        
        content_layout.addStretch()
        
        scroll.setWidget(content)
        layout.addWidget(scroll)
        
        # Default text
        self.set_guidance(self._get_default_guidance())
    
    def set_guidance(self, text: str):

        # Convert simple markdown to HTML
        html = self._markdown_to_html(text)
        self.guidance_text.setText(html)
    
    def _markdown_to_html(self, text: str) -> str:

        lines = text.strip().split('\n')
        html_lines = []
        
        in_list = False
        
        for line in lines:
            line = line.strip()
            
            # Headers
            if line.startswith('**') and line.endswith('**'):
                if in_list:
                    html_lines.append('</ul>')
                    in_list = False
                title = line.strip('*')
                html_lines.append(f'<h4 style="color: {COLORS["text_primary"]}; margin-top: 12px; margin-bottom: 8px;">{title}</h4>')
            
            # List items
            elif line.startswith('•') or line.startswith('-') or line.startswith('*'):
                if not in_list:
                    html_lines.append('<ul style="margin: 0; padding-left: 20px;">')
                    in_list = True
                content = line.lstrip('•-* ')
                # Bold text
                while '`' in content:
                    content = content.replace('`', f'<code style="background: {COLORS["background_dark"]}; padding: 2px 4px; border-radius: 3px;">', 1)
                    content = content.replace('`', '</code>', 1)
                html_lines.append(f'<li style="margin-bottom: 6px;">{content}</li>')
            
            # Empty line
            elif not line:
                if in_list:
                    html_lines.append('</ul>')
                    in_list = False
                html_lines.append('<br/>')
            
            # Regular text
            else:
                if in_list:
                    html_lines.append('</ul>')
                    in_list = False
                html_lines.append(f'<p style="margin: 4px 0;">{line}</p>')
        
        if in_list:
            html_lines.append('</ul>')
        
        return '\n'.join(html_lines)
    
    def _get_default_guidance(self) -> str:

        return 
    
    def set_method_guidance(self, method_name: str, guidance: str):

        full_text = f"**{method_name}**\n\n{guidance}"
        self.set_guidance(full_text)


class StatusPanel(QWidget):

    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        
        # Status label
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(f"""
            color: {COLORS['text_secondary']};
            font-size: 12px;
        """)
        layout.addWidget(self.status_label)
        
        # Metrics
        self.metrics_label = QLabel("")
        self.metrics_label.setStyleSheet(f"""
            color: {COLORS['text_muted']};
            font-size: 11px;
        """)
        layout.addWidget(self.metrics_label)
    
    def set_status(self, status: str, is_processing: bool = False):
        color = COLORS['warning'] if is_processing else COLORS['text_secondary']
        self.status_label.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.status_label.setText(status)
    
    def set_metrics(self, psnr: float = None, ssim: float = None, time_ms: float = None):
        parts = []
        if psnr is not None:
            parts.append(f"PSNR: {psnr:.2f} dB")
        if ssim is not None:
            parts.append(f"SSIM: {ssim:.4f}")
        if time_ms is not None:
            parts.append(f"Time: {time_ms:.0f} ms")
        
        self.metrics_label.setText(" | ".join(parts))
    
    def clear_metrics(self):
        self.metrics_label.setText("")

