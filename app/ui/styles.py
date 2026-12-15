# Color Palette
COLORS = {
    'background_dark': '#0a0e14',
    'background': '#0d1117',
    'background_light': '#161b22',
    'surface': '#1c2128',
    'surface_hover': '#262c36',
    'surface_active': '#2d333b',
    'border': '#30363d',
    'border_light': '#444c56',
    'text_primary': '#e6edf3',
    'text_secondary': '#8b949e',
    'text_muted': '#6e7681',
    'accent': '#58a6ff',
    'accent_hover': '#79b8ff',
    'accent_subtle': '#1f3a5f',
    'secondary': '#f0883e',
    'secondary_hover': '#f4a261',
    'success': '#3fb950',
    'warning': '#d29922',
    'error': '#f85149',
}

# Simplified stylesheet (kept for compatibility but main_window uses inline styles)
STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {COLORS['background']};
    color: {COLORS['text_primary']};
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}}
"""

def get_method_card_style(selected: bool = False) -> str:
    if selected:
        return f"background-color: {COLORS['accent_subtle']}; border: 1px solid {COLORS['accent']}; border-radius: 4px; padding: 6px;"
    return f"background-color: {COLORS['surface']}; border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 6px;"

def get_image_frame_style() -> str:
    return f"background-color: {COLORS['background_dark']}; border: 1px solid {COLORS['border']}; border-radius: 6px;"
