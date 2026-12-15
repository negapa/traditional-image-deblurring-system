import sys
import os
import traceback

# Ensure the application can find its modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def exception_hook(exctype, value, tb):
    print("=" * 60)
    print("UNHANDLED EXCEPTION:")
    print("=" * 60)
    traceback.print_exception(exctype, value, tb)
    print("=" * 60)
    # Don't exit - let the app try to continue
    # sys.exit(1)

# Install the exception hook
sys.excepthook = exception_hook

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase

from ui.main_window import MainWindow


def setup_application() -> QApplication:
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    
    # Set application metadata
    app.setApplicationName("Image Deblurring Studio")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("ImageDeblurring")
    
    # Try to load preferred fonts
    preferred_fonts = [
        "JetBrains Mono",
        "Cascadia Code", 
        "Fira Code",
        "Consolas",
        "SF Mono"
    ]
    
    # Set default font
    font = QFont()
    for font_name in preferred_fonts:
        font.setFamily(font_name)
        if font.exactMatch():
            break
    else:
        # Fallback to system default monospace
        font.setStyleHint(QFont.Monospace)
    
    font.setPointSize(10)
    app.setFont(font)
    
    return app


def main():
    # Create application
    app = setup_application()
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Center window on screen
    screen = app.primaryScreen()
    if screen:
        screen_geometry = screen.availableGeometry()
        window_geometry = window.frameGeometry()
        center_point = screen_geometry.center()
        window_geometry.moveCenter(center_point)
        window.move(window_geometry.topLeft())
    
    # Run application
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

