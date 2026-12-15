"""Capture real screenshots of the interactive deblurring application (PySide6) while it processes the evaluation images.

    python -X utf8 scripts/capture_app_screens.py "<path to Final_Project_Deblur>"

The application's own MainWindow is created and rendered off-screen (Qt.WA_DontShowOnScreen): an image is loaded through its
loader, the PSF and method are set through its own widgets, the parameters are set to the values tuned on the TUNE images,
and the app's own live-preview deblurring is run. The window is then grabbed to figures/app_*.png. Nothing in the
application is modified. Requires PySide6 + opencv + numpy.
"""
import csv
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = sys.argv[1]
sys.path.insert(0, ROOT)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from deblur import conv_reflect, make_kernel  # noqa: E402
from deblur.data import load_split  # noqa: E402

sys.path.insert(0, APP)
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication(sys.argv)
from ui.main_window import MainWindow  # noqa: E402  (the application's own window)

TUNED = {(r["blur_id"], float(r["noise"]), r["method"]): float(r["param"])
         for r in csv.DictReader(open(os.path.join(ROOT, "results", "tuned_params.csv")))}
OUT = os.path.join(ROOT, "figures")
tmp = tempfile.mkdtemp()


def blurred(img_idx, blur_id, kind, params, sigma=0.01, seed=0):
    name, x = load_split("test")[img_idx]
    y = conv_reflect(x, make_kernel(kind, *params))
    y = y + sigma * np.random.default_rng(1000 * (img_idx + 100) + seed).standard_normal(y.shape)
    p = os.path.join(tmp, f"{name}_{blur_id}.png")
    cv2.imwrite(p, np.clip(np.round(y * 255), 0, 255).astype(np.uint8))
    return p


def set_psf(w, kind, value):
    pv = w.psf_viewer
    pv.size_slider.setValue(7)                       # kernel window 15 x 15
    if kind == "motion":
        pv.type_combo.setCurrentText("Motion Blur")
        pv.angle_slider.setValue(0)
        pv.length_slider.setValue(int(value))
    elif kind == "gauss":
        pv.type_combo.setCurrentText("Gaussian Blur")
        pv.sigma_slider.setValue(int(round(value * 10)))
    else:
        pv.type_combo.setCurrentText("Defocus (Circular)")
        pv.sigma_slider.setValue(int(round(100 * value / 7)))   # radius = slider/100 * (15 // 2)


METHOD_INDEX = {"wiener": 0, "lr": 1, "tikhonov": 2, "inverse": 3}   # order of DeblurMethod in the app
PARAM_KEY = {"wiener": "nsr", "lr": "iterations", "tikhonov": "lambda_reg", "inverse": "threshold"}


def shot(fname, img_path, kind, value, blur_id, method):
    w = MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(1180, 660)
    w.show()
    app.processEvents()
    w._load_image(img_path)
    set_psf(w, kind, value)
    w.method_combo.setCurrentIndex(METHOD_INDEX[method])
    v = TUNED[(blur_id, 0.01, method)]
    w.parameter_panel.set_values({PARAM_KEY[method]: int(v) if method == "lr" else v})
    w.engine.set_params(w.parameter_panel.get_parameters())
    w._do_live_preview()
    for _ in range(5):
        app.processEvents()
    w.comparison_viewer.fit_both()
    app.processEvents()
    w.grab().save(os.path.join(OUT, fname))
    print("saved", fname, "|", method, PARAM_KEY[method], "=", w.parameter_panel.get_parameters().get(PARAM_KEY[method]))
    w.close()


street_motion = blurred(3, "motion_L15_a0", "motion", (15, 0))
mona_motion = blurred(0, "motion_L15_a0", "motion", (15, 0))
land_gauss = blurred(1, "gauss_s2", "gauss", (2,))
text_disk = blurred(2, "disk_r4", "disk", (4,))
for m in ("wiener", "lr", "tikhonov", "inverse"):
    shot(f"app_motion_{m}.png", street_motion, "motion", 15, "motion_L15_a0", m)
shot("app_mona_wiener.png", mona_motion, "motion", 15, "motion_L15_a0", "wiener")
shot("app_gauss_wiener.png", land_gauss, "gauss", 2, "gauss_s2", "wiener")
shot("app_disk_tikhonov.png", text_disk, "disk", 4, "disk_r4", "tikhonov")
