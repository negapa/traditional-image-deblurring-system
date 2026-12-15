"""Build figures/app_methods_row.png from the application screenshots made by capture_app_screens.py.

The input and output image areas are cut out of app_motion_{inverse,wiener,tikhonov,lr}.png (found as the
bright, non-background region of the left and right viewer) and placed side by side. No image is processed here.
"""
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def viewer_image(shot, side):
    """Cut the picture out of the INPUT (side=0) or OUTPUT (side=1) viewer of a screenshot."""
    # The pictures are grey (B == R) while the window background is bluish (B > R),
    # so the picture is the region where blue and red are (almost) equal.
    grey = np.abs(shot[:, :, 0].astype(np.int32) - shot[:, :, 2].astype(np.int32)) <= 2
    w = shot.shape[1]
    panel_end = int(0.77 * w)                     # the control panel starts at about 77 % of the width
    half = panel_end // 2
    mask = grey[:, :half] if side == 0 else grey[:, half:panel_end]
    rows = np.where(mask.mean(axis=1) > 0.5)[0]
    cols = np.where(mask.mean(axis=0) > 0.5)[0]
    off = 0 if side == 0 else half
    return shot[rows[0]:rows[-1] + 1, off + cols[0]:off + cols[-1] + 1], None


def main():
    names = [("inverse", "Inverse filter"), ("wiener", "Wiener filter"), ("tikhonov", "Tikhonov"),
             ("lr", "Richardson-Lucy")]
    shots = {m: cv2.imread(os.path.join(FIG, f"app_motion_{m}.png")) for m, _ in names}
    panels = [("blurred input", viewer_image(shots["wiener"], 0)[0])]
    panels += [(t, viewer_image(shots[m], 1)[0]) for m, t in names]
    fig, axes = plt.subplots(1, 5, figsize=(14.6, 3.4))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, wspace=0.0)
    out = os.path.join(FIG, "app_methods_row.png")
    fig.savefig(out, dpi=100)
    print("wrote", out, [p[1].shape[:2] for p in panels])


if __name__ == "__main__":
    main()
