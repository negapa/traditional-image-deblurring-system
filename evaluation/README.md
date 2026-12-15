# Evaluation

Compares the four methods on images that were blurred on purpose, so the sharp original is known. The methods are written
again in `deblur/`, without a user interface.

| Folder | Content |
|---|---|
| `deblur/` | Blur kernels, the four methods, PSNR and SSIM |
| `experiments/` | The comparisons: all four methods at every blur and noise level, the effect of each parameter, noise amplification and ringing, a wrong kernel, image borders, an automatic kernel search, and Richardson-Lucy with Poisson noise. `make_assets.py` makes the tables and figures from the results |
| `scripts/` | `run_all.py` runs everything. The other scripts time the methods, check the numbers in `tables/`, prepare your own images and make the application screenshots |
| `tests/` | Unit tests, and a comparison of the application with this package |
| `data/` | The eight test images |
| `results/`, `tables/`, `figures/` | What the scripts write: CSV files, LaTeX tables and PNG figures |

## Test setup
Eight grayscale images of 256x256 pixels, four to choose the parameters and four to report. Motion, Gaussian and out-of-focus
blur, noise with sigma 0, 0.01 and 0.03, five random seeds. Quality is PSNR and SSIM.

## Run
```
pip install -r requirements.txt
python scripts/run_all.py --quick --skip-bench    # about 1 minute
python scripts/run_all.py                         # about 35 minutes
```
To use your own images, run `python scripts/prepare_dataset.py path/to/folder_with_at_least_8_images`, which replaces the
eight in `data/images/`. To compare the application with this package, run `$env:DEBLUR_APP="../app"; python -m pytest tests`
in PowerShell.

## Limits
- Synthetic blur only, eight small grayscale images, and one desktop CPU for the timings.
- SSIM is an own implementation of the scikit-image defaults. The check against scikit-image itself was not run.
- The automatic kernel search is a simple grid search and it failed: the kernels it chose were too large.
