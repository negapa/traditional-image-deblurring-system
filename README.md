# Interactive image deblurring system

A desktop application that deblurs images with four classical methods (inverse filter, Wiener filter, Tikhonov
regularisation and Richardson-Lucy), and an evaluation of those methods on synthetic blur. It is a B.Sc. thesis project in
Computer Engineering (Islamic Azad University, Science and Research Branch, 2025): *Design and implementation of an
interactive image deblurring system based on traditional methods and point spread function (PSF) estimation*.

## The application
Written in Python with PySide6, NumPy and OpenCV. The user loads a blurred image, chooses a blur kernel (motion blur with a
length and an angle, Gaussian, out-of-focus disk, or a custom kernel loaded from an image), chooses a method and its
parameter, and sees the result next to the input. A live preview updates 200 ms after each change, Apply processes the full
image and Save writes it.

![The application: motion blur restored with the Wiener filter](evaluation/figures/app_motion_wiener.png)

The same blurred image restored with each of the four methods:

![The four methods on one image](evaluation/figures/app_methods_row.png)

| Method | Parameter | Range | Default |
|---|---|---|---|
| Inverse filter | threshold on abs(H) | 0 to 0.5 | 0 |
| Wiener filter | noise-to-signal ratio K | 0.0001 to 0.5 | 0.01 |
| Tikhonov regularisation | weight lambda | 0.0001 to 1 | 0.01 |
| | operator | Laplacian, identity, gradient | Laplacian |
| Richardson-Lucy | iterations | 1 to 100 | 15 |
| | damping | 0 to 0.1 | 0 |

The filters are computed with the FFT. Before the transform each channel is extended by reflection by the kernel radius, so
no stripes appear along the image borders. Color images are processed channel by channel.

### Run
```
pip install -r app/requirements.txt
python app/main.py
```

## Evaluation
`evaluation/` measures the four methods on synthetic blur with a known ground truth: eight grayscale 256x256 images (four to
choose the parameters, four to test), motion, Gaussian and out-of-focus blur, three noise levels and five noise seeds, scored
with PSNR and SSIM. It also looks at the effect of a wrong PSF, boundary handling, time and memory per frame, a simple
automatic PSF search, and Richardson-Lucy under Poisson noise. See [evaluation/README.md](evaluation/README.md).

Main findings, for synthetic blur on this small image set:
- At medium blur and noise 0.01 or 0.03, the best method improves the PSNR of the blurred image by 1.65 to 2.37 dB.
  Richardson-Lucy is best on motion blur at noise 0.01, and Tikhonov with the Laplacian is best in the other cases.
- A 30 % error in the motion length costs the Wiener filter 2.76 dB, and a 10 degree error in the angle costs it 2.45 dB.
- On a desktop CPU the Wiener filter needs 29.1 ms per 640x480 frame and Tikhonov 34.5 ms. Richardson-Lucy with 30 iterations
  needs 1167.5 ms.
- The simple automatic PSF search did not work.

## Thesis
`thesis/` holds the thesis in English (`thesis_en.pdf`, 36 pages) and in Persian (`thesis_fa.pdf`, 40 pages).

In the application, the kernels follow the thesis equations (an anti-aliased motion line, a Gaussian cut at 3 sigma, a disk
weighted by covered area), the image is reflect-padded before the FFT, Richardson-Lucy is computed with the FFT, the live
preview shrinks the kernel together with the image, and the inverse filter does not divide by zero.

## Limits
- All measurements use synthetic blur, a small image set and one desktop CPU.
- The PSF is set by hand in the application. The simple automatic search in the evaluation is reported as a failed
  attempt.

