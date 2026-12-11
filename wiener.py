import cv2
import numpy as np
from pathlib import Path


def prepare_psf(psf, image_shape):
    """Convert a measured PSF into an optical transfer function."""

    h, w = image_shape

    if psf.ndim == 3:
        psf = cv2.cvtColor(psf, cv2.COLOR_BGR2GRAY)

    psf = psf.astype(np.float32)

    # Estimate and remove background.
    psf = np.maximum(psf - np.percentile(psf, 10), 0)

    total = psf.sum()

    if total <= 0:
        raise ValueError("PSF contains no measurable energy.")

    psf /= total

    # Crop around the energy centroid.
    height, width = psf.shape
    yy, xx = np.mgrid[0:height, 0:width]

    cy = int(round((yy * psf).sum()))
    cx = int(round((xx * psf).sum()))

    radius = 64

    y1 = max(0, cy - radius)
    y2 = min(height, cy + radius + 1)
    x1 = max(0, cx - radius)
    x2 = min(width, cx + radius + 1)

    kernel = psf[y1:y2, x1:x2]

    kh, kw = kernel.shape

    padded = np.zeros((h, w), dtype=np.float32)
    padded[:kh, :kw] = kernel

    # Move the kernel origin to the FFT origin.
    padded = np.roll(
        padded,
        shift=(-kh // 2, -kw // 2),
        axis=(0, 1)
    )

    return np.fft.fft2(padded)


def wiener_deconvolution(image, psf, noise_factor=0.01):
    """Perform regularized Wiener deconvolution."""

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float32) / 255.0

    H = prepare_psf(psf, image.shape)
    Y = np.fft.fft2(image)

    H_conjugate = np.conjugate(H)

    # Regularized inverse filter.
    denominator = np.abs(H)**2 + noise_factor

    X = (H_conjugate / denominator) * Y

    restored = np.fft.ifft2(X).real
    restored = np.clip(restored, 0, 1)

    return (restored * 255).astype(np.uint8)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--psf", required=True)
    parser.add_argument("--output", default="reconstructed.png")
    parser.add_argument("--noise", type=float, default=0.01)

    args = parser.parse_args()

    image = cv2.imread(args.image)
    psf = cv2.imread(args.psf)

    if image is None or psf is None:
        raise FileNotFoundError("Could not load image or PSF.")

    result = wiener_deconvolution(
        image,
        psf,
        noise_factor=args.noise
    )

    cv2.imwrite(args.output, result)

    print("Reconstruction saved:", args.output)
