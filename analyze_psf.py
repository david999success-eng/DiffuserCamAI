import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "data" / "calibration"

def analyze_psf(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read {path}")

    image = image.astype(np.float32)

    # Estimate and remove background intensity.
    background = np.percentile(image, 10)
    response = np.maximum(image - background, 0)

    total_energy = response.sum()

    if total_energy <= 0:
        raise ValueError("No measurable light response.")

    height, width = response.shape
    yy, xx = np.mgrid[0:height, 0:width]

    cx = float((xx * response).sum() / total_energy)
    cy = float((yy * response).sum() / total_energy)

    radius = np.sqrt((xx - cx)**2 + (yy - cy)**2)

    # Radius containing 90% of measured energy.
    distances = radius.ravel()
    weights = response.ravel()

    order = np.argsort(distances)
    cumulative = np.cumsum(weights[order])

    radius_90 = distances[order][
        np.searchsorted(cumulative, 0.90 * total_energy)
    ]

    # Normalize PSF for visualization.
    psf = response / total_energy

    print(f"\nFile: {path.name}")
    print(f"Centroid: ({cx:.2f}, {cy:.2f})")
    print(f"90% energy radius: {radius_90:.2f} pixels")
    print(f"Peak intensity: {response.max():.2f}")

    return psf


def main():
    files = sorted(CALIBRATION.glob("psf_*.png"))

    if not files:
        print("No PSF measurements found.")
        return

    for path in files:
        try:
            psf = analyze_psf(path)

            plt.figure(figsize=(8, 5))
            plt.imshow(psf, cmap="inferno")
            plt.colorbar(label="Normalized intensity")
            plt.title(f"Point Spread Function: {path.stem}")
            plt.xlabel("X position (pixels)")
            plt.ylabel("Y position (pixels)")
            plt.tight_layout()
            plt.show()

        except ValueError as error:
            print(error)


if __name__ == "__main__":
    main()
