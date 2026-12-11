import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = ROOT / "data" / "original"
DISTORTED = ROOT / "data" / "distorted"


def analyze_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    return {
        "brightness": float(np.mean(image)),
        "contrast": float(np.std(image)),
        "sharpness": float(cv2.Laplacian(
            image, cv2.CV_64F
        ).var()),
        "width": image.shape[1],
        "height": image.shape[0]
    }


def main():
    original_files = sorted(ORIGINAL.glob("scene_*.png"))

    if not original_files:
        print("No original images found.")
        return

    print("\n=== OPTICAL CHARACTERIZATION ===")

    for original_path in original_files:
        distorted_path = DISTORTED / original_path.name

        if not distorted_path.exists():
            print(f"Missing pair: {original_path.name}")
            continue

        clean = analyze_image(original_path)
        distorted = analyze_image(distorted_path)

        print(f"\nScene: {original_path.stem}")

        for metric in ("brightness", "contrast", "sharpness"):
            clean_value = clean[metric]
            distorted_value = distorted[metric]

            ratio = (
                distorted_value / clean_value
                if clean_value != 0 else 0
            )

            print(
                f"{metric.capitalize():12}: "
                f"Clean={clean_value:.2f} | "
                f"Diffuser={distorted_value:.2f} | "
                f"Ratio={ratio:.3f}"
            )


if __name__ == "__main__":
    main()
