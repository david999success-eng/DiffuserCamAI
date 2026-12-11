import cv2
import numpy as np
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


def evaluate(reference_path, reconstructed_path):
    reference = cv2.imread(
        str(reference_path),
        cv2.IMREAD_GRAYSCALE
    )

    reconstructed = cv2.imread(
        str(reconstructed_path),
        cv2.IMREAD_GRAYSCALE
    )

    if reference is None or reconstructed is None:
        raise ValueError("Could not load comparison images.")

    if reference.shape != reconstructed.shape:
        reconstructed = cv2.resize(
            reconstructed,
            (reference.shape[1], reference.shape[0])
        )

    psnr = peak_signal_noise_ratio(
        reference,
        reconstructed,
        data_range=255
    )

    ssim = structural_similarity(
        reference,
        reconstructed,
        data_range=255
    )

    print("\n=== RECONSTRUCTION EVALUATION ===")
    print(f"PSNR: {psnr:.3f} dB")
    print(f"SSIM: {ssim:.4f}")

    return psnr, ssim


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--reconstructed", required=True)

    args = parser.parse_args()

    evaluate(args.reference, args.reconstructed)
