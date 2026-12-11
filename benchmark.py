import cv2
import torch
import numpy as np

from pathlib import Path
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.unet import UNet


ROOT = Path(__file__).resolve().parents[1]

TEST_ORIGINAL = ROOT / "data" / "test" / "original"
TEST_DISTORTED = ROOT / "data" / "test" / "distorted"

CHECKPOINT = ROOT / "checkpoints" / "best_model.pth"


def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )

    model = UNet().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint["image_size"]


def reconstruct(model, image, image_size, device):

    resized = cv2.resize(
        image,
        (image_size, image_size)
    )

    tensor = torch.from_numpy(
        resized.astype(np.float32) / 255.0
    ).unsqueeze(0).unsqueeze(0).to(device)

    with torch.inference_mode():
        prediction = model(tensor)

    result = prediction.squeeze().cpu().numpy()

    result = np.clip(
        result * 255,
        0,
        255
    ).astype(np.uint8)

    return cv2.resize(
        result,
        (image.shape[1], image.shape[0])
    )


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, image_size = load_model(device)

    files = sorted(TEST_ORIGINAL.glob("scene_*.png"))

    if not files:
        raise RuntimeError("No hidden test images found.")

    results = []

    print("\n=== DIFFUSERCAM AI BENCHMARK ===")

    for original_path in files:

        distorted_path = TEST_DISTORTED / original_path.name

        if not distorted_path.exists():
            print("Missing pair:", original_path.name)
            continue

        reference = cv2.imread(
            str(original_path),
            cv2.IMREAD_GRAYSCALE
        )

        raw = cv2.imread(
            str(distorted_path),
            cv2.IMREAD_GRAYSCALE
        )

        if reference is None or raw is None:
            print("Cannot read:", original_path.name)
            continue

        if reference.shape != raw.shape:
            print("Image dimensions differ:", original_path.name)
            continue

        restored = reconstruct(
            model,
            raw,
            image_size,
            device
        )

        raw_psnr = peak_signal_noise_ratio(
            reference,
            raw,
            data_range=255
        )

        ai_psnr = peak_signal_noise_ratio(
            reference,
            restored,
            data_range=255
        )

        raw_ssim = structural_similarity(
            reference,
            raw,
            data_range=255
        )

        ai_ssim = structural_similarity(
            reference,
            restored,
            data_range=255
        )

        results.append([
            raw_psnr,
            ai_psnr,
            raw_ssim,
            ai_ssim
        ])

        print(f"\n{original_path.name}")
        print(f"Raw PSNR: {raw_psnr:.3f} dB")
        print(f"AI PSNR:  {ai_psnr:.3f} dB")
        print(f"Raw SSIM: {raw_ssim:.4f}")
        print(f"AI SSIM:  {ai_ssim:.4f}")

    if not results:
        raise RuntimeError("No valid test pairs.")

    results = np.array(results)

    print("\n========== FINAL RESULTS ==========")
    print("Test scenes:", len(results))

    print(
        "Average raw PSNR:",
        round(results[:, 0].mean(), 3)
    )

    print(
        "Average AI PSNR:",
        round(results[:, 1].mean(), 3)
    )

    print(
        "Average raw SSIM:",
        round(results[:, 2].mean(), 4)
    )

    print(
        "Average AI SSIM:",
        round(results[:, 3].mean(), 4)
    )

    print(
        "PSNR improvement:",
        round(
            (results[:, 1] - results[:, 0]).mean(),
            3
        ),
        "dB"
    )

    print(
        "SSIM improvement:",
        round(
            (results[:, 3] - results[:, 2]).mean(),
            4
        )
    )


if __name__ == "__main__":
    main()
