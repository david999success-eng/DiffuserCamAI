import cv2
import torch
import numpy as np

from pathlib import Path
from models.unet import UNet


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "best_model.pth"


def load_model(device):

    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            "Trained model not found. Run models/train.py first."
        )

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


def reconstruct(image_path, output_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, image_size = load_model(device)

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(image_path)

    original_height, original_width = image.shape

    resized = cv2.resize(
        image,
        (image_size, image_size)
    )

    tensor = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(tensor).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(device)

    with torch.no_grad():
        prediction = model(tensor)

    result = prediction.squeeze().cpu().numpy()

    result = np.clip(result * 255, 0, 255).astype(np.uint8)

    result = cv2.resize(
        result,
        (original_width, original_height)
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), result)

    print("Reconstruction saved:", output_path)


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--output",
        default="reconstruction.png"
    )

    args = parser.parse_args()

    reconstruct(args.image, args.output)
