import cv2
import torch
import numpy as np
import time

from pathlib import Path
from models.unet import UNet


# ==========================================
# DIFFUSERCAM AI - LIVE RECONSTRUCTION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = ROOT / "checkpoints" / "best_model.pth"
OUTPUT_DIR = ROOT / "data" / "live_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 0
IMAGE_SIZE = 256

WINDOW_NAME = "DIFFUSERCAM AI - LIVE SYSTEM"


def initialize_camera():

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Cannot initialize webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    return camera


def initialize_model(device):

    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            "Model checkpoint not found. "
            "Train the network before starting live mode."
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

    return model


def reconstruct_frame(frame, model, device):

    grayscale = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(
        grayscale,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    normalized = resized.astype(
        np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        normalized
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(device)

    with torch.inference_mode():
        prediction = model(tensor)

    result = prediction.squeeze().cpu().numpy()

    result = np.clip(
        result * 255,
        0,
        255
    ).astype(np.uint8)

    result = cv2.resize(
        result,
        (grayscale.shape[1], grayscale.shape[0])
    )

    return grayscale, result


def create_dashboard(raw, reconstructed, fps):

    raw_color = cv2.cvtColor(
        raw,
        cv2.COLOR_GRAY2BGR
    )

    reconstructed_color = cv2.cvtColor(
        reconstructed,
        cv2.COLOR_GRAY2BGR
    )

    height = min(
        raw_color.shape[0],
        reconstructed_color.shape[0]
    )

    width = raw_color.shape[1]

    raw_color = cv2.resize(
        raw_color,
        (width, height)
    )

    reconstructed_color = cv2.resize(
        reconstructed_color,
        (width, height)
    )

    cv2.putText(
        raw_color,
        "RAW DIFFUSER MEASUREMENT",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    cv2.putText(
        reconstructed_color,
        "AI RECONSTRUCTION",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.putText(
        reconstructed_color,
        f"FPS: {fps:.2f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    dashboard = np.hstack([
        raw_color,
        reconstructed_color
    ])

    return dashboard


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("======================================")
    print("       DIFFUSERCAM AI SYSTEM")
    print("======================================")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = initialize_model(device)
    camera = initialize_camera()

    print("\nLive reconstruction started.")
    print("S - Save current results")
    print("Q - Quit")

    frame_count = 0
    fps = 0.0
    previous_time = time.perf_counter()

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable.")
                break

            raw, reconstructed = reconstruct_frame(
                frame,
                model,
                device
            )

            current_time = time.perf_counter()
            elapsed = current_time - previous_time
            previous_time = current_time

            if elapsed > 0:
                instant_fps = 1.0 / elapsed

                if frame_count == 0:
                    fps = instant_fps
                else:
                    fps = 0.9 * fps + 0.1 * instant_fps

            frame_count += 1

            dashboard = create_dashboard(
                raw,
                reconstructed,
                fps
            )

            cv2.imshow(WINDOW_NAME, dashboard)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):

                timestamp = time.strftime(
                    "%Y%m%d_%H%M%S"
                )

                raw_path = (
                    OUTPUT_DIR / f"raw_{timestamp}.png"
                )

                reconstructed_path = (
                    OUTPUT_DIR / f"reconstructed_{timestamp}.png"
                )

                cv2.imwrite(str(raw_path), raw)

                cv2.imwrite(
                    str(reconstructed_path),
                    reconstructed
                )

                print("Saved experimental results:")
                print(raw_path)
                print(reconstructed_path)

            elif key == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\nDiffuserCam AI stopped.")
        print("Frames processed:", frame_count)


if __name__ == "__main__":
    main()
