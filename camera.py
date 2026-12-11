import cv2
import os
import time
from pathlib import Path

# DiffuserCam AI - Camera Acquisition Module

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

ORIGINAL_DIR = DATA_DIR / "original"
DISTORTED_DIR = DATA_DIR / "distorted"

ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
DISTORTED_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 0
WIDTH = 1280
HEIGHT = 720


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Could not access the webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    return camera


def main():
    camera = open_camera()

    print("================================")
    print("       DIFFUSERCAM AI")
    print("================================")
    print("S - Save original image")
    print("D - Save distorted image")
    print("Q - Quit")
    print("--------------------------------")

    while True:
        success, frame = camera.read()

        if not success:
            print("Camera frame could not be read.")
            break

        cv2.imshow("DiffuserCam AI - Live Camera", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            filename = f"original_{time.time_ns()}.png"
            path = ORIGINAL_DIR / filename
            cv2.imwrite(str(path), frame)
            print(f"Saved original: {path}")

        elif key == ord("d"):
            filename = f"distorted_{time.time_ns()}.png"
            path = DISTORTED_DIR / filename
            cv2.imwrite(str(path), frame)
            print(f"Saved distorted: {path}")

        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
