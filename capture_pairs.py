import cv2
import csv
import time
from pathlib import Path

# DiffuserCam AI - Paired Dataset Acquisition

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

ORIGINAL = DATA / "original"
DISTORTED = DATA / "distorted"
METADATA = DATA / "metadata.csv"

for folder in (ORIGINAL, DISTORTED):
    folder.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 0
WIDTH = 1280
HEIGHT = 720


def next_scene_id():
    existing = [
        int(p.stem.split("_")[1])
        for p in ORIGINAL.glob("scene_*.png")
        if p.stem.split("_")[1].isdigit()
    ]
    return max(existing, default=0) + 1


def main():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    scene_id = next_scene_id()
    clean_frame = None

    print("\n=== DIFFUSERCAM AI: DATA COLLECTION ===")
    print("C = Capture clean image (without diffuser)")
    print("D = Capture distorted image (with diffuser)")
    print("R = Reset current scene")
    print("Q = Quit")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Camera read failed.")
                break

            display = frame.copy()

            status = (
                "CLEAN IMAGE REQUIRED"
                if clean_frame is None
                else "INSERT DIFFUSER - PRESS D"
            )

            cv2.putText(
                display,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("DiffuserCam AI - Acquisition", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("c"):
                if clean_frame is not None:
                    print("Reset the current scene first with R.")
                    continue

                clean_frame = frame.copy()
                print(f"Clean image captured for scene {scene_id}.")
                print("Keep the scene still. Install the diffuser.")

            elif key == ord("d"):
                if clean_frame is None:
                    print("Capture a clean image first using C.")
                    continue

                clean_path = ORIGINAL / f"scene_{scene_id:04d}.png"
                distorted_path = DISTORTED / f"scene_{scene_id:04d}.png"

                cv2.imwrite(str(clean_path), clean_frame)
                cv2.imwrite(str(distorted_path), frame)

                file_exists = METADATA.exists()

                with open(METADATA, "a", newline="") as file:
                    writer = csv.writer(file)

                    if not file_exists:
                        writer.writerow([
                            "scene_id",
                            "width",
                            "height",
                            "clean_file",
                            "distorted_file",
                            "capture_time"
                        ])

                    height, width = frame.shape[:2]

                    writer.writerow([
                        scene_id,
                        width,
                        height,
                        clean_path.name,
                        distorted_path.name,
                        time.strftime("%Y-%m-%d %H:%M:%S")
                    ])

                print(f"Scene {scene_id} saved successfully.")

                scene_id += 1
                clean_frame = None

                print("Ready for the next scene. Remove the diffuser.")

            elif key == ord("r"):
                clean_frame = None
                print("Current scene reset.")

            elif key == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
