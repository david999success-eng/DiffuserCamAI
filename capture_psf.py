import cv2
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "calibration"
OUTPUT.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 0
WIDTH, HEIGHT = 1280, 720


def main():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    csv_path = OUTPUT / "psf_metadata.csv"
    file_exists = csv_path.exists()

    capture_number = 1

    while (OUTPUT / f"psf_{capture_number:04d}.png").exists():
        capture_number += 1

    print("\n=== DIFFUSERCAM: PSF CALIBRATION ===")
    print("Position the illuminated point source.")
    print("Press P to capture a PSF measurement.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Camera capture failed.")
                break

            cv2.imshow("PSF Calibration", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("p"):
                filename = f"psf_{capture_number:04d}.png"
                filepath = OUTPUT / filename

                cv2.imwrite(str(filepath), frame)

                with open(csv_path, "a", newline="") as file:
                    writer = csv.writer(file)

                    if not file_exists:
                        writer.writerow([
                            "capture_id",
                            "filename",
                            "timestamp"
                        ])
                        file_exists = True

                    writer.writerow([
                        capture_number,
                        filename,
                        time.strftime("%Y-%m-%d %H:%M:%S")
                    ])

                print(f"Saved {filepath}")
                capture_number += 1

            elif key == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
