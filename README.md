# DiffuserCamAI
# Optics that Encode, Models that Decode
### A Diffuser Camera Beyond Its Resolution

**AI-powered computational imaging using a physical diffuser and deep learning.**

## 1. Project Overview

This project explores computational imaging through a low-cost optical system that uses a transparent diffuser to encode incoming light into a complex image pattern.

Instead of relying exclusively on a conventional camera sensor to directly capture a sharp image, we place a diffuser in front of a webcam. The diffuser transforms the incoming light, producing a distorted measurement that contains encoded information about the original scene.

A deep learning model is then trained to reconstruct an approximation of the original image from this distorted measurement.

The central idea is simple:

**Optics encode. Artificial intelligence decodes.**

Our objective is to investigate whether computational reconstruction can recover useful visual details that are difficult to distinguish in the raw diffuser measurement.

## 2. Main Objectives

- Build an affordable experimental diffuser-camera system.
- Capture corresponding clean and diffuser-distorted images.
- Characterize the optical system using point-spread function (PSF) measurements.
- Develop image reconstruction algorithms.
- Train a convolutional neural network using PyTorch.
- Compare conventional and AI-based reconstruction methods.
- Evaluate reconstruction quality using PSNR and SSIM.
- Demonstrate the system through a live webcam application.

## 3. How It Works

The project follows five main stages:

1. **Optical encoding:** A transparent diffuser is positioned in front of a webcam, transforming the incoming light.
2. **Data acquisition:** The system captures clean reference images and corresponding diffuser-distorted images.
3. **Optical calibration:** Point-source measurements are collected to investigate the diffuser's point-spread function.
4. **AI reconstruction:** A U-Net-based neural network learns to reconstruct clean images from distorted measurements.
5. **Evaluation:** Reconstructed images are compared against reference images using quantitative metrics.

### Reconstruction Pipeline

```text
Original Scene
      |
      v
Transparent Diffuser
      |
      v
Webcam Measurement
      |
      v
Distorted Image
      |
      v
Neural Network (U-Net)
      |
      v
Reconstructed Image
      |
      v
PSNR / SSIM Evaluation
```

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| OpenCV | Camera access and image processing |
| NumPy | Numerical operations |
| PyTorch | Deep learning and model training |
| Matplotlib | Data visualization |
| Pillow | Image loading and processing |
| scikit-image | Image quality metrics |

## 5. Hardware Requirements

The experimental setup is designed to be affordable and accessible.

**Required hardware:**
- Laptop or computer.
- Built-in or external webcam.
- Transparent plastic material or diffuser.
- Stable support for positioning the diffuser.
- Light source for optical calibration.

**Recommended:**
- A controllable LED point source.
- A fixed camera and diffuser mount.
- A computer with a CUDA-compatible NVIDIA GPU.

The project can also run on a CPU, although training and inference may be slower.

## 6. Project Structure

```text
DiffuserCam-AI/
│
├── data/
│   ├── original/
│   ├── distorted/
│   ├── calibration/
│   ├── test/
│   │   ├── original/
│   │   └── distorted/
│   └── live_results/
│
├── hardware/
│   └── camera.py
│
├── calibration/
│   ├── capture_pairs.py
│   ├── capture_psf.py
│   ├── analyze_psf.py
│   └── analyze_optics.py
│
├── models/
│   ├── dataset.py
│   ├── unet.py
│   └── train.py
│
├── reconstruction/
│   ├── wiener.py
│   ├── metrics.py
│   ├── reconstruct.py
│   └── benchmark.py
│
├── app/
│   └── live_demo.py
│
├── checkpoints/
│
├── check_gpu.py
├── requirements.txt
└── README.md
```

## 7. Installation

### Step 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd DiffuserCam-AI
```

### Step 2. Create a virtual environment

Using Conda:

```bash
conda create -n diffusercam python=3.11 -y
conda activate diffusercam
```

### Step 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

If PyTorch is not installed correctly, install the appropriate version for your system using the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

### Step 4. Check hardware availability

```bash
python check_gpu.py
```

This script checks the installed PyTorch version and whether CUDA is available.

## 8. Running the Project

Run the following commands from the project root directory.

### A. Camera test

```bash
python hardware/camera.py
```

Check whether the webcam is detected and the image is displayed correctly.

### B. Capture training image pairs

```bash
python calibration/capture_pairs.py
```

Collect corresponding reference and diffuser-distorted images.

The two datasets should contain matching filenames:

```text
data/
├── original/
│   ├── scene_0001.png
│   └── scene_0002.png
│
└── distorted/
    ├── scene_0001.png
    └── scene_0002.png
```

Keep the camera, scene, focus, exposure and diffuser position as consistent as possible.

### C. Analyze optical measurements

```bash
python calibration/analyze_optics.py
```

Capture point-source measurements:

```bash
python calibration/capture_psf.py
```

Analyze the collected PSF measurements:

```bash
python calibration/analyze_psf.py
```

### D. Train the neural network

```bash
python -m models.train
```

The training process uses paired images to teach the U-Net to reconstruct the original scene.

The best model checkpoint is saved in:

```text
checkpoints/best_model.pth
```

### E. Reconstruct an image

```bash
python -m reconstruction.reconstruct
```

### F. Run the live demonstration

```bash
python -m app.live_demo
```

The application displays the webcam measurement and AI reconstruction side by side.

### G. Evaluate reconstruction quality

Place previously unseen, matching reference and distorted images in:

```text
data/test/
├── original/
└── distorted/
```

Then run:

```bash
python -m reconstruction.benchmark
```

The benchmark compares the raw distorted images and AI reconstructions against the corresponding clean reference images.

## 9. Evaluation Metrics

The project uses two standard image-quality metrics.

**Peak Signal-to-Noise Ratio (PSNR)**

Measures reconstruction error relative to the maximum possible pixel intensity. Higher values generally indicate better reconstruction quality.

**Structural Similarity Index (SSIM)**

Measures similarity in image structure, luminance and contrast. Values closer to 1 indicate greater similarity.

The evaluation compares:

- Original reference image.
- Raw diffuser measurement.
- AI-reconstructed image.

The objective is to demonstrate measurable improvements in reconstruction quality on scenes that were not used during training.

## 10. Scientific Considerations and Limitations

The project investigates the potential of computational imaging, but several factors must be considered:

- A neural network cannot reliably recover information that the optical system has completely destroyed.
- A single PSF may not accurately describe a spatially varying diffuser.
- Camera movement, changing focus and exposure can introduce inconsistencies between reference and distorted images.
- Image pairs must be accurately aligned for meaningful supervised training.
- PSNR and SSIM measurements require corresponding, properly aligned reference images.
- Live reconstruction does not provide quantitative image-quality measurements without a ground-truth reference.

The term **"beyond its resolution"** represents the research objective. Any claim of resolution improvement must be supported by controlled experiments and independent test results.

## 11. Future Improvements

Potential extensions include:

- Spatially varying PSF calibration.
- Physics-informed neural network reconstruction.
- Differentiable optical forward models.
- Improved image registration.
- More advanced reconstruction architectures.
- Real-time performance optimization.
- Quantitative resolution-target experiments.
- Testing with different diffuser materials and optical configurations.

## 12. Expected Outcome

The final system aims to demonstrate how a relatively simple optical component, combined with computational reconstruction, can provide useful imaging capabilities beyond those visible in its raw measurements.

Rather than treating optical distortion exclusively as an obstacle, this project investigates how encoded optical information can be interpreted and reconstructed using artificial intelligence.

---

**Project:** Optics that Encode, Models that Decode  
**Domain:** Computational Imaging / Artificial Intelligence / Computer Vision  
**Main Framework:** PyTorch  
**Language:** Python 3.11
