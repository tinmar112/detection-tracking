# Autonomous Vehicle Perception Pipeline

A collection of Python projects for autonomous vehicle perception tasks, including LiDAR-camera calibration and object detection.

## Projects

### 1. LiDAR-Camera Calibration (`lidar-camera-calibration/`)

Calibration and visualization framework for multi-modal autonomous vehicle datasets. Loads and displays:
- **Camera images** (2D)
- **LiDAR point clouds** (3D)
- **Calibration matrices** for sensor fusion
- **Object labels** (ground truth annotations)

Provides visualization tools including 3D bounding boxes and Bird's Eye View (BEV) representations.

**Key files:**
- `src/main.py` - Entry point for loading and displaying frames
- `src/frame.py` - Core frame handling and visualization logic
- `src/lidar/` - LiDAR processing pipeline (pillarization, backbone networks)

### 2. Object Detection & Tracking (`object-detection-tracking/`)

Real-time object detection pipeline using YOLOv5 for video processing.

**Features:**
- YOLOv5 inference on video streams
- Video output with detected objects
- Configurable confidence and IoU thresholds

## BEV-PointPillars 3D Object Detection

A comprehensive Bird's Eye View (BEV) based 3D object detection model using the PointPillars architecture. This model processes LiDAR point clouds for autonomous vehicle perception.

### Architecture Overview

The PointPillars model consists of four main components:

1. **Pillarization Layer** - Voxelizes 3D point clouds into 2D pillars
   - Converts irregular point clouds into regular grid structure
   - Configurable pillar size (delta_x, delta_y)
   - Crops points to region of interest

2. **Pillar Feature Network (PFN)** - Encodes point features within each pillar
   - Processes max 32 points per pillar
   - Outputs 64-channel feature vectors
   - Handles variable point counts with masking

3. **BEV Backbone** - 2D convolutional neural network
   - Processes pillar features in bird's eye view
   - Extracts multi-scale spatial features
   - Output: 128-channel feature maps

4. **Detection Heads** - Task-specific prediction heads
   - **Classification head**: Vehicle probability (1 channel)
   - **Regression head**: Bounding box parameters (x, y, z, w, l, h)
   - **Yaw head**: Orientation prediction (2 channels for sin/cos)

### Training

Training notebooks are provided for the BEV-PointPillars model:

#### `src/train.ipynb` - Main Training Notebook

This notebook includes:
- Model instantiation and configuration
- Dataset loading from KITTI format
- Training loop with loss computation
- Inference on test data
- Detection post-processing

**Key Steps:**

1. **Setup** - Import dependencies and configure paths
2. **Pillarization** - Define pillar grid parameters
   ```python
   x_min, x_max = 0.0, 69.12
   y_min, y_max = -39.68, 39.68
   z_min, z_max = -3.0, 1.0
   delta_x, delta_y = 0.32, 0.32
   ```
3. **Dataset Creation** - Load training data
4. **Model Initialization** - Create PointPillars model
5. **Training** - Run training loop for specified epochs
6. **Inference** - Evaluate on test frames with visualization

#### `src/pillars.ipynb` - Pillarization Exploration

This notebook demonstrates:
- LiDAR point cloud loading and cropping
- Pillarization process step-by-step
- Pillar feature computation with PFN
- Visualization of pillar structure

### Training Configuration

Default hyperparameters:
- **Batch size**: 4
- **Learning rate**: 1e-3
- **Optimizer**: AdamW with weight decay 1e-4
- **Loss function**: Multi-task loss combining:
  - Binary cross-entropy for classification
  - Smooth L1 loss for regression and yaw prediction
- **Gradient clipping**: max_norm=10.0

### Loss Function

The training loss combines three components:
```
Total Loss = Classification Loss + Regression Loss + Yaw Loss
```

- **Classification Loss**: Binary cross-entropy on classification predictions
- **Regression Loss**: Smooth L1 loss only on positive (car) cells
- **Yaw Loss**: Smooth L1 loss for orientation (sin/cos representation)

### Inference

The model outputs three prediction tensors (per batch):
- `cls_pred`: [B, 1, H, W] - Vehicle probability scores
- `reg_pred`: [B, 6, H, W] - Bounding box parameters
- `yaw_pred`: [B, 2, H, W] - Orientation (sin, cos)

Post-processing steps:
1. Apply sigmoid to classification scores
2. Select top-K detections by confidence
3. Convert cell coordinates to BEV coordinates
4. Compute orientation from sin/cos predictions

## Usage

### LiDAR-Camera Calibration

```bash
cd lidar-camera-calibration
python src/main.py --frame_id <ID> [--img PATH] [--lidar PATH] [--calib PATH] [--objects PATH]
```

Example:
```bash
python src/main.py --frame_id 000006
```

### Object Detection

```bash
cd object-detection-tracking
python detect.py
```

### BEV-PointPillars Training

Open and run the Jupyter notebooks:
- `src/train.ipynb` - Full training and inference pipeline
- `src/pillars.ipynb` - Explore pillarization process

## Requirements

- Python 3.7+
- PyTorch (>=1.9)
- OpenCV (>=4.0)
- NumPy
- Jupyter (for notebooks)

### Installation

```bash
pip install torch torchvision
pip install opencv-python
pip install numpy
pip install jupyter
```

## Dataset

Both projects are designed to work with the **KITTI dataset** format:
- Point clouds: `.bin` files (32-bit floats)
- Calibration: Intrinsic and extrinsic parameters
- Images: `.png` files
- Labels: Text format with object annotations

Expected structure:
```
data/
├── data_object_velodyne/
│   ├── training/velodyne/     # Training LiDAR scans
│   └── testing/velodyne/      # Test LiDAR scans
├── data_object_image_2/
│   ├── training/image_2/      # Training images
│   └── testing/image_2/       # Test images
├── data_object_calib/
│   ├── training/calib/        # Training calibrations
│   └── testing/calib/         # Test calibrations
└── data_object_label_2/
    └── training/label_2/      # Training labels
```

## Status

🚧 **Work in Progress** — This project is a side quest developed during an internship. Features and documentation are actively being developed.
