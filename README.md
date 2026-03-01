# MediaPipe Vision Toolkit

Real-time computer vision suite built on MediaPipe and OpenCV — face detection, face mesh, hand tracking, pose estimation, gesture recognition, and interactive applications.

![Python](https://img.shields.io/badge/Python-3.9%20|%203.10-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Features

| Module | Description |
|--------|-------------|
| Face Detection | Bounding boxes, keypoints, and confidence scores for up to N faces |
| Face Mesh | 468-point landmark mesh with iris tracking |
| Hand Tracking | 21-point landmarks, per-finger raise detection, handedness |
| Pose Estimation | 33-point body skeleton with visibility scores |
| Holistic | Single-pass combined face, hand, and pose pipeline |
| Finger Counter | Real-time raised finger count per hand |
| Volume Control | Pinch-gesture distance mapped to system volume (Windows) |
| Pose Angles | Joint angle overlay at elbows, shoulders, hips, and knees |

---

## Architecture

```mermaid
graph TD
    CLI[main.py] --> FD[FaceDetector]
    CLI --> FM[FaceMeshDetector]
    CLI --> HT[HandTracker]
    CLI --> PD[PoseDetector]
    CLI --> HL[HolisticDetector]
    CLI --> FC[apps/finger_counter]
    CLI --> VC[apps/volume_control]
    CLI --> PA[apps/pose_angles]

    FD & FM & HT & PD & HL --> BASE[src/detectors/base.py]
    FC --> HT
    VC --> HT
    PA --> PD

    BASE --> MP[MediaPipe]
    BASE --> OCV[OpenCV]
```

---

## Project Structure

```
.
├── src/
│   ├── detectors/
│   │   ├── base.py          abstract detector interface
│   │   ├── face.py          face detection
│   │   ├── face_mesh.py     468-point face mesh
│   │   ├── hands.py         hand tracking and gesture state
│   │   ├── pose.py          body pose with angle computation
│   │   └── holistic.py      all-in-one pipeline
│   └── utils/
│       ├── fps.py           high-resolution FPS counter
│       └── drawing.py       overlay drawing helpers
├── apps/
│   ├── finger_counter.py    finger counting application
│   ├── volume_control.py    pinch-to-volume application
│   └── pose_angles.py       joint angle display application
├── main.py                  CLI entry point
└── requirements.txt
```

---

## Installation

Python 3.9 or 3.10 is recommended for full MediaPipe compatibility.

```bash
git clone https://github.com/punyamodi/Computer-Vision-Mediapipe.git
cd Computer-Vision-Mediapipe
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py <mode> [options]
```

### Modes

| Mode | Description |
|------|-------------|
| `face` | Face detection with bounding boxes |
| `mesh` | Face mesh with 468 landmarks and iris |
| `hands` | Hand tracking with finger state |
| `pose` | Body pose estimation |
| `holistic` | Combined face, hand, and pose |
| `fingers` | Finger counter application |
| `volume` | Pinch-gesture volume control (Windows) |
| `angles` | Joint angle overlay application |

### Examples

```bash
python main.py face
python main.py mesh --max-faces 3
python main.py hands --max-hands 4
python main.py pose --complexity 2
python main.py holistic --confidence 0.6
python main.py fingers
python main.py volume
python main.py angles
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--camera INDEX` | `0` | Camera device index |
| `--max-faces N` | `2` | Max faces (mesh, holistic) |
| `--max-hands N` | `2` | Max hands to track |
| `--confidence FLOAT` | `0.5` | Minimum detection confidence |
| `--complexity 0\|1\|2` | `1` | Pose model complexity |

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save screenshot to current directory |

---

## Requirements

- Python 3.9 or 3.10
- OpenCV 4.8+
- MediaPipe 0.10+
- NumPy 1.24+
- pycaw (Windows only — volume control)

---

## Legacy Code

The original single-file scripts are preserved in the [`legacy`](https://github.com/punyamodi/Computer-Vision-Mediapipe/tree/legacy) branch.

