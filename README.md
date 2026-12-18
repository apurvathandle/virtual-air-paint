
# Virtual Air Paint

A real-time virtual painting application that allows users to
draw in the air using hand gestures captured through a webcam.

The project combines computer vision, gesture recognition
and mathematical concepts from linear algebra.

## Features

- Real-time hand landmark detection
- Index finger-controlled drawing
- Open-palm gesture to clear the canvas
- Multiple brush colours
- Adjustable brush size and eraser
- Exponential smoothing for smoother strokes
- Real-time PCA axis and hand orientation visualisation

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## Mathematical Concepts

- Centroid calculation and mean centering
- Covariance matrices
- Principal Component Analysis (PCA)
- Eigenvalues and eigenvectors
- Rotation matrices
- Dot products and vector angles
- Coordinate transformations
- Exponential smoothing

## Installation

Python 3.12 is recommended.

Create a virtual environment:

    python3.12 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Run the application:

    python virtual_paint.py

The hand landmark model is downloaded automatically
on the first run.

## Controls

| Gesture / Key | Action |
|---|---|
| Index finger extended | Draw |
| Other gestures | Hover |
| Hold open palm | Clear canvas |
| 1-4 | Select colour |
| E | Toggle eraser |
| C | Clear canvas |
| U | Restore saved canvas state |
| + / - | Adjust brush size |
| Q / Esc | Quit |

## Future Improvements

- Stroke-level undo and redo
- Save artwork as an image
- Gesture-based colour selection
- Improved gesture stability

## Acknowledgements

Hand landmark detection uses Google's pretrained
MediaPipe Hand Landmarker model.

