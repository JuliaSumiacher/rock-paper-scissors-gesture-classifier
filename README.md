# rock-paper-scissors-gesture-classifier

Real-time rock, paper, scissors hand gesture recognition from a webcam, using MediaPipe hand landmarks and a small neural network built with TensorFlow/Keras.

<div align="center">
  <img src="images/demo.png" alt="Gesture classifier demo" width="50%">
</div>

## Features

- 🖐️ Hand landmark detection with the MediaPipe Hand Landmarker.
- 🧠 Lightweight dense neural network that classifies the gesture from 21 landmarks.
- 🎥 Real-time classification from the webcam, with a confidence threshold.
- 📊 Tool to record your own dataset and retrain the model.

## How it works

1. **Landmark extraction**: MediaPipe detects one hand per frame and returns 21 landmarks. The normalized `x` and `y` coordinates form a 42-feature vector.
2. **Classification**: the features are standardized with a `StandardScaler` and passed to a dense network:
   - `GaussianNoise(0.01)` to simulate small variations in the landmarks
   - `Dense(32, relu)` + L2 regularization + `Dropout(0.3)`
   - `Dense(16, relu)` + L2 regularization + `Dropout(0.3)`
   - `Dense(3, softmax)` → rock, paper or scissors
3. **Decision**: the predicted class is shown only when its confidence is above 60%; otherwise the app reports that no gesture was detected.

Training uses a stratified 60/20/20 train/validation/test split, early stopping on the validation loss and a slightly higher class weight for *scissors*, which was the hardest gesture to recognize.

## Results

On the 300-samples-per-class dataset, the model reaches **~96% accuracy** on the test set.

| Training metrics | Confusion matrix |
| --- | --- |
| ![Training metrics](images/training_metrics.png) | ![Confusion matrix](images/confusion_matrix.png) |

## Project structure

| Path | Description |
| --- | --- |
| `record_dataset.py` | Captures hand landmarks from the webcam and saves labeled samples. |
| `train_gesture_classifier.py` | Trains and evaluates the classifier and saves the model and scaler. |
| `realtime_gesture_classifier.py` | Classifies gestures from the webcam in real time. |
| `hand_landmarker.task` | Pretrained MediaPipe Hand Landmarker model. |
| `data/` | Recorded datasets with 100, 200 and 300 samples per class (`rps_dataset_<n>.npy`, `rps_labels_<n>.npy`). |
| `models/` | Trained model (`rps_model.keras`) and fitted scaler (`rps_scaler.pkl`). |
| `images/` | Screenshots and result plots. |

## Requirements

- Python 3.9 – 3.12 (MediaPipe 0.10.21 is not available for newer versions)
- A working webcam

## Installation

```bash
git clone https://github.com/<your-username>/rock-paper-scissors-gesture-classifier.git
cd rock-paper-scissors-gesture-classifier

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

The dependency versions are pinned on purpose: newer MediaPipe releases removed the `mp.solutions` API used to draw the landmarks, and MediaPipe 0.10.21 needs `protobuf` 4.x.

## Usage

Run all scripts from the repository root.

### 1. Record a dataset (optional)

```bash
python record_dataset.py
```

- Choose whether to create a new dataset or continue with the existing one.
- Show your hand to the camera and press `0` (rock), `1` (paper) or `2` (scissors) to save a sample.
- Press `q` to quit and save to `data/rps_dataset_300.npy` and `data/rps_labels_300.npy`.

The number in each file name is the number of samples per class in that dataset.

### 2. Train the model (optional)

```bash
python train_gesture_classifier.py
```

Prints the test metrics and classification report, shows the confusion matrix and training curves, and saves `models/rps_model.keras` and `models/rps_scaler.pkl`.

### 3. Run the real-time classifier

```bash
python realtime_gesture_classifier.py
```

Draws the hand landmarks and the predicted gesture with its confidence on the video feed. Press `q` to quit.

| Rock | Paper | Scissors |
| --- | --- | --- |
| ![Rock](images/classifier_rock.png) | ![Paper](images/classifier_paper.png) | ![Scissors](images/classifier_scissors.png) |

## Tips for recording data

- Record many samples per class.
- Vary the hand position, distance to the camera and lighting.

## Resources

- [MediaPipe Hand Landmarker documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [Pretrained Hand Landmarker models](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)

## Contributing

1. Fork the repository.
2. Create a branch: `git checkout -b feature/my-feature`.
3. Commit your changes: `git commit -m "Add my feature"`.
4. Push the branch: `git push origin feature/my-feature`.
5. Open a pull request.

## Authors

- Julia Sumiacher
- Nancy Lucía Cima
- Gonzalo Longo
