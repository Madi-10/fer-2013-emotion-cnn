# Reading Faces: A CNN for Human Emotion Recognition

Code and results of my Matura project at Kantonsschule Olten (2026/27).
A convolutional neural network was designed in PyTorch and trained from scratch
to classify facial expressions from the FER-2013 dataset into seven emotions:
angry, disgust, fear, happy, sad, surprise and neutral.

Author: Madhavan Jayanarayanan Menon (G23aB)
Supervisor: Mauro Elser

## Contents

| File / folder | Content |
|---|---|
| `FER2013_CNN_Matura.ipynb` | Complete code: data loading, augmentation, model, training, evaluation |
| `baseline_results/` | Baseline model (3×3 kernels) |
| `5x5_kernel_results/` | Experiment with 5×5 kernels |
| `7x7_kernel_results/` | Experiment with 7×7 kernels |
| `gaussian_blur_results/` | Experiment with Gaussian-blurred training images (σ = 1) |

Each results folder contains:

- `config.json`: settings used for the run
- `history.csv`: training and validation loss and accuracy for every epoch
- `results.json`: test accuracy, per-class accuracy and training history
- `confusion_matrix.csv`, `classification_report.txt`: results on the test set
- `test_predictions.csv`: prediction for every test image (file, actual label, prediction, confidence, correct)
- plots of the training curves, per-class accuracy and the confusion matrix

The trained model weights (`best.pt`) are not included because of GitHub's file size limit.

## Results

| Model | Parameters | Test accuracy |
|---|---|---|
| Baseline (3×3) | 1,207,399 | 67.73 % |
| 5×5 kernels | 3,288,679 | 68.53 % |
| 7×7 kernels | 6,410,599 | 67.72 % |
| Blurred training images | 1,207,399 | 53.57 % |

All models were evaluated on the same 7,178 test images.

## How to run

1. Open the notebook in Google Colab.
2. Select *Runtime > Change runtime type > T4 GPU*.
3. Run all cells. The dataset is downloaded automatically with `kagglehub`.

To run an experiment, change the settings in the **Config** cell
(e.g. `KERNEL_SIZE = 5` or `BLUR_TRAIN = True`) and run everything again.

## Dataset

FER-2013 (Goodfellow et al., 2013), Kaggle version by msambare:
https://www.kaggle.com/datasets/msambare/fer2013
The images are not included in this repository.
