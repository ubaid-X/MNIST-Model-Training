* # MNIST Handwritten Digit Classification with PyTorch

A complete, CPU-trained **Convolutional Neural Network (CNN)** that classifies grayscale handwritten digits (0–9) from the MNIST dataset. The project covers the workflow from reading the original IDX dataset files and exploratory data analysis to preprocessing, model training, evaluation, saving the trained model, and making predictions on individual images.

## Results at a glance

| Metric | Result |
|---|---:|
| Test accuracy | **99.23%** |
| Correct test predictions | **9,923 / 10,000** |
| Incorrect test predictions | 77 |
| Macro F1-score | **0.9922** |
| Best validation accuracy | **98.93%** (epoch 8) |
| Training time | **304 seconds** (about 5 minutes) |
| Trainable parameters | **207,018** |
| Device used | CPU |

> Results above are the recorded outputs saved in the supplied notebook. Training time is hardware-dependent and may differ when rerun.

## Project overview

The model receives a 28 × 28 grayscale image and predicts one of ten classes: digits `0` through `9`. The notebook uses the official MNIST IDX files and implements their decoding rather than relying on a dataset-loading wrapper.

The notebook is organized into these stages:

1. Environment setup and reproducibility.
2. Validation of the four MNIST IDX dataset files.
3. Reading and checking image and label data.
4. Exploratory data analysis (EDA).
5. Stratified train/validation split and image preprocessing.
6. CNN architecture definition and output-shape verification.
7. Model training and learning-curve visualization.
8. Evaluation on the untouched test set.
9. Single-image inference.
10. Saving the model and verifying that it reloads correctly.
11. Real-image inference experiment.

## Dataset

The project uses the standard MNIST dataset:

| Dataset portion | Number of images | Image shape |
|---|---:|---|
| Original training set | 60,000 | 28 × 28 |
| Original test set | 10,000 | 28 × 28 |
| Training split used for fitting | 54,001 | 28 × 28 |
| Validation split | 5,999 | 28 × 28 |
| Final test set | 10,000 | 28 × 28 |

The training set is split using a **stratified 90/10 split**, preserving the proportion of each digit class. The official test set is held out until final evaluation.

### Required IDX files

Place these four files in the `datasets/` directory:

- `train-images.idx3-ubyte`
- `train-labels.idx1-ubyte`
- `t10k-images.idx3-ubyte`
- `t10k-labels.idx1-ubyte`

The notebook checks IDX magic numbers, header values, expected dimensions, and payload lengths before using the files.

## Exploratory data analysis

### Class distribution

The training and test sets contain examples of all ten digits. The class counts are reasonably balanced, with each class representing approximately 9–11% of its respective set.


### Example handwritten digits

A sample of the original MNIST training images:


### Pixel-value distribution

Pixel values range from 0 (black) to 255 (white). In the inspected sample of 10,000 training images, the mean pixel value is 33.44, the standard deviation is 78.72, and 80.84% of pixels are zero.


### Average image for each digit

The average image for each class provides a visual representation of the common shape and stroke pattern of that digit.


## Preprocessing

The notebook applies the following steps:

1. Convert image arrays from `uint8` to `float32`.
2. Scale pixel values from `[0, 255]` to `[0, 1]` by dividing by 255.
3. Normalize using statistics calculated from the training split only:
   - Mean: `0.1307`
   - Standard deviation: `0.3081`
4. Add the grayscale channel dimension, producing tensors with shape `(batch, 1, 28, 28)`.
5. Convert labels to `int64` for `CrossEntropyLoss`.
6. Load data in mini-batches using PyTorch `DataLoader`.

Using only training-split statistics for normalization avoids leaking validation or test information into training.

## CNN architecture

The network has two convolutional feature-extraction blocks followed by a fully connected classifier.

| Stage | Layer | Output shape (per image) |
|---|---|---|
| Input | Grayscale image | `1 × 28 × 28` |
| Feature block 1 | Conv2D (1 → 16, 3×3) + BatchNorm + ReLU + MaxPool | `16 × 14 × 14` |
| Feature block 2 | Conv2D (16 → 32, 3×3) + BatchNorm + ReLU + MaxPool | `32 × 7 × 7` |
| Flatten | Flatten | `1,568` features |
| Classifier | Dropout (0.25) + Linear (1,568 → 128) + ReLU | `128` |
| Output | Dropout (0.25) + Linear (128 → 10) | `10` class scores |

**Trainable parameters:** 207,018.

The final layer returns ten raw class scores (logits). `CrossEntropyLoss` is used during training; softmax is applied during inference to convert scores into class probabilities.

## Training configuration

| Setting | Value |
|---|---:|
| Random seed | `42` |
| Device | CPU |
| Epochs | `8` |
| Training batch size | `128` |
| Evaluation batch size | `1024` |
| Optimizer | Adam |
| Initial learning rate | `0.001` |
| Loss function | CrossEntropyLoss |
| Learning-rate scheduler | StepLR |
| Scheduler step size | 3 epochs |
| Scheduler gamma | 0.5 |
| Dropout | 0.25 |

The learning rate is halved every three epochs. After each epoch, the model is evaluated on the validation set, and the weights with the highest validation accuracy are retained.

### Training history

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.2256 | 93.06% | 0.0723 | 97.73% |
| 2 | 0.0822 | 97.51% | 0.0482 | 98.52% |
| 3 | 0.0636 | 98.06% | 0.0452 | 98.63% |
| 4 | 0.0438 | 98.62% | 0.0424 | 98.63% |
| 5 | 0.0419 | 98.71% | 0.0376 | 98.83% |
| 6 | 0.0352 | 98.84% | 0.0400 | 98.82% |
| 7 | 0.0296 | 99.06% | 0.0370 | 98.85% |
| 8 | 0.0271 | 99.11% | 0.0350 | 98.93% |


The training loss decreases and accuracy increases over the eight epochs. Validation accuracy remains close to training accuracy, with no large divergence in the recorded run.

## Test-set evaluation

The final model was evaluated once on the untouched test set of 10,000 images.

- **Accuracy:** 99.23%
- **Correct predictions:** 9,923
- **Incorrect predictions:** 77
- **Macro F1-score:** 0.9922

### Confusion matrix

Rows represent the true digit; columns represent the model's predicted digit. Correct predictions appear on the main diagonal.


### Per-class metrics

| Digit | Precision | Recall | F1-score | Support |
|---:|---:|---:|---:|---:|
| 0 | 0.9909 | 0.9949 | 0.9929 | 980 |
| 1 | 0.9956 | 0.9974 | 0.9965 | 1,135 |
| 2 | 0.9904 | 0.9952 | 0.9928 | 1,032 |
| 3 | 0.9941 | 0.9980 | 0.9960 | 1,010 |
| 4 | 0.9949 | 0.9908 | 0.9929 | 982 |
| 5 | 0.9921 | 0.9910 | 0.9916 | 892 |
| 6 | 0.9906 | 0.9885 | 0.9896 | 958 |
| 7 | 0.9903 | 0.9883 | 0.9893 | 1,028 |
| 8 | 0.9938 | 0.9887 | 0.9913 | 974 |
| 9 | 0.9901 | 0.9891 | 0.9896 | 1,009 |

The most frequent class confusions in this run were:

- True `7` predicted as `2`: 8 times.
- True `6` predicted as `0`: 5 times.
- True `4` predicted as `9`: 5 times.
- True `9` predicted as `7`: 3 times.
- True `9` predicted as `4`: 3 times.

### Most confident incorrect predictions

The notebook also inspects the ten incorrect predictions with the highest model confidence. This is useful for understanding cases where the model is confidently wrong.


## Single-image prediction

The notebook demonstrates prediction on an image from the test set. In the recorded example, the true digit was `7`, the predicted digit was `7`, and the displayed confidence rounded to `100.00%`.


## Real-image test

The final notebook section loads an external image named `input.jfif`, converts it to grayscale, pads/resizes it to 28 × 28, and passes it through the saved model's prediction function.

Recorded output:

```text
Image shape: (28, 28)
Image dtype: uint8
Pixel range: 0 - 255
Predicted digit: 2 (confidence 97.1%)
```


For best compatibility, the external image should resemble MNIST input: a single centered digit, grayscale, with a dark background and a light digit. If the source has a light background and dark writing, invert it before prediction (the notebook includes a comment showing where to do this).

## Saving and reloading the model

The notebook saves the trained checkpoint to:

```text
outputs/mnist_cnn.pt
```

The checkpoint contains:

- `model_state_dict` — learned model parameters.
- `mean` — training normalization mean.
- `std` — training normalization standard deviation.
- `test_accuracy` — recorded test accuracy.

The notebook reloads the checkpoint into a new `SimpleCNN` instance and compares the restored model's test scores with the original model. The assertion passes, confirming matching outputs within the specified tolerance.

## Repository structure

A recommended project layout based on the notebook and prediction script:

```text
MNIST-Digit-Classification/
├── mnist_digit_classification.ipynb
├── predict.py
├── input.jfif                 # optional external image for predict.py
├── datasets/
│   ├── train-images.idx3-ubyte
│   ├── train-labels.idx1-ubyte
│   ├── t10k-images.idx3-ubyte
│   └── t10k-labels.idx1-ubyte
├── outputs/
│   └── mnist_cnn.pt            # generated after running the notebook
└── mnist_readme_assets/
    ├── class_distribution.png
    ├── sample_digits.png
    ├── pixel_value_distribution.png
    ├── average_digit_images.png
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── confident_misclassifications.png
    ├── single_image_prediction.png
    └── real_image_preprocessing.png
```

## Installation

Python 3.9 or later is specified in the notebook. Install the required packages:

```bash
pip install numpy pandas matplotlib pillow jupyter
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`Pillow` is needed for the external-image preprocessing shown in the notebook's real-image test. The notebook's main training pipeline uses PyTorch, NumPy, pandas, and Matplotlib.

## Running the project

1. Download the four MNIST IDX files and place them in `datasets/`.
2. Keep the notebook in the project root, alongside the `datasets/` folder.
3. Open and run `mnist_digit_classification.ipynb` from top to bottom.
4. The notebook trains the CNN, evaluates it, and creates `outputs/mnist_cnn.pt`.
5. To run the standalone prediction script, put a compatible image at `input.jfif` and ensure the checkpoint exists at `outputs/mnist_cnn.pt`.

### Important note about `predict.py`

The supplied `predict.py` loads `outputs/mnist_cnn.pt` and reads `input.jfif` using `matplotlib.pyplot.imread`. It takes the first channel if the image is RGB and converts the result to `uint8`, but **it does not resize or pad the image**. Its `predict()` function therefore expects an image array that is already 28 × 28 pixels. The notebook's separate real-image test does resize/pad the input to 28 × 28 using Pillow.

To use arbitrary-sized images with `predict.py`, add the same grayscale conversion and 28 × 28 resizing/padding preprocessing used in the notebook before calling `predict()`.

## Technologies

- **Python**
- **PyTorch** — CNN, tensor operations, training, inference, checkpointing
- **NumPy** — numerical arrays and preprocessing
- **Pandas** — class distributions and evaluation tables
- **Matplotlib** — data visualization and evaluation plots
- **Pillow** — external-image loading and resizing in the notebook's real-image test
- **Jupyter Notebook** — experiment workflow and documentation

## Possible future improvements

The notebook identifies several possible extensions:

- Compare the CNN with a fully connected neural-network baseline.
- Apply data augmentation such as small shifts and rotations.
- Tune learning rate, batch size, dropout, and number of epochs.
- Improve the external-image preprocessing pipeline for less controlled handwritten inputs.
- Expose the prediction function through a small Gradio, Streamlit, or FastAPI application.

## Notes and limitations

- The reported metrics are from the saved notebook outputs; rerunning training can produce different values if the environment or code changes.
- The recorded test accuracy measures performance on the MNIST test distribution. It does not guarantee the same accuracy on photographs, unusual handwriting, or images with different backgrounds and alignment.
- The notebook's final real-image test and the standalone `predict.py` use different preprocessing paths. Keep preprocessing consistent with training when making predictions.

---

**Project:** MNIST handwritten digit classification  
**Model:** SimpleCNN  
**Framework:** PyTorch  
**Task:** 10-class image classification
