## COVID-19 Detection from Chest X‑ray Images

This project uses a **Convolutional Neural Network (CNN)** with TensorFlow/Keras to detect **COVID‑19** from chest X‑ray images.

The main implementation is in the notebook `Detect-Covid-19.ipynb`.

### 1. Project Overview

- **Goal**: Classify chest X‑ray images as either:
  - **covid** – COVID‑19 pneumonia
  - **normal** – non‑COVID, normal lungs
- **Input**: Grayscale or RGB chest X‑ray images.
- **Output**: Binary prediction (COVID‑19 vs normal) with probability.
- **Methods**:
  - Image loading and preprocessing with `PIL` and `OpenCV`.
  - Train/validation split using `scikit-learn`.
  - CNN model (`model_2`) built using `tensorflow.keras` (Conv2D, BatchNormalization, MaxPooling2D, Dense, Dropout).
  - Evaluation using accuracy and other metrics from `sklearn.metrics`.

### 2. Dataset

The notebook expects a ZIP file containing a chest X‑ray dataset with at least two folders:

- `dataset/`
  - `covid/` – COVID‑19 X‑ray images
  - `normal/` – normal X‑ray images

By default, the notebook uses:

- `data_path = "C:/Users/vassi/Covid.zip"`

Steps:

1. Download a suitable COVID‑19 chest X‑ray dataset (from Kaggle – search for *"COVID-19 chest X-ray"* datasets).
2. Create a ZIP file (or use the one provided) with the structure above.
3. Update `data_path` in `Detect-Covid-19.ipynb` so it points to the ZIP file location on your system.
4. Run the extraction cell so that a `dataset/` folder is created beside the notebook.

> **Note**: The dataset is **not** included in this repository due to size and licensing.




### 3. Model Architecture (High Level)

The `model_2` CNN follows this general structure:

- Input layer for images of shape \((299, 299, 3)\) (or similar).
- **Convolutional blocks**:
  - Conv2D → BatchNormalization → MaxPooling2D (several times with 32, 64, 128 filters, etc.).
- **Flatten layer**:
  - Converts feature maps into a 1D vector.
- **Dense layers**:
  - Dense layer (e.g. 64 units, ReLU) with `Dropout` for regularization.
  - Output Dense layer with 1 unit and `sigmoid` activation for binary classification.

This architecture is suitable for learning discriminative patterns between COVID‑19 and normal X‑rays.

### 4. Results and Evaluation

The notebook typically includes:

- Training and validation accuracy/loss curves.
- Predictions on validation/test images.
- Metrics such as accuracy, precision, recall, F1‑score, and confusion matrix (via `sklearn.metrics`).

Exact performance will depend on:

- Dataset source and quality.
- Train/validation split.
- Number of epochs and batch size.
- Hardware (CPU/GPU) and other hyperparameters.

### 5. Reproducibility and Tips

- Set seeds (NumPy, TensorFlow) if you require reproducible runs.
- For experimentation or limited hardware:
  - Start with fewer epochs.
  - Use a smaller image size.
  - Train on a subset of the dataset to validate the pipeline.

### 6. Repository Structure

Key elements:

- `Detect-Covid-19.ipynb` – main notebook implementing the COVID‑19 detection pipeline.
- `dataset/` – directory containing image data (`covid/`, `normal/`, **not** committed).

You can refactor the notebook code into standalone Python scripts or a package if you need a production‑ready pipeline.

### 7. License and Attribution

- Check the original dataset source for **license terms and required citations**.
- The code in this repository is intended for educational and research purposes. If you use it in academic work, please cite both the dataset and this project as appropriate.

