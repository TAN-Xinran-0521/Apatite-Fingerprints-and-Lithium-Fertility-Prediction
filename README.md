# Apatite Fingerprints and Lithium Fertility Prediction

This repository contains the machine learning framework and geochemical data analysis scripts associated with the study of the Jiajika LCT pegmatite field. Using in-situ major and trace element compositions of apatite, we developed a diagnostic model to differentiate between fertile and barren granitic-pegmatite systems.

## Key Features

*   **Ensemble Modeling**: Integration of Logistic Regression (LR) and Optimized Random Forest (RF) with a weighted voting scheme (0.6 RF + 0.4 LR).
*   **Interpretability**: Full integration of SHAP (SHapley Additive exPlanations) for global and local feature importance.
*   **Reproducibility**: Each script in `models/scripts/` is independent. Users only need to set the `DATA_PATH` and `OUTPUT_DIR` to run them.

## Repository Structure
```
├── data/
│ └── processed/ # Contains Train_Imputed_Median.csv & Test_Imputed_Median.csv
│ └── raw/ # Contains raw data
├── models/
│ └── trained_models/ # Contains trained models
│   ├── ensemble_model.py
│   ├── logistic_model.py
│   └── rf_model.py
│ └── scripts/ # Independent evaluation and prediction scripts
│   ├── model_comparison.py # PR Curves & Fitting analysis
│   ├── eval_shap.py # SHAP summary and force plots
│   ├── confusion_matrix.py # Confusion matrix heatmaps
│   ├── eval_correlation.py # Feature correlation heatmap
│   ├── cross_validation.py # 10-fold cross-validation analysis
│   └── predict_new_samples.py # Main prediction tool for new data
├── figures/
└── requirements.txt # Python dependencies
```

## Installation & Setup  Installation & Setup

1.  **Clone the repository:**


2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare Data:** Ensure your datasets are placed in `data/processed/`. The scripts expect CSV files with the following features: `CaO`, `Li`, `Eu/Eu*`, `TE1,3`, `TE1`, `TE3`, `Y/Ho`.

## Script Overview

### 1. Model Evaluation (`model_comparison.py`)
Generates Precision-Recall (PR) curves and compares the Average Precision (AP) between training and testing sets to evaluate model robustness.

### 2. SHAP Interpretability (`eval_shap.py`)
Computes SHAP values to explain the model's decisions. It generates:
*   **Summary Plots**: Global feature importance.
*   **Force Plots**: Detailed breakdown for individual apatite samples.

### 3. Confusion Matrix (`confusion_matrix.py`)
Visualizes the classification accuracy for the LR, RF, and Ensemble models using the optimized ensemble threshold of 0.40.

### 4. Correlation Analysis (`eval_correlation.py`)
Produces a Pearson correlation heatmap to analyze the geochemical relationships between input features.

### 5. 10-Fold-Cross-Validation (`cross_validation.py`)
Perform stratified 10-fold cross-validation to evaluate the robustness of Random Forest (RF) and Logistic Regression (LR) models.

## Prediction on New Data

To predict the lithium fertility of new apatite samples, use `predict_new_samples.py`:

1.  Open the script and update the `USER_INPUT_PATH` to your file.
2.  Run the script:
    ```bash
    python models/scripts/predict_new_samples.py
    ```
The output will include the original data plus probability scores and a final **'Fertile (True)'** or **'Barren (False)'** classification.
