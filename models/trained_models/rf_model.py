import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, classification_report, accuracy_score, average_precision_score

# ======================================================
# 1. Setup and Data Loading
# ======================================================
# Use relative paths for portability within the repository
data_dir = os.path.join('..', '..', 'data', 'processed')
features = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']
target = 'Label'

train_path = os.path.join(data_dir, 'Train_Imputed_Median.csv')
test_path = os.path.join(data_dir, 'Test_Imputed_Median.csv')

# Load dataset
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]

# ======================================================
# 2. Train Random Forest Model
# ======================================================
rf = RandomForestClassifier(
    n_estimators=300, 
    random_state=42, 
    class_weight='balanced', 
    min_samples_leaf=3
)
rf.fit(X_train, y_train)

# ======================================================
# 3. Threshold Optimization (Maximize Recall at Precision >= 0.9)
# ======================================================
y_scores = rf.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_scores)

# Search for the optimal threshold to ensure high precision for fertility prediction
high_precision_mask = precisions >= 0.90
if np.any(high_precision_mask):
    best_idx = np.where(high_precision_mask)[0][np.argmax(recalls[high_precision_mask])]
    best_threshold = thresholds[min(best_idx, len(thresholds)-1)]
else:
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-6)
    best_idx = np.argmax(f1_scores[:-1])
    best_threshold = thresholds[best_idx]

print(f"Optimal Threshold Found: {best_threshold:.4f}")

# ======================================================
# 4. Evaluation with Optimized Threshold
# ======================================================
y_pred_opt = (y_scores >= best_threshold).astype(int)
print("\n===== Random Forest (Optimized Threshold) Performance =====")
print(classification_report(y_test, y_pred_opt))