import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, average_precision_score, accuracy_score

# ======================================================
# 1. Setup and Preprocessing Functions
# ======================================================
data_dir = os.path.join('..', '..', 'data', 'processed')
features = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']
target = 'Label'
log_features = ['Li', 'Eu/Eu*']

def preprocess_for_lr(df):
    df_copy = df.copy()
    for col in log_features:
        df_copy[col] = np.log1p(df_copy[col])
    return df_copy

# ======================================================
# 2. Data Preparation
# ======================================================
train_raw = pd.read_csv(os.path.join(data_dir, 'Train_Imputed_Median.csv'))
test_raw = pd.read_csv(os.path.join(data_dir, 'Test_Imputed_Median.csv'))

# LR requires specific preprocessing
train_lr = preprocess_for_lr(train_raw)
test_lr = preprocess_for_lr(test_raw)
y_train = train_raw[target]
y_test = test_raw[target]

# Scaling for LR
scaler = StandardScaler()
X_train_lr_s = scaler.fit_transform(train_lr[features])
X_test_lr_s = scaler.transform(test_lr[features])

# RF uses raw features
X_train_rf = train_raw[features]
X_test_rf = test_raw[features]

# ======================================================
# 3. Model Training
# ======================================================
# Logistic Regression
lr_model = LogisticRegression(max_iter=2000, class_weight='balanced')
lr_model.fit(X_train_lr_s, y_train)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=3)
rf_model.fit(X_train_rf, y_train)

# ======================================================
# 4. Weighted Ensemble Prediction
# ======================================================
prob_lr = lr_model.predict_proba(X_test_lr_s)[:, 1]
prob_rf = rf_model.predict_proba(X_test_rf)[:, 1]

# Soft voting with weights: 0.6 RF + 0.4 LR
final_probs = (0.6 * prob_rf) + (0.4 * prob_lr)
final_threshold = 0.40 
y_pred_final = (final_probs >= final_threshold).astype(int)

print(f"===== Ensemble Model (LR + RF) Test Report (Threshold={final_threshold}) =====")
print(classification_report(y_test, y_pred_final))