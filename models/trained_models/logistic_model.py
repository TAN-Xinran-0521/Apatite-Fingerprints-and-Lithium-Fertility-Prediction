import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc

# ======================================================
# 1. Global Settings
# ======================================================
data_dir = os.path.join('..', '..', 'data', 'processed')
features = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']
target = 'Label'
log_features = ['Li', 'Eu/Eu*']

# ======================================================
# 2. Preprocessing: Log-transformation for skewed features
# ======================================================
def preprocess(df):
    df = df.copy()
    for col in log_features:
        df[col] = np.log1p(df[col])
    return df

# ======================================================
# 3. Training and ROC Evaluation
# ======================================================
def evaluate_lr(train_file, test_file):
    train = preprocess(pd.read_csv(os.path.join(data_dir, train_file)))
    test = preprocess(pd.read_csv(os.path.join(data_dir, test_file)))

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    # Logistic Regression requires feature scaling
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=2000, class_weight='balanced')
    lr.fit(X_train_s, y_train)

    y_score = lr.predict_proba(X_test_s)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    return fpr, tpr, roc_auc

# Compare Median Imputation results
auc_m = evaluate_lr('Train_Imputed_Median.csv', 'Test_Imputed_Median.csv')[2]
print(f"Logistic Regression AUC (Median Imputation): {auc_m:.4f}")