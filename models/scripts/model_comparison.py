import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, average_precision_score

# ================= USER SETTINGS =================
TRAIN_DATA_PATH = '../../data/processed/Train_Imputed_Median.csv'
TEST_DATA_PATH = '../../data/processed/Test_Imputed_Median.csv'
OUTPUT_DIR = '../../results/figures/'
# =================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
FEATURES = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']
LOG_FEATURES = ['Li', 'Eu/Eu*']

def preprocess_lr(df):
    df_copy = df.copy()
    for col in LOG_FEATURES:
        df_copy[col] = np.log1p(df_copy[col])
    return df_copy

# 1. Load Data
train_raw = pd.read_csv(TRAIN_DATA_PATH, encoding='gbk')
test_raw = pd.read_csv(TEST_DATA_PATH, encoding='gbk')
y_train, y_test = train_raw['Label'], test_raw['Label']

# 2. Train Models
# Random Forest
rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=3)
rf.fit(train_raw[FEATURES], y_train)

# Logistic Regression
scaler = StandardScaler()
X_train_lr = scaler.fit_transform(preprocess_lr(train_raw)[FEATURES])
X_test_lr = scaler.transform(preprocess_lr(test_raw)[FEATURES])
lr = LogisticRegression(max_iter=2000, class_weight='balanced')
lr.fit(X_train_lr, y_train)

# 3. Calculate Probabilities
prob_rf_test = rf.predict_proba(test_raw[FEATURES])[:, 1]
prob_lr_test = lr.predict_proba(X_test_lr)[:, 1]
prob_en_test = (0.6 * prob_rf_test) + (0.4 * prob_lr_test)

prob_rf_train = rf.predict_proba(train_raw[FEATURES])[:, 1]
prob_lr_train = lr.predict_proba(X_train_lr)[:, 1]
prob_en_train = (0.6 * prob_rf_train) + (0.4 * prob_lr_train)

# 4. Plot PR Curves
plt.figure(figsize=(8, 6))
for p, r, label, ap in [
    (*precision_recall_curve(y_test, prob_rf_test)[:2], 'RF', average_precision_score(y_test, prob_rf_test)),
    (*precision_recall_curve(y_test, prob_lr_test)[:2], 'LR', average_precision_score(y_test, prob_lr_test)),
    (*precision_recall_curve(y_test, prob_en_test)[:2], 'Ensemble', average_precision_score(y_test, prob_en_test))
]:
    plt.plot(r, p, label=f'{label} (AP={ap:.3f})')
plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.title('PR Curves (Test Set)')
plt.savefig(os.path.join(OUTPUT_DIR, 'PR_Curves_Comparison.pdf'))

# 5. Plot Fitting Comparison
models = ['RF', 'LR', 'Ensemble']
train_aps = [average_precision_score(y_train, prob_rf_train), average_precision_score(y_train, prob_lr_train), average_precision_score(y_train, prob_en_train)]
test_aps = [average_precision_score(y_test, prob_rf_test), average_precision_score(y_test, prob_lr_test), average_precision_score(y_test, prob_en_test)]

x = np.arange(len(models))
plt.figure(figsize=(8, 6))
plt.bar(x - 0.2, train_aps, 0.4, label='Train AP')
plt.bar(x + 0.2, test_aps, 0.4, label='Test AP')
plt.xticks(x, models); plt.ylabel('Average Precision'); plt.legend(); plt.title('Model Fitting: Train vs Test')
plt.savefig(os.path.join(OUTPUT_DIR, 'Fitting_Comparison.pdf'))