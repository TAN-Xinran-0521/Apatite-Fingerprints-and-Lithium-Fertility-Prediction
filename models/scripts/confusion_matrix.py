import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

# ================= USER SETTINGS =================
TRAIN_DATA_PATH = '../../data/processed/Train_Imputed_Median.csv'
TEST_DATA_PATH = '../../data/processed/Test_Imputed_Median.csv'
OUTPUT_DIR = '../../results/figures/'
# =================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
FEATURES = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']

# 1. Load & Train
train = pd.read_csv(TRAIN_DATA_PATH, encoding='gbk')
test = pd.read_csv(TEST_DATA_PATH, encoding='gbk')

rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=3).fit(train[FEATURES], train['Label'])

train_lr = train.copy()
test_lr = test.copy()
for c in ['Li', 'Eu/Eu*']: 
    train_lr[c] = np.log1p(train_lr[c])
    test_lr[c] = np.log1p(test_lr[c])
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(train_lr[FEATURES])
X_te_s = scaler.transform(test_lr[FEATURES])
lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(X_tr_s, train['Label'])

# 2. Predictions (Ensemble threshold = 0.40)
p_rf = rf.predict_proba(test[FEATURES])[:, 1]
p_lr = lr.predict_proba(X_te_s)[:, 1]
p_en = (0.6 * p_rf) + (0.4 * p_lr)

y_pred_rf = (p_rf >= 0.5).astype(int)
y_pred_lr = (p_lr >= 0.5).astype(int)
y_pred_en = (p_en >= 0.40).astype(int)

# 3. Visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (y_p, name) in enumerate([(y_pred_rf, 'RF'), (y_pred_lr, 'LR'), (y_pred_en, 'Ensemble')]):
    sns.heatmap(confusion_matrix(test['Label'], y_p), annot=True, fmt='d', ax=axes[i], cmap='Blues')
    axes[i].set_title(f'{name} Confusion Matrix')
plt.savefig(os.path.join(OUTPUT_DIR, 'Confusion_Matrices.pdf'))