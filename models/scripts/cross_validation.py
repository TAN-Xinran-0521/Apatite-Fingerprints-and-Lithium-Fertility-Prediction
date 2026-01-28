import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, roc_auc_score, average_precision_score

# ================= USER SETTINGS =================
TRAIN_DATA_PATH = '../../data/processed/Train_Imputed_Median.csv'
OUTPUT_DIR = '../../results/figures/'
# =================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
train = pd.read_csv(TRAIN_DATA_PATH, encoding='gbk')
X, y = train[FEATURES], train['Label']
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# RF Cross-Val
rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=3)
rf_roc = cross_val_score(rf, X, y, cv=skf, scoring='roc_auc')

# LR Cross-Val (Requires Pipeline-like scaling inside CV, or manual loop)
# Simplified here for the script:
lr_roc = []
for train_idx, val_idx in skf.split(X, y):
    X_tr, X_va = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
    for c in ['Li', 'Eu/Eu*']:
        X_tr[c], X_va[c] = np.log1p(X_tr[c]), np.log1p(X_va[c])
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)
    model = LogisticRegression(max_iter=2000, class_weight='balanced').fit(X_tr_s, y_tr)
    lr_roc.append(roc_auc_score(y_va, model.predict_proba(X_va_s)[:, 1]))

# Visualize
plt.figure(figsize=(8, 6))
sns.boxplot(data=[rf_roc, lr_roc])
plt.xticks([0, 1], ['RF', 'LR']); plt.ylabel('ROC-AUC')
plt.savefig(os.path.join(OUTPUT_DIR, 'Cross_Validation_ROC.pdf'))