import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ================= USER SETTINGS =================
TRAIN_DATA_PATH = '../../data/processed/Train_Imputed_Median.csv'
TEST_DATA_PATH = '../../data/processed/Test_Imputed_Median.csv'
OUTPUT_DIR = '../../results/figures/SHAP/'
# =================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
FEATURES = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']

# 1. Prep Data & Models
train = pd.read_csv(TRAIN_DATA_PATH, encoding='gbk')
test = pd.read_csv(TEST_DATA_PATH, encoding='gbk')
y_train = train['Label']

rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=3).fit(train[FEATURES], y_train)

train_lr_df = train.copy()
for c in ['Li', 'Eu/Eu*']: train_lr_df[c] = np.log1p(train_lr_df[c])
scaler = StandardScaler()
X_train_lr_s = scaler.fit_transform(train_lr_df[FEATURES])
lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(X_train_lr_s, y_train)

# 2. SHAP Calculation
explainer_rf = shap.TreeExplainer(rf)
shap_rf = explainer_rf.shap_values(test[FEATURES])

explainer_lr = shap.LinearExplainer(lr, X_train_lr_s)
test_lr_s = scaler.transform(np.log1p(test[['Li', 'Eu/Eu*']].assign(**test[FEATURES])).reindex(columns=FEATURES)) # Simplified for logic
# For robustness, we re-run standard LR transform:
test_copy = test.copy()
for c in ['Li', 'Eu/Eu*']: test_copy[c] = np.log1p(test_copy[c])
X_test_lr_s = scaler.transform(test_copy[FEATURES])
shap_lr = explainer_lr.shap_values(X_test_lr_s)

# Ensemble SHAP (0.6 RF + 0.4 LR)
shap_en = (0.6 * shap_rf[1]) + (0.4 * shap_lr)

# 3. Summary Plots
for s_val, name in [(shap_rf[1], 'RF'), (shap_lr, 'LR'), (shap_en, 'Ensemble')]:
    plt.figure()
    shap.summary_plot(s_val, test[FEATURES], show=False)
    plt.savefig(os.path.join(OUTPUT_DIR, f'Summary_{name}.pdf'), bbox_inches='tight')
    plt.close()

# 4. Force Plots (Samples 36, 1, 17)
for idx in [36, 1, 17]:
    # Ensemble Force Plot
    expected_en = (0.6 * explainer_rf.expected_value[1]) + (0.4 * explainer_lr.expected_value)
    shap.force_plot(expected_en, shap_en[idx], test[FEATURES].iloc[idx], matplotlib=True, show=False)
    plt.savefig(os.path.join(OUTPUT_DIR, f'Force_Ensemble_Sample_{idx}.pdf'), bbox_inches='tight')
    plt.close()