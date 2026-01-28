import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ================= USER CONFIGURATION =================
TRAIN_DATA_PATH = '../../data/processed/Train_Imputed_Median.csv'
USER_INPUT_PATH = './my_new_data.csv'   # Path to your data
OUTPUT_RESULT_PATH = './prediction_results.csv'
# ======================================================

FEATURES = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']
LOG_FEATURES = ['Li', 'Eu/Eu*']

def run_prediction():
    # 1. Training (Dynamic training as it is fast)
    train = pd.read_csv(TRAIN_DATA_PATH)
    X_train_rf, y_train = train[FEATURES], train['Label']
    
    # RF
    rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=3).fit(X_train_rf, y_train)
    
    # LR (with scaling)
    train_lr = train.copy()
    for col in LOG_FEATURES: train_lr[col] = np.log1p(train_lr[col])
    scaler = StandardScaler()
    X_train_lr_s = scaler.fit_transform(train_lr[FEATURES])
    lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(X_train_lr_s, y_train)

    # 2. Prediction on User Data
    user_df = pd.read_csv(USER_INPUT_PATH)
    X_user_rf = user_df[FEATURES]
    
    user_lr = user_df.copy()
    for col in LOG_FEATURES: user_lr[col] = np.log1p(user_lr[col])
    X_user_lr_s = scaler.transform(user_lr[FEATURES])
    
    prob_rf = rf.predict_proba(X_user_rf)[:, 1]
    prob_lr = lr.predict_proba(X_user_lr_s)[:, 1]
    prob_en = (0.6 * prob_rf) + (0.4 * prob_lr)

    # 3. Save Results
    user_df['RF_Prob'] = prob_rf
    user_df['LR_Prob'] = prob_lr
    user_df['Ensemble_Prob'] = prob_en
    user_df['Fertility_Prediction'] = np.where(prob_en >= 0.4, 'Fertile', 'Barren')
    
    user_df.to_csv(OUTPUT_RESULT_PATH, index=False)
    print(f"Success! Results saved to {OUTPUT_RESULT_PATH}")

if __name__ == "__main__":
    run_prediction()