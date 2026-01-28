import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ================= USER SETTINGS =================
TRAIN_DATA = '../../data/processed/Train_Imputed_Median.csv'
OUTPUT_DIR = '../../results/figures/'
# =================================================

train = pd.read_csv(TRAIN_DATA)
FEATURES = ['CaO', 'Li', 'Eu/Eu*', 'TE1,3', 'TE1', 'TE3', 'Y/Ho']

plt.figure(figsize=(10, 8))
corr = train[FEATURES].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='RdBu_r', center=0)
plt.title('Feature Pearson Correlation')
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.pdf'))