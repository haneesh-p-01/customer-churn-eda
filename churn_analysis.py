import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ── 1. CREATE DATASET ──────────────────────────────────────────────
np.random.seed(42)
n = 500

data = {
    'CustomerID': range(1, n+1),
    'Age': np.random.randint(18, 70, n),
    'Tenure_Months': np.random.randint(1, 72, n),
    'Monthly_Charges': np.random.uniform(300, 1500, n).round(2),
    'Contract_Type': np.random.choice(['Month-to-Month', 'One Year', 'Two Year'],
                                       n, p=[0.55, 0.25, 0.20]),
    'Internet_Service': np.random.choice(['Fiber', 'DSL', 'None'],
                                          n, p=[0.45, 0.35, 0.20]),
    'Tech_Support': np.random.choice(['Yes', 'No'], n, p=[0.35, 0.65]),
    'Payment_Method': np.random.choice(
        ['Credit Card', 'Bank Transfer', 'E-Wallet', 'Cash'], n),
}

df = pd.DataFrame(data)

# Churn logic — realistic rules
churn_prob = (
    (df['Contract_Type'] == 'Month-to-Month') * 0.35 +
    (df['Tenure_Months'] < 12) * 0.25 +
    (df['Monthly_Charges'] > 1000) * 0.20 +
    (df['Tech_Support'] == 'No') * 0.15 +
    (df['Internet_Service'] == 'Fiber') * 0.10
)
churn_prob = churn_prob.clip(0, 1)
df['Churned'] = (np.random.rand(n) < churn_prob).astype(int)

# ── 2. BASIC INFO ───────────────────────────────────────────────────
print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Total Customers : {len(df)}")
print(f"Total Churned   : {df['Churned'].sum()}")
print(f"Churn Rate      : {df['Churned'].mean()*100:.1f}%")
print(f"\nMissing Values  :\n{df.isnull().sum()}")
print(f"\nData Types      :\n{df.dtypes}")

# ── 3. FEATURE ENGINEERING ─────────────────────────────────────────
df['Tenure_Group'] = pd.cut(df['Tenure_Months'],
    bins=[0, 12, 24, 48, 72],
    labels=['0-1 yr', '1-2 yr', '2-4 yr', '4+ yr'])

df['Charge_Group'] = pd.cut(df['Monthly_Charges'],
    bins=[0, 500, 800, 1100, 1500],
    labels=['Low', 'Medium', 'High', 'Very High'])

df['High_Value'] = (df['Monthly_Charges'] > 1000).astype(int)
df['New_Customer'] = (df['Tenure_Months'] <= 6).astype(int)
df['Risk_Score'] = (
    (df['Contract_Type'] == 'Month-to-Month').astype(int) * 3 +
    (df['Tenure_Months'] < 12).astype(int) * 2 +
    (df['Tech_Support'] == 'No').astype(int) * 1
)

print("\n✅ 5 new features engineered successfully")

# ── 4. STATISTICAL TESTS ───────────────────────────────────────────
print("\n" + "=" * 50)
print("STATISTICAL HYPOTHESIS TESTS")
print("=" * 50)

# T-test: Monthly charges vs churn
churned = df[df['Churned'] == 1]['Monthly_Charges']
not_churned = df[df['Churned'] == 0]['Monthly_Charges']
t_stat, p_val = stats.ttest_ind(churned, not_churned)
print(f"\nT-Test (Monthly Charges vs Churn)")
print(f"  t-statistic : {t_stat:.3f}")
print(f"  p-value     : {p_val:.4f}")
print(f"  Result      : {'Significant ✅' if p_val < 0.05 else 'Not significant'}")

# Chi-square: Contract type vs churn
ct = pd.crosstab(df['Contract_Type'], df['Churned'])
chi2, p_chi, _, _ = stats.chi2_contingency(ct)
print(f"\nChi-Square (Contract Type vs Churn)")
print(f"  chi2        : {chi2:.3f}")
print(f"  p-value     : {p_chi:.4f}")
print(f"  Result      : {'Significant ✅' if p_chi < 0.05 else 'Not significant'}")

# ── 5. VISUALIZATIONS ──────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted')
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Customer Churn Analysis — EDA Report', fontsize=16, fontweight='bold')

# Plot 1 — Churn rate pie
churn_counts = df['Churned'].value_counts()
axes[0, 0].pie(churn_counts, labels=['Not Churned', 'Churned'],
               autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[0, 0].set_title('Overall Churn Rate')

# Plot 2 — Churn by Contract Type
churn_by_contract = df.groupby('Contract_Type')['Churned'].mean() * 100
churn_by_contract.plot(kind='bar', ax=axes[0, 1], color='#3498db', edgecolor='white')
axes[0, 1].set_title('Churn Rate by Contract Type')
axes[0, 1].set_ylabel('Churn Rate (%)')
axes[0, 1].set_xlabel('')
axes[0, 1].tick_params(axis='x', rotation=15)

# Plot 3 — Monthly charges distribution
axes[0, 2].hist(churned, bins=20, alpha=0.6, label='Churned', color='#e74c3c')
axes[0, 2].hist(not_churned, bins=20, alpha=0.6, label='Not Churned', color='#2ecc71')
axes[0, 2].set_title('Monthly Charges Distribution')
axes[0, 2].set_xlabel('Monthly Charges (₹)')
axes[0, 2].legend()

# Plot 4 — Churn by Tenure Group
churn_by_tenure = df.groupby('Tenure_Group', observed=True)['Churned'].mean() * 100
churn_by_tenure.plot(kind='bar', ax=axes[1, 0], color='#9b59b6', edgecolor='white')
axes[1, 0].set_title('Churn Rate by Tenure Group')
axes[1, 0].set_ylabel('Churn Rate (%)')
axes[1, 0].set_xlabel('')
axes[1, 0].tick_params(axis='x', rotation=15)

# Plot 5 — Correlation heatmap
num_cols = ['Age', 'Tenure_Months', 'Monthly_Charges', 'Risk_Score', 'Churned']
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            ax=axes[1, 1], linewidths=0.5)
axes[1, 1].set_title('Correlation Heatmap')

# Plot 6 — Churn by Internet Service
churn_by_internet = df.groupby('Internet_Service')['Churned'].mean() * 100
churn_by_internet.plot(kind='bar', ax=axes[1, 2], color='#e67e22', edgecolor='white')
axes[1, 2].set_title('Churn Rate by Internet Service')
axes[1, 2].set_ylabel('Churn Rate (%)')
axes[1, 2].set_xlabel('')
axes[1, 2].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('churn_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Chart saved as churn_analysis.png")

# ── 6. SUMMARY ─────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("KEY INSIGHTS")
print("=" * 50)
top_contract = churn_by_contract.idxmax()
print(f"1. Highest churn contract : {top_contract}")
print(f"2. New customers (<6mo) churn rate : {df[df['New_Customer']==1]['Churned'].mean()*100:.1f}%")
print(f"3. High-value customers churn rate : {df[df['High_Value']==1]['Churned'].mean()*100:.1f}%")
print(f"4. Fiber internet churn rate : {df[df['Internet_Service']=='Fiber']['Churned'].mean()*100:.1f}%")
print(f"5. No tech support churn rate : {df[df['Tech_Support']=='No']['Churned'].mean()*100:.1f}%")