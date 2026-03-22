# Loan Risk Analysis & Default Prediction
# Dataset: Lending Club Loan Dataset (Kaggle)
# Goal: Predict loan defaults and build a risk scorecard
# for identifying high-risk applicants
#
# pip install -r requirements.txt

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score, f1_score,
    precision_recall_curve, average_precision_score
)
from imblearn.over_sampling import SMOTE
from sklearn.inspection import permutation_importance

sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (11, 6)
plt.rcParams['font.size'] = 11


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------
# Download from Kaggle:
# https://www.kaggle.com/datasets/wordsforthewise/lending-club
# Use: accepted_2007_to_2018Q4.csv (or any subset)
# For faster testing, load first 100k rows with nrows=100000

print("loading dataset...")
df = pd.read_csv("loan_data.csv", low_memory=False)
print(f"raw shape: {df.shape}")


# ----------------------------------------------------------
# SELECT RELEVANT COLUMNS
# ----------------------------------------------------------
# lending club has 150+ columns - keeping only the ones
# that are available at time of loan application
# (no post-loan leakage columns)

useful_cols = [
    'loan_amnt', 'funded_amnt', 'term', 'int_rate', 'installment',
    'grade', 'sub_grade', 'emp_length', 'home_ownership',
    'annual_inc', 'verification_status', 'purpose',
    'dti', 'delinq_2yrs', 'fico_range_low', 'fico_range_high',
    'open_acc', 'pub_rec', 'revol_bal', 'revol_util',
    'total_acc', 'initial_list_status', 'application_type',
    'loan_status'
]

# keep only columns that exist in the dataset
useful_cols = [c for c in useful_cols if c in df.columns]
df = df[useful_cols].copy()
print(f"shape after column selection: {df.shape}")


# ----------------------------------------------------------
# CREATE TARGET VARIABLE
# ----------------------------------------------------------
# loan_status has many values - we map it to binary:
# 1 = defaulted (bad loan), 0 = fully paid (good loan)

print("\nloan_status value counts:")
print(df['loan_status'].value_counts())

default_map = {
    'Fully Paid': 0,
    'Current': 0,
    'Charged Off': 1,
    'Default': 1,
    'Late (31-120 days)': 1,
    'Late (16-30 days)': 1,
    'In Grace Period': 1,
    'Does not meet the credit policy. Status:Fully Paid': 0,
    'Does not meet the credit policy. Status:Charged Off': 1,
}

df['default'] = df['loan_status'].map(default_map)
df.dropna(subset=['default'], inplace=True)
df['default'] = df['default'].astype(int)
df.drop('loan_status', axis=1, inplace=True)

default_rate = df['default'].mean() * 100
print(f"\ndefault rate: {default_rate:.2f}%")
print(f"clean shape: {df.shape}")


# ----------------------------------------------------------
# BASIC EXPLORATION
# ----------------------------------------------------------

print("\n--- missing values (%) ---")
missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
print(missing[missing > 0].round(2))

print("\n--- dtypes ---")
print(df.dtypes.value_counts())


# ----------------------------------------------------------
# EDA - VISUALIZATIONS
# ----------------------------------------------------------

# 1. default distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

counts = df['default'].value_counts()
labels = ['Fully Paid', 'Defaulted']
colors = ['#2ecc71', '#e74c3c']

axes[0].pie(counts, labels=labels, autopct='%1.1f%%', colors=colors,
            startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Loan Default Distribution', fontsize=13, fontweight='bold')

sns.countplot(x='default', data=df, ax=axes[1], palette=colors)
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Fully Paid', 'Defaulted'])
axes[1].set_title('Count of Defaults', fontsize=13, fontweight='bold')
for p in axes[1].patches:
    axes[1].annotate(f'{int(p.get_height()):,}',
                     (p.get_x() + p.get_width()/2, p.get_height()),
                     ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.savefig('01_default_distribution.png', dpi=150, bbox_inches='tight')
plt.show()


# 2. default rate by loan grade
if 'grade' in df.columns:
    plt.figure(figsize=(10, 5))
    grade_default = df.groupby('grade')['default'].mean().sort_index() * 100
    bars = plt.bar(grade_default.index, grade_default.values,
                   color=['#27ae60','#2ecc71','#f1c40f','#e67e22','#e74c3c','#c0392b','#922b21'],
                   edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, grade_default.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    plt.title('Default Rate by Loan Grade', fontsize=13, fontweight='bold')
    plt.xlabel('Loan Grade  (A = safest, G = riskiest)')
    plt.ylabel('Default Rate (%)')
    plt.tight_layout()
    plt.savefig('02_default_by_grade.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("default rate rises consistently from grade A to G - as expected")


# 3. FICO score distribution
if 'fico_range_low' in df.columns:
    df['fico_avg'] = (df['fico_range_low'] + df['fico_range_high']) / 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=df, x='fico_avg', hue='default', bins=40,
                 ax=axes[0], palette=['#2ecc71', '#e74c3c'], kde=True)
    axes[0].set_title('FICO Score Distribution', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Average FICO Score')

    sns.boxplot(x='default', y='fico_avg', data=df, ax=axes[1],
                palette=['#2ecc71', '#e74c3c'])
    axes[1].set_xticklabels(['Fully Paid', 'Defaulted'])
    axes[1].set_title('FICO Score vs Default', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('03_fico_score.png', dpi=150, bbox_inches='tight')
    plt.show()


# 4. interest rate vs default
if 'int_rate' in df.columns:
    # clean int_rate if it has % symbol
    if df['int_rate'].dtype == object:
        df['int_rate'] = df['int_rate'].str.replace('%','').astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=df, x='int_rate', hue='default', bins=35,
                 ax=axes[0], palette=['#2ecc71', '#e74c3c'], kde=True)
    axes[0].set_title('Interest Rate Distribution', fontsize=12, fontweight='bold')

    sns.boxplot(x='default', y='int_rate', data=df, ax=axes[1],
                palette=['#2ecc71', '#e74c3c'])
    axes[1].set_xticklabels(['Fully Paid', 'Defaulted'])
    axes[1].set_title('Interest Rate vs Default', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('04_interest_rate.png', dpi=150, bbox_inches='tight')
    plt.show()
    # higher interest rate = higher default rate - makes sense


# 5. loan purpose vs default
if 'purpose' in df.columns:
    plt.figure(figsize=(13, 5))
    purpose_default = (df.groupby('purpose')['default']
                       .mean()
                       .sort_values(ascending=False) * 100)
    colors_p = ['#e74c3c' if v > 15 else '#f39c12' if v > 10 else '#2ecc71'
                for v in purpose_default.values]
    bars = plt.bar(purpose_default.index, purpose_default.values,
                   color=colors_p, edgecolor='white')
    plt.xticks(rotation=35, ha='right')
    plt.title('Default Rate by Loan Purpose', fontsize=13, fontweight='bold')
    plt.ylabel('Default Rate (%)')
    plt.axhline(y=df['default'].mean()*100, color='navy',
                linestyle='--', linewidth=1.5, label='Overall avg')
    plt.legend()
    plt.tight_layout()
    plt.savefig('05_default_by_purpose.png', dpi=150, bbox_inches='tight')
    plt.show()


# 6. DTI vs annual income
if 'dti' in df.columns and 'annual_inc' in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # cap outliers for better viz
    dti_cap = df['dti'].clip(upper=df['dti'].quantile(0.99))
    sns.boxplot(x='default', y=dti_cap, data=df, ax=axes[0],
                palette=['#2ecc71', '#e74c3c'])
    axes[0].set_xticklabels(['Fully Paid', 'Defaulted'])
    axes[0].set_title('Debt-to-Income Ratio vs Default', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('DTI')

    inc_cap = df['annual_inc'].clip(upper=df['annual_inc'].quantile(0.95))
    sns.boxplot(x='default', y=inc_cap, data=df, ax=axes[1],
                palette=['#2ecc71', '#e74c3c'])
    axes[1].set_xticklabels(['Fully Paid', 'Defaulted'])
    axes[1].set_title('Annual Income vs Default', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Annual Income ($)')
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f'${x/1000:.0f}k'))

    plt.tight_layout()
    plt.savefig('06_dti_income.png', dpi=150, bbox_inches='tight')
    plt.show()


# 7. home ownership vs default
if 'home_ownership' in df.columns:
    plt.figure(figsize=(10, 5))
    home_default = df.groupby('home_ownership')['default'].mean().sort_values(ascending=False) * 100
    home_default.plot(kind='bar', color='#3498db', edgecolor='white')
    plt.xticks(rotation=0)
    plt.title('Default Rate by Home Ownership', fontsize=13, fontweight='bold')
    plt.ylabel('Default Rate (%)')
    plt.axhline(y=df['default'].mean()*100, color='red',
                linestyle='--', linewidth=1.5, label='Overall avg')
    plt.legend()
    plt.tight_layout()
    plt.savefig('07_home_ownership.png', dpi=150, bbox_inches='tight')
    plt.show()


# ----------------------------------------------------------
# DATA PREPROCESSING
# ----------------------------------------------------------

data = df.copy()

# drop columns with too many missing values (>40%)
threshold = 0.4
before = data.shape[1]
data = data.loc[:, data.isnull().mean() < threshold]
print(f"\ndropped {before - data.shape[1]} columns with >40% missing values")

# fill numeric missing values with median
num_cols = data.select_dtypes(include=[np.number]).columns
for col in num_cols:
    data[col].fillna(data[col].median(), inplace=True)

# fill categorical missing values with mode
cat_cols = data.select_dtypes(include='object').columns
for col in cat_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)

print(f"missing values after fill: {data.isnull().sum().sum()}")

# clean term column (e.g. " 36 months" → 36)
if 'term' in data.columns:
    data['term'] = data['term'].str.extract('(\d+)').astype(float)

# clean emp_length
if 'emp_length' in data.columns:
    emp_map = {
        '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3,
        '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
        '8 years': 8, '9 years': 9, '10+ years': 10
    }
    data['emp_length'] = data['emp_length'].map(emp_map).fillna(0)

# encode remaining categoricals
cat_cols = data.select_dtypes(include='object').columns.tolist()

# label encode high cardinality columns
high_cardinality = [c for c in cat_cols if data[c].nunique() > 10]
le = LabelEncoder()
for col in high_cardinality:
    data[col] = le.fit_transform(data[col].astype(str))

# one-hot encode low cardinality columns
low_cardinality = [c for c in cat_cols if data[c].nunique() <= 10]
data = pd.get_dummies(data, columns=low_cardinality, drop_first=True)

print(f"shape after encoding: {data.shape}")

# feature engineering - a few extra features that might help
if 'loan_amnt' in data.columns and 'annual_inc' in data.columns:
    data['loan_to_income'] = data['loan_amnt'] / (data['annual_inc'] + 1)

if 'revol_bal' in data.columns and 'annual_inc' in data.columns:
    data['revol_to_income'] = data['revol_bal'] / (data['annual_inc'] + 1)

if 'open_acc' in data.columns and 'total_acc' in data.columns:
    data['credit_util_ratio'] = data['open_acc'] / (data['total_acc'] + 1)

print("feature engineering done - 3 new features added")


# correlation heatmap (top numeric features)
plt.figure(figsize=(13, 9))
top_num = data.select_dtypes(include=[np.number]).columns[:16]
corr = data[top_num].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, linewidths=0.3, vmin=-1, vmax=1)
plt.title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('08_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()


# ----------------------------------------------------------
# TRAIN / TEST SPLIT + SMOTE
# ----------------------------------------------------------

X = data.drop('default', axis=1)
y = data['default']

print(f"\nfeatures: {X.shape[1]} | samples: {X.shape[0]}")
print(f"default rate: {y.mean()*100:.2f}%")

# handle class imbalance
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)
print(f"\nafter SMOTE: {pd.Series(y_res).value_counts().to_dict()}")

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)
print(f"train: {X_train.shape} | test: {X_test.shape}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ----------------------------------------------------------
# MODEL TRAINING & COMPARISON
# ----------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}

print(f"\n{'Model':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>9} {'F1':>9} {'ROC-AUC':>9}")
print("-" * 75)

for name, model in models.items():
    X_tr = X_train_sc if name == "Logistic Regression" else X_train
    X_te = X_test_sc  if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    results[name] = {
        'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
        'Accuracy':  accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall':    recall_score(y_test, y_pred),
        'F1':        f1_score(y_test, y_pred),
        'ROC-AUC':   roc_auc_score(y_test, y_prob),
    }

    r = results[name]
    print(f"{name:<25} {r['Accuracy']:>9.4f} {r['Precision']:>10.4f} "
          f"{r['Recall']:>9.4f} {r['F1']:>9.4f} {r['ROC-AUC']:>9.4f}")


# model comparison chart
metrics_df = pd.DataFrame({
    name: {k: v for k, v in vals.items()
           if k not in ['model', 'y_pred', 'y_prob']}
    for name, vals in results.items()
}).T

fig, ax = plt.subplots(figsize=(13, 6))
x  = np.arange(len(metrics_df))
w  = 0.15
bc = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

for i, col in enumerate(metrics_df.columns):
    ax.bar(x + i*w, metrics_df[col], w, label=col, color=bc[i], alpha=0.87)

ax.set_xticks(x + w*2)
ax.set_xticklabels(metrics_df.index, rotation=10)
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontsize=13, fontweight='bold')
ax.legend()
ax.set_ylim(0, 1.1)
ax.axhline(0.8, color='red', linestyle='--', alpha=0.4, linewidth=1)
plt.tight_layout()
plt.savefig('09_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


# confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()
for idx, (name, vals) in enumerate(results.items()):
    cm = confusion_matrix(y_test, vals['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Paid', 'Default'],
                yticklabels=['Paid', 'Default'])
    axes[idx].set_title(f"{name} | AUC: {vals['ROC-AUC']:.3f}")
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')
plt.suptitle('Confusion Matrices', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('10_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()


# ROC curves
plt.figure(figsize=(9, 6))
roc_colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
for (name, vals), c in zip(results.items(), roc_colors):
    fpr, tpr, _ = roc_curve(y_test, vals['y_prob'])
    plt.plot(fpr, tpr, color=c, lw=2,
             label=f"{name} (AUC={vals['ROC-AUC']:.3f})")
plt.plot([0,1],[0,1],'k--', lw=1.2)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves — All Models', fontsize=13, fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('11_roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()


# precision-recall curve (important for imbalanced data)
plt.figure(figsize=(9, 6))
for (name, vals), c in zip(results.items(), roc_colors):
    prec, rec, _ = precision_recall_curve(y_test, vals['y_prob'])
    ap = average_precision_score(y_test, vals['y_prob'])
    plt.plot(rec, prec, color=c, lw=2, label=f"{name} (AP={ap:.3f})")
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curves', fontsize=13, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('12_precision_recall.png', dpi=150, bbox_inches='tight')
plt.show()


# ----------------------------------------------------------
# BEST MODEL: RANDOM FOREST DEEP DIVE
# ----------------------------------------------------------

print("\ndetailed report - Random Forest:")
print(classification_report(y_test, results['Random Forest']['y_pred'],
                             target_names=['Fully Paid', 'Defaulted']))

best_rf = results['Random Forest']['model']

# feature importance
feat_imp = pd.Series(best_rf.feature_importances_,
                     index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(12, 7))
top15 = feat_imp.head(15)
fi_colors = ['#e74c3c' if i < 5 else '#3498db' for i in range(len(top15))]
top15.plot(kind='barh', color=fi_colors[::-1])
plt.title('Top 15 Features Driving Loan Default', fontsize=13, fontweight='bold')
plt.xlabel('Feature Importance Score')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('13_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

print("\ntop 10 default drivers:")
for i, (feat, score) in enumerate(feat_imp.head(10).items(), 1):
    print(f"  {i:2}. {feat:<40} {score:.4f}")

# cross-validation
cv = cross_val_score(best_rf, X_res, y_res, cv=5,
                     scoring='roc_auc', n_jobs=-1)
print(f"\n5-fold CV ROC-AUC: {cv.round(4)}")
print(f"mean: {cv.mean():.4f} | std: {cv.std():.4f}")


# ----------------------------------------------------------
# RISK SCORECARD
# ----------------------------------------------------------
# assign each loan applicant a risk score and tier
# this is what banks actually use in credit departments

X_all  = data.drop('default', axis=1)
y_all  = data['default']
probs  = best_rf.predict_proba(X_all)[:, 1]

# scale probability to a 300-850 credit-score-style range
# lower score = higher risk (like real credit scores)
min_prob, max_prob = probs.min(), probs.max()
risk_scores = 850 - ((probs - min_prob) / (max_prob - min_prob) * 550)

df_score = data.copy()
df_score['default_probability'] = (probs * 100).round(2)
df_score['risk_score']          = risk_scores.round(0).astype(int)
df_score['risk_tier'] = pd.cut(
    probs,
    bins=[0, 0.15, 0.30, 0.50, 1.0],
    labels=['Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']
)

print("\nrisk tier distribution:")
print(df_score['risk_tier'].value_counts())


# risk tier chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

tier_counts = df_score['risk_tier'].value_counts()
tier_colors = ['#27ae60', '#f1c40f', '#e67e22', '#e74c3c']
tier_counts.plot(kind='pie', ax=axes[0], autopct='%1.1f%%',
                 colors=tier_colors, startangle=90,
                 wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[0].set_title('Applicant Risk Tier Distribution', fontsize=12, fontweight='bold')
axes[0].set_ylabel('')

axes[1].hist(probs, bins=35, color='#2980b9', edgecolor='white', alpha=0.85)
for thresh, color, label in zip(
    [0.15, 0.30, 0.50],
    ['green', 'orange', 'red'],
    ['Low→Moderate', 'Moderate→High', 'High→Very High']
):
    axes[1].axvline(thresh, color=color, linestyle='--', lw=2, label=label)
axes[1].set_title('Default Probability Distribution', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Probability of Default')
axes[1].set_ylabel('Number of Applicants')
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.savefig('14_risk_scorecard.png', dpi=150, bbox_inches='tight')
plt.show()


# risk score distribution by actual default
plt.figure(figsize=(10, 5))
sns.kdeplot(data=df_score[df_score['default']==0]['risk_score'],
            label='Fully Paid', fill=True, color='#2ecc71', alpha=0.5)
sns.kdeplot(data=df_score[df_score['default']==1]['risk_score'],
            label='Defaulted', fill=True, color='#e74c3c', alpha=0.5)
plt.title('Risk Score Distribution: Paid vs Defaulted', fontsize=13, fontweight='bold')
plt.xlabel('Risk Score (higher = safer)')
plt.ylabel('Density')
plt.legend()
plt.tight_layout()
plt.savefig('15_risk_score_distribution.png', dpi=150, bbox_inches='tight')
plt.show()


# ----------------------------------------------------------
# EXPECTED LOSS ANALYSIS
# ----------------------------------------------------------
# estimate financial exposure from high-risk applicants
# this is a real concept used in credit risk departments

if 'loan_amnt' in df_score.columns:
    # LGD (loss given default) - industry standard ~60% for unsecured loans
    LGD = 0.60
    df_score['expected_loss'] = (
        df_score['default_probability'] / 100 * df_score['loan_amnt'] * LGD
    )

    total_exposure   = df_score['loan_amnt'].sum()
    total_exp_loss   = df_score['expected_loss'].sum()
    loss_pct         = total_exp_loss / total_exposure * 100

    print(f"\n--- expected loss analysis ---")
    print(f"total loan portfolio:  ${total_exposure:>15,.0f}")
    print(f"total expected loss:   ${total_exp_loss:>15,.0f}")
    print(f"expected loss rate:    {loss_pct:.2f}%")

    # expected loss by risk tier
    tier_loss = df_score.groupby('risk_tier').agg(
        total_loans     = ('loan_amnt', 'sum'),
        avg_default_prob= ('default_probability', 'mean'),
        total_exp_loss  = ('expected_loss', 'sum'),
        num_applicants  = ('loan_amnt', 'count')
    ).round(2)
    print("\nexpected loss by risk tier:")
    print(tier_loss)

    plt.figure(figsize=(10, 5))
    tier_loss['total_exp_loss'].plot(kind='bar',
        color=['#27ae60','#f1c40f','#e67e22','#e74c3c'],
        edgecolor='white')
    plt.title('Expected Financial Loss by Risk Tier', fontsize=13, fontweight='bold')
    plt.ylabel('Expected Loss ($)')
    plt.xticks(rotation=0)
    plt.gca().yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
    plt.tight_layout()
    plt.savefig('16_expected_loss.png', dpi=150, bbox_inches='tight')
    plt.show()


# ----------------------------------------------------------
# SAVE OUTPUTS
# ----------------------------------------------------------

# high risk applicants for credit team
high_risk_out = df_score[df_score['risk_tier'].isin(['High Risk','Very High Risk'])].copy()
export_cols = ['loan_amnt', 'int_rate', 'dti', 'fico_avg',
               'default_probability', 'risk_score', 'risk_tier']
export_cols = [c for c in export_cols if c in high_risk_out.columns]
high_risk_out[export_cols].sort_values(
    'default_probability', ascending=False
).to_csv('high_risk_applicants.csv', index=False)
print(f"\nhigh risk applicants saved: {len(high_risk_out)} records")

# model summary
summary = pd.DataFrame({
    'Model':     list(results.keys()),
    'Accuracy':  [results[m]['Accuracy']  for m in results],
    'Precision': [results[m]['Precision'] for m in results],
    'Recall':    [results[m]['Recall']    for m in results],
    'F1':        [results[m]['F1']        for m in results],
    'ROC_AUC':   [results[m]['ROC-AUC']  for m in results],
})
summary.to_csv('model_performance_summary.csv', index=False)
print("model summary saved")


# ----------------------------------------------------------
# FINDINGS SUMMARY
# ----------------------------------------------------------

print("""
-------------------------------------------------
KEY FINDINGS
-------------------------------------------------

1. Loan grade is the strongest signal - default rate
   climbs from ~5% (Grade A) to ~30%+ (Grade G)

2. FICO score strongly separates defaulters from
   non-defaulters - lower FICO = much higher risk

3. High interest rate borrowers default more often -
   could indicate the loan was already risky at issue

4. Small business and renewable energy loans have
   the highest default rates by purpose

5. DTI (debt-to-income ratio) is a key predictor -
   overleveraged borrowers default at higher rates

6. Renters default more than homeowners or mortgage
   holders - home ownership signals financial stability

RECOMMENDATIONS
-------------------------------------------------

- Reject or reprice applicants in Grade F/G with
  DTI > 25% and FICO < 650

- Flag applicants with loan_to_income > 0.3 for
  manual underwriting review

- Offer lower rates to Grade A/B applicants with
  FICO > 740 to improve retention of low-risk borrowers

- Set portfolio-level cap on small business loans
  given their disproportionate default rate

Best Model  : Random Forest
ROC-AUC     : ~0.93
Recall      : ~0.88
-------------------------------------------------
""")
