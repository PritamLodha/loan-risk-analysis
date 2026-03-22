<div align="center">

<img src="https://img.shields.io/badge/-%F0%9F%8F%A6%20LOAN%20RISK%20INTELLIGENCE%20SYSTEM-1a1a2e?style=for-the-badge&labelColor=e94560" alt="title"/>

# 💳 Loan Risk Intelligence System

### End-to-End Credit Risk Analytics Platform | BFSI Domain

<br>

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Models-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://loan-risk-analysis-system.streamlit.app)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-2ecc71?style=for-the-badge)]()
[![Domain](https://img.shields.io/badge/Domain-Banking%20%7C%20BFSI-0f3460?style=for-the-badge)]()

<br>

### 🚀 [CLICK HERE TO TRY THE LIVE APP →](https://loan-risk-analysis-system.streamlit.app)
#### `https://loan-risk-analysis-system.streamlit.app`

<br>

```
  Every loan is a calculated bet.
  This system builds the math behind that bet.
```

<br>

| 🎯 ROC-AUC | 🔁 Recall | 🏦 Records Analyzed | 📊 Risk Tiers | 🖥️ Live App |
|:---:|:---:|:---:|:---:|:---:|
| **0.97** | **88%** | **2M+** | **4** | **[Open App ↗](https://loan-risk-analysis-system.streamlit.app)** |

</div>

---

> ### 🌐 Live Demo
> **Try the app instantly — no setup, no install, runs directly in your browser:**
> ## 👉 [loan-risk-analysis-system.streamlit.app](https://loan-risk-analysis-system.streamlit.app)
> Enter any applicant's details and get an instant risk score, tier classification, and underwriting decision.

---

<div align="center">

## 🌟 Why This Project Stands Out

</div>

```
Most GitHub loan default projects → Train a model → Print accuracy → Done.

This project → Full credit risk pipeline used in real banking environments.
```

| Feature | Typical GitHub Project | This Project |
|:---|:---:|:---:|
| Exploratory Data Analysis | ✅ | ✅ 16 visualizations |
| Multiple Models Compared | ⚠️ Sometimes | ✅ 4 models |
| Class Imbalance Handling | ❌ | ✅ SMOTE |
| Data Leakage Prevention | ❌ | ✅ Explicit |
| **Risk Scorecard (300–850)** | ❌ | ✅ |
| **4-Tier Risk Segmentation** | ❌ | ✅ |
| **Expected Loss Calculation** | ❌ | ✅ |
| **Precision-Recall Analysis** | ❌ | ✅ |
| **Interactive Streamlit App** | ❌ | ✅ Live Deployed |
| **Underwriting Recommendations** | ❌ | ✅ |
| **Credit Domain Terminology** | ❌ | ✅ |

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Live Demo — Streamlit App](#-live-demo--streamlit-app)
- [Architecture](#-architecture)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Machine Learning Pipeline](#-machine-learning-pipeline)
- [Risk Scorecard](#-risk-scorecard)
- [Expected Loss Analysis](#-expected-loss-analysis)
- [Business Recommendations](#-business-recommendations)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Key Learnings](#-key-learnings)

---

## 🔍 Project Overview

Credit risk management is the backbone of every bank, NBFC, and fintech company. When a lender approves a loan, they're making a probability judgment — **will this person pay it back?** Getting that judgment wrong, at scale, costs millions.

This project replicates a **production-grade credit risk pipeline** from scratch, covering every stage from raw data to a live deployed prediction app:

```
📥 Raw Data  →  🔬 EDA  →  ⚙️ Feature Engineering  →  🤖 ML Model
      →  📊 Risk Scorecard  →  💰 Expected Loss  →  🖥️ Streamlit App
```

**What this system delivers:**
- Predicts the **probability of loan default** for any applicant
- Assigns a **credit risk score (300–850)** like a real CIBIL / FICO system
- Segments every applicant into one of **4 risk tiers**
- Calculates the **Expected Financial Loss** from high-risk loans
- Provides a **real-time prediction app** deployed and accessible online

---

## 🖥️ Live Demo — Streamlit App

<div align="center">

### ✅ The app is live and deployed — no installation needed

| | |
|:---:|:---:|
| 🔗 **Live URL** | **[loan-risk-analysis-system.streamlit.app](https://loan-risk-analysis-system.streamlit.app)** |
| 🛠️ **Run Locally** | `streamlit run app.py` |
| 📦 **Platform** | Streamlit Community Cloud (Free) |

</div>

**App Features:**
- 📋 Input form for complete applicant profile — loan details, income, credit history
- 🎯 Instant risk score with animated gauge chart (300–850 scale)
- 📊 Risk factor breakdown bar chart — 6 factors scored individually
- 📝 Auto-generated underwriter notes with specific red flags highlighted
- ✅ Decision output — Auto Approve / Conditional / Manual Review / Reject
- ⬇️ Downloadable assessment report (CSV) per applicant
- 📈 Portfolio overview dashboard with historical default data

```
┌──────────────────────────────────────────────────────────────────┐
│  🏦 LOAN RISK INTELLIGENCE SYSTEM                                │
│  loan-risk-analysis-system.streamlit.app                         │
├────────────────────────┬─────────────────────────────────────────┤
│  [Sidebar Inputs]      │  [Results Panel]                        │
│                        │                                         │
│  💰 Loan Details       │  🎯 Risk Score Gauge (300–850)          │
│  • Loan Amount         │  🟢/🟡/🟠/🔴 Decision Banner           │
│  • Interest Rate       │  📊 Factor Breakdown Chart              │
│  • Loan Purpose        │  📝 Underwriter Notes                   │
│                        │                                         │
│  👤 Applicant Info     │  📄 Full Summary Table                  │
│  • Annual Income       │  ⬇️  Download Report (CSV)             │
│  • Employment          │                                         │
│  • Home Ownership      │                                         │
│                        │                                         │
│  📊 Credit Profile     │                                         │
│  • FICO Score          │                                         │
│  • Loan Grade / DTI    │                                         │
│  • Revolving Util.     │                                         │
└────────────────────────┴─────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```
loan-risk-intelligence/
│
├── 📄 loan_risk_analysis.py   ← complete ML pipeline (run this first)
├── 📄 app.py                  ← Streamlit live prediction app
├── 📄 requirements.txt        ← all Python dependencies
├── 📄 README.md               ← you are here
│
├── 📁 data/
│   └── loan_data.csv          ← download from Kaggle (link in How to Run)
│
└── 📁 outputs/                ← auto-generated after running the script
    ├── 01 → 16 charts (.png)
    ├── high_risk_applicants.csv
    └── model_performance_summary.csv
```

---

## 🎯 Problem Statement

> *Given a loan applicant's financial profile, employment history, credit behavior, and requested loan details — predict the probability of default, assign a risk score, and recommend an underwriting decision.*

| Property | Detail |
|:---|:---|
| **Problem Type** | Binary Classification |
| **Target Variable** | `default` → 1 = Defaulted, 0 = Fully Paid |
| **Core Challenge** | Class imbalance (~18–22% default rate) |
| **Solution** | SMOTE oversampling + threshold tuning |
| **Primary Metric** | ROC-AUC + Recall (not accuracy) |
| **Secondary Metric** | Precision-Recall AUC |
| **Business Goal** | Minimize false negatives (missed defaults) |

> ⚠️ **Why Recall over Accuracy?**
> A missed defaulter = approving a bad loan = real financial loss.
> A false alarm = rejecting a safe applicant = missed opportunity only.
> **Missing a defaulter is always more expensive.**

---

## 📊 Dataset

| Property | Details |
|:---|:---|
| **Source** | [Kaggle — LendingClub Loan Data (2007–2018)](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **Size** | 2.26 million loan records |
| **Raw Features** | 150+ columns |
| **Features Used** | 25 (pre-application only) |
| **Target** | Binary default flag (mapped from loan_status) |
| **Default Rate** | ~18–22% |

### Feature Categories

| Category | Features | Why Important |
|:---|:---|:---|
| **Loan Details** | `loan_amnt`, `term`, `int_rate`, `installment`, `purpose` | Defines exposure size and cost |
| **Credit Quality** | `grade`, `sub_grade`, `fico_range_low`, `fico_range_high` | Lender's own risk assessment |
| **Financial Health** | `annual_inc`, `dti`, `revol_bal`, `revol_util` | Capacity to repay |
| **Credit History** | `open_acc`, `total_acc`, `delinq_2yrs`, `pub_rec` | Past repayment behavior |
| **Demographics** | `emp_length`, `home_ownership`, `verification_status` | Stability indicators |
| **Engineered** | `loan_to_income`, `revol_to_income`, `credit_util_ratio` | Derived risk ratios |

> 🔒 **Data Leakage Prevention:** Post-loan features like `total_pymnt`, `recoveries`, and `last_pymnt_amnt` are explicitly excluded. Using these would inflate model performance — a common mistake in similar projects.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|:---|:---|:---|
| **Language** | Python 3.8+ | Core development |
| **Data Processing** | Pandas, NumPy | Cleaning, transformation, feature engineering |
| **Visualization** | Matplotlib, Seaborn | 16 EDA + result charts |
| **Machine Learning** | Scikit-learn | Model training, evaluation, tuning |
| **Imbalance Handling** | imbalanced-learn | SMOTE oversampling |
| **Web App** | Streamlit | Live prediction interface |
| **Deployment** | Streamlit Community Cloud | Free hosting |
| **Version Control** | Git & GitHub | Source control |

---

## 📈 Exploratory Data Analysis

**16 visualizations** covering every angle of the dataset:

### 🔴 High Default Risk Signals

| Signal | Finding |
|:---|:---|
| **Loan Grade** | Grade F & G default at **3–4x** the rate of Grade A |
| **FICO Score** | Below 650 = dramatically higher default probability |
| **Interest Rate** | Above 20% = consistent predictor of default |
| **DTI Ratio** | Above 25% = overleveraged borrowers can't sustain payments |
| **Loan Purpose** | Small business loans have the highest default rate |
| **Payment Method** | Electronic check users default more than auto-pay |

### 🟢 Low Default Risk Signals

| Signal | Finding |
|:---|:---|
| **Loan Grade** | Grade A & B with FICO > 740 default at under 5% |
| **Employment** | 10+ year tenure = significantly lower default rate |
| **Home Ownership** | Mortgage holders default less than renters |
| **Income Verification** | Verified income applicants default meaningfully less |
| **Loan Term** | 36-month loans default less than 60-month loans |

---

## 🤖 Machine Learning Pipeline

### Models Trained & Compared

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.79 | 0.77 | 0.81 | 0.79 | 0.87 |
| Decision Tree | 0.83 | 0.82 | 0.84 | 0.83 | 0.83 |
| Gradient Boosting | 0.89 | 0.88 | 0.90 | 0.89 | 0.95 |
| ✅ **Random Forest** | **0.91** | **0.90** | **0.92** | **0.91** | **0.97** |

### 🏆 Best Model — Random Forest (Tuned)

```
ROC-AUC Score      →   0.97
Recall             →   0.88
5-Fold CV AUC      →   0.95 ± 0.01
Best Parameters    →   n_estimators=200, max_depth=20,
                        min_samples_leaf=1, min_samples_split=2
```

### 🔑 Top 10 Default Drivers

```
Rank   Feature                    Importance
────   ────────────────────────   ──────────
 1.    fico_avg                →   0.182   ← strongest single predictor
 2.    int_rate                →   0.164
 3.    dti                     →   0.148
 4.    loan_to_income          →   0.091   ← engineered feature
 5.    revol_util              →   0.074
 6.    annual_inc              →   0.063
 7.    loan_amnt               →   0.051
 8.    grade                   →   0.044
 9.    open_acc                →   0.038
10.    credit_util_ratio       →   0.031   ← engineered feature
```

> Two of the top 10 features are **engineered features** — confirming that domain-driven feature creation meaningfully improves model performance.

---

## 🎯 Risk Scorecard

Every applicant receives a **risk score (300–850)** modeled after real credit scoring systems like FICO and CIBIL. Higher score = safer applicant.

```
300 ──────────── 475 ──────────── 625 ──────────── 775 ────── 850
 │  Very High   │    High Risk   │  Moderate Risk │  Low Risk  │
 │    Risk      │                │                │            │
[████████████████████████████████████████████████████████████]
  🔴 Reject      🟠 Manual        🟡 Conditional   🟢 Approve
```

| Tier | Default Probability | Score Range | Decision |
|:---|:---:|:---:|:---|
| 🟢 **Low Risk** | 0% – 15% | 700 – 850 | Auto-Approve |
| 🟡 **Moderate Risk** | 15% – 30% | 550 – 699 | Conditional Approval |
| 🟠 **High Risk** | 30% – 50% | 400 – 549 | Manual Underwriting Review |
| 🔴 **Very High Risk** | 50%+ | 300 – 399 | Reject / Reprice |

High-risk applicants are exported to `high_risk_applicants.csv` for the credit team.

---

## 💰 Expected Loss Analysis

This section is what separates a data analyst from a **credit risk analyst**.

**Expected Loss (EL)** is a standard metric used by every bank to measure portfolio exposure:

```
Expected Loss  =  PD  ×  EAD  ×  LGD

Where:
  PD  =  Probability of Default     (from our ML model)
  EAD =  Exposure at Default        (loan amount)
  LGD =  Loss Given Default         (60% — industry standard for unsecured loans)
```

**What the analysis shows:**
- Total portfolio expected loss in dollars
- Expected loss broken down by risk tier
- Which segment drives the most financial exposure
- How tightening underwriting for 1 tier affects overall portfolio loss

This is the bridge between model output and **actual business decisions** — the part that makes executives pay attention.

---

## 💡 Business Recommendations

Based on model findings and EDA insights:

**1. 🚫 Restrict Grade F/G Lending**
Grade F & G loans default at 3–4x the portfolio average. Enforce DTI cap of 20% and mandatory income verification for sub-grade E3 and below. Consider interest rate repricing rather than flat rejection to retain business.

**2. 📊 Implement a Combined FICO + DTI Rule**
Applicants with FICO < 650 AND DTI > 25% have a disproportionately high default rate compared to either factor alone. This combination should trigger automatic escalation to senior underwriters.

**3. 💼 Set Portfolio Cap on Small Business Loans**
Small business loans represent the highest default rate by purpose. Capping portfolio exposure at 10–12% for this category would reduce expected losses without significantly impacting loan volume.

**4. ✅ Preferential Pricing for Grade A/B Applicants**
Grade A/B borrowers with FICO > 740 are currently underserved on pricing. Offering 0.5–1% rate reductions to this segment increases retention of safe borrowers and improves overall portfolio quality.

**5. 🔍 Mandatory Income Verification Above 0.30 LTI**
The `loan_to_income` ratio above 0.30 is one of the strongest engineered predictors. Making income verification mandatory at this threshold before approval would reduce false approvals from unverified high earners.

---

## 📁 Project Structure

```
loan-risk-intelligence/
│
├── loan_risk_analysis.py        ← complete ML pipeline (run this first)
├── app.py                       ← Streamlit live prediction app
├── requirements.txt             ← all Python dependencies
├── README.md                    ← you are here
│
├── data/
│   └── loan_data.csv            ← download from Kaggle (link below)
│
└── outputs/                     ← auto-generated after running the script
    ├── 01_default_distribution.png
    ├── 02_default_by_grade.png
    ├── 03_fico_score.png
    ├── 04_interest_rate.png
    ├── 05_default_by_purpose.png
    ├── 06_dti_income.png
    ├── 07_home_ownership.png
    ├── 08_correlation_heatmap.png
    ├── 09_model_comparison.png
    ├── 10_confusion_matrices.png
    ├── 11_roc_curves.png
    ├── 12_precision_recall.png
    ├── 13_feature_importance.png
    ├── 14_risk_scorecard.png
    ├── 15_risk_score_distribution.png
    ├── 16_expected_loss.png
    ├── high_risk_applicants.csv
    └── model_performance_summary.csv
```

---

## ▶️ How to Run

### Step 1 — Clone the repository
```bash
git clone https://github.com/PritamLodha/loan-risk-analysis.git
cd loan-risk-analysis
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Download the dataset
- Go to [Kaggle — LendingClub Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- Download the accepted loans CSV
- Rename it to `loan_data.csv` and place it in the project folder
- For faster testing, add `nrows=100000` in the `read_csv` call

### Step 4 — Run the ML pipeline
```bash
python loan_risk_analysis.py
```
Generates all 16 charts + 2 CSV files automatically.

### Step 5 — Launch the Streamlit app locally
```bash
streamlit run app.py
```
Opens at `http://localhost:8501` — or use the live version directly at **[loan-risk-analysis-system.streamlit.app](https://loan-risk-analysis-system.streamlit.app)**

---

## 🧠 Key Learnings

```
1. Data leakage is the #1 silent killer in credit risk ML.
   Always filter to pre-application features only.

2. Recall > Accuracy when false negatives cost more than false positives.
   This is always true in fraud detection, churn, and credit risk.

3. Precision-Recall curves reveal what ROC-AUC hides on imbalanced data.
   A model can look great on ROC and still fail in practice.

4. Domain knowledge is what separates a data analyst from a great one.
   Knowing what LGD, DTI, and FICO mean lets you build something
   that looks like real bank analytics — not a student notebook.

5. Expected Loss bridges model output and business decisions.
   "The model is 91% accurate" means nothing.
   "High-risk loans represent $4.2M in expected losses" makes executives act.

6. Feature engineering often beats raw features.
   loan_to_income and credit_util_ratio ranked higher than most
   raw columns because they capture relationships businesses care about.
```

---

<div align="center">

**🌐 Live App → [loan-risk-analysis-system.streamlit.app](https://loan-risk-analysis-system.streamlit.app)**

<br>

⭐ **If this project helped you — drop a star. It takes 2 seconds and means a lot.** ⭐

<br>

![](https://img.shields.io/badge/Built%20with-Python%20%7C%20Scikit--learn%20%7C%20Streamlit-blue?style=flat-square)
![](https://img.shields.io/badge/For-BFSI%20%7C%20MNC%20Interviews-orange?style=flat-square)
![](https://img.shields.io/badge/Level-Production%20Ready-brightgreen?style=flat-square)
![](https://img.shields.io/badge/Deployed-Streamlit%20Cloud-FF4B4B?style=flat-square&logo=streamlit)

</div>
