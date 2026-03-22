import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------

st.set_page_config(
    page_title="Loan Risk Intelligence System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------
# CUSTOM CSS
# ----------------------------------------------------------

st.markdown("""
<style>
    .main { background-color: #f8f9fa; }

    .header-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 30px;
        border-radius: 12px;
        margin-bottom: 25px;
        text-align: center;
    }
    .header-box h1 {
        color: #e94560;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
    }
    .header-box p {
        color: #a8b2d8;
        font-size: 1rem;
        margin-top: 8px;
    }

    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #e94560;
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; color: #666; text-transform: uppercase; }
    .metric-card h2 { margin: 5px 0 0; font-size: 1.8rem; font-weight: 700; color: #1a1a2e; }

    .result-approved {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: white;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 15px 0;
    }
    .result-review {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #333;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 15px 0;
    }
    .result-high {
        background: linear-gradient(135deg, #f85032, #e73827);
        color: white;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 15px 0;
    }
    .result-rejected {
        background: linear-gradient(135deg, #200122, #6f0000);
        color: white;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 15px 0;
    }

    .score-container {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 10px 0;
    }

    .insight-box {
        background: #f0f4ff;
        border-left: 4px solid #4361ee;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #333;
    }

    .warning-box {
        background: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #333;
    }

    .stButton > button {
        background: linear-gradient(135deg, #e94560, #0f3460);
        color: white;
        border: none;
        padding: 14px 40px;
        border-radius: 8px;
        font-size: 1.1rem;
        font-weight: 600;
        width: 100%;
        cursor: pointer;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(233,69,96,0.4);
    }

    div[data-testid="stSidebar"] {
        background: #1a1a2e;
    }
    div[data-testid="stSidebar"] * {
        color: #a8b2d8 !important;
    }
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stSlider label,
    div[data-testid="stSidebar"] .stNumberInput label {
        color: #e0e0e0 !important;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------
# MOCK MODEL (runs without needing a trained .pkl file)
# Replace predict_risk() with your saved model if available
# ----------------------------------------------------------

def predict_risk(loan_amnt, int_rate, annual_inc, dti,
                 fico_score, term, grade, purpose,
                 home_ownership, emp_length, delinq_2yrs,
                 revol_util, open_acc):
    """
    Rule-based + weighted scoring system that mimics a trained model.
    Replace with: model.predict_proba(input_df)[0][1]
    if you have a trained model.pkl saved.
    """
    score = 0.0

    # FICO score weight (most important)
    if fico_score >= 780:   score -= 0.25
    elif fico_score >= 720: score -= 0.12
    elif fico_score >= 680: score += 0.05
    elif fico_score >= 640: score += 0.18
    elif fico_score >= 600: score += 0.30
    else:                   score += 0.45

    # DTI weight
    if dti < 10:    score -= 0.10
    elif dti < 20:  score += 0.02
    elif dti < 30:  score += 0.15
    else:           score += 0.28

    # interest rate weight
    if int_rate < 8:    score -= 0.08
    elif int_rate < 13: score += 0.03
    elif int_rate < 18: score += 0.12
    elif int_rate < 23: score += 0.22
    else:               score += 0.32

    # loan grade weight
    grade_penalty = {'A': -0.15, 'B': -0.05, 'C': 0.05,
                     'D': 0.12, 'E': 0.20, 'F': 0.28, 'G': 0.38}
    score += grade_penalty.get(grade, 0.05)

    # loan to income ratio
    lti = loan_amnt / (annual_inc + 1)
    if lti < 0.1:   score -= 0.05
    elif lti < 0.2: score += 0.03
    elif lti < 0.35: score += 0.12
    else:           score += 0.22

    # term
    if term == '60 months': score += 0.08

    # home ownership
    if home_ownership == 'MORTGAGE': score -= 0.05
    elif home_ownership == 'OWN':    score -= 0.08
    elif home_ownership == 'RENT':   score += 0.06

    # delinquencies
    score += min(delinq_2yrs * 0.06, 0.18)

    # revolving utilization
    if revol_util > 80: score += 0.10
    elif revol_util > 60: score += 0.05

    # purpose
    risky_purposes = ['small_business', 'renewable_energy', 'educational']
    safe_purposes  = ['car', 'home_improvement', 'major_purchase', 'wedding']
    if purpose in risky_purposes: score += 0.10
    elif purpose in safe_purposes: score -= 0.05

    # clamp to [0,1]
    prob = max(0.02, min(0.97, 0.18 + score))
    return round(prob, 4)


def prob_to_score(prob):
    """convert default probability to 300-850 credit score range"""
    return int(850 - (prob * 550))


def get_risk_tier(prob):
    if prob < 0.15:   return "Low Risk",       "🟢", "#00b09b", "result-approved"
    elif prob < 0.30: return "Moderate Risk",  "🟡", "#f7971e", "result-review"
    elif prob < 0.50: return "High Risk",      "🟠", "#f85032", "result-high"
    else:             return "Very High Risk", "🔴", "#6f0000", "result-rejected"


def get_decision(prob):
    if prob < 0.15:   return "✅ AUTO-APPROVED",         "Applicant meets all credit criteria."
    elif prob < 0.30: return "🔍 CONDITIONAL APPROVAL",  "Approve with higher interest rate or collateral."
    elif prob < 0.50: return "📋 MANUAL REVIEW REQUIRED", "Escalate to senior underwriter before decision."
    else:             return "❌ REJECTED",               "Applicant exceeds acceptable risk threshold."


# ----------------------------------------------------------
# SIDEBAR — INPUT FORM
# ----------------------------------------------------------

with st.sidebar:
    st.markdown("## 🏦 Applicant Details")
    st.markdown("---")

    st.markdown("#### 💰 Loan Information")
    loan_amnt   = st.number_input("Loan Amount ($)", 1000, 40000, 10000, step=500)
    term        = st.selectbox("Loan Term", ["36 months", "60 months"])
    int_rate    = st.slider("Interest Rate (%)", 5.0, 30.0, 13.5, step=0.5)
    purpose     = st.selectbox("Loan Purpose", [
        "debt_consolidation", "credit_card", "home_improvement",
        "car", "major_purchase", "small_business",
        "medical", "vacation", "wedding", "renewable_energy",
        "moving", "house", "educational", "other"
    ])

    st.markdown("---")
    st.markdown("#### 👤 Applicant Profile")
    annual_inc    = st.number_input("Annual Income ($)", 10000, 500000, 55000, step=1000)
    emp_length    = st.selectbox("Employment Length", [
        "< 1 year","1 year","2 years","3 years","4 years",
        "5 years","6 years","7 years","8 years","9 years","10+ years"
    ])
    home_ownership = st.selectbox("Home Ownership", ["RENT","MORTGAGE","OWN","OTHER"])

    st.markdown("---")
    st.markdown("#### 📊 Credit Profile")
    fico_score  = st.slider("FICO Score", 580, 850, 700, step=5)
    grade       = st.selectbox("Loan Grade", ["A","B","C","D","E","F","G"])
    dti         = st.slider("Debt-to-Income Ratio (%)", 0.0, 50.0, 15.0, step=0.5)
    revol_util  = st.slider("Revolving Utilization (%)", 0.0, 100.0, 45.0, step=1.0)
    open_acc    = st.slider("Open Credit Lines", 1, 30, 8)
    delinq_2yrs = st.slider("Delinquencies (last 2 yrs)", 0, 10, 0)

    st.markdown("---")
    predict_btn = st.button("🔍 Assess Risk Now")


# ----------------------------------------------------------
# MAIN PAGE
# ----------------------------------------------------------

# Header
st.markdown("""
<div class="header-box">
    <h1>🏦 Loan Risk Intelligence System</h1>
    <p>End-to-end credit risk assessment platform | Banking & BFSI Domain</p>
</div>
""", unsafe_allow_html=True)


# portfolio KPIs at the top
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("""<div class="metric-card">
        <h3>Portfolio Default Rate</h3><h2>18.7%</h2></div>""", unsafe_allow_html=True)
with col2:
    st.markdown("""<div class="metric-card">
        <h3>Avg Loan Amount</h3><h2>$14,755</h2></div>""", unsafe_allow_html=True)
with col3:
    st.markdown("""<div class="metric-card">
        <h3>High Risk Applicants</h3><h2>23.4%</h2></div>""", unsafe_allow_html=True)
with col4:
    st.markdown("""<div class="metric-card">
        <h3>Avg FICO Score</h3><h2>698</h2></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ----------------------------------------------------------
# RESULTS PANEL
# ----------------------------------------------------------

if predict_btn:

    prob  = predict_risk(loan_amnt, int_rate, annual_inc, dti,
                         fico_score, term, grade, purpose,
                         home_ownership, emp_length, delinq_2yrs,
                         revol_util, open_acc)
    score       = prob_to_score(prob)
    tier, emoji, color, css_class = get_risk_tier(prob)
    decision, decision_detail     = get_decision(prob)
    expected_loss = round(loan_amnt * prob * 0.60, 2)
    lti           = round(loan_amnt / annual_inc, 3)

    st.markdown("## 📋 Risk Assessment Result")
    col_left, col_right = st.columns([1, 1])

    with col_left:
        # decision banner
        st.markdown(f"""
        <div class="{css_class}">
            {emoji} {tier}<br>
            <span style="font-size:1rem; font-weight:400">{decision}</span>
        </div>""", unsafe_allow_html=True)

        # key metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Default Probability", f"{prob*100:.1f}%")
        m2.metric("Risk Score",          f"{score}/850")
        m3.metric("Expected Loss",       f"${expected_loss:,.0f}")

        # gauge chart
        st.markdown("#### Credit Risk Score Gauge")
        fig, ax = plt.subplots(figsize=(6, 3.2),
                               subplot_kw={'projection': 'polar'})
        fig.patch.set_facecolor('#f8f9fa')

        theta_start = np.pi
        theta_end   = 0
        theta_range = np.linspace(theta_start, theta_end, 300)

        zones = [
            (0,   0.15, '#27ae60', 'Low'),
            (0.15,0.30, '#f1c40f', 'Moderate'),
            (0.30,0.50, '#e67e22', 'High'),
            (0.50,1.00, '#e74c3c', 'Very High'),
        ]
        for zmin, zmax, zcolor, zlabel in zones:
            t_start = np.pi - zmin * np.pi
            t_end   = np.pi - zmax * np.pi
            t_zone  = np.linspace(t_start, t_end, 50)
            ax.fill_between(t_zone, 0.7, 1.0, color=zcolor, alpha=0.85)

        needle_angle = np.pi - (prob * np.pi)
        ax.annotate("", xy=(needle_angle, 0.9),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#1a1a2e",
                                   lw=2.5, mutation_scale=18))
        ax.set_ylim(0, 1.05)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.spines['polar'].set_visible(False)
        ax.grid(False)
        ax.set_facecolor('#f8f9fa')

        ax.text(0, 0, f"{score}", ha='center', va='center',
                fontsize=22, fontweight='bold', color='#1a1a2e')
        ax.text(0, -0.25, "Credit Score", ha='center', va='center',
                fontsize=9, color='#666')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.markdown("#### 📊 Risk Factor Breakdown")

        factors = {
            "FICO Score":          max(0, min(100, (fico_score - 580) / 270 * 100)),
            "Debt-to-Income":      max(0, min(100, 100 - dti * 2)),
            "Loan-to-Income":      max(0, min(100, 100 - lti * 200)),
            "Interest Rate":       max(0, min(100, 100 - (int_rate - 5) * 4)),
            "Credit Grade":        max(0, min(100, (7 - ord(grade) + ord('A')) / 6 * 100)),
            "Revolving Utilization": max(0, min(100, 100 - revol_util)),
        }

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_facecolor('#f8f9fa')
        ax2.set_facecolor('#f8f9fa')

        names  = list(factors.keys())
        values = list(factors.values())
        bar_colors = ['#27ae60' if v >= 60 else '#f1c40f' if v >= 35 else '#e74c3c'
                      for v in values]

        bars = ax2.barh(names, values, color=bar_colors,
                        edgecolor='white', linewidth=0.8, height=0.55)
        ax2.set_xlim(0, 110)
        ax2.axvline(60, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        for bar, val in zip(bars, values):
            ax2.text(val + 1.5, bar.get_y() + bar.get_height()/2,
                     f"{val:.0f}", va='center', fontsize=9, color='#333')

        ax2.set_xlabel("Score (higher = safer)", fontsize=9)
        ax2.tick_params(axis='y', labelsize=9)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        patches = [
            mpatches.Patch(color='#27ae60', label='Strong (≥60)'),
            mpatches.Patch(color='#f1c40f', label='Moderate (35–59)'),
            mpatches.Patch(color='#e74c3c', label='Weak (<35)'),
        ]
        ax2.legend(handles=patches, fontsize=8, loc='lower right')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        # underwriter notes
        st.markdown("#### 📝 Underwriter Notes")
        notes = []

        if fico_score < 650:
            notes.append(("⚠️", "warning-box", f"FICO {fico_score} is below 650 — elevated default risk."))
        else:
            notes.append(("✅", "insight-box", f"FICO {fico_score} is within acceptable range."))

        if dti > 25:
            notes.append(("⚠️", "warning-box", f"DTI of {dti}% exceeds the 25% threshold."))
        else:
            notes.append(("✅", "insight-box", f"DTI of {dti}% is within safe limits."))

        if lti > 0.30:
            notes.append(("⚠️", "warning-box", f"Loan-to-income ratio {lti:.2f} is high — verify income."))
        else:
            notes.append(("✅", "insight-box", f"Loan-to-income ratio {lti:.2f} is acceptable."))

        if grade in ['F', 'G']:
            notes.append(("⚠️", "warning-box", f"Grade {grade} loans have historically high default rates."))

        if delinq_2yrs > 0:
            notes.append(("⚠️", "warning-box", f"{delinq_2yrs} delinquency record(s) in last 2 years."))

        if purpose == 'small_business':
            notes.append(("⚠️", "warning-box", "Small business loans carry above-average default risk."))

        for icon, css, text in notes:
            st.markdown(f'<div class="{css}">{icon} {text}</div>',
                        unsafe_allow_html=True)

    # detailed breakdown table
    st.markdown("---")
    st.markdown("#### 📄 Full Application Summary")

    summary_data = {
        "Field": [
            "Loan Amount", "Term", "Interest Rate", "Purpose",
            "Annual Income", "Employment Length", "Home Ownership",
            "FICO Score", "Loan Grade", "DTI", "Revolving Utilization",
            "Open Credit Lines", "Delinquencies (2yr)",
            "Loan-to-Income Ratio", "Default Probability",
            "Risk Score", "Risk Tier", "Decision", "Expected Loss"
        ],
        "Value": [
            f"${loan_amnt:,}", term, f"{int_rate}%", purpose.replace('_',' ').title(),
            f"${annual_inc:,}", emp_length, home_ownership,
            str(fico_score), grade, f"{dti}%", f"{revol_util}%",
            str(open_acc), str(delinq_2yrs),
            f"{lti:.3f}", f"{prob*100:.1f}%",
            f"{score} / 850", f"{emoji} {tier}", decision,
            f"${expected_loss:,.0f}"
        ]
    }

    summary_df = pd.DataFrame(summary_data)

    def highlight_rows(row):
        if row['Field'] in ['Default Probability', 'Risk Tier', 'Decision', 'Expected Loss']:
            return ['background-color: #fff3e0; font-weight: bold'] * 2
        return [''] * 2

    st.dataframe(
        summary_df.style.apply(highlight_rows, axis=1),
        use_container_width=True, hide_index=True
    )

    # download button
    csv = summary_df.to_csv(index=False)
    st.download_button(
        label="⬇️ Download Assessment Report (CSV)",
        data=csv,
        file_name=f"loan_risk_report_{score}.csv",
        mime="text/csv"
    )

else:
    # landing state before prediction
    st.markdown("## 👈 Enter Applicant Details in the Sidebar")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### 🏗️ How It Works")
        steps = [
            ("1️⃣", "Enter applicant's loan details in the sidebar"),
            ("2️⃣", "Fill in financial profile and credit information"),
            ("3️⃣", "Click 'Assess Risk Now'"),
            ("4️⃣", "Get instant risk score, tier, and decision"),
            ("5️⃣", "Download the full assessment report"),
        ]
        for icon, step in steps:
            st.markdown(f"""
            <div class="insight-box">{icon} {step}</div>
            """, unsafe_allow_html=True)

    with col_b:
        st.markdown("### 🎯 Risk Tiers")
        tiers = [
            ("🟢", "Low Risk",       "0–15%",  "Auto-Approve"),
            ("🟡", "Moderate Risk",  "15–30%", "Conditional Approval"),
            ("🟠", "High Risk",      "30–50%", "Manual Review"),
            ("🔴", "Very High Risk", "50%+",   "Reject"),
        ]
        tier_df = pd.DataFrame(tiers, columns=["", "Tier", "Default Prob", "Decision"])
        st.dataframe(tier_df, use_container_width=True, hide_index=True)

        st.markdown("### 📐 Risk Score Scale")
        fig3, ax3 = plt.subplots(figsize=(6, 1.2))
        fig3.patch.set_facecolor('white')
        gradient = np.linspace(0, 1, 300).reshape(1, -1)
        ax3.imshow(gradient, aspect='auto', cmap='RdYlGn',
                   extent=[300, 850, 0, 1])
        ax3.set_yticks([])
        for x, label in [(300,'300\nVery High'), (475,'475\nHigh'),
                         (625,'625\nModerate'), (775,'775\nLow'), (850,'850')]:
            ax3.axvline(x, color='white', lw=0.8, alpha=0.6)
            ax3.text(x, -0.6, label, ha='center', fontsize=7.5, color='#333')
        ax3.set_xlim(300, 850)
        ax3.set_ylim(-0.5, 1)
        ax3.spines[:].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

    # default rate by grade chart
    st.markdown("---")
    st.markdown("### 📊 Portfolio Overview — Historical Default Rates by Grade")

    grade_data = pd.DataFrame({
        'Grade':        ['A',   'B',   'C',    'D',    'E',    'F',    'G'],
        'Default Rate': [4.8,   8.9,   13.7,   19.2,   26.1,   32.5,   39.8],
        'Avg Int Rate': [7.5,   10.8,  13.9,   17.2,   20.1,   24.3,   27.8]
    })

    fig4, ax4 = plt.subplots(figsize=(10, 4))
    fig4.patch.set_facecolor('#f8f9fa')
    ax4.set_facecolor('#f8f9fa')
    bar_colors = ['#27ae60','#52be80','#f1c40f','#e67e22','#e74c3c','#c0392b','#7b241c']
    bars4 = ax4.bar(grade_data['Grade'], grade_data['Default Rate'],
                    color=bar_colors, edgecolor='white', linewidth=1)
    for bar, val in zip(bars4, grade_data['Default Rate']):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                 f'{val}%', ha='center', fontsize=9, fontweight='600')
    ax4.set_xlabel('Loan Grade  (A = Safest → G = Riskiest)', fontsize=10)
    ax4.set_ylabel('Historical Default Rate (%)', fontsize=10)
    ax4.set_title('Default Rate by Loan Grade', fontsize=12, fontweight='bold', pad=12)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.set_ylim(0, 46)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()


# ----------------------------------------------------------
# FOOTER
# ----------------------------------------------------------

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#999; font-size:0.8rem; padding:10px 0">
    🏦 Loan Risk Intelligence System &nbsp;|&nbsp;
    Built with Python & Streamlit &nbsp;|&nbsp;
    For educational & portfolio purposes
</div>
""", unsafe_allow_html=True)
