import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# ---------------------------------------------------------
# 1. PAGE CONFIG & ENTERPRISE GLASSMORPHIC CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="ChurnGuard AI | Retention Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Clean dark gradient canvas & tighter layout */
    .stApp {
        background: radial-gradient(circle at top right, #111927 0%, #090d16 65%);
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    /* Top Hero Header Card */
    .hero-header {
        background: linear-gradient(120deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    /* Glassmorphic KPI Cards */
    .kpi-card {
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.45);
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0.25rem 0;
        color: #f8fafc;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #cbd5e1;
    }

    /* Dynamic Alert Banners */
    .alert-high {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.65), rgba(69, 10, 10, 0.85));
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-left: 6px solid #ef4444;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .alert-med {
        background: linear-gradient(135deg, rgba(120, 53, 15, 0.65), rgba(69, 26, 3, 0.85));
        border: 1px solid rgba(251, 191, 36, 0.45);
        border-left: 6px solid #f59e0b;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .alert-low {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.65), rgba(2, 44, 34, 0.85));
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-left: 6px solid #10b981;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }

    /* Factor Pills */
    .chip-risk {
        display: inline-block;
        padding: 0.35rem 0.8rem;
        margin: 0.25rem 0.25rem 0.25rem 0;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #fca5a5;
    }
    .chip-safe {
        display: inline-block;
        padding: 0.35rem 0.8rem;
        margin: 0.25rem 0.25rem 0.25rem 0;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6ee7b7;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.7);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. LOAD SAVED MODEL ARTIFACTS
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/churn_rf_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    feature_cols = joblib.load("models/feature_columns.joblib")
    return model, scaler, feature_cols

model, scaler, feature_cols = load_artifacts()

# Helper: Encode single customer dictionary -> scaled DataFrame -> probability
def build_feature_row(profile: dict) -> pd.DataFrame:
    row = {col: 0 for col in feature_cols}
    row["SeniorCitizen"] = 1 if profile["senior_citizen"] == "Yes" else 0
    row["tenure"] = profile["tenure"]
    row["MonthlyCharges"] = profile["monthly_charges"]
    row["TotalCharges"] = profile["total_charges"]
    row["PaperlessBilling_Yes"] = 1 if profile["paperless_billing"] == "Yes" else 0
    row["Partner_Yes"] = 1 if profile["partner"] == "Yes" else 0
    row["Dependents_Yes"] = 1 if profile["dependents"] == "Yes" else 0

    if profile["contract"] == "One year":
        row["Contract_One year"] = 1
    elif profile["contract"] == "Two year":
        row["Contract_Two year"] = 1

    if profile["internet_service"] == "Fiber optic":
        row["InternetService_Fiber optic"] = 1
    elif profile["internet_service"] == "No":
        row["InternetService_No"] = 1

    if profile["online_security"] == "Yes":
        row["OnlineSecurity_Yes"] = 1
    elif profile["online_security"] == "No internet service":
        row["OnlineSecurity_No internet service"] = 1

    if profile["tech_support"] == "Yes":
        row["TechSupport_Yes"] = 1
    elif profile["tech_support"] == "No internet service":
        row["TechSupport_No internet service"] = 1

    if profile["payment_method"] == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1
    elif profile["payment_method"] == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1
    elif profile["payment_method"] == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1

    df_row = pd.DataFrame([row])[feature_cols]
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df_row[num_cols] = scaler.transform(df_row[num_cols])
    return df_row

def predict_single(profile: dict) -> float:
    df_row = build_feature_row(profile)
    return float(model.predict_proba(df_row)[0][1])

# ---------------------------------------------------------
# 3. SIDEBAR: REACTIVE CUSTOMER SIMULATOR CONTROLS
# ---------------------------------------------------------
if "preset" not in st.session_state:
    st.session_state.preset = "high_risk"

def set_preset(mode: str):
    st.session_state.preset = mode

with st.sidebar:
    st.markdown("## 🎛️ Live Customer Simulator")
    st.caption("Every slider & selector updates predictions in real time.")

    c1, c2 = st.columns(2)
    with c1:
        st.button("🚨 High Risk", on_click=set_preset, args=("high_risk",), use_container_width=True)
    with c2:
        st.button("🛡️ Loyal User", on_click=set_preset, args=("loyal",), use_container_width=True)

    is_high = st.session_state.preset == "high_risk"
    st.divider()

    tenure = st.slider("Tenure (Months)", 0, 72, value=2 if is_high else 54)
    monthly_charges = st.slider("Monthly Bill ($)", 18.0, 120.0, value=92.0 if is_high else 54.0, step=0.5)
    total_charges = st.number_input(
        "Cumulative Total Charges ($)", min_value=0.0, max_value=9500.0,
        value=float(round(tenure * monthly_charges, 2)), step=25.0
    )

    contract = st.selectbox("Contract Term", ["Month-to-month", "One year", "Two year"], index=0 if is_high else 2)
    internet_service = st.selectbox("Internet Plan", ["Fiber optic", "DSL", "No"], index=0 if is_high else 1)
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        index=0 if is_high else 3
    )

    with st.expander("⚙️ Value-Added Services & Demographics", expanded=False):
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=0 if is_high else 1)
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=0 if is_high else 1)
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if is_high else 1)
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"], index=0)
        partner = st.selectbox("Partner", ["No", "Yes"], index=0 if is_high else 1)
        dependents = st.selectbox("Dependents", ["No", "Yes"], index=0 if is_high else 1)

    st.divider()
    decision_threshold = st.slider(
        "Alert Threshold (%)", min_value=20, max_value=80, value=50, step=5,
        help="Lower threshold catches more churners (higher Recall); higher threshold reduces false alarms."
    ) / 100.0

# Build current profile dictionary
profile = {
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "contract": contract,
    "internet_service": internet_service,
    "payment_method": payment_method,
    "online_security": online_security,
    "tech_support": tech_support,
    "paperless_billing": paperless_billing,
    "senior_citizen": senior_citizen,
    "partner": partner,
    "dependents": dependents
}

churn_prob = predict_single(profile)
annual_ltv = monthly_charges * 12
expected_loss = annual_ltv * churn_prob
incentive_cost = 240.0  # $20/mo * 12 months
net_roi = ((annual_ltv - incentive_cost) / incentive_cost) if churn_prob >= decision_threshold else 0.0

# ---------------------------------------------------------
# 4. HERO HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">Random Forest Classifier • Tuned Recall: 83%</div>
    <h1 style="margin:0; font-size:2.05rem; font-weight:800; color:#f8fafc;">
        📡 ChurnGuard AI — Customer Retention Command Center
    </h1>
    <p style="margin:0.35rem 0 0 0; color:#94a3b8; font-size:0.98rem;">
        Real-time subscriber churn scoring, interactive retention simulation, and batch portfolio risk analysis.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. MULTI-TAB WORKSPACE
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🎯 Live Subscriber Intelligence",
    "📂 Batch Portfolio Scoring (CSV)",
    "📈 Model & Business ROI Lab"
])

# =========================================================
# TAB 1: LIVE SUBSCRIBER INTELLIGENCE
# =========================================================
with tab1:
    # Dynamic Status Banner
    if churn_prob >= decision_threshold and churn_prob >= 0.65:
        st.markdown(f"""
        <div class="alert-high">
            <h3 style="margin:0; color:#fecaca;">🚨 CRITICAL CHURN RISK ({churn_prob*100:.1f}%) — Immediate Action Required</h3>
            <p style="margin:0.35rem 0 0 0; color:#fee2e2;">
                Exceeds your {decision_threshold*100:.0f}% alert threshold. Recommend offering a <b>$20/mo retention credit</b> bundled with a <b>1-Year Contract upgrade</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)
    elif churn_prob >= decision_threshold:
        st.markdown(f"""
        <div class="alert-med">
            <h3 style="margin:0; color:#fde68a;">⚠️ ELEVATED CHURN RISK ({churn_prob*100:.1f}%) — Proactive Outreach</h3>
            <p style="margin:0.35rem 0 0 0; color:#fef3c7;">
                Customer exceeds your {decision_threshold*100:.0f}% threshold. Recommend offering free <b>Tech Support / Online Security</b> trial or Auto-Pay discount.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="alert-low">
            <h3 style="margin:0; color:#a7f3d0;">✅ LOW CHURN RISK ({churn_prob*100:.1f}%) — Healthy Account</h3>
            <p style="margin:0.35rem 0 0 0; color:#d1fae5;">
                Below your {decision_threshold*100:.0f}% alert threshold. Do not spend retention budget—maintain standard service quality.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # 4 Glassmorphic KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    delta_vs_avg = (churn_prob - 0.265) * 100
    delta_color = "#f87171" if delta_vs_avg > 0 else "#34d399"

    with k1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Churn Probability</div>
            <div class="kpi-value">{churn_prob*100:.1f}%</div>
            <div class="kpi-sub" style="color:{delta_color};">{delta_vs_avg:+.1f}% vs. company baseline (26.5%)</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Annual Customer Value</div>
            <div class="kpi-value">${annual_ltv:,.0f}</div>
            <div class="kpi-sub">${monthly_charges:.2f}/mo × 12 months</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Expected Revenue at Risk</div>
            <div class="kpi-value">${expected_loss:,.0f}</div>
            <div class="kpi-sub">Probability-weighted annual exposure</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        roi_text = f"{net_roi:.1f}x ROI" if churn_prob >= decision_threshold else "No Spend Needed"
        roi_sub = "Save $600+ with $20/mo offer" if churn_prob >= decision_threshold else "Margin preserved"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Retention Action ROI</div>
            <div class="kpi-value">{roi_text}</div>
            <div class="kpi-sub">{roi_sub}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: Plotly Radial Speedometer + Risk Factor Chips
    col_gauge, col_drivers = st.columns([1, 1.25])

    with col_gauge:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=churn_prob * 100,
            number={"suffix": "%", "font": {"size": 42, "color": "#f8fafc"}},
            delta={"reference": decision_threshold * 100, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#10b981"}},
            title={"text": "Live Churn Risk Meter", "font": {"size": 18, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": "#ef4444" if churn_prob >= decision_threshold else "#10b981"},
                "bgcolor": "rgba(15, 23, 42, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [40, 65], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.18)"}
                ],
                "threshold": {
                    "line": {"color": "#38bdf8", "width": 4},
                    "thickness": 0.8,
                    "value": decision_threshold * 100
                }
            }
        ))
        fig_gauge.update_layout(
            height=310,
            margin=dict(l=25, r=25, t=55, b=15),
            paper_bgcolor="rgba(30, 41, 59, 0.45)",
            font={"color": "#f8fafc"}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_drivers:
        st.subheader("🔍 Personalized Risk & Loyalty Signals")
        risks, safes = [], []

        if contract == "Month-to-month":
            risks.append("Month-to-Month Contract (Zero Lock-in)")
        else:
            safes.append(f"{contract} Commitment")

        if tenure <= 12:
            risks.append(f"New Subscriber ({tenure} mos tenure)")
        elif tenure >= 24:
            safes.append(f"Established Tenure ({tenure} mos)")

        if internet_service == "Fiber optic":
            risks.append("Fiber Optic Plan (High Price Sensitivity)")
        elif internet_service == "No":
            safes.append("Voice-Only Plan (Low Churn Segment)")

        if payment_method == "Electronic check":
            risks.append("Electronic Check (Manual Billing Friction)")
        elif "automatic" in payment_method:
            safes.append("Automated Payment Enrolled")

        if online_security == "No" and internet_service != "No":
            risks.append("Missing Online Security")
        elif online_security == "Yes":
            safes.append("Online Security Active")

        if tech_support == "No" and internet_service != "No":
            risks.append("Missing Tech Support")
        elif tech_support == "Yes":
            safes.append("Tech Support Active")

        if risks:
            st.markdown("**⚠️ Risk Amplifiers:**")
            st.markdown("".join([f'<span class="chip-risk">▲ {r}</span>' for r in risks]), unsafe_allow_html=True)
        if safes:
            st.markdown("**🛡️ Retention Anchors:**")
            st.markdown("".join([f'<span class="chip-safe">▼ {s}</span>' for s in safes]), unsafe_allow_html=True)

        # Interactive What-If Bar Chart
        sim_1yr = {**profile, "contract": "One year"}
        sim_2yr = {**profile, "contract": "Two year"}
        sim_bundle = {**profile, "online_security": "Yes", "tech_support": "Yes"}
        sim_full = {**profile, "contract": "One year", "online_security": "Yes", "tech_support": "Yes", "payment_method": "Credit card (automatic)"}

        scenarios = ["Current", "1-Yr Contract", "Security+Support", "Full Retention Pkg", "2-Yr Contract"]
        probs = [
            churn_prob * 100,
            predict_single(sim_1yr) * 100,
            predict_single(sim_bundle) * 100,
            predict_single(sim_full) * 100,
            predict_single(sim_2yr) * 100
        ]
        bar_colors = ["#ef4444" if p >= decision_threshold * 100 else "#10b981" for p in probs]

        fig_sim = go.Figure(go.Bar(
            x=scenarios,
            y=probs,
            marker_color=bar_colors,
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside"
        ))
        fig_sim.add_hline(y=decision_threshold * 100, line_dash="dash", line_color="#38bdf8", annotation_text="Threshold")
        fig_sim.update_layout(
            title="🧪 What-If Retention Intervention Simulator",
            yaxis=dict(range=[0, 105], title="Churn Risk (%)", gridcolor="rgba(148,163,184,0.12)"),
            xaxis=dict(title=""),
            height=270,
            margin=dict(l=20, r=20, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0")
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    # Row 3: Lifecycle Curve (How Churn Risk Evolves Across Months 0 -> 72)
    st.subheader("📉 Subscriber Lifecycle Risk Trajectory (Month 0 to Month 72)")
    tenure_points = list(range(0, 73, 4))
    curve_probs = []
    for t in tenure_points:
        temp_p = {**profile, "tenure": t, "total_charges": float(t * monthly_charges)}
        curve_probs.append(predict_single(temp_p) * 100)

    fig_curve = go.Figure()
    fig_curve.add_trace(go.Scatter(
        x=tenure_points, y=curve_probs, mode="lines+markers",
        name="Predicted Risk Trajectory",
        line=dict(color="#38bdf8", width=3),
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.12)"
    ))
    fig_curve.add_trace(go.Scatter(
        x=[tenure], y=[churn_prob * 100], mode="markers",
        name="Current Customer Position",
        marker=dict(color="#ef4444", size=14, line=dict(color="#ffffff", width=2))
    ))
    fig_curve.add_hline(y=decision_threshold * 100, line_dash="dot", line_color="#f59e0b")
    fig_curve.update_layout(
        xaxis=dict(title="Customer Tenure (Months)", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="Churn Probability (%)", range=[0, 100], gridcolor="rgba(148,163,184,0.12)"),
        height=280,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="rgba(30, 41, 59, 0.35)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_curve, use_container_width=True)

# =========================================================
# TAB 2: BATCH PORTFOLIO SCORING (CSV UPLOAD)
# =========================================================
with tab2:
    st.subheader("📂 Bulk Customer Churn Scoring & Prioritized Retention List")
    st.write("Upload a customer CSV file (such as `WA_Fn-UseC_-Telco-Customer-Churn.csv`) to score hundreds or thousands of accounts at once.")

    uploaded_file = st.file_uploader("Upload Telco Customer CSV", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        proc_df = raw_df.copy()

        # Preserve customerID if present
        customer_ids = proc_df["customerID"] if "customerID" in proc_df.columns else pd.Series(range(1, len(proc_df) + 1), name="Customer_Index")

        for col_to_drop in ["customerID", "Churn"]:
            if col_to_drop in proc_df.columns:
                proc_df = proc_df.drop(columns=[col_to_drop])

        proc_df["TotalCharges"] = pd.to_numeric(proc_df["TotalCharges"], errors="coerce").fillna(0)
        encoded_batch = pd.get_dummies(proc_df, drop_first=True, dtype=int)

        # Align columns identically to training schema
        for col in feature_cols:
            if col not in encoded_batch.columns:
                encoded_batch[col] = 0
        encoded_batch = encoded_batch[feature_cols]

        num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        encoded_batch[num_cols] = scaler.transform(encoded_batch[num_cols])

        batch_probs = model.predict_proba(encoded_batch)[:, 1]
        results_df = raw_df.copy()
        results_df["Churn_Probability_%"] = np.round(batch_probs * 100, 1)
        results_df["Risk_Tier"] = np.where(batch_probs >= 0.65, "🚨 Critical",
                                  np.where(batch_probs >= decision_threshold, "⚠️ Watch", "✅ Low"))
        results_df["Annual_Revenue_At_Risk_$"] = np.round(results_df["MonthlyCharges"] * 12 * batch_probs, 2)

        # Batch Summary KPIs
        high_risk_count = int((batch_probs >= decision_threshold).sum())
        total_at_risk_rev = results_df.loc[batch_probs >= decision_threshold, "Annual_Revenue_At_Risk_$"].sum()

        b1, b2, b3 = st.columns(3)
        b1.metric("Total Accounts Scored", f"{len(results_df):,}")
        b2.metric("Flagged High-Risk Accounts", f"{high_risk_count:,}", delta=f"{high_risk_count/len(results_df)*100:.1f}% of base", delta_color="inverse")
        b3.metric("Total Revenue Exposed", f"${total_at_risk_rev:,.0f}/yr")

        # Sort highest risk first
        prioritized_df = results_df.sort_values(by="Churn_Probability_%", ascending=False)
        st.dataframe(prioritized_df.head(50), use_container_width=True)

        csv_bytes = prioritized_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Full Prioritized Retention List (.CSV)",
            data=csv_bytes,
            file_name="prioritized_retention_targets.csv",
            mime="text/csv",
            type="primary"
        )
    else:
        st.info("💡 Tip: Drag and drop `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` above to test bulk scoring across all 7,043 customers!")

# =========================================================
# TAB 3: MODEL GOVERNANCE & THRESHOLD LAB
# =========================================================
with tab3:
    st.subheader("📈 Global Feature Importance & Threshold Economics")
    g1, g2 = st.columns([1.15, 1])

    with g1:
        imp_series = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(10)
        fig_imp = px.bar(
            x=imp_series.values,
            y=imp_series.index,
            orientation="h",
            title="Top 10 Predictive Features (Random Forest Gini Importance)",
            labels={"x": "Relative Importance", "y": ""},
            color=imp_series.values,
            color_continuous_scale="Blues"
        )
        fig_imp.update_layout(
            height=380,
            coloraxis_showscale=False,
            paper_bgcolor="rgba(30, 41, 59, 0.35)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0")
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with g2:
        st.markdown("### 💰 Business Cost Optimization Logic")
        st.write("""
        In telecom retention, errors carry **asymmetric financial consequences**:
        - **False Negative (Missed Churner):** ~$600 lost annual revenue.
        - **False Positive (Unnecessary Offer):** ~$20 retention discount cost.
        """)
        st.markdown(f"""
        **Current Active Threshold (`{decision_threshold*100:.0f}%`):**
        - Lowering the threshold in the sidebar (`35%–45%`) maximizes **Recall**, ensuring almost no churning subscriber slips through unnoticed.
        - Raising the threshold (`60%–75%`) maximizes **Precision**, focusing retention budget strictly on the highest-risk accounts.
        """)
        st.success("Model Artifact: `models/churn_rf_model.joblib` • 200 Trees • `max_depth=5` • `class_weight='balanced'`")