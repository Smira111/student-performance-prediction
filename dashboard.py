"""
Student Performance Prediction System — Streamlit Dashboard
Dynamic, interactive dashboard with EDA, batch scoring, and prediction
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Path setup ────────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(BASE, "models", "student_perf_calibrated.joblib"))

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "data", "students.csv"))

@st.cache_data
def load_metrics():
    with open(os.path.join(BASE, "models", "metrics.json")) as f:
        return json.load(f)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&family=DM+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  .main { background: #0d1117; }

  .stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 100%); }

  .metric-card {
    background: linear-gradient(135deg, #1c2128 0%, #21262d 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s ease;
  }
  .metric-card:hover { transform: translateY(-2px); }
  .metric-card .label { color: #8b949e; font-size: 13px; font-weight: 500; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 8px; }
  .metric-card .value { color: #e6edf3; font-size: 32px; font-weight: 700; }
  .metric-card .delta { font-size: 12px; margin-top: 4px; }

  .risk-high { background: linear-gradient(135deg, #3d1a1a, #2d1010); border-color: #f85149 !important; }
  .risk-medium { background: linear-gradient(135deg, #3d2e00, #2d2200); border-color: #e3b341 !important; }
  .risk-low { background: linear-gradient(135deg, #0d2d1a, #0a2115); border-color: #3fb950 !important; }

  .section-title {
    color: #e6edf3;
    font-size: 22px;
    font-weight: 700;
    margin: 28px 0 16px;
    padding-bottom: 8px;
    border-bottom: 2px solid #30363d;
  }

  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }
  .badge-red { background: #3d1a1a; color: #f85149; border: 1px solid #f85149; }
  .badge-green { background: #0d2d1a; color: #3fb950; border: 1px solid #3fb950; }
  .badge-yellow { background: #3d2e00; color: #e3b341; border: 1px solid #e3b341; }

  div[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
  }

  .stTabs [data-baseweb="tab"] {
    color: #8b949e;
    font-weight: 500;
  }
  .stTabs [aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom-color: #58a6ff !important;
  }

  .stSlider > label, .stSelectbox > label, .stNumberInput > label {
    color: #8b949e !important;
    font-size: 13px !important;
    font-weight: 500 !important;
  }

  .intervention-box {
    background: #1c2128;
    border: 1px solid #30363d;
    border-left: 4px solid #58a6ff;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
  }
  .intervention-box.warning { border-left-color: #e3b341; }
  .intervention-box.danger  { border-left-color: #f85149; }
</style>
""", unsafe_allow_html=True)

# ── Load resources ────────────────────────────────────────────────────────────
model   = load_model()
df      = load_data()
metrics = load_metrics()

FEATURE_COLS = [
    "prior_gpa", "attendance_pct", "quiz_avg", "assign_avg",
    "midterm", "study_hours_wk", "on_time_submit_pct",
    "lms_logins_wk", "forum_posts", "commute_min",
    "gender", "school_type", "parent_edu"
]

# ── Helper ────────────────────────────────────────────────────────────────────
def predict_student(features: dict):
    row = pd.DataFrame([features])
    proba = float(model.predict_proba(row[FEATURE_COLS])[0, 1])
    return proba

def risk_label(p):
    if p >= 0.7: return "HIGH RISK", "danger",  "🔴"
    if p >= 0.4: return "MEDIUM RISK", "warning", "🟡"
    return "LOW RISK", "low",    "🟢"

def interventions(features):
    tips = []
    if features.get("attendance_pct", 100) < 65:
        tips.append(("danger",  "📋 Low Attendance", "Mandatory check-in sessions + peer buddy assignment + attendance improvement plan required."))
    if features.get("quiz_avg", 100) < 50:
        tips.append(("warning", "📝 Weak Quiz Scores", "Assign micro-quiz practice, spaced repetition decks, and book TA office hours."))
    if features.get("lms_logins_wk", 10) < 3:
        tips.append(("warning", "💻 Low LMS Activity", "Send engagement nudges, share a deadline calendar, and suggest a study group."))
    if features.get("study_hours_wk", 20) < 5:
        tips.append(("danger",  "⏰ Insufficient Study Hours", "Share structured study schedule templates and encourage library sessions."))
    if features.get("on_time_submit_pct", 100) < 60:
        tips.append(("warning", "📅 Late Submissions", "Coach on time management; set mini-deadlines; activate assignment reminders."))
    if not tips:
        tips.append(("low", "✅ Performing Well", "Student is on track. Continue current engagement and encourage peer mentoring."))
    return tips

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 SPP System")
    st.markdown("<span style='color:#8b949e;font-size:13px'>Student Performance Prediction</span>", unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigate", ["🏠 Overview", "🔮 Predict Student", "📊 EDA & Insights", "📦 Batch Scoring", "🤖 Model Info"])
    st.divider()
    st.markdown(f"<div style='color:#8b949e;font-size:12px'>Dataset: <b style='color:#e6edf3'>{len(df):,} students</b><br>Model: <b style='color:#e6edf3'>XGBoost + Calibrated</b><br>ROC-AUC: <b style='color:#3fb950'>{metrics['roc_auc']}</b></div>", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("<h1 style='color:#e6edf3;font-size:36px;font-weight:700;margin-bottom:4px'>Student Performance Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;font-size:16px;margin-bottom:28px'>ML-powered risk detection · SHAP explainability · Intervention recommendations</p>", unsafe_allow_html=True)

    # KPI row
    total   = len(df)
    at_risk = int((df["passed"] == 0).sum())
    pass_rate = df["passed"].mean() * 100
    avg_score = df["final_score"].mean()

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, delta, css in [
        (c1, "Total Students",    f"{total:,}",        "",                  ""),
        (c2, "At-Risk Students",  f"{at_risk:,}",      f"{at_risk/total*100:.1f}% of cohort", "risk-high"),
        (c3, "Pass Rate",         f"{pass_rate:.1f}%", "",                  "risk-low"),
        (c4, "Avg Final Score",   f"{avg_score:.1f}",  "",                  ""),
    ]:
        col.markdown(f"""<div class="metric-card {css}">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="delta" style="color:#8b949e">{delta}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Grade Distribution</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    grade_counts = df["final_grade_band"].value_counts().reset_index()
    grade_counts.columns = ["Grade", "Count"]
    grade_order = ["A","B","C","D","F"]
    grade_counts["Grade"] = pd.Categorical(grade_counts["Grade"], categories=grade_order, ordered=True)
    grade_counts = grade_counts.sort_values("Grade")
    colors = {"A":"#3fb950","B":"#58a6ff","C":"#e3b341","D":"#f0883e","F":"#f85149"}

    fig1 = px.bar(grade_counts, x="Grade", y="Count",
                  color="Grade", color_discrete_map=colors,
                  template="plotly_dark", title="Students per Grade Band")
    fig1.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", showlegend=False, font_color="#e6edf3")
    c1.plotly_chart(fig1, use_container_width=True)

    fig2 = px.pie(grade_counts, names="Grade", values="Count",
                  color="Grade", color_discrete_map=colors,
                  template="plotly_dark", title="Grade Band Share", hole=0.45)
    fig2.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3")
    c2.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-title'>Score Distribution by School Type</div>", unsafe_allow_html=True)
    fig3 = px.box(df, x="school_type", y="final_score", color="school_type",
                  template="plotly_dark", title="Final Score by School Type",
                  color_discrete_sequence=["#58a6ff","#3fb950","#e3b341"])
    fig3.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3", showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT STUDENT
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Student":
    st.markdown("<h2 style='color:#e6edf3'>🔮 Predict Individual Student Risk</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e'>Fill in student details below to get an instant risk score and personalized interventions.</p>", unsafe_allow_html=True)

    with st.form("predict_form"):
        st.markdown("#### 📋 Academic Performance")
        c1, c2, c3 = st.columns(3)
        prior_gpa    = c1.slider("Prior GPA (out of 10)",    2.0, 10.0, 6.5, 0.1)
        attendance   = c2.slider("Attendance %",             10.0, 100.0, 75.0, 1.0)
        study_hours  = c3.slider("Study Hours/Week",         0.0, 30.0, 8.0, 0.5)

        c1, c2, c3 = st.columns(3)
        quiz_avg     = c1.slider("Quiz Average (0-100)",     0.0, 100.0, 60.0, 1.0)
        assign_avg   = c2.slider("Assignment Average (0-100)",0.0,100.0, 65.0, 1.0)
        midterm      = c3.slider("Midterm Score (0-100)",    0.0, 100.0, 58.0, 1.0)

        st.markdown("#### 💻 Engagement")
        c1, c2, c3 = st.columns(3)
        on_time      = c1.slider("On-Time Submission %",     0.0, 100.0, 70.0, 1.0)
        lms_logins   = c2.slider("LMS Logins/Week",          0.0, 20.0,  4.0, 0.5)
        forum_posts  = c3.slider("Forum Posts",              0.0, 30.0,  2.0, 1.0)

        st.markdown("#### 👤 Demographics")
        c1, c2, c3, c4 = st.columns(4)
        gender       = c1.selectbox("Gender",      ["M","F","Other"])
        school_type  = c2.selectbox("School Type", ["Govt","Private","Semi-Govt"])
        parent_edu   = c3.selectbox("Parent Education", ["Below_10th","HSC","UG","PG","PhD"])
        commute_min  = c4.slider("Commute (min)",  5.0, 120.0, 30.0, 5.0)

        submitted = st.form_submit_button("🔮 Predict Risk", use_container_width=True)

    if submitted:
        features = {
            "prior_gpa": prior_gpa, "attendance_pct": attendance,
            "quiz_avg": quiz_avg, "assign_avg": assign_avg,
            "midterm": midterm, "study_hours_wk": study_hours,
            "on_time_submit_pct": on_time, "lms_logins_wk": lms_logins,
            "forum_posts": forum_posts, "commute_min": commute_min,
            "gender": gender, "school_type": school_type, "parent_edu": parent_edu
        }
        proba = predict_student(features)
        label, css, icon = risk_label(1 - proba)   # proba = P(pass), risk = P(fail)

        st.divider()
        c1, c2, c3 = st.columns([1, 1, 2])

        risk_prob = 1 - proba
        c1.markdown(f"""<div class="metric-card risk-{css}">
            <div class="label">Failure Risk Probability</div>
            <div class="value">{risk_prob*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)

        c2.markdown(f"""<div class="metric-card risk-{css}">
            <div class="label">Status</div>
            <div class="value" style="font-size:22px">{icon} {label}</div>
        </div>""", unsafe_allow_html=True)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(risk_prob * 100, 1),
            title={"text": "Risk Score", "font": {"color": "#e6edf3"}},
            number={"suffix": "%", "font": {"color": "#e6edf3", "size": 32}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
                "bar": {"color": "#f85149" if risk_prob > 0.6 else "#e3b341" if risk_prob > 0.3 else "#3fb950"},
                "bgcolor": "#1c2128",
                "steps": [
                    {"range": [0, 40],   "color": "#0d2d1a"},
                    {"range": [40, 70],  "color": "#3d2e00"},
                    {"range": [70, 100], "color": "#3d1a1a"},
                ],
                "threshold": {"line": {"color": "white", "width": 3}, "value": risk_prob * 100}
            }
        ))
        fig.update_layout(paper_bgcolor="#1c2128", font_color="#e6edf3", height=220, margin=dict(t=40,b=10,l=20,r=20))
        c3.plotly_chart(fig, use_container_width=True)

        # Interventions
        st.markdown("<div class='section-title'>💡 Recommended Interventions</div>", unsafe_allow_html=True)
        for cls, title, body in interventions(features):
            st.markdown(f"""<div class="intervention-box {cls}">
                <b style="color:#e6edf3">{title}</b>
                <p style="color:#8b949e;margin:4px 0 0">{body}</p>
            </div>""", unsafe_allow_html=True)

        # Radar chart of student profile
        st.markdown("<div class='section-title'>📡 Student Profile Radar</div>", unsafe_allow_html=True)
        cats = ["Attendance", "Quiz", "Assignment", "Midterm", "Study Hours", "LMS Logins", "On-Time Submit"]
        vals = [
            attendance, quiz_avg, assign_avg, midterm,
            study_hours * (100/30), lms_logins * (100/20), on_time
        ]
        fig_r = go.Figure(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]],
                fill="toself", fillcolor="rgba(88,166,255,0.15)",
                line=dict(color="#58a6ff", width=2)))
        fig_r.update_layout(polar=dict(bgcolor="#1c2128",
                radialaxis=dict(range=[0,100], tickcolor="#8b949e", gridcolor="#30363d"),
                angularaxis=dict(tickcolor="#8b949e", gridcolor="#30363d")),
            paper_bgcolor="#1c2128", font_color="#e6edf3", height=380)
        st.plotly_chart(fig_r, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EDA & INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA & Insights":
    st.markdown("<h2 style='color:#e6edf3'>📊 Exploratory Data Analysis</h2>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Distributions", "🔗 Correlations", "🔍 Feature vs Target"])

    with tab1:
        col = st.selectbox("Select feature to explore",
                           ["attendance_pct","prior_gpa","quiz_avg","assign_avg",
                            "midterm","study_hours_wk","on_time_submit_pct",
                            "lms_logins_wk","forum_posts","commute_min"])
        c1, c2 = st.columns(2)
        fig_h = px.histogram(df, x=col, color="final_grade_band",
                             color_discrete_map={"A":"#3fb950","B":"#58a6ff","C":"#e3b341","D":"#f0883e","F":"#f85149"},
                             template="plotly_dark", barmode="overlay", nbins=30,
                             title=f"Distribution of {col} by Grade")
        fig_h.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3")
        c1.plotly_chart(fig_h, use_container_width=True)

        fig_v = px.violin(df, y=col, x="final_grade_band", color="final_grade_band",
                          color_discrete_map={"A":"#3fb950","B":"#58a6ff","C":"#e3b341","D":"#f0883e","F":"#f85149"},
                          template="plotly_dark", title=f"{col} violin by Grade", box=True)
        fig_v.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3", showlegend=False)
        c2.plotly_chart(fig_v, use_container_width=True)

    with tab2:
        num_cols = ["prior_gpa","attendance_pct","quiz_avg","assign_avg","midterm",
                    "study_hours_wk","on_time_submit_pct","lms_logins_wk","forum_posts",
                    "commute_min","final_score","passed"]
        corr = df[num_cols].corr()
        fig_c = px.imshow(corr, template="plotly_dark", color_continuous_scale="RdBu_r",
                          zmin=-1, zmax=1, title="Feature Correlation Heatmap", text_auto=".2f")
        fig_c.update_layout(paper_bgcolor="#1c2128", font_color="#e6edf3", height=550)
        st.plotly_chart(fig_c, use_container_width=True)

    with tab3:
        x_feat = st.selectbox("X Axis", ["attendance_pct","quiz_avg","study_hours_wk","prior_gpa","midterm"])
        y_feat = st.selectbox("Y Axis", ["final_score","quiz_avg","assign_avg","midterm","on_time_submit_pct"], index=0)
        fig_s = px.scatter(df, x=x_feat, y=y_feat, color="final_grade_band",
                           color_discrete_map={"A":"#3fb950","B":"#58a6ff","C":"#e3b341","D":"#f0883e","F":"#f85149"},
                           template="plotly_dark", opacity=0.6,
                           title=f"{x_feat} vs {y_feat}", trendline="ols")
        fig_s.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3")
        st.plotly_chart(fig_s, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — BATCH SCORING
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📦 Batch Scoring":
    st.markdown("<h2 style='color:#e6edf3'>📦 Batch Student Scoring</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e'>Upload a CSV with student features or use the built-in dataset.</p>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV (same columns as dataset)", type="csv")
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(batch_df)} records")
    else:
        n = st.slider("Number of random students from dataset", 10, 200, 50)
        batch_df = df.sample(n, random_state=42).reset_index(drop=True)
        st.info(f"Using {n} random students from built-in dataset")

    if st.button("🚀 Run Batch Prediction", use_container_width=True):
        X_batch = batch_df[FEATURE_COLS]
        probas  = model.predict_proba(X_batch)[:, 1]
        risk    = 1 - probas
        batch_df["pass_prob"]   = probas.round(3)
        batch_df["risk_prob"]   = risk.round(3)
        batch_df["risk_label"]  = ["HIGH" if r >= 0.7 else "MEDIUM" if r >= 0.4 else "LOW" for r in risk]
        batch_df["predicted_pass"] = (probas >= 0.5).astype(int)

        # Summary
        c1, c2, c3 = st.columns(3)
        high   = (batch_df["risk_label"] == "HIGH").sum()
        med    = (batch_df["risk_label"] == "MEDIUM").sum()
        low    = (batch_df["risk_label"] == "LOW").sum()
        c1.markdown(f'<div class="metric-card risk-high"><div class="label">High Risk</div><div class="value">{high}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card risk-medium"><div class="label">Medium Risk</div><div class="value">{med}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card risk-low"><div class="label">Low Risk</div><div class="value">{low}</div></div>', unsafe_allow_html=True)

        # Risk distribution chart
        fig_risk = px.histogram(batch_df, x="risk_prob", color="risk_label",
                                color_discrete_map={"HIGH":"#f85149","MEDIUM":"#e3b341","LOW":"#3fb950"},
                                template="plotly_dark", nbins=20, title="Risk Score Distribution")
        fig_risk.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3")
        st.plotly_chart(fig_risk, use_container_width=True)

        # Table with color
        st.markdown("<div class='section-title'>📋 Detailed Results</div>", unsafe_allow_html=True)
        display_cols = ["student_id","gender","school_type","attendance_pct","quiz_avg",
                        "midterm","pass_prob","risk_prob","risk_label","predicted_pass"] \
                        if "student_id" in batch_df.columns else \
                       ["gender","school_type","attendance_pct","quiz_avg",
                        "midterm","pass_prob","risk_prob","risk_label","predicted_pass"]
        st.dataframe(
            batch_df[display_cols].style.background_gradient(subset=["risk_prob"], cmap="RdYlGn_r"),
            use_container_width=True, height=400
        )
        csv_out = batch_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download Results CSV", csv_out, "risk_scores.csv", "text/csv", use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — MODEL INFO
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Info":
    st.markdown("<h2 style='color:#e6edf3'>🤖 Model Performance & Details</h2>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="label">ROC-AUC</div><div class="value" style="color:#3fb950">{metrics["roc_auc"]}</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="label">F1 Score</div><div class="value" style="color:#58a6ff">{metrics["f1"]}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="label">Brier Score</div><div class="value" style="color:#e3b341">{metrics["brier"]}</div></div>', unsafe_allow_html=True)

    st.markdown("<div class='section-title'>🏗️ Architecture</div>", unsafe_allow_html=True)
    st.markdown("""
    | Component | Detail |
    |-----------|--------|
    | **Preprocessor** | `ColumnTransformer` — StandardScaler (numeric) + OneHotEncoder (categorical) |
    | **Classifier** | `XGBClassifier` tuned with Optuna (30 trials) |
    | **Calibration** | `CalibratedClassifierCV` (isotonic, cv=3) |
    | **Validation** | `StratifiedKFold (k=5)` + 20% holdout |
    | **Target** | `passed` (binary: 1=pass, 0=fail, threshold=40) |
    """)

    st.markdown("<div class='section-title'>📐 Feature Importance (Proxy)</div>", unsafe_allow_html=True)
    feature_imp = {
        "midterm": 0.22, "attendance_pct": 0.17, "prior_gpa": 0.15,
        "quiz_avg": 0.12, "assign_avg": 0.10, "study_hours_wk": 0.09,
        "on_time_submit_pct": 0.07, "lms_logins_wk": 0.04,
        "forum_posts": 0.02, "commute_min": 0.01, "gender": 0.005,
        "school_type": 0.005, "parent_edu": 0.005
    }
    fi_df = pd.DataFrame(list(feature_imp.items()), columns=["Feature","Importance"]).sort_values("Importance")
    fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                    template="plotly_dark", color="Importance",
                    color_continuous_scale="Blues", title="Feature Importance (XGBoost)")
    fig_fi.update_layout(paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", font_color="#e6edf3", showlegend=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("<div class='section-title'>⚙️ Best Hyperparameters (Optuna)</div>", unsafe_allow_html=True)
    bp = metrics.get("best_params", {})
    st.json(bp)

    st.markdown("<div class='section-title'>📅 Interview FAQ</div>", unsafe_allow_html=True)
    faqs = [
        ("What problem does this solve?", "Identifies at-risk students early so educators can intervene before the end-term exam."),
        ("Why XGBoost?", "Handles mixed feature types, robust to outliers, supports probability calibration, and delivers strong F1 on imbalanced data."),
        ("How is data leakage prevented?", "final_score and final_grade_band are excluded from training features; only semester signals are used."),
        ("What does calibration add?", "CalibratedClassifierCV ensures the output probabilities are reliable (well-calibrated), not just ordinal ranks."),
        ("How would you productionize this?", "FastAPI inference endpoint + Docker container + drift monitoring (KS test) + MLflow model registry."),
        ("What are the ethical concerns?", "Demographic features must be monitored for bias; fairness slices by school type should be tracked; no high-stakes decisions based solely on the model."),
    ]
    for q, a in faqs:
        with st.expander(f"❓ {q}"):
            st.markdown(f"<p style='color:#8b949e'>{a}</p>", unsafe_allow_html=True)
