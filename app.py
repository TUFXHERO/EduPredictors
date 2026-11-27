import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="EduPredictors", page_icon="🎓", layout="wide")

FULL_COLS = ["G1", "G2", "studytime", "failures", "absences", "goout", "health", "age"]
EARLY_COLS = ["studytime", "failures", "absences", "goout", "health", "age", "Medu", "Fedu", "freetime", "traveltime"]
LABELS = {"G1": "First period grade", "G2": "Second period grade", "studytime": "Study time", "failures": "Past failures",
          "absences": "Absences", "goout": "Going out", "health": "Health", "age": "Age", "Medu": "Mother's education",
          "Fedu": "Father's education", "freetime": "Free time", "traveltime": "Travel time"}

st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#1F2A44 0%,#0FA3B1 100%); padding: 28px 32px; border-radius: 16px; color: white; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.1rem; color: white;}
.hero p {margin: 6px 0 0 0; opacity: .9; font-size: 1.05rem; color: white;}
.card {padding: 22px; border-radius: 16px; color: white; text-align: center;}
.card .big {font-size: 3.4rem; font-weight: 800; line-height: 1.1;}
.card .small {font-size: 1rem; opacity: .95;}
.bar-wrap {position: relative; height: 22px; border-radius: 11px; background: linear-gradient(90deg,#E5484D 0%,#F5A623 50%,#2FB171 100%); margin: 26px 0 6px 0;}
.marker {position: absolute; top: -8px; width: 6px; height: 38px; background: white; border: 2px solid #1F2A44; border-radius: 3px;}
.passline {position: absolute; top: -4px; width: 2px; height: 30px; background: #1F2A44; opacity: .7;}
.scale {display: flex; justify-content: space-between; font-size: .8rem; opacity: .7;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🎓 EduPredictors</h1>
  <p>Predict a student's final grade and spot Pass/Fail risk early, powered by a Random Forest model.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    return joblib.load("model_full.joblib"), joblib.load("model_early.joblib")

model_full, model_early = load_models()

# ---------------- Sidebar inputs (live updating) ----------------
with st.sidebar:
    st.header("🧑‍🎓 Student details")
    has_grades = st.toggle("I have G1 and G2 grades", value=True,
                           help="Turn off to predict early, before any grades exist (less accurate).")
    vals = {}
    if has_grades:
        vals["G1"] = st.slider("G1: first period grade", 0, 20, 12)
        vals["G2"] = st.slider("G2: second period grade", 0, 20, 12)
    vals["studytime"] = st.select_slider("Weekly study time", options=[1, 2, 3, 4], value=2,
                                         format_func=lambda x: {1: "< 2 h", 2: "2-5 h", 3: "5-10 h", 4: "> 10 h"}[x])
    vals["failures"] = st.slider("Past class failures", 0, 3, 0)
    vals["absences"] = st.slider("Absences", 0, 75, 4)
    vals["goout"] = st.slider("Going out with friends (1 low - 5 high)", 1, 5, 3)
    vals["health"] = st.slider("Health status (1 poor - 5 excellent)", 1, 5, 3)
    vals["age"] = st.slider("Age", 15, 22, 17)
    if not has_grades:
        vals["Medu"] = st.slider("Mother's education (0-4)", 0, 4, 2)
        vals["Fedu"] = st.slider("Father's education (0-4)", 0, 4, 2)
        vals["freetime"] = st.slider("Free time after school (1-5)", 1, 5, 3)
        vals["traveltime"] = st.slider("Travel time to school (1-4)", 1, 4, 1)

cols = FULL_COLS if has_grades else EARLY_COLS
model = model_full if has_grades else model_early

def predict(v):
    row = pd.DataFrame([[v[c] for c in cols]], columns=cols)
    return max(0.0, min(20.0, float(model.predict(row)[0])))

pred = predict(vals)

if pred >= 14:
    color, status, emoji = "linear-gradient(135deg,#2FB171,#1B8A5A)", "Strong performance", "🌟"
elif pred >= 10:
    color, status, emoji = "linear-gradient(135deg,#0FA3B1,#1F6F8B)", "On track to pass", "✅"
else:
    color, status, emoji = "linear-gradient(135deg,#E5484D,#B3262B)", "At risk of failing", "⚠️"

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction", "📊 What matters", "🧪 What-if", "ℹ️ About"])

# ---------------- Tab 1: prediction ----------------
with tab1:
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown(f"""
        <div class="card" style="background:{color}">
          <div class="small">Predicted final grade</div>
          <div class="big">{pred:.1f}<span style="font-size:1.4rem"> / 20</span></div>
          <div class="small">{emoji} {status}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.subheader("Grade meter")
        st.markdown(f"""
        <div class="bar-wrap">
          <div class="passline" style="left:50%"></div>
          <div class="marker" style="left:calc({pred/20*100:.1f}% - 3px)"></div>
        </div>
        <div class="scale"><span>0</span><span>10 (pass line)</span><span>20</span></div>
        """, unsafe_allow_html=True)
        margin = pred - 10
        if margin >= 0:
            st.write(f"About **{margin:.1f} points above** the pass mark.")
        else:
            st.write(f"About **{abs(margin):.1f} points below** the pass mark.")
        if not has_grades:
            st.caption("Early prediction without G1/G2 is less accurate (R² about 0.31 in our tests).")
        else:
            st.caption("Model accuracy on test data: R² about 0.80, typical error about 1.2 grade points.")

    st.subheader("💡 Suggestions")
    tips = []
    if vals["absences"] >= 10:
        tips.append("High absences: talk to the student about attendance barriers.")
    if vals["failures"] >= 1:
        tips.append("Past failures: offer catch-up sessions or peer tutoring.")
    if vals["studytime"] <= 1:
        tips.append("Very low study time: help build a weekly study routine.")
    if vals["goout"] >= 4:
        tips.append("Frequent going out: discuss time balance with the student.")
    if has_grades and vals["G2"] < vals["G1"]:
        tips.append("Grades are falling from G1 to G2: check in early before the final period.")
    if pred < 10:
        tips.append("Predicted to fail: arrange mentoring and review progress every two weeks.")
    if not tips:
        tips.append("No major risk signals. Keep up the good work and monitor progress.")
    for t in tips:
        st.info(t)
    st.caption("These suggestions come from simple rules and correlations in the data. They are not proof of cause.")

# ---------------- Tab 2: feature importance ----------------
with tab2:
    st.subheader("What drives the prediction?")
    imp = pd.Series(model.feature_importances_, index=[LABELS[c] for c in cols]).sort_values()
    st.bar_chart(imp, horizontal=True, color="#0FA3B1")
    if has_grades:
        st.write("Earlier grades (G1, G2) dominate the prediction. Turn off the G1/G2 toggle in the sidebar to see which "
                 "lifestyle and background factors matter when no grades exist.")
    else:
        st.write("Without earlier grades, absences and past failures carry the most signal, followed by health, going out and age.")
    st.caption("Importance shows how much a feature helps the model, not the direction of its effect.")

# ---------------- Tab 3: what-if ----------------
with tab3:
    st.subheader("What if this student changes?")
    factor = st.selectbox("Change one factor and watch the predicted grade",
                          [c for c in ["absences", "studytime", "failures", "goout", "G2", "G1"] if c in cols],
                          format_func=lambda c: LABELS[c])
    ranges = {"absences": range(0, 41, 2), "studytime": range(1, 5), "failures": range(0, 4),
              "goout": range(1, 6), "G2": range(0, 21), "G1": range(0, 21)}
    pts = []
    for x in ranges[factor]:
        v = dict(vals); v[factor] = x
        pts.append((x, predict(v)))
    sweep = pd.DataFrame(pts, columns=[LABELS[factor], "Predicted grade"]).set_index(LABELS[factor])
    st.line_chart(sweep, color="#F5A623")
    st.caption(f"All other inputs stay as set in the sidebar. Current {LABELS[factor].lower()}: {vals[factor]}.")

# ---------------- Tab 4: about ----------------
with tab4:
    st.subheader("About this project")
    st.write("**Team EduPredictors**: Adithyan Menon and Anusha Agarwal. Statistical Machine Learning course project.")
    st.write("**Data:** UCI Student Performance dataset (395 maths students, 33 attributes).")
    st.write("**Models:** Random Forest regressor predicting the final grade G3 (0-20). Pass means G3 of 10 or more.")
    st.write("**Results:** R² 0.80 with G1/G2, R² 0.31 without. Logistic Regression Pass/Fail accuracy 0.91.")
    st.warning("Course project only. Not for real-world decisions about students.")
