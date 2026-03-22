import os
import re
from io import StringIO
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier

from data_store import init_db, load_recent_analyses, load_recent_documents, save_analysis, save_document
from rag_handler import get_rag_context
from who_rules import evaluate_who_risk, who_label_from_features

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from pypdf import PdfReader

    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


st.set_page_config(page_title="HealthGuard AI | Compound Risk", page_icon="Health", layout="wide")
load_dotenv()


def local_css():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
            .stApp {
                background:
                    radial-gradient(circle at top right, rgba(56, 189, 248, 0.18), transparent 28%),
                    radial-gradient(circle at top left, rgba(14, 165, 233, 0.18), transparent 22%),
                    linear-gradient(180deg, #08111f 0%, #0f172a 55%, #111827 100%);
            }
            html, body, [class*="css"] {
                font-family: 'Poppins', sans-serif;
                color: #e5eef8;
            }
            h1, h2, h3, h4, h5, h6 {
                color: #f8fafc !important;
                font-weight: 600;
                letter-spacing: 0.01em;
            }
            p, span, div, label {
                color: #d7e3f2;
            }
            [data-testid="stSidebar"] {
                background: rgba(15, 23, 42, 0.95);
                border-right: 1px solid rgba(148, 163, 184, 0.22);
            }
            .stButton>button, .stDownloadButton>button {
                background: linear-gradient(135deg, #0ea5e9 0%, #14b8a6 100%);
                color: white !important;
                border-radius: 12px;
                border: none;
                padding: 0.75rem 1.25rem;
                font-weight: 600;
                width: 100%;
                box-shadow: 0 10px 25px rgba(14, 165, 233, 0.22);
            }
            .stTextInput>div>div>input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div,
            .stMultiSelect div[data-baseweb="select"] > div, .stTextArea textarea {
                background-color: rgba(30, 41, 59, 0.88) !important;
                color: #f8fafc !important;
                border: 1px solid rgba(148, 163, 184, 0.25) !important;
                border-radius: 10px !important;
            }
            .stChatInputContainer {
                background-color: rgba(15, 23, 42, 0.96) !important;
                border-radius: 16px;
                border: 1px solid rgba(148, 163, 184, 0.25) !important;
            }
            div[data-testid="metric-container"] {
                background: rgba(15, 23, 42, 0.84);
                border: 1px solid rgba(148, 163, 184, 0.16);
                padding: 16px;
                border-radius: 14px;
            }
            .panel {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 16px;
                padding: 1rem 1.1rem;
                margin-bottom: 1rem;
                backdrop-filter: blur(8px);
            }
            .sentiment-badge {
                display: inline-block;
                padding: 0.35rem 0.75rem;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 600;
                margin-bottom: 0.75rem;
                background: rgba(14, 165, 233, 0.16);
                color: #7dd3fc;
                border: 1px solid rgba(125, 211, 252, 0.28);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


local_css()


def get_api_key():
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if api_key:
        return api_key

    try:
        secrets_key = st.secrets.get("GOOGLE_API_KEY", "").strip()
        if secrets_key:
            os.environ["GOOGLE_API_KEY"] = secrets_key
            return secrets_key
    except Exception:
        pass
    return ""


API_KEY = get_api_key()
AI_READY = bool(API_KEY and genai is not None)

if AI_READY:
    genai.configure(api_key=API_KEY)


@st.cache_data(show_spinner=False)
def get_active_model():
    if not AI_READY:
        return None

    preferred = "gemini-1.5-flash"
    try:
        for model in genai.list_models():
            supported = getattr(model, "supported_generation_methods", [])
            if "generateContent" not in supported:
                continue
            if "1.5-flash" in model.name:
                return model.name
            preferred = model.name
    except Exception:
        pass
    return preferred


ACTIVE_MODEL = get_active_model()


@st.cache_resource
def load_or_create_model():
    model_path = "health_model.pkl"
    if os.path.exists(model_path):
        loaded_model = joblib.load(model_path)
        if getattr(loaded_model, "model_source", "") == "who_guideline_grounded":
            return loaded_model

    np.random.seed(42)
    data = {
        "Age": np.random.randint(18, 90, 500),
        "BMI": np.random.uniform(15.0, 45.0, 500),
        "Systolic_BP": np.random.randint(90, 180, 500),
        "Glucose": np.random.randint(70, 250, 500),
        "Cholesterol": np.random.randint(120, 300, 500),
        "Activity_Score": np.random.randint(0, 11, 500),
        "Sleep_Hours": np.random.randint(4, 10, 500),
    }
    df = pd.DataFrame(data)
    df["Target"] = df.apply(who_label_from_features, axis=1)
    feature_columns = ["Age", "BMI", "Systolic_BP", "Glucose", "Cholesterol", "Activity_Score"]
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(df[feature_columns], df["Target"])
    clf.model_source = "who_guideline_grounded"
    clf.feature_columns = feature_columns
    joblib.dump(clf, model_path)
    return clf


model = load_or_create_model()
init_db()


def get_gemini_response(prompt, temperature=0.2):
    if not AI_READY or not ACTIVE_MODEL:
        return None

    try:
        model_ai = genai.GenerativeModel(ACTIVE_MODEL)
        response = model_ai.generate_content(
            prompt,
            generation_config={"temperature": temperature},
        )
        return getattr(response, "text", None)
    except Exception:
        return None


def rule_based_sentiment(user_text):
    text = user_text.lower()
    if any(word in text for word in ["pain", "hurt", "burning", "dizzy", "faint"]):
        return "Pain", "!"
    if any(word in text for word in ["worried", "anxious", "scared", "panic", "afraid"]):
        return "Anxious", "?"
    if any(word in text for word in ["angry", "frustrated", "upset", "annoyed"]):
        return "Frustrated", "!"
    if any(word in text for word in ["how", "why", "what", "explain", "can you"]):
        return "Curious", "*"
    if any(word in text for word in ["okay", "fine", "good", "better", "thanks"]):
        return "Calm", "~"
    return "Neutral", "-"


def detect_sentiment(user_text):
    prompt = (
        "Classify the user's emotional tone in one word only from this list: "
        "Anxious, Calm, Frustrated, Pain, Curious, Neutral.\n"
        f"User text: {user_text}"
    )
    sentiment = get_gemini_response(prompt, temperature=0)
    if sentiment:
        normalized = sentiment.strip().split()[0].capitalize()
        emoji_map = {
            "Anxious": "?",
            "Calm": "~",
            "Frustrated": "!",
            "Pain": "!",
            "Curious": "*",
            "Neutral": "-",
        }
        return normalized, emoji_map.get(normalized, "-")
    return rule_based_sentiment(user_text)


def calculate_condition_risks(age, bmi, bp, gluc, chol, act, sleep, fam_hx):
    cardio = ((bp - 90) / 100) * 40 + ((chol - 150) / 150) * 40 + ((bmi - 20) / 20) * 20 - (act * 2)
    diab = ((gluc - 90) / 110) * 50 + ((bmi - 20) / 20) * 30 + (age / 100) * 20 - (act * 2)
    bmi_risk_score = ((bmi - 25) / 25) * 40 + (10 - act) * 5 - (sleep - 7) * 2

    if "Heart Disease" in fam_hx or "Hypertension" in fam_hx:
        cardio += 15
    if "Diabetes" in fam_hx:
        diab += 15
    if "High BMI / Obesity" in fam_hx:
        bmi_risk_score += 15
    if sleep < 6:
        cardio += 10
        diab += 5
        bmi_risk_score += 10

    return (
        max(0, min(100, cardio)) / 100.0,
        max(0, min(100, diab)) / 100.0,
        max(0, min(100, bmi_risk_score)) / 100.0,
    )


def get_risk_band(probability):
    if probability >= 0.75:
        return "Critical attention"
    if probability >= 0.5:
        return "High attention"
    if probability >= 0.25:
        return "Moderate attention"
    return "Lower attention"


def get_alert_flags(age, bmi, bp, gluc, chol, sleep):
    alerts = []
    if bp >= 180:
        alerts.append("Systolic blood pressure is in a severe range. Seek urgent medical evaluation.")
    elif bp >= 140:
        alerts.append("Blood pressure is elevated and deserves clinician follow-up.")
    if gluc >= 250:
        alerts.append("Glucose is in a very high range. Urgent clinical review is recommended.")
    elif gluc >= 126:
        alerts.append("Glucose is above the diabetes threshold and should be confirmed with a clinician.")
    if chol >= 240:
        alerts.append("Cholesterol is high enough to justify a focused lipid review.")
    if bmi >= 35:
        alerts.append("BMI is in a higher-risk obesity range, which increases cardiometabolic burden.")
    if sleep < 5:
        alerts.append("Very low sleep duration can worsen blood pressure, glucose control, and stress.")
    if age >= 65:
        alerts.append("Age increases baseline cardiovascular risk, so trends matter more.")
    return alerts


def get_feature_contributions(row):
    thresholds = {
        "Age": (50, "Older age is increasing baseline risk."),
        "BMI": (30, "BMI is above the obesity threshold."),
        "Systolic_BP": (140, "Systolic blood pressure is elevated."),
        "Glucose": (140, "Glucose is elevated."),
        "Cholesterol": (200, "Cholesterol is elevated."),
    }
    drivers = []
    for feature, (threshold, message) in thresholds.items():
        if row[feature] > threshold:
            drivers.append((feature, message, row[feature]))
    if row["Activity_Score"] < 4:
        drivers.append(("Activity_Score", "Low activity is increasing risk.", row["Activity_Score"]))
    return drivers


def build_patient_snapshot(user_data, overall_prob, cardio_prob, diab_prob, bmi_prob, alerts, who_assessment, ml_prob):
    return {
        "vitals": user_data,
        "overall_raw": overall_prob,
        "ml_raw": ml_prob,
        "who_raw": who_assessment["score"],
        "cardio_raw": cardio_prob,
        "diab_raw": diab_prob,
        "bmi_raw": bmi_prob,
        "overall_band": get_risk_band(overall_prob),
        "ml_band": get_risk_band(ml_prob),
        "who_band": who_assessment["band"],
        "cardio_band": get_risk_band(cardio_prob),
        "diabetes_band": get_risk_band(diab_prob),
        "weight_band": get_risk_band(bmi_prob),
        "alerts": alerts,
        "who_flags": who_assessment["flags"],
    }


def heuristic_recommendations(snapshot):
    vitals = snapshot["vitals"]
    actions = []
    if vitals["Systolic_BP"] >= 140:
        actions.append("Track home blood pressure for 1 to 2 weeks and review the pattern with a clinician.")
    if vitals["Glucose"] >= 100:
        actions.append("Reduce sugary drinks and refined carbohydrates while asking about fasting glucose or HbA1c testing.")
    if vitals["BMI"] >= 25:
        actions.append("Aim for a gradual calorie deficit, higher protein intake, and consistent weekly activity.")
    if vitals["Activity_Score"] < 5:
        actions.append("Build toward 150 minutes of moderate activity per week, starting with short daily walks.")
    if vitals["Sleep_Hours"] < 7:
        actions.append("Protect sleep consistency because poor sleep can worsen metabolic and cardiovascular markers.")
    return actions[:3] or ["Maintain current healthy habits and continue regular preventive screening."]


def heuristic_lab_recommendations(snapshot):
    vitals = snapshot["vitals"]
    labs = [
        "HbA1c: helpful for longer-term glucose pattern review.",
        "Lipid panel: clarifies LDL, HDL, and triglyceride risk.",
        "Basic metabolic panel: useful when blood pressure or glucose trends are abnormal.",
    ]
    if vitals["Systolic_BP"] >= 140:
        labs[2] = "Kidney function and urine albumin: often useful when hypertension is present."
    return labs


def extract_numeric_marker(text, patterns):
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
    return None


def extract_lab_markers(report_text):
    text = report_text.replace(",", "")
    markers = {
        "glucose": extract_numeric_marker(text, [r"(?:glucose|fasting glucose)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "hba1c": extract_numeric_marker(text, [r"(?:hba1c|a1c)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "cholesterol": extract_numeric_marker(text, [r"(?:total cholesterol|cholesterol)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "ldl": extract_numeric_marker(text, [r"(?:ldl)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "hdl": extract_numeric_marker(text, [r"(?:hdl)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "triglycerides": extract_numeric_marker(text, [r"(?:triglycerides|tg)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "creatinine": extract_numeric_marker(text, [r"(?:creatinine)[^\d]{0,20}(\d+(?:\.\d+)?)"]),
        "systolic_bp": extract_numeric_marker(text, [r"(?:blood pressure|bp)[^\d]{0,20}(\d{2,3})\s*/\s*\d{2,3}"]),
    }
    return {key: value for key, value in markers.items() if value is not None}


def explain_lab_markers(markers):
    explanations = []
    if "glucose" in markers:
        explanations.append(f"Glucose {markers['glucose']}: reflects short-term blood sugar at the time of the test.")
    if "hba1c" in markers:
        explanations.append(f"HbA1c {markers['hba1c']}: reflects average blood sugar over about 3 months.")
    if "cholesterol" in markers:
        explanations.append(f"Total cholesterol {markers['cholesterol']}: higher values can increase cardiovascular risk.")
    if "ldl" in markers:
        explanations.append(f"LDL {markers['ldl']}: this is the cholesterol fraction often targeted for risk reduction.")
    if "hdl" in markers:
        explanations.append(f"HDL {markers['hdl']}: this is often called protective cholesterol.")
    if "triglycerides" in markers:
        explanations.append(f"Triglycerides {markers['triglycerides']}: elevated levels can track with metabolic risk.")
    if "creatinine" in markers:
        explanations.append(f"Creatinine {markers['creatinine']}: helps reflect kidney function.")
    if not explanations:
        explanations.append("No structured lab markers were confidently extracted from the report text.")
    return explanations


def reconcile_report_with_analysis(analysis, markers):
    if not analysis:
        return ["No dynamic risk analysis is available yet, so report-to-risk reconciliation is limited."]

    findings = []
    vitals = analysis["vitals"]
    if "glucose" in markers:
        report_glucose = markers["glucose"]
        if report_glucose >= 126 and analysis["diab_raw"] >= 0.5:
            findings.append("The report glucose value supports the elevated diabetes risk seen in Dynamic Risk Analysis.")
        elif report_glucose < 100 and analysis["diab_raw"] >= 0.5:
            findings.append("The report glucose looks less severe than the current diabetes risk score, so repeat testing or context review may help.")
    if "cholesterol" in markers:
        report_chol = markers["cholesterol"]
        if report_chol >= 200 and analysis["cardio_raw"] >= 0.5:
            findings.append("The cholesterol value is consistent with the elevated cardiovascular risk profile.")
    if "systolic_bp" in markers:
        report_bp = markers["systolic_bp"]
        if report_bp >= 140 and vitals["Systolic_BP"] >= 140:
            findings.append("The report blood pressure aligns with the hypertensive pattern in the risk assessment.")
    if "hba1c" in markers and markers["hba1c"] >= 6.5:
        findings.append("HbA1c is in the diabetes range, which strengthens the need for clinician follow-up.")
    if not findings:
        findings.append("No strong contradiction or confirmation was detected between the latest report and current risk profile.")
    return findings


def generate_action_plan(snapshot):
    vitals = snapshot["vitals"]
    focus = []
    if snapshot["cardio_raw"] >= 0.5:
        focus.append("blood pressure support")
    if snapshot["diab_raw"] >= 0.5:
        focus.append("glucose control")
    if snapshot["bmi_raw"] >= 0.5:
        focus.append("weight management")
    plan = [
        "Day 1: Record baseline blood pressure, sleep duration, weight, and current food pattern.",
        "Day 2: Add a 20-minute brisk walk and reduce packaged salty food.",
        "Day 3: Build one plate around vegetables, protein, and fewer refined carbs.",
        "Day 4: Review hydration, stress triggers, and bedtime consistency.",
        "Day 5: Repeat activity goal and log symptoms or unusual fatigue.",
        "Day 6: Compare progress with WHO risk drivers and prepare questions for a clinician if needed.",
        "Day 7: Recheck key home metrics and reflect on what changed most.",
    ]
    if vitals["Sleep_Hours"] < 7:
        plan[3] = "Day 4: Prioritize a fixed bedtime and reduce late caffeine or screen exposure."
    if vitals["Activity_Score"] < 5:
        plan[1] = "Day 2: Start with two 10-minute walks if a 20-minute walk feels too much."
    return {"focus_areas": focus or ["general prevention"], "plan": plan}


def calculate_confidence_score(shared_context, markers=None):
    score = 35
    reasons = []
    if shared_context.get("analysis"):
        score += 25
        reasons.append("Latest dynamic risk analysis is available.")
    if shared_context.get("document"):
        score += 20
        reasons.append("Latest document analysis is available.")
    if markers:
        score += min(20, len(markers) * 4)
        reasons.append("Structured lab values were extracted from the report.")
    if shared_context.get("combined_guidance"):
        score += 10
        reasons.append("WHO-grounded retrieval context is available.")
    score = min(95, score)
    if score >= 80:
        band = "High confidence"
    elif score >= 60:
        band = "Moderate confidence"
    else:
        band = "Low confidence"
    return {"score": score, "band": band, "reasons": reasons}


def detect_response_language(text):
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi"
    return "English"


def generate_visit_brief(analysis, document, markers, reconciliation, action_plan):
    buffer = StringIO()
    buffer.write("Doctor Visit Brief\n")
    buffer.write("=================\n\n")
    if analysis:
        buffer.write("Latest risk summary\n")
        buffer.write(f"- Overall hybrid risk: {analysis['overall_prob']} ({analysis['overall_band']})\n")
        buffer.write(f"- WHO score: {analysis['who_prob']} ({analysis['who_band']})\n")
        buffer.write(f"- Key drivers: {', '.join(analysis['drivers']) if analysis['drivers'] else 'None recorded'}\n")
        buffer.write(f"- Alerts: {', '.join(analysis['alerts']) if analysis['alerts'] else 'None recorded'}\n\n")
    if document:
        buffer.write("Latest report summary\n")
        buffer.write(f"{document.get('summary', 'No summary available.')}\n\n")
    if markers:
        buffer.write("Extracted lab values\n")
        for key, value in markers.items():
            buffer.write(f"- {key}: {value}\n")
        buffer.write("\n")
    buffer.write("Reconciliation notes\n")
    for item in reconciliation:
        buffer.write(f"- {item}\n")
    buffer.write("\nQuestions to ask the clinician\n")
    questions = [
        "Which abnormal values matter most right now?",
        "Do I need confirmatory testing such as HbA1c, lipid panel, or kidney testing?",
        "What lifestyle target should I prioritize first over the next 4 weeks?",
    ]
    for item in questions:
        buffer.write(f"- {item}\n")
    buffer.write("\n7-day plan focus\n")
    for item in action_plan["plan"][:3]:
        buffer.write(f"- {item}\n")
    return buffer.getvalue()


def grounded_health_response(prompt, fallback_text):
    response = get_gemini_response(prompt)
    return response if response else fallback_text


def generate_ai_outputs(snapshot, retrieved_context):
    actions = heuristic_recommendations(snapshot)
    labs = heuristic_lab_recommendations(snapshot)
    fallback_advice = "\n".join(f"- {item}" for item in actions)
    fallback_labs = "\n".join(f"- {item}" for item in labs)

    prompt_base = (
        "You are a cautious health-support assistant. Do not diagnose. "
        "Use the supplied guideline context, mention uncertainty, and recommend clinician review for persistent or severe abnormalities.\n\n"
        f"Guideline context:\n{retrieved_context}\n\n"
        f"Patient snapshot:\n{snapshot}"
    )

    advice = grounded_health_response(
        prompt_base + "\n\nProvide 3 concise, high-impact lifestyle or monitoring interventions.",
        fallback_advice,
    )
    labs_text = grounded_health_response(
        prompt_base + "\n\nRecommend 3 clinical tests and briefly explain why each matters.",
        fallback_labs,
    )
    return advice, labs_text


def extract_pdf_text(uploaded_file):
    if not PYPDF_AVAILABLE:
        return "PDF support is unavailable because pypdf is not installed."
    try:
        reader = PdfReader(uploaded_file)
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts).strip()
    except Exception as exc:
        return f"Error extracting text: {exc}"


def summarize_document(text):
    lowered = text.lower()
    findings = []
    if any(word in lowered for word in ["glucose", "hba1c", "a1c"]):
        findings.append("The document appears to contain diabetes-related markers or lab terms.")
    if any(word in lowered for word in ["cholesterol", "ldl", "hdl", "triglyceride"]):
        findings.append("The document appears to contain lipid-related findings.")
    if any(word in lowered for word in ["bp", "blood pressure", "hypertension"]):
        findings.append("The document mentions blood pressure or hypertension-related content.")
    if any(word in lowered for word in ["creatinine", "egfr", "kidney"]):
        findings.append("There may be kidney function information worth reviewing.")
    if not findings:
        findings.append("The document was extracted, but no specific high-signal health keywords were detected by the fallback parser.")
    return findings


def analyze_document_with_context(report_text):
    safe_text = report_text[:15000]
    rag_context = get_rag_context(safe_text[:1200] or "general preventive care")
    markers = extract_lab_markers(report_text)
    marker_lines = [f"- {key}: {value}" for key, value in markers.items()]
    if not marker_lines:
        marker_lines = ["- No structured markers detected."]
    fallback_lines = ["1. Key Findings"]
    fallback_lines.extend([f"- {item}" for item in summarize_document(report_text)])
    fallback_lines.extend(
        [
            "",
            "Extracted markers",
        ]
    )
    fallback_lines.extend(marker_lines)
    fallback_lines.extend(
        [
            "",
            "2. Flagged Anomalies",
            "- Manual medical review is still needed because this is an automated summary.",
            "",
            "3. Suggested Next Steps",
            "- Compare abnormal values against the report's reference range.",
            "- Review persistent or severe abnormalities with a licensed clinician.",
        ]
    )
    fallback = "\n".join(fallback_lines)
    prompt = (
        "Analyze the following medical document cautiously. "
        "Return exactly 3 sections titled: Key Findings, Flagged Anomalies, Suggested Next Steps. "
        "Do not diagnose. Mention urgent review if the text suggests markedly abnormal values.\n\n"
        f"Relevant guideline context:\n{rag_context}\n\n"
        f"Document text:\n{safe_text}"
    )
    return grounded_health_response(prompt, fallback), rag_context, markers


def build_download_report(data):
    buffer = StringIO()
    vitals = data["vitals"]
    buffer.write("HealthGuard AI Patient Snapshot\n")
    buffer.write("===============================\n\n")
    buffer.write("Vitals and history\n")
    for key, value in vitals.items():
        buffer.write(f"- {key}: {value}\n")
    buffer.write("\nRisk overview\n")
    buffer.write(f"- Overall Hybrid: {data['overall_prob']} ({data['overall_band']})\n")
    buffer.write(f"- WHO Score: {data['who_prob']} ({data['who_band']})\n")
    buffer.write(f"- ML Score: {data['ml_prob']} ({data['ml_band']})\n")
    buffer.write(f"- Cardiovascular: {data['cardio_prob']} ({data['cardio_band']})\n")
    buffer.write(f"- Diabetes: {data['diabetes_prob']} ({data['diabetes_band']})\n")
    buffer.write(f"- Weight: {data['weight_prob']} ({data['weight_band']})\n")
    buffer.write("\nWHO rule flags\n")
    for item in data["who_flags"] or ["No major WHO rule flag triggered."]:
        buffer.write(f"- {item}\n")
    buffer.write("\nPriority flags\n")
    for item in data["alerts"] or ["No immediate high-severity rule-based alert triggered."]:
        buffer.write(f"- {item}\n")
    buffer.write("\nTop risk drivers\n")
    for item in data["drivers"] or ["No major threshold driver detected."]:
        buffer.write(f"- {item}\n")
    buffer.write("\nGrounded recommendations\n")
    buffer.write(f"{data['advice']}\n\n")
    buffer.write("Suggested labs\n")
    buffer.write(f"{data['labs']}\n\n")
    buffer.write("Guideline context used\n")
    buffer.write(f"{data['guideline_context']}\n\n")
    buffer.write("Safety note: This tool is educational support and not a medical diagnosis.\n")
    return buffer.getvalue()


def summarize_analysis_context(analysis):
    if not analysis:
        return "No dynamic risk analysis is available yet."

    return "\n".join(
        [
            f"Overall hybrid risk: {analysis['overall_prob']} ({analysis['overall_band']}).",
            f"WHO score: {analysis['who_prob']} ({analysis['who_band']}).",
            f"ML score: {analysis['ml_prob']} ({analysis['ml_band']}).",
            f"Cardiovascular risk: {analysis['cardio_prob']} ({analysis['cardio_band']}).",
            f"Diabetes risk: {analysis['diabetes_prob']} ({analysis['diabetes_band']}).",
            f"Weight risk: {analysis['weight_prob']} ({analysis['weight_band']}).",
            "Top drivers: " + (", ".join(analysis["drivers"]) if analysis["drivers"] else "No major threshold driver detected."),
            "WHO flags: " + (", ".join(analysis["who_flags"]) if analysis["who_flags"] else "No major WHO rule flag triggered."),
            "Priority alerts: " + (", ".join(analysis["alerts"]) if analysis["alerts"] else "No urgent rule-based alert stored."),
        ]
    )


def summarize_document_context(document):
    if not document:
        return "No document analysis is available yet."

    summary = document.get("summary", "No summary available.")
    excerpt = document.get("excerpt", "")
    return "\n".join(
        [
            "Latest document AI summary:",
            summary,
            "",
            "Document excerpt preview:",
            excerpt[:1200] if excerpt else "No extracted excerpt stored.",
        ]
    )


def build_shared_chat_context(user_question):
    analysis_context = st.session_state.get("latest_analysis")
    document_context = st.session_state.get("latest_document_analysis")
    markers = document_context.get("lab_markers", {}) if document_context else {}

    question_context = get_rag_context(user_question, top_k=2)
    analysis_guidance = analysis_context["guideline_context"] if analysis_context else ""
    document_guidance = document_context["guideline_context"] if document_context else ""

    combined_guidance_parts = [part for part in [question_context, analysis_guidance, document_guidance] if part]
    combined_guidance = "\n\n".join(combined_guidance_parts) if combined_guidance_parts else "WHO-aligned preventive guidance applies."

    return {
        "analysis": analysis_context,
        "document": document_context,
        "markers": markers,
        "analysis_summary": summarize_analysis_context(analysis_context),
        "document_summary": summarize_document_context(document_context),
        "combined_guidance": combined_guidance,
    }


def build_chat_fallback(sentiment_text, emoji, shared_context, prompt):
    marker_text = ", ".join(f"{key}={value}" for key, value in shared_context["markers"].items()) if shared_context["markers"] else "No structured lab markers stored."
    fallback_parts = [
        f"Detected mood: {sentiment_text} {emoji}",
        "I am answering using your connected app context: dynamic risk analysis, latest document AI result, and WHO-grounded guidance.",
        f"Your question: {prompt}",
        "",
        shared_context["analysis_summary"],
        "",
        shared_context["document_summary"],
        "",
        "Structured lab markers:",
        marker_text,
        "",
        "WHO-grounded guidance used:",
        shared_context["combined_guidance"][:1200],
        "",
        "This is supportive health information, not a diagnosis.",
        "Seek urgent medical care for chest pain, severe shortness of breath, fainting, severe weakness, or rapidly worsening symptoms.",
    ]
    return "\n".join(fallback_parts)


def answer_with_shared_context(prompt, sentiment_text, emoji):
    shared_context = build_shared_chat_context(prompt)
    fallback = build_chat_fallback(sentiment_text, emoji, shared_context, prompt)
    confidence = calculate_confidence_score(shared_context, shared_context["markers"])
    response_language = detect_response_language(prompt)

    ai_prompt = (
        "You are HealthGuard AI, a supportive health assistant grounded in WHO-style guidance.\n"
        "The user may ask about their dynamic risk analysis, their uploaded medical report, or both together.\n"
        "Always connect the answer to the latest available app context.\n"
        "If risk analysis exists, explain it in plain language.\n"
        "If document analysis exists, interpret it cautiously using the stored summary and excerpt.\n"
        "If both exist, synthesize them together.\n"
        "Do not diagnose. Mention uncertainty. Escalate urgent symptoms.\n\n"
        f"Dynamic Risk Analysis Context:\n{shared_context['analysis_summary']}\n\n"
        f"Document AI Context:\n{shared_context['document_summary']}\n\n"
        f"Structured lab markers: {shared_context['markers']}\n\n"
        f"WHO Grounding Context:\n{shared_context['combined_guidance']}\n\n"
        f"Confidence level: {confidence['band']} ({confidence['score']}/95)\n"
        f"Reply language: {response_language}\n"
        f"User emotional tone: {sentiment_text}\n"
        f"User question: {prompt}\n\n"
        "Answer in a warm, clear way. If the user asks about 'my report' or 'my risk', use the stored context directly. "
        "If useful, explain any extracted marker in plain language."
    )
    answer = grounded_health_response(ai_prompt, fallback)
    answer = f"Confidence: {confidence['band']} ({confidence['score']}/95)\n\n{answer}"
    return answer, shared_context, confidence


def plot_custom_gauge(probability, title, theme):
    color_map = {
        "overall": ("#ef4444", "#10b981"),
        "who": ("#f97316", "#38bdf8"),
        "cardio": ("#f97316", "#38bdf8"),
        "diabetes": ("#f43f5e", "#2dd4bf"),
        "weight": ("#eab308", "#8b5cf6"),
    }
    high_color, low_color = color_map[theme]
    color = high_color if probability > 0.5 else low_color
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={"text": title, "font": {"size": 15, "color": "#e2e8f0"}},
            gauge={
                "axis": {"range": [None, 100], "tickcolor": "#cbd5e1"},
                "bar": {"color": color},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 2,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.12)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.12)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.12)"},
                ],
            },
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=40, b=10),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
    )
    return fig


if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "latest_analysis" not in st.session_state:
    st.session_state["latest_analysis"] = None
if "latest_document_analysis" not in st.session_state:
    st.session_state["latest_document_analysis"] = None
if "latest_confidence" not in st.session_state:
    st.session_state["latest_confidence"] = None


def render_sidebar():
    st.sidebar.markdown("## System Status")
    st.sidebar.write(f"AI model access: {'Ready' if AI_READY and ACTIVE_MODEL else 'Fallback mode'}")
    st.sidebar.write(f"PDF analysis: {'Ready' if PYPDF_AVAILABLE else 'Install pypdf'}")
    st.sidebar.write("Clinical grounding: WHO text + retrieval context")
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This app provides educational support only. "
        "Persistent symptoms, very abnormal vitals, chest pain, breathing trouble, or fainting need urgent medical care."
    )


def main():
    render_sidebar()

    st.markdown("<h1 style='text-align:center;'>HealthGuard AI</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center; color:#94a3b8;'>Grounded risk screening, document review, and supportive clinical chat</p>",
        unsafe_allow_html=True,
    )

    hero1, hero2, hero3 = st.columns(3)
    hero1.metric("Modes", "3", "Risk, Docs, Chat")
    hero2.metric("Grounding", "WHO + RAG", "Integrated")
    hero3.metric("Safety", "Fallback-ready", "No hardcoded key")

    tab1, tab2, tab3, tab4 = st.tabs(["Dynamic Risk Analysis", "Document AI", "Empathic Chat", "Health Timeline"])

    with tab1:
        st.markdown("### Enter Patient Vitals and History")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (Years)", 18, 100, 30)
        bmi = c1.number_input("BMI", 10.0, 50.0, 22.0)
        bp = c1.number_input("Systolic BP (mmHg)", 80, 220, 120)
        gluc = c2.number_input("Glucose (mg/dL)", 50, 350, 100)
        chol = c2.number_input("Cholesterol (mg/dL)", 100, 400, 180)
        act = c2.slider("Activity Level (0-10)", 0, 10, 5)
        sleep = c3.number_input("Average Sleep (Hours)", 2, 14, 7)
        stress = c3.slider("Stress Load (0-10)", 0, 10, 4)
        fam_hx = c3.multiselect(
            "Family History",
            ["Diabetes", "Heart Disease", "Hypertension", "High BMI / Obesity"],
        )

        if st.button("Generate Compound Risk Profile"):
            with st.spinner("Generating grounded risk profile..."):
                df = pd.DataFrame(
                    [[age, bmi, bp, gluc, chol, act]],
                    columns=["Age", "BMI", "Systolic_BP", "Glucose", "Cholesterol", "Activity_Score"],
                )
                pred = model.predict(df)[0]
                ml_prob = float(model.predict_proba(df)[0][1])
                cardio_prob, diab_prob, bmi_prob = calculate_condition_risks(age, bmi, bp, gluc, chol, act, sleep, fam_hx)
                who_assessment = evaluate_who_risk(age, bmi, bp, gluc, chol, act, sleep)

                if stress >= 8:
                    cardio_prob = min(1.0, cardio_prob + 0.05)
                    diab_prob = min(1.0, diab_prob + 0.03)
                    who_assessment["score"] = min(1.0, who_assessment["score"] + 0.03)
                    who_assessment["flags"] = who_assessment["flags"] + ["Stress load is high and may worsen cardiometabolic risk."]

                overall_prob = min(1.0, (ml_prob + who_assessment["score"]) / 2)

                user_data = df.iloc[0].to_dict()
                user_data["Sleep_Hours"] = sleep
                user_data["Stress_Load"] = stress
                user_data["Family_History"] = fam_hx
                user_data["Overall_Model_Label"] = "High Risk" if pred == 1 else "Low Risk"

                drivers = [message for _, message, _ in get_feature_contributions(df.iloc[0])]
                alerts = get_alert_flags(age, bmi, bp, gluc, chol, sleep)
                guideline_context = get_rag_context(str(user_data), top_k=3)
                snapshot = build_patient_snapshot(
                    user_data,
                    overall_prob,
                    cardio_prob,
                    diab_prob,
                    bmi_prob,
                    alerts,
                    who_assessment,
                    ml_prob,
                )
                advice, labs = generate_ai_outputs(snapshot, guideline_context)

                st.session_state["latest_analysis"] = {
                    **snapshot,
                    "overall_label": "High Risk" if overall_prob >= 0.5 else "Low Risk",
                    "overall_prob": f"{overall_prob * 100:.1f}%",
                    "who_prob": f"{who_assessment['score'] * 100:.1f}%",
                    "ml_prob": f"{ml_prob * 100:.1f}%",
                    "cardio_prob": f"{cardio_prob * 100:.1f}%",
                    "diabetes_prob": f"{diab_prob * 100:.1f}%",
                    "weight_prob": f"{bmi_prob * 100:.1f}%",
                    "drivers": drivers,
                    "advice": advice,
                    "labs": labs,
                    "guideline_context": guideline_context,
                }
                if st.session_state.get("latest_document_analysis"):
                    doc_markers = st.session_state["latest_document_analysis"].get("lab_markers", {})
                    st.session_state["latest_document_analysis"]["reconciliation"] = reconcile_report_with_analysis(
                        st.session_state["latest_analysis"], doc_markers
                    )
                save_analysis(
                    datetime.now().isoformat(timespec="seconds"),
                    {
                        "overall_prob": f"{overall_prob * 100:.1f}%",
                        "overall_raw": overall_prob,
                        "who_prob": f"{who_assessment['score'] * 100:.1f}%",
                        "who_raw": who_assessment["score"],
                        "ml_prob": f"{ml_prob * 100:.1f}%",
                        "ml_raw": ml_prob,
                        "cardio_prob": f"{cardio_prob * 100:.1f}%",
                        "cardio_raw": cardio_prob,
                        "diabetes_prob": f"{diab_prob * 100:.1f}%",
                        "diab_raw": diab_prob,
                        "weight_prob": f"{bmi_prob * 100:.1f}%",
                        "bmi_raw": bmi_prob,
                        "overall_band": get_risk_band(overall_prob),
                        "who_band": who_assessment["band"],
                        "ml_band": get_risk_band(ml_prob),
                        "alerts": alerts,
                        "drivers": drivers,
                        "who_flags": who_assessment["flags"],
                        "vitals": user_data,
                    },
                )

        if st.session_state["latest_analysis"]:
            data = st.session_state["latest_analysis"]
            st.markdown("---")
            g1, g2, g3, g4, g5 = st.columns(5)
            with g1:
                st.plotly_chart(plot_custom_gauge(data["overall_raw"], "Hybrid Index", "overall"), use_container_width=True)
            with g2:
                st.plotly_chart(plot_custom_gauge(data["who_raw"], "WHO Score", "who"), use_container_width=True)
            with g3:
                st.plotly_chart(plot_custom_gauge(data["ml_raw"], "ML Score", "overall"), use_container_width=True)
            with g4:
                st.plotly_chart(plot_custom_gauge(data["cardio_raw"], "Cardiovascular", "cardio"), use_container_width=True)
            with g5:
                st.plotly_chart(plot_custom_gauge(data["diab_raw"], "Diabetes Risk", "diabetes"), use_container_width=True)

            st.plotly_chart(plot_custom_gauge(data["bmi_raw"], "Weight Risk", "weight"), use_container_width=True)

            a1, a2 = st.columns([1.25, 1])
            with a1:
                st.markdown("### Advanced Care Priorities")
                st.markdown(f"<div class='panel'><strong>Overall status:</strong> {data['overall_label']} | {data['overall_band']}</div>", unsafe_allow_html=True)
                st.info(data["advice"])
                if data["alerts"]:
                    st.error("\n".join(data["alerts"]))
            with a2:
                st.markdown("### Explainable Risk Drivers")
                driver_text = "\n".join(f"- {item}" for item in data["drivers"]) or "- No major threshold-based driver detected."
                st.markdown(driver_text)
                st.markdown("### WHO Rule Flags")
                st.markdown("\n".join(f"- {item}" for item in data["who_flags"]) or "- No major WHO rule flag triggered.")
                st.markdown("### Suggested Labs")
                st.warning(data["labs"])

            with st.expander("Guideline Context Used"):
                st.write(data["guideline_context"])

            report_text = build_download_report(data)
            action_plan = generate_action_plan(data)
            latest_document = st.session_state.get("latest_document_analysis") or {}
            visit_brief = generate_visit_brief(
                data,
                latest_document or None,
                latest_document.get("lab_markers", {}),
                latest_document.get("reconciliation", ["No document comparison available yet."]),
                action_plan,
            )
            st.download_button(
                "Download Patient Snapshot",
                data=report_text,
                file_name="healthguard_patient_snapshot.txt",
                mime="text/plain",
            )
            st.download_button(
                "Download Doctor Visit Brief",
                data=visit_brief,
                file_name="doctor_visit_brief.txt",
                mime="text/plain",
            )

            with st.expander("7-Day WHO Action Plan"):
                st.write("Focus areas: " + ", ".join(action_plan["focus_areas"]))
                st.markdown("\n".join(f"- {item}" for item in action_plan["plan"]))

    with tab2:
        st.markdown("### Clinical Document Analysis")
        uploaded_file = st.file_uploader("Upload a medical PDF", type="pdf")

        if uploaded_file and st.button("Analyze Document"):
            if not PYPDF_AVAILABLE:
                st.error("Install pypdf to enable PDF extraction.")
            else:
                with st.spinner("Extracting text and generating grounded insights..."):
                    report_text = extract_pdf_text(uploaded_file)
                    if report_text.startswith("Error"):
                        st.error(report_text)
                    elif not report_text:
                        st.warning("The PDF was uploaded, but no readable text could be extracted.")
                    else:
                        summary, guideline_context, markers = analyze_document_with_context(report_text)
                        marker_explanations = explain_lab_markers(markers)
                        reconciliation = reconcile_report_with_analysis(st.session_state.get("latest_analysis"), markers)
                        st.session_state["latest_document_analysis"] = {
                            "summary": summary,
                            "guideline_context": guideline_context,
                            "excerpt": report_text[:2000],
                            "full_text": report_text[:12000],
                            "lab_markers": markers,
                            "marker_explanations": marker_explanations,
                            "reconciliation": reconciliation,
                        }
                        save_document(
                            datetime.now().isoformat(timespec="seconds"),
                            {
                                "summary": summary,
                                "excerpt": report_text[:1200],
                                "lab_markers": markers,
                                "reconciliation": reconciliation,
                            },
                        )

        if st.session_state["latest_document_analysis"]:
            doc = st.session_state["latest_document_analysis"]
            st.success("Document processed.")
            st.markdown(doc["summary"])
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Extracted Lab Values")
                if doc["lab_markers"]:
                    st.markdown("\n".join(f"- {key}: {value}" for key, value in doc["lab_markers"].items()))
                else:
                    st.write("No structured markers extracted.")
                st.markdown("### Marker Explainer")
                st.markdown("\n".join(f"- {item}" for item in doc["marker_explanations"]))
            with c2:
                st.markdown("### Report vs Risk Reconciliation")
                st.markdown("\n".join(f"- {item}" for item in doc["reconciliation"]))
            with st.expander("Grounding Context"):
                st.write(doc["guideline_context"])
            with st.expander("Extracted Text Preview"):
                st.write(doc["excerpt"])

    with tab3:
        st.markdown("### Empathic Clinical Chat")
        st.caption("Responses use your latest Dynamic Risk Analysis, latest Document AI result, and WHO-grounded guidance together.")

        info_col1, info_col2 = st.columns(2)
        with info_col1:
            st.markdown(
                f"<div class='panel'><strong>Risk context:</strong> "
                f"{'Loaded' if st.session_state.get('latest_analysis') else 'Not analyzed yet'}</div>",
                unsafe_allow_html=True,
            )
        with info_col2:
            st.markdown(
                f"<div class='panel'><strong>Document context:</strong> "
                f"{'Loaded' if st.session_state.get('latest_document_analysis') else 'No report analyzed yet'}</div>",
                unsafe_allow_html=True,
            )

        for msg in st.session_state["chat_history"]:
            if msg["role"] == "user":
                st.chat_message("user").write(msg["content"])
            else:
                st.markdown(
                    f"<div class='sentiment-badge'>Mood: {msg.get('sentiment', 'Neutral')}</div>",
                    unsafe_allow_html=True,
                )
                st.chat_message("assistant").write(msg["content"])

        if prompt := st.chat_input("Ask a health question..."):
            st.session_state["chat_history"].append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)

            with st.spinner("Building a grounded response..."):
                sentiment_text, emoji = detect_sentiment(prompt)
                answer, shared_context, confidence = answer_with_shared_context(prompt, sentiment_text, emoji)
                st.session_state["latest_confidence"] = confidence

                st.markdown(
                    f"<div class='sentiment-badge'>Detected Mood: {sentiment_text} {emoji}</div>",
                    unsafe_allow_html=True,
                )
                st.chat_message("assistant").write(answer)
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sentiment": sentiment_text,
                        "used_analysis_context": bool(shared_context["analysis"]),
                        "used_document_context": bool(shared_context["document"]),
                        "confidence": confidence["band"],
                    }
                )

        if st.session_state.get("latest_confidence"):
            confidence = st.session_state["latest_confidence"]
            st.markdown(
                f"<div class='panel'><strong>Response confidence:</strong> {confidence['band']} ({confidence['score']}/95)<br/>"
                f"{' '.join(confidence['reasons'])}</div>",
                unsafe_allow_html=True,
            )

    with tab4:
        st.markdown("### Health Timeline and Trends")
        analyses = load_recent_analyses(limit=20)
        documents = load_recent_documents(limit=20)
        latest_confidence = st.session_state.get("latest_confidence") or {}

        m1, m2, m3 = st.columns(3)
        m1.metric("Saved analyses", len(analyses))
        m2.metric("Saved documents", len(documents))
        m3.metric("Latest confidence", latest_confidence.get("band", "Not generated"))

        if analyses:
            trend_df = pd.DataFrame(
                [
                    {
                        "created_at": item["created_at"],
                        "overall": item.get("overall_raw"),
                        "who": item.get("who_raw"),
                        "ml": item.get("ml_raw"),
                        "cardio": item.get("cardio_raw"),
                        "diabetes": item.get("diab_raw"),
                        "weight": item.get("bmi_raw"),
                    }
                    for item in reversed(analyses)
                ]
            )
            trend_fig = go.Figure()
            trend_fig.add_trace(go.Scatter(x=trend_df["created_at"], y=trend_df["overall"], mode="lines+markers", name="Hybrid"))
            trend_fig.add_trace(go.Scatter(x=trend_df["created_at"], y=trend_df["who"], mode="lines+markers", name="WHO"))
            trend_fig.add_trace(go.Scatter(x=trend_df["created_at"], y=trend_df["ml"], mode="lines+markers", name="ML"))
            trend_fig.update_layout(
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.4)",
                font={"color": "#f8fafc"},
                title="Risk Trend Timeline",
                yaxis_title="Risk score",
            )
            st.plotly_chart(trend_fig, use_container_width=True)

            latest_history = analyses[0]
            st.markdown("### Latest Saved Snapshot")
            st.markdown(
                f"<div class='panel'><strong>{latest_history['created_at']}</strong><br/>"
                f"Hybrid: {latest_history.get('overall_prob')} | WHO: {latest_history.get('who_prob')} | ML: {latest_history.get('ml_prob')}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Generate at least one Dynamic Risk Analysis to unlock trend tracking.")

        if documents:
            latest_doc = documents[0]
            st.markdown("### Latest Saved Document Summary")
            st.markdown(latest_doc.get("summary", "No summary stored."))
            if latest_doc.get("lab_markers"):
                st.markdown("### Stored Lab Marker Timeline Entry")
                st.markdown("\n".join(f"- {key}: {value}" for key, value in latest_doc["lab_markers"].items()))
        else:
            st.info("Analyze at least one document to build a longitudinal report timeline.")


if __name__ == "__main__":
    main()
