import streamlit as st
import os

# --- 1. PAGE CONFIG (Must be first) ---
st.set_page_config(page_title="HealthGuard AI | Compound Risk", page_icon="🩺", layout="wide")

# --- CUSTOM CSS (DARK THEME) ---
def local_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
        .stApp { background-color: #0f172a; }
        html, body, [class*="css"] { font-family: 'Poppins', sans-serif; color: #f8fafc; }
        h1, h2, h3, h4, h5, h6 { color: #e2e8f0 !important; font-weight: 600; }
        p, span, div { color: #cbd5e1; }
        .stButton>button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white !important; border-radius: 8px; border: none; padding: 10px 24px; font-weight: 600; width: 100%;
        }
        .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,0,0,0.5); }
        [data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
        [data-testid="stHeader"] { background-color: transparent; }
        .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div { background-color: #334155; color: #f8fafc; border: 1px solid #475569; }
        .stChatInputContainer { background-color: #1e293b !important; border-radius: 12px; border: 1px solid #475569 !important; }
        .stChatInputContainer textarea { color: white !important; }
        div[data-testid="metric-container"] { background-color: #1e293b; border: 1px solid #334155; padding: 15px; border-radius: 10px; }
        div[data-testid="metric-container"] label { color: #94a3b8 !important; }
        div[data-testid="metric-container"] div { color: #f8fafc !important; }
        .stTabs [data-baseweb="tab-list"] { background-color: transparent; }
        .stTabs [data-baseweb="tab"] { color: #cbd5e1; }
        .stTabs [aria-selected="true"] { color: #667eea !important; }
        .sentiment-badge {
            display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 0.8em; font-weight: 600; margin-bottom: 10px;
            background-color: #334155; color: #a78bfa; border: 1px solid #475569;
        }
    </style>
    """, unsafe_allow_html=True)

local_css()

import pandas as pd
import joblib
import db_manager as db
import google.generativeai as genai
import plotly.graph_objects as go

# --- 2. SETUP API ---
API_KEY = "AIzaSyCxpn-icsqdCRc_OyW-wP4Pn0EiVKm6UYQ" 
genai.configure(api_key=API_KEY)
os.environ["GOOGLE_API_KEY"] = API_KEY

def get_working_model():
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods and 'flash' in m.name: return m.name
        return 'gemini-pro'
    except: return 'gemini-pro'

ACTIVE_MODEL = get_working_model()

# --- 3. SAFE IMPORTS ---
RAG_AVAILABLE = False
try: import rag_handler; RAG_AVAILABLE = True
except: pass

FPDF_AVAILABLE = False
try: from fpdf import FPDF; FPDF_AVAILABLE = True
except: pass

PYPDF_AVAILABLE = False
try: from pypdf import PdfReader; PYPDF_AVAILABLE = True
except: pass

# --- 4. LOAD PREDICTION MODEL ---
model = None
try: model = joblib.load('health_model.pkl')
except: st.error("⚠️ Prediction model missing. Run 'python train_model.py'.")

db.create_table()

# --- 5. HELPER FUNCTIONS & ENGINES ---
def get_gemini_response(prompt):
    try:
        model_ai = genai.GenerativeModel(ACTIVE_MODEL)
        return model_ai.generate_content(prompt).text
    except Exception as e: return f"AI Error: {str(e)}"

def detect_sentiment(user_text):
    try:
        prompt = f"Analyze the sentiment of this medical query: '{user_text}'. Reply with ONLY ONE WORD from this list: [Anxious, Calm, Frustrated, Pain, Curious, Neutral]."
        sentiment = get_gemini_response(prompt).strip().capitalize()
        emoji_map = {"Anxious": "😟", "Calm": "😌", "Frustrated": "😠", "Pain": "🤕", "Curious": "🤔", "Neutral": "😐"}
        return sentiment, emoji_map.get(sentiment, "😐")
    except:
        return "Neutral", "😐"

# UPGRADED: Dynamic Risk Scoring Engine with Compound Factors (Swapped Respiratory for High BMI)
def calculate_condition_risks(age, bmi, bp, gluc, chol, act, sleep, fam_hx):
    # Base computations
    cardio = ((bp-90)/100)*40 + ((chol-150)/150)*40 + ((bmi-20)/20)*20 - (act*2)
    diab = ((gluc-90)/110)*50 + ((bmi-20)/20)*30 + (age/100)*20 - (act*2)
    
    # New BMI/Obesity Risk Computation
    bmi_risk_score = ((bmi-25)/25)*40 + (10-act)*5 - (sleep-7)*2
    
    # Compound Risk Adjustments (Family History)
    if "Heart Disease" in fam_hx or "Hypertension" in fam_hx: cardio += 15
    if "Diabetes" in fam_hx: diab += 15
    if "High BMI / Obesity" in fam_hx: bmi_risk_score += 15
    
    # Compound Risk Adjustments (Sleep & Lifestyle)
    if sleep < 6: 
        cardio += 10
        diab += 5
        bmi_risk_score += 10

    return max(0, min(100, cardio))/100.0, max(0, min(100, diab))/100.0, max(0, min(100, bmi_risk_score))/100.0

def detect_compound_patterns(bmi, act, sleep, bp, chol, fam_hx):
    patterns = []
    if bmi >= 25 and act <= 4 and "Diabetes" in fam_hx:
        patterns.append("⚠️ **High BMI + Sedentary + Family History:** Critically amplifies Diabetes risk.")
    if bp >= 130 and chol >= 200 and sleep < 6:
        patterns.append("⚠️ **High BP + High Cholesterol + Poor Sleep:** Critically amplifies Cardiovascular risk.")
    if bmi >= 30 and sleep < 6 and "High BMI / Obesity" in fam_hx:
        patterns.append("⚠️ **Obesity + Poor Sleep + Family History:** Strong indicator for severe metabolic and weight complications.")
    return patterns

def plot_custom_gauge(probability, title, color_theme="red"):
    color = "#ef4444" if probability > 0.5 else "#10b981"
    if color_theme == "orange": color = "#f97316" if probability > 0.5 else "#3b82f6"
    if color_theme == "purple": color = "#a855f7" if probability > 0.5 else "#14b8a6"
    if color_theme == "blue": color = "#0ea5e9" if probability > 0.5 else "#8b5cf6"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        title={'text': title, 'font': {'size': 14, 'color': '#e2e8f0'}},
        gauge={'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#cbd5e1"},
               'bar': {'color': color}, 'bgcolor': "rgba(0,0,0,0)", 'borderwidth': 2, 'bordercolor': "#475569"}))
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=200, paper_bgcolor="rgba(0,0,0,0)", font={'color': "#f8fafc"})
    return fig

def create_pdf_report(user_data, overall_risk, cardio_risk, diab_risk, bmi_risk, ai_advice, lab_tests):
    if not FPDF_AVAILABLE: return None
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="HealthGuard AI Clinical Report", ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt=f"Composite Health Index: {overall_risk}", ln=True)
    pdf.cell(200, 8, txt=f"Cardiovascular Risk Score: {cardio_risk*100:.1f}%", ln=True)
    pdf.cell(200, 8, txt=f"Diabetes Risk Score: {diab_risk*100:.1f}%", ln=True)
    pdf.cell(200, 8, txt=f"Weight/Obesity Risk Score: {bmi_risk*100:.1f}%", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Prioritized Interventions:", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, txt=str(ai_advice).encode('latin-1', 'replace').decode('latin-1'))
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Recommended Lab Tests:", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, txt=str(lab_tests).encode('latin-1', 'replace').decode('latin-1'))
    
    return pdf.output(dest='S').encode('latin-1')

def extract_pdf_text(uploaded_file):
    if not PYPDF_AVAILABLE: return "Error: Install 'pypdf'."
    try:
        reader = PdfReader(uploaded_file)
        return "".join([page.extract_text() for page in reader.pages])
    except Exception as e: return f"Error reading PDF: {e}"

# --- 6. MAIN APP UI ---
if 'logged_in' not in st.session_state: st.session_state['logged_in'] = False
if 'chat_history' not in st.session_state: st.session_state['chat_history'] = []
if 'latest_analysis' not in st.session_state: st.session_state['latest_analysis'] = None 

def main():
    st.markdown("<h1 style='text-align: center; color: #a78bfa !important;'>🩺 HealthGuard AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1em;'>Compound Pattern Detection & Empathic Intelligence</p>", unsafe_allow_html=True)
    st.markdown("---")

    if not st.session_state['logged_in']:
        st.sidebar.markdown("### 🔐 Authentication")
        choice = st.sidebar.radio("Navigate", ["Login", "SignUp"])
        if choice == "SignUp":
            email = st.sidebar.text_input("Email")
            phone = st.sidebar.text_input("Phone")
            pw = st.sidebar.text_input("Password", type='password')
            if st.sidebar.button("✨ Signup"):
                if db.add_user(email, phone, pw): st.sidebar.success("Success! Login now.")
                else: st.sidebar.error("User exists.")
        elif choice == "Login":
            email = st.sidebar.text_input("Email")
            pw = st.sidebar.text_input("Password", type='password')
            if st.sidebar.button("🚀 Login"):
                if db.login_user(email, pw):
                    st.session_state['logged_in'] = True; st.rerun()
                else: st.sidebar.error("Invalid Login")
        st.info("👋 Please Login or Sign Up from the sidebar to access the dashboard.")

    else:
        st.sidebar.markdown("### 👤 User Panel")
        if st.sidebar.button("🚪 Logout"): st.session_state['logged_in'] = False; st.rerun()
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📚 Knowledge Base")
        if RAG_AVAILABLE and st.sidebar.button("🔄 Sync WHO Guidelines"):
            try:
                if rag_handler.build_vector_store(): st.sidebar.success("Updated!")
            except: st.sidebar.error("Update Failed")

        tab1, tab2, tab3 = st.tabs(["📊 Dynamic Risk Analysis", "📄 Document AI", "💬 Empathic Chat"])

        with tab1:
            st.markdown("### 🏥 Enter Patient Vitals & History")
            # Changed the family history options to include High BMI / Obesity
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Age (Years)", 18, 100, 30)
            bmi = c1.number_input("BMI", 10.0, 50.0, 22.0)
            bp = c1.number_input("Systolic BP (mmHg)", 80, 200, 120)
            
            gluc = c2.number_input("Glucose (mg/dL)", 50, 300, 100)
            chol = c2.number_input("Cholesterol (mg/dL)", 100, 400, 180)
            act = c2.slider("Activity Level (0-10)", 0, 10, 5)
            
            sleep = c3.number_input("Avg Sleep (Hours)", 2, 14, 7)
            fam_hx = c3.multiselect("Family History:", ["Diabetes", "Heart Disease", "Hypertension", "High BMI / Obesity"])

            if st.button("🔍 Generate Compound Risk Profile"):
                if model:
                    with st.spinner("Processing Compound Risk Patterns across all diseases..."):
                        # Original ML model prediction
                        df = pd.DataFrame([[age, bmi, bp, gluc, chol, act]], columns=['Age', 'BMI', 'Systolic_BP', 'Glucose', 'Cholesterol', 'Activity_Score'])
                        pred = model.predict(df)[0]
                        overall_prob = model.predict_proba(df)[0][1]
                        label = "High Risk Profile" if pred == 1 else "Low Risk Profile"
                        
                        # Dynamic condition-wise scoring incorporating the NEW variables
                        cardio_prob, diab_prob, bmi_prob = calculate_condition_risks(age, bmi, bp, gluc, chol, act, sleep, fam_hx)
                        
                        # Save comprehensive data to dict
                        user_data = df.iloc[0].to_dict()
                        user_data["Sleep_Hours"] = sleep
                        user_data["Family_History"] = fam_hx

                        st.session_state['latest_analysis'] = {
                            "vitals": user_data,
                            "overall_label": label,
                            "overall_prob": f"{overall_prob*100:.1f}%",
                            "cardio_prob": f"{cardio_prob*100:.1f}%",
                            "diabetes_prob": f"{diab_prob*100:.1f}%",
                            "weight_prob": f"{bmi_prob*100:.1f}%"
                        }
                        
                        st.markdown("---")
                        st.markdown("### 📈 Multi-Condition Probability Scores")
                        g1, g2, g3, g4 = st.columns(4)
                        with g1: st.plotly_chart(plot_custom_gauge(overall_prob, "Composite Index", "red"), use_container_width=True)
                        with g2: st.plotly_chart(plot_custom_gauge(cardio_prob, "Cardiovascular", "orange"), use_container_width=True)
                        with g3: st.plotly_chart(plot_custom_gauge(diab_prob, "Diabetes Risk", "purple"), use_container_width=True)
                        with g4: st.plotly_chart(plot_custom_gauge(bmi_prob, "Weight/Obesity Risk", "blue"), use_container_width=True)

                        # Compound Risk Detection Display
                        st.markdown("### 🧩 Detected Compound Risk Patterns")
                        patterns = detect_compound_patterns(bmi, act, sleep, bp, chol, fam_hx)
                        if patterns:
                            for p in patterns: st.error(p)
                        else:
                            st.success("✅ No critical compound risk patterns detected based on current inputs.")
                        
                        context = "General Health Advice"
                        if RAG_AVAILABLE:
                            try: context = rag_handler.get_rag_context(f"Cardio {cardio_prob} Diabetes {diab_prob} BMI {bmi}")
                            except: pass
                        
                        st.markdown("### 🎯 Prioritized Intervention Engine")
                        advice_prompt = f"""
                        Patient Vitals & History: {user_data}
                        Detected Compound Patterns: {patterns}
                        Risks: Cardio {cardio_prob*100}%, Diabetes {diab_prob*100}%, Weight/Obesity {bmi_prob*100}%
                        WHO Context: {context}
                        TASK: Provide condition-specific recommendations, addressing any detected compound patterns. Format into:
                        1. 🚨 HIGH-IMPACT IMMEDIATE ACTIONS (Break compound chains first).
                        2. 🛠️ LONG-TERM PREVENTIVE HABITS.
                        """
                        advice = get_gemini_response(advice_prompt)
                        st.info(advice)
                        
                        st.markdown("### 🔬 Recommended Lab Tests")
                        lab_prompt = f"Patient Risks: Cardio {cardio_prob*100}%, Diabetes {diab_prob*100}%, Weight/Obesity {bmi_prob*100}%. Vitals: {user_data}. Recommend 3 specific clinical lab tests targeting their highest compound risks."
                        lab_tests = get_gemini_response(lab_prompt)
                        st.warning(lab_tests)
                        
                        if FPDF_AVAILABLE:
                            pdf_bytes = create_pdf_report(user_data, label, cardio_prob, diab_prob, bmi_prob, advice, lab_tests)
                            st.download_button("📥 Download Comprehensive Report", pdf_bytes, "Compound_Risk_Report.pdf")

        with tab2:
            st.markdown("### 📁 Clinical Document Analysis")
            uploaded_file = st.file_uploader("Upload Medical PDF", type="pdf")
            if uploaded_file and st.button("🧠 Analyze Document"):
                with st.spinner("Extracting..."):
                    report_text = extract_pdf_text(uploaded_file)
                    ctx = rag_handler.get_rag_context(report_text[:200]) if RAG_AVAILABLE else ""
                    prompt = f"Role: Medical Analyst. Context: {ctx}. Text: {report_text}. Output: 1. Key Findings, 2. Compound Risk Identifications, 3. Prioritized Actions."
                    st.markdown(get_gemini_response(prompt))

        with tab3:
            st.markdown("### 💬 Empathic Clinical Chat")
            for msg in st.session_state['chat_history']:
                if msg['role'] == 'user':
                    st.chat_message("user").write(msg['content'])
                else:
                    if 'sentiment' in msg:
                        st.markdown(f"<div class='sentiment-badge'>Detected Mood: {msg['sentiment']}</div>", unsafe_allow_html=True)
                    st.chat_message("assistant").write(msg['content'])
            
            if p := st.chat_input("How are you feeling? Ask a health question..."):
                st.session_state['chat_history'].append({'role':'user', 'content':p})
                st.chat_message("user").write(p)
                
                with st.spinner("Analyzing text and sentiment..."):
                    sentiment_text, emoji = detect_sentiment(p)
                    sentiment_display = f"{sentiment_text} {emoji}"
                    
                    ctx = rag_handler.get_rag_context(p) if RAG_AVAILABLE else ""

                    patient_memory = ""
                    if st.session_state['latest_analysis']:
                        mem = st.session_state['latest_analysis']
                        patient_memory = f"\n[SYSTEM NOTE: The patient recently ran a health analysis. Vitals & History: {mem['vitals']}. Risks: Overall: {mem['overall_label']}, Cardio: {mem['cardio_prob']}, Diabetes: {mem['diabetes_prob']}, Weight/Obesity: {mem['weight_prob']}. Use this data directly.]"
                    
                    tone_instruction = f"The user is feeling {sentiment_text}. Adjust your tone accordingly (e.g., be highly empathetic and calming if anxious/in pain, informative if curious)."
                    ans = get_gemini_response(f"System: {tone_instruction} {patient_memory}\nContext: {ctx}\nQuestion: {p}")
                    
                    st.markdown(f"<div class='sentiment-badge'>Detected Mood: {sentiment_display}</div>", unsafe_allow_html=True)
                    st.chat_message("assistant").write(ans)
                    st.session_state['chat_history'].append({'role':'assistant', 'content':ans, 'sentiment': sentiment_display})

if __name__ == '__main__':
    main()