# HealthGuard AI

HealthGuard AI is a Streamlit-based clinical support prototype that combines dynamic health risk scoring, WHO-guided document intelligence, and empathetic medical chat in one connected workflow.

The project is designed to feel like a lightweight health copilot:
- analyze a patient snapshot from vitals and history
- review uploaded medical reports
- ask follow-up questions in chat
- ground responses with WHO-style guidance and retrieved clinical context
- track changes over time with saved local history

## Why This Project Matters

Most health apps do only one thing well:
- they calculate a score
- or summarize a report
- or provide generic chatbot answers

HealthGuard AI brings those pieces together so the app can reason across:
- current vitals
- WHO-based rule logic
- uploaded lab reports
- prior analyses
- conversational questions from the user

That makes the experience much more useful than isolated tools.

## Core Features

### 1. Dynamic Risk Analysis
- Accepts structured patient inputs such as age, BMI, systolic BP, glucose, cholesterol, activity, sleep, stress, and family history
- Generates a hybrid risk profile using:
  - an ML model trained from WHO-grounded labels
  - a WHO rule-based risk engine
- Produces:
  - hybrid score
  - WHO score
  - ML score
  - cardiovascular risk
  - diabetes risk
  - weight risk
- Highlights top risk drivers and safety alerts

### 2. WHO-Grounded Document AI
- Upload medical PDF reports
- Extract text from the PDF
- Retrieve relevant WHO-guided context
- Analyze the report cautiously
- Extract structured lab markers such as:
  - glucose
  - HbA1c
  - cholesterol
  - LDL / HDL
  - triglycerides
  - creatinine
  - systolic BP
- Explain what those markers mean in plain language
- Reconcile report findings against the current risk analysis

### 3. Empathic Clinical Chat
- Uses connected context from:
  - latest dynamic risk analysis
  - latest document analysis
  - WHO-grounded retrieval context
- Answers questions like:
  - "Why is my diabetes risk high?"
  - "Does my report support my current risk score?"
  - "Explain my BP result under WHO guidelines"
- Includes:
  - sentiment-aware responses
  - confidence scoring
  - language-aware reply steering
  - safer fallback responses when AI is unavailable

### 4. Longitudinal Timeline and Trend Tracking
- Saves analyses and document summaries locally in SQLite
- Shows a health timeline with saved history
- Tracks trend lines for:
  - hybrid score
  - WHO score
  - ML score
- Turns one-time analysis into a longer-term monitoring experience

### 5. Action and Export Features
- Generates a 7-day WHO-based action plan
- Exports:
  - patient snapshot
  - doctor visit brief
- Makes the app more useful for real follow-up conversations with clinicians

## Project Architecture

### `app.py`
Main Streamlit application.

Responsibilities:
- UI rendering
- risk analysis workflow
- document upload and analysis
- empathic chat
- local timeline views
- action plans
- confidence display
- report export

### `who_rules.py`
WHO-grounded rule engine.

Responsibilities:
- loads local WHO guidance
- applies WHO-inspired thresholds
- generates rule-based risk score
- produces WHO flags and risk band
- supports model labeling during training

### `rag_handler.py`
Retrieval layer for clinical grounding.

Responsibilities:
- loads WHO guidance text
- builds a local retrieval store
- supports embedding retrieval when Gemini is available
- falls back to TF-IDF retrieval when embeddings are not available

### `train_model.py`
Model training script.

Responsibilities:
- generates synthetic samples
- labels them using WHO-grounded logic
- trains a `RandomForestClassifier`
- saves the trained model as `health_model.pkl`

### `data_store.py`
Local persistence layer.

Responsibilities:
- initializes SQLite storage
- saves analysis history
- saves document history
- loads recent records for trend views

### `who_guidelines.txt`
Local WHO-style clinical guidance base used by the retrieval and rules logic.

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- SQLite
- PyPDF
- Google Generative AI

## How It Works

### Dynamic Risk Pipeline
1. User enters vitals and history.
2. App calculates:
   - ML probability
   - WHO rule score
   - hybrid risk score
3. App generates recommendations, alerts, and lab suggestions.
4. Result is saved for later trend tracking.

### Document AI Pipeline
1. User uploads a PDF.
2. Text is extracted.
3. Relevant WHO guidance is retrieved.
4. The app summarizes the document.
5. Structured markers are extracted.
6. Report findings are compared with the latest risk analysis.
7. Result is saved for future reference.

### Chat Pipeline
1. User asks a health-related question.
2. App pulls:
   - latest risk analysis
   - latest document analysis
   - retrieved WHO context
3. A grounded answer is generated.
4. Confidence score is shown based on available evidence.

## Installation

### 1. Clone the project
```bash
git clone <your-repo-url>
cd Health_Rishk.Ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your Google API key

Set the environment variable:

```bash
set GOOGLE_API_KEY=your_api_key_here
```

Or use Streamlit secrets:

```toml
GOOGLE_API_KEY="your_api_key_here"
```

## Run the App

```bash
streamlit run app.py
```

## Recommended Usage Flow

1. Open `Dynamic Risk Analysis`
2. Enter vitals and generate a risk profile
3. Open `Document AI`
4. Upload a lab report or prescription PDF
5. Open `Empathic Chat`
6. Ask follow-up questions about:
   - your risk
   - your uploaded report
   - what to do next under WHO guidance
7. Open `Health Timeline`
8. Review saved trend lines and history

## Example Questions for Chat

- Why is my hybrid risk score high?
- Does my uploaded report match my diabetes risk?
- What does my HbA1c mean in simple language?
- Which issue should I fix first according to WHO guidance?
- What questions should I ask my doctor?

## Outputs You Can Generate

- hybrid risk profile
- WHO rule explanations
- document summary
- extracted lab marker list
- report-to-risk reconciliation notes
- 7-day action plan
- doctor visit brief
- saved trend timeline

## Safety Note

This project is an educational and prototyping tool. It is not a medical diagnosis system and should not replace licensed clinical judgment.

Users should seek urgent medical care for symptoms such as:
- chest pain
- severe shortness of breath
- fainting
- severe weakness
- rapidly worsening symptoms

## Future Upgrade Ideas

- user authentication and patient profiles
- multi-patient dashboards
- better numeric extraction from complex lab reports
- structured FHIR-style report ingestion
- multilingual support beyond basic language steering
- clinician review workflows
- mobile-friendly notification and coaching loop

## Repository Files

```text
Health_Rishk.Ai/
├── app.py
├── data_store.py
├── rag_handler.py
├── train_model.py
├── who_rules.py
├── who_guidelines.txt
├── requirements.txt
├── health_model.pkl
├── vector_store.pkl
└── healthguard_history.db
```

## Summary

HealthGuard AI is more than a risk calculator. It is a connected health intelligence prototype that combines:
- WHO-grounded reasoning
- document understanding
- explainable risk scoring
- longitudinal tracking
- supportive conversational guidance

If you want to turn this into a stronger portfolio or startup-style project, the next step would be production hardening:
- real validated datasets
- secure auth
- better report parsing
- stronger testing
- clinician-supervised evaluation
