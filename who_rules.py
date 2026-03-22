from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
WHO_GUIDELINES_PATH = BASE_DIR / "who_guidelines.txt"


def load_who_guidelines_text():
    if WHO_GUIDELINES_PATH.exists():
        return WHO_GUIDELINES_PATH.read_text(encoding="utf-8", errors="replace")
    return ""


WHO_GUIDELINES_TEXT = load_who_guidelines_text()


def evaluate_who_risk(age, bmi, systolic_bp, glucose, cholesterol, activity_score, sleep_hours=7):
    """
    WHO-inspired rule engine grounded in the local guideline text file.
    Returns a normalized score, risk band, and explanation flags.
    """
    score = 0
    flags = []

    if systolic_bp >= 160:
        score += 35
        flags.append("WHO high-risk blood pressure threshold reached (SBP >= 160 mmHg).")
    elif systolic_bp >= 140:
        score += 22
        flags.append("WHO hypertension range reached (SBP >= 140 mmHg).")
    elif systolic_bp >= 120:
        score += 10
        flags.append("Blood pressure is above optimal range.")

    if glucose >= 126:
        score += 25
        flags.append("Glucose is in the WHO/diabetes diagnostic range.")
    elif glucose >= 100:
        score += 12
        flags.append("Glucose is in the prediabetes range.")

    if cholesterol >= 310:
        score += 30
        flags.append("Total cholesterol is in the WHO high-risk range.")
    elif cholesterol >= 240:
        score += 18
        flags.append("Cholesterol is high.")
    elif cholesterol >= 200:
        score += 10
        flags.append("Cholesterol is borderline elevated.")

    if bmi >= 40:
        score += 22
        flags.append("BMI is in obesity class III.")
    elif bmi >= 35:
        score += 18
        flags.append("BMI is in obesity class II.")
    elif bmi >= 30:
        score += 14
        flags.append("BMI is in obesity class I.")
    elif bmi >= 25:
        score += 8
        flags.append("BMI is in the overweight range.")

    if activity_score < 4:
        score += 12
        flags.append("Physical activity is below WHO lifestyle guidance.")
    elif activity_score < 6:
        score += 6

    if sleep_hours < 6:
        score += 10
        flags.append("Sleep duration is below the healthy range.")
    elif sleep_hours < 7:
        score += 4

    if age >= 80:
        score += 12
        flags.append("Advanced age raises baseline cardiovascular risk.")
    elif age >= 60:
        score += 8
    elif age >= 50:
        score += 5

    normalized_score = max(0.0, min(100.0, float(score))) / 100.0

    if normalized_score >= 0.7:
        band = "Very High"
    elif normalized_score >= 0.45:
        band = "High"
    elif normalized_score >= 0.2:
        band = "Moderate"
    else:
        band = "Low"

    return {
        "score": normalized_score,
        "band": band,
        "flags": flags,
        "guideline_excerpt": WHO_GUIDELINES_TEXT[:1200],
    }


def who_label_from_features(row):
    result = evaluate_who_risk(
        age=row["Age"],
        bmi=row["BMI"],
        systolic_bp=row["Systolic_BP"],
        glucose=row["Glucose"],
        cholesterol=row["Cholesterol"],
        activity_score=row["Activity_Score"],
        sleep_hours=row.get("Sleep_Hours", 7),
    )
    return 1 if result["score"] >= 0.45 else 0
