import os
from pathlib import Path

import joblib
import numpy as np
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
VECTOR_DB_PATH = BASE_DIR / "vector_store.pkl"
WHO_GUIDELINES_PATH = BASE_DIR / "who_guidelines.txt"

FALLBACK_KNOWLEDGE_BASE = [
    "Cardiovascular disease prevention includes regular physical activity, blood pressure control, lower sodium intake, and cholesterol management.",
    "Type 2 diabetes prevention focuses on weight management, reducing refined carbohydrates, increasing fiber intake, and monitoring fasting glucose.",
    "BMI above 30 is associated with obesity-related risk, and sleep below 6 hours can worsen metabolic and cardiovascular health.",
    "Sustained systolic blood pressure at or above 140 mmHg requires prompt medical review and lifestyle intervention.",
    "Adults generally benefit from at least 150 minutes of moderate physical activity each week and about 7 hours of sleep per night."
]


def load_guideline_chunks():
    if WHO_GUIDELINES_PATH.exists():
        text = WHO_GUIDELINES_PATH.read_text(encoding="utf-8", errors="replace")
        sections = [section.strip() for section in text.split("\n\n") if section.strip()]
        if sections:
            return sections
    return FALLBACK_KNOWLEDGE_BASE


CLINICAL_KNOWLEDGE_BASE = load_guideline_chunks()


def get_embedding(text):
    """Generate an embedding when a Gemini API key is available."""
    try:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            return None

        genai.configure(api_key=api_key)
        result = genai.embed_content(
            model="models/embedding-001",
            content=text,
            task_type="retrieval_document",
            title="Clinical Context",
        )
        return result["embedding"]
    except Exception:
        return None


def build_vector_store():
    """Persist either semantic embeddings or a TF-IDF fallback index."""
    db = {"chunks": CLINICAL_KNOWLEDGE_BASE}

    embeddings = []
    for chunk in CLINICAL_KNOWLEDGE_BASE:
        emb = get_embedding(chunk)
        if emb:
            embeddings.append(emb)

    if len(embeddings) == len(CLINICAL_KNOWLEDGE_BASE):
        db["backend"] = "embedding"
        db["embeddings"] = embeddings
    else:
        vectorizer = TfidfVectorizer(stop_words="english")
        db["backend"] = "tfidf"
        db["vectorizer"] = vectorizer
        db["matrix"] = vectorizer.fit_transform(CLINICAL_KNOWLEDGE_BASE)

    joblib.dump(db, VECTOR_DB_PATH)
    return db


def load_vector_store():
    if VECTOR_DB_PATH.exists():
        try:
            return joblib.load(VECTOR_DB_PATH)
        except Exception:
            pass
    return build_vector_store()


def get_rag_context(query, top_k=2):
    """Return the most relevant guideline snippets for a query."""
    try:
        db = load_vector_store()

        if db.get("backend") == "embedding":
            query_emb = get_embedding(query)
            if query_emb:
                query_vec = np.array(query_emb).reshape(1, -1)
                doc_vecs = np.array(db["embeddings"])
                similarities = cosine_similarity(query_vec, doc_vecs)[0]
            else:
                db = build_vector_store()
        if db.get("backend") == "tfidf":
            query_matrix = db["vectorizer"].transform([query])
            similarities = cosine_similarity(query_matrix, db["matrix"])[0]

        top_indices = np.argsort(similarities)[-top_k:][::-1]
        context_chunks = [db["chunks"][i] for i in top_indices if similarities[i] > 0]

        if not context_chunks:
            context_chunks = db["chunks"][:top_k]

        return "\n\n".join(context_chunks)
    except Exception:
        return "Standard clinical prevention guidance applies: monitor abnormal vitals, prioritize lifestyle optimization, and seek clinician review for persistent abnormalities."
