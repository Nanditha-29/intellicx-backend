from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = FastAPI(title="IntelliCX Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------
# NLTK setup
# ----------------------------
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

stop_words = set(stopwords.words("english"))

negation_words = {
    "no", "nor", "not", "don't", "didn't", "doesn't", "won't", "wouldn't",
    "shouldn't", "couldn't", "can't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "needn't", "mustn't", "mightn't"
}
stop_words = stop_words - negation_words

lemmatizer = WordNetLemmatizer()

def expand_contractions(text: str) -> str:
    contractions = {
        "n't": " not",
        "'re": " are",
        "'s": " is",
        "'d": " would",
        "'ll": " will",
        "'t": " not",
        "'ve": " have",
        "'m": " am"
    }
    for key, value in contractions.items():
        text = re.sub(key, value, text)
    return text

def clean_text(text: str) -> str:
    text = text.lower()
    text = expand_contractions(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)

# ----------------------------
# Load trained sentiment model
# ----------------------------
sentiment_model = pickle.load(
    open(os.path.join(BASE_DIR, "sentiment_model.pkl"), "rb")
)
tfidf_vectorizer = pickle.load(
    open(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"), "rb")
)

# ----------------------------
# Request body schemas
# ----------------------------
class SentimentInput(BaseModel):
    text: str

class SegmentInput(BaseModel):
    age: float
    annual_income: float
    spending_score: float

class ChurnInput(BaseModel):
    tenure: float
    monthly_charges: float
    total_charges: float
    support_calls: float
    usage_frequency: float
    payment_delay: float

# ----------------------------
# Helper functions
# ----------------------------
def simple_segment(age: float, annual_income: float, spending_score: float):
    if annual_income >= 80000 and spending_score >= 70000:
        return 0, "High Value Customers"
    elif spending_score < 30000:
        return 1, "Low Engagement Customers"
    else:
        return 2, "Regular Customers"

def simple_churn(tenure, total_charges, support_calls, usage_frequency, payment_delay):
    risk_score = 0

    if tenure < 12:
        risk_score += 1
    if support_calls >= 3:
        risk_score += 1
    if payment_delay >= 2:
        risk_score += 1
    if usage_frequency < 5:
        risk_score += 1
    if total_charges < 500:
        risk_score += 1

    prediction = "Yes" if risk_score >= 3 else "No"

    if risk_score >= 4:
        action = "High priority retention support, discount offers, and proactive engagement are recommended."
    elif risk_score >= 2:
        action = "Monitor the customer closely and improve support quality with targeted offers."
    else:
        action = "Customer appears stable. Continue regular engagement and loyalty communication."

    return prediction, risk_score, action

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
def home():
    return {"message": "IntelliCX backend is running successfully"}

@app.post("/predict/sentiment")
def predict_sentiment(data: SentimentInput):

    text = data.text.strip()
    lowered = text.lower()   # ✅ IMPORTANT

    negation_rules = {
        # Neutral
        "not bad": "Neutral",
        "not too bad": "Neutral",
        "not so bad": "Neutral",
        "not great": "Neutral",
        "not terrible": "Neutral",
        "not amazing": "Neutral",

        # Negative
        "not good": "Negative",
        "not happy": "Negative",
        "not satisfied": "Negative",
        "not impressed": "Negative",

        # Positive
        "not unhappy": "Positive",
        "not disappointed": "Positive",
        "not dissatisfied": "Positive",
    }

    # 🔥 Loop inside function
    for phrase, sentiment in negation_rules.items():
        if phrase in lowered:
            return {
                "sentiment": sentiment,
                "input_text": text,
                "cleaned_text": clean_text(text)
            }

    # 👇 OUTSIDE loop
    cleaned = clean_text(text)

    vector = tfidf_vectorizer.transform([cleaned])
    pred = sentiment_model.predict(vector)[0]

    label_map = {
        0: "Negative",
        1: "Positive"
    }

    sentiment = label_map.get(pred, str(pred))

    return {
        "sentiment": sentiment,
        "input_text": text,
        "cleaned_text": cleaned
    }

@app.post("/predict/segment")
def predict_segment(data: SegmentInput):
    cluster, segment = simple_segment(
        data.age,
        data.annual_income,
        data.spending_score
    )
    return {
        "cluster": cluster,
        "segment": segment
    }

@app.post("/predict/churn")
def predict_churn(data: ChurnInput):
    prediction, risk_score, action = simple_churn(
        data.tenure,
        data.total_charges,
        data.support_calls,
        data.usage_frequency,
        data.payment_delay
    )
    return {
        "prediction": prediction,
        "risk_score": risk_score,
        "recommended_action": action
    }