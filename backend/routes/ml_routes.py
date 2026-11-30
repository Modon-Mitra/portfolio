from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

import model_store

router = APIRouter()


class SkillQuery(BaseModel):
    job_role: str = Field(min_length=1, max_length=200)


class SentimentQuery(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class ChatQuery(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _need(key: str):
    model = model_store.get(key)
    if model is None:
        raise HTTPException(status_code=503, detail="This AI model is unavailable right now.")
    return model


# ── SKILL MATCH ──
@router.post("/skill-match")
def skill_match(query: SkillQuery):
    m = _need("skill_matcher")
    vec = m["vectorizer"].transform([query.job_role])
    sims = cosine_similarity(vec, m["skill_vectors"])[0]
    ranked = sorted(zip(m["skill_names"], sims), key=lambda x: x[1], reverse=True)[:6]
    matches = [{"skill": name, "score": min(round(float(score) * 120), 98)}
               for name, score in ranked if score > 0.03]
    return {"matches": matches, "role": query.job_role}


# ── SENTIMENT ──
@router.post("/sentiment")
def analyze_sentiment(query: SentimentQuery):
    m = _need("sentiment")
    pred = str(m.predict([query.text])[0])
    score = float(max(m.predict_proba([query.text])[0]))
    return {"sentiment": pred, "score": round(score, 3)}


# ── CHATBOT ──
@router.post("/chat")
def chatbot(query: ChatQuery):
    m = _need("chatbot")
    vec = m["vectorizer"].transform([query.question.lower()])
    sims = cosine_similarity(vec, m["question_vectors"])[0]
    best = int(sims.argmax())
    if sims[best] < 0.12:
        return {"answer": "I'm not sure about that one! You can ask Abhijeet directly at abhijeetsengupta30@gmail.com"}
    return {"answer": m["answers"][best]}


# ── INTEREST PREDICTOR ──
@router.post("/predict-interest")
def predict_interest(data: dict):
    clicks = data.get("clicks", {})
    if not clicks:
        return {"predicted_interest": "General"}
    top = max(clicks, key=clicks.get)
    mapping = {
        "projects": "Project Collaboration",
        "ml-tools": "AI / ML Integration",
        "certificates": "Academic Background",
        "about": "General Profile",
        "comments": "Networking",
    }
    return {"predicted_interest": mapping.get(top, "General Interest")}
