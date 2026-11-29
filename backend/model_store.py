import os
import pickle

_models = {}

def load_all():
    global _models
    model_dir = "saved_models"
    files = {
        "sentiment": "sentiment_model.pkl",
        "skill_matcher": "skill_matcher.pkl",
        "chatbot": "chatbot.pkl",
    }
    for key, fname in files.items():
        path = os.path.join(model_dir, fname)
        if os.path.exists(path):
            with open(path, "rb") as f:
                _models[key] = pickle.load(f)
        else:
            _models[key] = None

def get(name):
    return _models.get(name)

def status():
    return {k: (v is not None) for k, v in _models.items()}