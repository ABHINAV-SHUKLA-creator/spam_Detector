import math
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "spam_model.joblib"
_model = None


def _load():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(text: str, threshold: float = 0.5) -> dict:
    """Return label and spam score (0-1). Threshold is tunable."""
    model = _load()
    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba([text])[0][1])
    else:  # LinearSVC: squash decision function into 0-1
        score = 1 / (1 + math.exp(-float(model.decision_function([text])[0])))
    return {"label": "spam" if score >= threshold else "ham",
            "spam_score": round(score, 4)}


if __name__ == "__main__":
    import sys
    msg = " ".join(sys.argv[1:]) or "Congratulations! You won a free prize, click now"
    print(predict(msg))
