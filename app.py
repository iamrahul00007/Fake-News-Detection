from pathlib import Path

import joblib
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).parent
model = joblib.load(BASE_DIR / "fake_news_model.pkl")

app = Flask(__name__)


@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    content = f"{data.get('title', '')} {data.get('text', '')}".strip()

    if len(content.split()) < 3:
        return jsonify(error="Add a headline or a few sentences first."), 400

    return jsonify(
        label=str(model.predict([content])[0]),
        score=float(model.decision_function([content])[0]),
    )


@app.after_request
def allow_local_pages(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


if __name__ == "__main__":
    app.run(debug=True)
