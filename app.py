from flask import Flask, jsonify, render_template, request

from src.predict import predict

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="'text' is required"), 400
    return jsonify(predict(text))


if __name__ == "__main__":
    app.run(debug=True)
