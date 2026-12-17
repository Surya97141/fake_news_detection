"""Flask version of the app: a single page plus a JSON endpoint.

    python app.py            then open http://127.0.0.1:5000
    curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
         -d '{"text": "..."}'
"""

from flask import Flask, jsonify, render_template, request

from detector import predict

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(silent=True)
    if not data or not isinstance(data.get("text"), str):
        return jsonify({"error": "Send JSON with a 'text' field."}), 400
    try:
        return jsonify(predict(data["text"]))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
