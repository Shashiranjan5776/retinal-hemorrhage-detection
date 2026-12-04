import os
from flask import Flask, render_template, request, jsonify
from detector import detect_hemorrhages, generate_sample_fundus_bytes

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No image file provided."}), 400
    try:
        return jsonify(detect_hemorrhages(request.files["file"].read()))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/sample", methods=["GET"])
def sample():
    try:
        return jsonify(detect_hemorrhages(generate_sample_fundus_bytes()))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
