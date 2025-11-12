import os
import requests
import joblib
import pandas as pd
import traceback
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from transformers import pipeline

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()
SERPAPI_KEY = os.getenv("SERPAPI_KEY")
if SERPAPI_KEY is None:
    print("❌ SerpApi key not found. Please check your .env file.")
    exit()

# ----------------------------
# Initialize Flask app
# ----------------------------
app = Flask(__name__, template_folder="templates")
CORS(app, origins=["http://localhost:3000"])  # Allow React/other frontend

# ----------------------------
# Load ML model
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "simplified_model.pkl")
print("Model path:", MODEL_PATH)

try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded successfully from: {MODEL_PATH}")
except FileNotFoundError:
    print(f"❌ Error: Model file not found at {MODEL_PATH}")
    model = None
except Exception as e:
    print("❌ Error loading model:", str(e))
    traceback.print_exc()
    model = None

# ----------------------------
# Recommendation mapping
# ----------------------------
recommendation_map = {
    "anomaly_detected": (
        "Do regular exercise, consider physiotherapy, visit a doctor, "
        "and practice yoga/meditation regularly."
    ),
    "normal": (
        "Maintain your current healthy habits, stay active, eat balanced meals, "
        "and practice mindfulness."
    )
}

# ----------------------------
# Initialize Hugging Face summarizer
# ----------------------------
summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small")

# ----------------------------
# SerpApi search function
# ----------------------------
def serpapi_search(query, num_results=3):
    results_text = ""
    search_url = f"https://serpapi.com/search.json?q={query}&num={num_results}&api_key={SERPAPI_KEY}"
    try:
        response = requests.get(search_url, timeout=10)
        data = response.json()
        if "organic_results" in data:
            for result in data["organic_results"]:
                snippet = result.get("snippet", "")
                if snippet:
                    results_text += snippet + " "
    except Exception as e:
        print(f"⚠ SerpApi error: {e}")
    return results_text

def summarize_text(text):
    if not text.strip():
        return "Sorry, could not fetch relevant information."
    if len(text) > 1000:
        text = text[:1000]  # keep input small for summarizer
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]['summary_text']

# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def index():
    # Serve frontend from templates/index.html
    return render_template("index.html")

# ML Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        input_data = request.get_json()
        print("RAW DATA:", input_data)

        df = pd.DataFrame([{
            "heart_rate_bpm": input_data.get("heart_rate_bpm", 0),
            "step_count": input_data.get("step_count", 0),
            "sleep_duration_hours": input_data.get("sleep_duration_hours", 0)
        }])
        print("DATAFRAME COLUMNS:", df.columns.tolist())

        prediction = model.predict(df)[0]
        recommendation = recommendation_map.get(
            prediction, "Maintain healthy habits, monitor your health regularly."
        )

        # Log output for debugging
        print(f"Prediction: {prediction}, Recommendation: {recommendation}")

        return jsonify({
            "prediction": prediction,
            "recommendation": recommendation
        })

    except Exception as e:
        print("❌ Error during prediction:", str(e))
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# Chatbot Q&A endpoint
@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "")
    snippets = serpapi_search(question)
    answer = summarize_text(snippets)

    # Log output for debugging
    print(f"Q: {question}\nA: {answer}")

    return jsonify({"answer": answer})

# ----------------------------
# Run app
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
