# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import torch
# from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
# import os

# # -------------------------------
# # APP
# # -------------------------------
# app = Flask(__name__)
# CORS(app)

# # -------------------------------
# # PATH CHECK (ABSOLUTE SAFE)
# # -------------------------------
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODEL_PATH = os.path.join(BASE_DIR, "model")
# TOKENIZER_PATH = os.path.join(BASE_DIR, "model/tokenizer")
# LABELS_PATH = os.path.join(BASE_DIR, "model/labels.txt")

# # -------------------------------
# # LOAD TOKENIZER & MODEL
# # -------------------------------
# tokenizer = DistilBertTokenizerFast.from_pretrained(TOKENIZER_PATH)
# model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
# model.eval()

# # -------------------------------
# # LOAD LABELS
# # -------------------------------
# with open(LABELS_PATH, "r", encoding="utf-8") as f:
#     LABELS = [line.strip() for line in f.readlines()]

# # -------------------------------
# # RECOMMENDATION DATA (STATIC)
# # -------------------------------
# RECOMMENDATIONS = {
#     "Normal": {
#         "severity": "low",
#         "color": "green",
#         "message": "You are emotionally stable. Keep following a healthy lifestyle 🌿",
#         "yoga": "Morning walk, stretching",
#         "diet": "Balanced diet, fruits",
#         "image": "https://images.unsplash.com/photo-1506126613408-eca07ce68773"
#     },
#     "Anxiety": {
#         "severity": "medium",
#         "color": "yellow",
#         "message": "Try to slow down and focus on calm breathing 💛",
#         "yoga": "Anulom Vilom, deep breathing",
#         "diet": "Herbal tea, fruits",
#         "image": "https://images.unsplash.com/photo-1507537297725-24a1c029d3ca"
#     },
#     "Stress": {
#         "severity": "medium",
#         "color": "orange",
#         "message": "Take breaks and reduce workload 🧡",
#         "yoga": "Neck stretch, meditation",
#         "diet": "Light meals, hydration",
#         "image": "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee"
#     },
#     "Depression": {
#         "severity": "high",
#         "color": "orange",
#         "message": "You matter. Small steps every day help 💙",
#         "yoga": "Child pose, slow breathing",
#         "diet": "Warm food, nuts",
#         "image": "https://images.unsplash.com/photo-1526318472351-c75fcf070305"
#     },
#     "Bipolar": {
#         "severity": "high",
#         "color": "purple",
#         "message": "Maintain routine and emotional balance 💜",
#         "yoga": "Mindfulness meditation",
#         "diet": "Consistent meals",
#         "image": "https://images.unsplash.com/photo-1500534314209-a26db0f5cdd8"
#     },
#     "Personality disorder": {
#         "severity": "high",
#         "color": "blue",
#         "message": "Self-awareness and consistency are important 💠",
#         "yoga": "Grounding meditation",
#         "diet": "Structured meal plan",
#         "image": "https://images.unsplash.com/photo-1517836357463-d25dfeac3438"
#     },
#     "Suicidal": {
#         "severity": "critical",
#         "color": "red",
#         "message": "Please seek immediate help. You are not alone ❤️",
#         "yoga": "Guided grounding breathing",
#         "diet": "Warm fluids only",
#         "image": "https://images.unsplash.com/photo-1496307042754-b4aa456c4a2d",
#         "helpline": {
#             "India": "+91-9820466726",
#             "Emergency": "112"
#         }
#     }
# }

# # -------------------------------
# # PREDICT ROUTE
# # -------------------------------
# @app.route("/predict", methods=["POST"])
# def predict():
#     data = request.get_json()
#     text = data.get("text", "").strip()

#     if not text:
#         return jsonify({"error": "Empty input"}), 400

#     inputs = tokenizer(
#         text,
#         return_tensors="pt",
#         truncation=True,
#         padding=True,
#         max_length=128
#     )

#     with torch.no_grad():
#         outputs = model(**inputs)

#     probs = torch.softmax(outputs.logits, dim=1)
#     pred_id = torch.argmax(probs, dim=1).item()

#     prediction = LABELS[pred_id]
#     confidence = round(probs[0][pred_id].item(), 3)

#     # ❗ VERY LIMITED SAFETY RULE (NO OVER-BIAS)
#     suicide_keywords = [
#         "kill myself", "want to die", "end my life",
#         "commit suicide", "no reason to live"
#     ]

#     if any(k in text.lower() for k in suicide_keywords):
#         prediction = "Suicidal"
#         confidence = 0.99

#     return jsonify({
#         "prediction": prediction,
#         "confidence": confidence,
#         "details": RECOMMENDATIONS.get(prediction, {})
#     })

# # -------------------------------
# # RUN
# # -------------------------------
# if __name__ == "__main__":
#     app.run(host="127.0.0.1", port=5001)

print("start")
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)
CORS(app)

# ---------- CONFIG ----------
MODEL_DIR = "./model"
TOKENIZER_DIR = "./model/tokenizer"

LABELS = [
    "Anxiety",
    "Bipolar",
    "Depression",
    "Normal",
    "Personality disorder",
    "Stress",
    "Suicidal"
]

# ---------- LOAD MODEL ----------
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    num_labels=len(LABELS)
)

model.eval()

# ---------- RULE BASED SAFETY ----------
HIGH_RISK = [
    "suicide",
    "kill myself",
    "want to die",
    "end my life",
    "i want to die"
]

# ---------- API ----------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    # 🔴 SAFETY OVERRIDE
    for phrase in HIGH_RISK:
        if phrase in text.lower():
            return jsonify({
                "label": "Suicidal",
                "confidence": 1.0
            })

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred_id = torch.argmax(probs).item()
        confidence = probs[0][pred_id].item()

    return jsonify({
        "label": LABELS[pred_id],
        "confidence": round(confidence, 4)
    })


if __name__ == "__main__":
    print("🚀 Backend running at http://127.0.0.1:5001")
    app.run(port=5001)
