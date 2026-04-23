import sys
import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
MODEL_PATH = os.path.join(script_dir, "models", "best_model")
label_map = {
    0: "Anxiety",
    1: "Bipolar",
    2: "Depression",
    3: "Normal",
    4: "Personality Disorder",
    5: "Stress",
    6: "Suicidal"
}

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# Load tokenizer and model once, not per request
try:
    sys.stderr.write(f"[predict_service] loading model from {MODEL_PATH}\n")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    sys.stderr.write(f"[predict_service] model loaded on {device}\n")
except Exception as e:
    sys.stderr.write(f"[predict_service] model_load_failed: {e}\n")
    print(json.dumps({"error": f"model_load_failed: {e}"}), flush=True)
    sys.exit(1)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue

    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        print(json.dumps({"error": "invalid_input"}), flush=True)
        continue

    message = data.get("message", "")
    if not isinstance(message, str) or not message.strip():
        print(json.dumps({"error": "invalid_input"}), flush=True)
        continue

    try:
        inputs = tokenizer(
            message,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        prediction_id = torch.argmax(outputs.logits, dim=-1).item()
        prediction_label = label_map.get(prediction_id, "unknown")
        print(json.dumps({"prediction": prediction_label}), flush=True)
    except Exception as e:
        print(json.dumps({"error": f"prediction_failed: {e}"}), flush=True)
