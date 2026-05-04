from fastapi import FastAPI
from pydantic import BaseModel
from model.predict import predict
from utils.shap_explain import get_shap_explanation, generate_reason
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = FastAPI()

# Load model once
model_path = "./model/saved_model"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)

# Request schema
class EmailRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Phishing Detection API Running"}

@app.post("/predict")
def predict_api(request: EmailRequest):
    text = request.text

    label, confidence = predict(text)

    important_words = get_shap_explanation(model, tokenizer, text)
    reason = generate_reason(important_words)

    return {
        "prediction": "Phishing" if label == 1 else "Legit",
        "confidence": round(confidence, 3),
        "reason": reason,
        "shap": important_words
    }