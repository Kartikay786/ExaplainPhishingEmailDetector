import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

model_path = "./model/saved_model"

tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)

model.eval()

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)

    label = torch.argmax(probs).item()
    confidence = probs.max().item()

    return label, confidence