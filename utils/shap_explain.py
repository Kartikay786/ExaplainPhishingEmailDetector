import shap
import torch

def get_shap_explanation(model, tokenizer, text):

    def model_predict(texts):
        if isinstance(texts, str):
            texts = [texts]

        texts = [str(t) for t in texts]

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)

        return probs.detach().numpy()

    explainer = shap.Explainer(model_predict, shap.maskers.Text(tokenizer))
    shap_values = explainer([text])

    tokens = shap_values.data[0]
    values = shap_values.values[0][:, 1]

    word_importance = list(zip(tokens, values))

    # sort by importance
    word_importance = sorted(word_importance, key=lambda x: abs(x[1]), reverse=True)

    important_words = []

    for word, score in word_importance[:10]:
        score = abs(score)

        if score > 0.2:
            impact = "high"
        elif score > 0.05:
            impact = "medium"
        else:
            impact = "low"

        # remove special tokens
        if word in ["[CLS]", "[SEP]", "[PAD]"]:
            continue

        important_words.append({
            "word": str(word),
            "impact": impact
        })

    return important_words



def generate_reason(words):
    high_words = [w["word"] for w in words if w["impact"] == "high"]

    if len(high_words) == 0:
        return "The email does not contain strong phishing indicators."

    return f"This email is classified as phishing because it contains suspicious keywords like {', '.join(high_words[:3])}, which are commonly used in phishing attacks."