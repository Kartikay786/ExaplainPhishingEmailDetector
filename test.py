from model.predict import predict

text = "Your account is suspended. Click here to verify."

label, confidence = predict(text)

print("Prediction:", "Phishing" if label else "Legit")
print("Confidence:", confidence)