def preprocess(text):
    if not isinstance(text, str):
        return ""
    return text.lower().strip()