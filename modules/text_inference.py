from transformers import pipeline
nlp = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned")
def predict_text(text):
    res = nlp(text)[0]
    return res['label'], res['score']

