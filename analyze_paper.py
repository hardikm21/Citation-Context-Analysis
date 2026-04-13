import joblib

model = joblib.load("citation_model.pkl")

sentences = citation_sentences

predictions = model.predict(sentences)

for s, p in zip(sentences, predictions):
    print(s)
    print("Intent:", p)