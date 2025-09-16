# chat.py (run with: python3 chat.py)
import json, random, numpy as np, pickle
from pathlib import Path
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from retriever import Retriever  # <- from root file

lemmatizer = WordNetLemmatizer()
ART_DIR = Path("artifacts")

# ---- load intent artifacts ----
INTENTS = json.load(open("intents.json", "r"))
WORDS   = pickle.load(open(ART_DIR / "words.pkl", "rb"))
CLASSES = pickle.load(open(ART_DIR / "classes.pkl", "rb"))
MODEL   = load_model(ART_DIR / "chatbot.keras")

# ---- load retriever ----
RETRIEVER = Retriever()

def tokenize(sentence):
    tokens, word = [], ""
    for ch in sentence:
        if ch.isalnum() or ch in ["'", "-"]:
            word += ch
        else:
            if word:
                tokens.append(word)
                word = ""
    if word:
        tokens.append(word)
    return tokens

def bow(sentence, vocab):
    tokens = [lemmatizer.lemmatize(w.lower()) for w in tokenize(sentence)]
    return np.array([1 if w in tokens else 0 for w in vocab], dtype=np.float32)

def predict_intent(sentence):
    vec = bow(sentence, WORDS).reshape(1, -1)
    probs = MODEL.predict(vec, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx])

def canned_response(tag):
    for intent in INTENTS["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return None

def format_citations(results):
    return "Sources: " + ", ".join(f"[{i}] {r['source']} ({r['score']:.2f})" for i, r in enumerate(results, 1))

def synthesize_from_passages(results, max_chars=400):
    out, used = [], 0
    for r in results:
        t = r["text"].strip()
        if not t:
            continue
        if used + len(t) > max_chars and used > 0:
            break
        out.append(t)
        used += len(t)
    return "\n\n".join(out)

# Prefer retrieval (stats docs) unless intent confidence is VERY high.
CONFIDENCE_INTENT = 0.90

if __name__ == "__main__":
    print("Smart FAQ Chatbot ready! Type 'quit' to exit.")
    while True:
        msg = input("You: ").strip()
        if msg.lower() in {"quit", "exit"}:
            break

        tag, conf = predict_intent(msg)

        if conf >= CONFIDENCE_INTENT:
            resp = canned_response(tag) or "Okay."
            print(f"Bot ({tag}, {conf:.2f}): {resp}")
            continue

        results = RETRIEVER.retrieve(msg, k=3)
        if not results:
            print("Bot: I’m not sure yet. Could you rephrase?")
            continue

        answer = synthesize_from_passages(results)
        cites = format_citations(results)
        print(f"Bot (retrieval): {answer}\n\n{cites}")
