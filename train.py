import json, random, numpy as np, pickle
from pathlib import Path
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

lemmatizer = WordNetLemmatizer()

# ----- Load data -----
with open("intents.json", "r") as f:
    intents = json.load(f)

words = []
classes = []
documents = []  # (token_list, tag)
ignore_chars = ["?", "!", ".", ","]

def tokenize(sentence):
    # lightweight tokenizer to avoid extra NLTK downloads
    tokens = []
    word = ""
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

for intent in intents["intents"]:
    tag = intent["tag"]
    if tag not in classes:
        classes.append(tag)
    for pattern in intent["patterns"]:
        token_list = tokenize(pattern.lower())
        lemmas = [lemmatizer.lemmatize(w) for w in token_list if w not in ignore_chars]
        words.extend(lemmas)
        documents.append((lemmas, tag))

words = sorted(set(words))
classes = sorted(set(classes))

# ----- Build training data (bag of words) -----
X = []
y = []
for tokens, tag in documents:
    bag = [1 if w in tokens else 0 for w in words]
    X.append(bag)
    y.append(classes.index(tag))

X = np.array(X, dtype=np.float32)
y = to_categorical(np.array(y), num_classes=len(classes))

# ----- Define & train model -----
model = Sequential([
    Dense(128, input_shape=(len(words),), activation="relu"),
    Dropout(0.5),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(len(classes), activation="softmax"),
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.fit(X, y, epochs=150, batch_size=8, verbose=0)

# ----- Save artifacts -----
model.save("chatbot.keras")
with open("words.pkl", "wb") as f:
    pickle.dump(words, f)
with open("classes.pkl", "wb") as f:
    pickle.dump(classes, f)

print("✅ Trained and saved: chatbot.keras, words.pkl, classes.pkl")
