# 📊 Smart FAQ Chatbot (Statistics Edition)

A hybrid chatbot that combines:
- **Intent classification** with TensorFlow/Keras
- **Retrieval-Augmented Generation (RAG)** with Sentence-BERT
- Answers with **citations** from a `/data` knowledge base

### Features
- Ask about statistics concepts (p-value, CLT, bootstrap, etc.)
- Retrieves relevant chunks from Markdown/JSONL/TXT notes
- Falls back to intent model for canned responses

### Setup
```bash
pip install -r requirements.txt
python scripts/build_index.py
python chat.py


You: what is a p-value?
Bot (retrieval): A p-value is the probability...
Sources: [1] faq.md (0.87)
