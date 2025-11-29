import os
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
from rank_bm25 import BM25Okapi


nltk.download('punkt')
nltk.download('stopwords')


DATA_DIR = "data"
INDEX_DIR = "indexes"
os.makedirs(INDEX_DIR, exist_ok=True)


stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [stemmer.stem(t) for t in tokens if t.isalnum() and t not in stop_words]
    return " ".join(tokens)


documents = []
doc_ids = []


for filename in os.listdir(DATA_DIR):
    if filename.endswith(".txt"):
        path = os.path.join(DATA_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        documents.append(preprocess(raw))
        doc_ids.append(filename)


vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)


bm25_corpus = [doc.split() for doc in documents]
bm25_model = BM25Okapi(bm25_corpus)


with open(os.path.join(INDEX_DIR, "tfidf.pkl"), "wb") as f:
    pickle.dump((vectorizer, tfidf_matrix, doc_ids), f)


with open(os.path.join(INDEX_DIR, "bm25.pkl"), "wb") as f:
    pickle.dump((bm25_model, bm25_corpus, doc_ids), f)


print("Indexing complete.")