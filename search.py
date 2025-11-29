import pickle
import numpy as np
import nltk
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK resources (if not already downloaded)
nltk.download('punkt')
nltk.download('stopwords')

# Paths
INDEX_DIR = "indexes"

# Preprocessing tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# Preprocess function
def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [stemmer.stem(t) for t in tokens if t.isalnum() and t not in stop_words]
    return " ".join(tokens)

# Load TF-IDF and BM25 indexes
with open(f"{INDEX_DIR}/tfidf.pkl", "rb") as f:
    vectorizer, tfidf_matrix, doc_ids = pickle.load(f)

with open(f"{INDEX_DIR}/bm25.pkl", "rb") as f:
    bm25_model, bm25_corpus, doc_ids2 = pickle.load(f)

# Search function
def search(query, top_k=10):
    q = preprocess(query)
    q_vec = vectorizer.transform([q])  # <-- THIS DEFINES q_vec

    tfidf_scores = cosine_similarity(q_vec, tfidf_matrix)[0]
    bm25_scores = bm25_model.get_scores(q.split())

    final_scores = 0.7 * tfidf_scores + 0.3 * bm25_scores
    ranked = np.argsort(final_scores)[::-1][:top_k]

    print("\nTop results:\n")
    for idx in ranked:
        print(doc_ids[idx], " | Score:", float(final_scores[idx]))

# Main block to run from command line
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Please provide a search query in quotes.")
    else:
        query = " ".join(sys.argv[1:])
        search(query)
