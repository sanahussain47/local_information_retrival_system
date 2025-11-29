import numpy as np


# queries format:
# queries = {
# "query text": ["relevant1.txt", "relevant2.txt"]
# }


from search import search, preprocess, vectorizer, tfidf_matrix, bm25_model, doc_ids
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity


def precision_at_k(relevant, retrieved, k):
    return len([d for d in retrieved[:k] if d in relevant]) / k


def recall_at_k(relevant, retrieved, k):
    return len([d for d in retrieved[:k] if d in relevant]) / len(relevant)


def average_precision(relevant, retrieved):
    score = 0
    hits = 0
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / len(relevant)


def evaluate_query(query, relevant_docs, k=10):
    q = preprocess(query)
    q_vec = vectorizer.transform([q])
    tfidf_scores = cosine_similarity(q_vec, tfidf_matrix)[0]
    bm25_scores = bm25_model.get_scores(q.split())
    combined = 0.7 * tfidf_scores + 0.3 * bm25_scores
    ranked = np.argsort(combined)[::-1]
    retrieved_docs = [doc_ids[i] for i in ranked[:k]]


    prec = precision_at_k(relevant_docs, retrieved_docs, k)
    rec = recall_at_k(relevant_docs, retrieved_docs, k)
    ap = average_precision(relevant_docs, retrieved_docs)


    rel_vector = [1 if doc in relevant_docs else 0 for doc in doc_ids]
    ndcg = ndcg_score([rel_vector], [combined])


    return prec, rec, ap, ndcg


print("Evaluation module loaded.")


# Define test queries and their relevant documents
queries = {
    "heart disease symptoms": ["doc1.txt", "doc7.txt"],
    "latest technology news": ["doc2.txt", "doc15.txt"]
}

# Loop over queries and evaluate
for query, relevant_docs in queries.items():
    prec, rec, ap, ndcg = evaluate_query(query, relevant_docs)
    print(f"Query: {query}")
    print(f"Precision@10: {prec:.2f}, Recall@10: {rec:.2f}, AP: {ap:.2f}, nDCG: {ndcg:.2f}\n")
