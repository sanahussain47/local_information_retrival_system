# Local Information Retrieval System
The dataset can be access from here https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles


## Installation

pip install scikit-learn numpy nltk rank-bm25
python -m nltk.downloader punkt
python -m nltk.downloader stopwords

## How to Run Indexing

python index.py

## How to Run Search

python search.py "your query here"

## How to Run Evaluation
Edit evaluation.py and add your queries + relevant documents.
Then run:

python evaluation.py
This system uses:
- TF-IDF + cosine similarity
- BM25 probabilistic scoring
- Hybrid ranking
- Precision, Recall, MAP, nDCG for evaluation

After running python search.py "heart disease systems" on cmd

gives



<img width="1028" height="531" alt="image" src="https://github.com/user-attachments/assets/1600cc64-b834-49ff-9fa2-c8e0bba91f27" />

