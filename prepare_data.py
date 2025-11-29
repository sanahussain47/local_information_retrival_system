import pandas as pd
import os

DATA_DIR = "data"  # your IR system data folder
os.makedirs(DATA_DIR, exist_ok=True)

df = pd.read_csv("C:/Users/Lenovo/Documents/IRTM project/project/data/Articles.csv", encoding='ISO-8859-1')  # change path accordingly

for i, row in df.iterrows():
    filename = f"doc{i+1}.txt"
    filepath = os.path.join(DATA_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(str(row['Article']))  # replace 'content' with the correct column name if different
