"""Count GPT-2 tokens for every CLZ strategy text (Idee 6). No pandas/numpy needed.

Input : data/gate1/clz_texts_all.csv   (item_id, text)  - built by Claude from signal_labels + Yan-Zheng
Output: data/gate1/clz_tokens_all.csv  (item_id, n_tokens)
The token count is used to match negatives to positives (G1-A) on length as the model sees it.

Usage: python code/count_tokens.py
"""
import csv
import tiktoken

enc = tiktoken.get_encoding("gpt2")
with open("data/gate1/clz_texts_all.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
with open("data/gate1/clz_tokens_all.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item_id", "n_tokens"])
    for r in rows:
        w.writerow([r["item_id"], len(enc.encode(r["text"]))])
print(f"wrote data/gate1/clz_tokens_all.csv ({len(rows)} rows)")
