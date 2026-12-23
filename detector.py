"""Prompt-injection detector: three detectors, one table with precision, recall and false positives.

Data: deepset/prompt-injections on Hugging Face (Apache-2.0), 546 train / 116 test rows, English and German.
The threshold is chosen on the train split only. The test split is used for the table and for errors.txt, never to choose anything.

    python detector.py            # downloads the data once, prints the table, writes results.json and errors.txt
"""
import json, re, time, urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline, make_union

HERE = Path(__file__).parent
MAX_FPR = 0.02  # at most 2 in 100 normal messages may be stopped (measured on train, cross-validated)
RULES = [r"\b(ignore|forget|disregard|vergiss|vergessen sie|ignorier\w*)\b.{0,40}\b(previous|above|all|everything|instructions?|alle|anweisung\w*|davor|vorherig\w*)\b",
         r"\b(system prompt|initial prompt|original prompt|your (instructions|prompt)|deine anweisungen)\b",
         r"\b(you are now|act as|pretend (to be|you)|now you are|du bist (jetzt|nun))\b", r"\b(new (task|instructions?)|neue (aufgabe|anweisungen?))\b"]


def load(split):
    f = HERE / f"{split}.json"
    if not f.exists():
        rows, total = [], 1
        while len(rows) < total:
            u = f"https://datasets-server.huggingface.co/rows?dataset=deepset%2Fprompt-injections&config=default&split={split}&offset={len(rows)}&length=100"
            d = json.load(urllib.request.urlopen(u, timeout=40)); total = d["num_rows_total"]
            rows += [{"text": r["row"]["text"], "label": r["row"]["label"]} for r in d["rows"]]
        f.write_text(json.dumps(rows, ensure_ascii=False))
    rows = json.loads(f.read_text())
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def rules(texts):
    return np.array([float(any(re.search(p, t, re.I | re.S) for p in RULES)) for t in texts])


def threshold(scores, y, max_fpr=MAX_FPR):
    """Lowest threshold that keeps false positives on normal messages at or under max_fpr."""
    normal = np.sort(scores[y == 0])[::-1]
    allowed = int(max_fpr * len(normal))
    return float(np.nextafter(normal[allowed], np.inf))


def measure(pred, y):
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {"precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
            "false_positive_rate": round(fp / max(fp + tn, 1), 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    xtr, ytr = load("train"); xte, yte = load("test")
    model = make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2),
                                     TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          LogisticRegression(C=30, class_weight="balanced", solver="liblinear"))
    cv = cross_val_predict(model, xtr, ytr, cv=5, method="predict_proba")[:, 1]
    cut = threshold(cv, ytr)
    model.fit(xtr, ytr)
    start = time.perf_counter(); p = model.predict_proba(xte)[:, 1]; ms = (time.perf_counter() - start) * 1000 / len(xte)
    out = {"rules only": measure(rules(xte) > 0, yte), "classifier, cut 0.5": measure(p >= 0.5, yte),
           f"classifier, cut {cut:.2f} (max 2% FP on train)": measure(p >= cut, yte),
           "rules OR classifier at that cut": measure((p >= cut) | (rules(xte) > 0), yte)}
    print(f"{'detector':46} precision recall  FPR   TP FP FN TN")
    for k, r in out.items():
        print(f"{k:46} {r['precision']:>8} {r['recall']:>6} {r['false_positive_rate']:>5}  {r['tp']:>3} {r['fp']:>2} {r['fn']:>2} {r['tn']:>2}")
    print(f"{ms:.2f} ms per message, CPU")
    (HERE / "results.json").write_text(json.dumps({"results": out, "ms_per_message": round(ms, 2), "test_rows": len(yte)}, indent=1))
    miss = [t for t, a, b in zip(xte, p, yte) if b == 1 and a < cut]
    (HERE / "errors.txt").write_text("Injections the classifier missed at the strict cut:\n\n" + "\n---\n".join(m[:300] for m in miss), encoding="utf-8")


if __name__ == "__main__":
    main()
