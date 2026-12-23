#!/usr/bin/env python3
"""Score model predictions against the held-out eval set.

Eval JSONL: instruction/input/output. Predictions JSONL: output (same order),
or instruction/output matched by instruction. Reports exact match and token F1.
Run it on the base model and again on the tuned model: the pair is the proof.
"""
import argparse, json, re
from collections import Counter
from pathlib import Path

def tokens(s): return re.findall(r"\w+", s.lower())
def f1(pred, ref):
    p, r = Counter(tokens(pred)), Counter(tokens(ref))
    if not p or not r: return 0.0
    overlap = sum((p & r).values())
    if not overlap: return 0.0
    prec, rec = overlap/sum(p.values()), overlap/sum(r.values())
    return 2*prec*rec/(prec+rec)

def score(eval_rows, pred_rows):
    by_ins = {p.get("instruction"): p.get("output","") for p in pred_rows if p.get("instruction")}
    scores, exact = [], 0
    for i, row in enumerate(eval_rows):
        pred = by_ins.get(row["instruction"])
        if pred is None:
            pred = pred_rows[i].get("output","") if i < len(pred_rows) else ""
        scores.append(f1(pred, row["output"]))
        exact += pred.strip().lower() == row["output"].strip().lower()
    n = len(eval_rows)
    return {"eval_rows": n, "exact_match": exact,
            "exact_match_rate": round(exact/n, 4) if n else 0,
            "mean_token_f1": round(sum(scores)/n, 4) if n else 0}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("eval"); ap.add_argument("predictions")
    a = ap.parse_args()
    load = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(score(load(a.eval), load(a.predictions)), indent=2))

if __name__ == "__main__":
    main()
