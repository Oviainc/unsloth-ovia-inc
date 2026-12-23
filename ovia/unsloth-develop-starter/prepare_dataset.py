#!/usr/bin/env python3
"""Validate, dedupe and split instruction data for a local fine tune.

Input: JSONL rows with instruction/output (input optional), or messages.
Output: train.jsonl, eval.jsonl and stats.json in the output folder.
No row is invented, rewritten or silently dropped: rejects are counted
with reasons in stats.json.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s.-]?){9,}\d(?!\d)")

def normalise(row):
    if isinstance(row.get("messages"), list):
        msgs = row["messages"]
        user = next((m.get("content","") for m in msgs if m.get("role")=="user"), "")
        asst = next((m.get("content","") for m in msgs if m.get("role")=="assistant"), "")
        if not user.strip() or not asst.strip():
            return None, "messages missing user or assistant content"
        return {"instruction": user.strip(), "input": "", "output": asst.strip()}, None
    ins, out = str(row.get("instruction","")).strip(), str(row.get("output","")).strip()
    if not ins or not out:
        return None, "missing instruction or output"
    return {"instruction": ins, "input": str(row.get("input","")).strip(), "output": out}, None

def prepare(rows, eval_fraction=0.2):
    kept, rejects, seen = [], {}, set()
    flags = {"email_like": 0, "phone_like": 0}
    for row in rows:
        item, why = normalise(row)
        if item is None:
            rejects[why] = rejects.get(why, 0) + 1
            continue
        key = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
        if key in seen:
            rejects["exact duplicate"] = rejects.get("exact duplicate", 0) + 1
            continue
        seen.add(key)
        text = " ".join(item.values())
        flags["email_like"] += bool(EMAIL.search(text))
        flags["phone_like"] += bool(PHONE.search(text))
        kept.append(item)
    # Deterministic split by content hash, stable across runs and machines.
    kept.sort(key=lambda r: hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest())
    n_eval = max(1, round(len(kept) * eval_fraction)) if len(kept) >= 5 else 0
    return kept[n_eval:], kept[:n_eval], rejects, flags

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("--out", default="out")
    ap.add_argument("--eval-fraction", type=float, default=0.2)
    a = ap.parse_args()
    rows = []
    for line in Path(a.input).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    train, ev, rejects, flags = prepare(rows, a.eval_fraction)
    if not train:
        print("No usable training rows. Nothing written.", file=sys.stderr); return 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, data in [("train.jsonl", train), ("eval.jsonl", ev)]:
        (out/name).write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in data), encoding="utf-8")
    stats = {"input_rows": len(rows), "train_rows": len(train), "eval_rows": len(ev),
             "rejects": rejects, "review_flags": flags,
             "note": "Review flagged rows before training. Flags are counts only, values are not copied here."}
    (out/"stats.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(stats, indent=2)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
