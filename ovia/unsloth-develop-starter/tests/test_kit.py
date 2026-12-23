import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prepare_dataset import prepare
from evaluate import score, f1

def rows(n=10):
    return [{"instruction": f"Task {i}", "output": f"Answer {i}"} for i in range(n)]

def test_split_is_deterministic_and_complete():
    a = prepare(rows()); b = prepare(rows())
    assert a == b
    train, ev, rejects, flags = a
    assert len(train) == 8 and len(ev) == 2 and rejects == {}

def test_duplicates_and_blanks_counted_not_dropped_silently():
    data = rows(5) + [rows(5)[0], {"instruction": "", "output": "x"}]
    train, ev, rejects, flags = prepare(data)
    assert rejects["exact duplicate"] == 1
    assert rejects["missing instruction or output"] == 1
    assert len(train) + len(ev) == 5

def test_messages_form_accepted():
    data = [{"messages": [{"role": "user", "content": "Hi"},
                          {"role": "assistant", "content": "Hello"}]}] * 1 + rows(4)
    train, ev, rejects, flags = prepare(data)
    assert len(train) + len(ev) == 5

def test_contact_details_flagged():
    data = rows(4) + [{"instruction": "Mail me", "output": "Write to a@example.com"}]
    _, _, _, flags = prepare(data)
    assert flags["email_like"] == 1

def test_evaluate_exact_and_f1():
    ev = [{"instruction": "a", "output": "one two"}, {"instruction": "b", "output": "three"}]
    pred = [{"output": "one two"}, {"output": "four"}]
    r = score(ev, pred)
    assert r["exact_match"] == 1 and r["exact_match_rate"] == 0.5
    assert f1("one two", "one two") == 1.0 and f1("x", "y") == 0.0
