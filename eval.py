"""Score predictions by execution accuracy: run predicted and gold SQL, compare results.

Usage: python eval.py preds/base_zeroshot.jsonl [--db-dir spider_data/database]
Input rows: {"db_id", "question", "gold", "hardness", "pred"} (from the Kaggle notebook).
Writes results/<name>.json: overall accuracy, valid-SQL rate, per-difficulty accuracy, failures.
"""
import argparse
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path


def clean(pred):
    """Model output -> one SQL statement (drops ```sql fences and anything after the first ';')."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", pred, re.S | re.I)
    sql = m.group(1) if m else pred
    return sql.strip().split(";")[0].strip()


def run(db_path, sql, timeout=10.0, headers=False):
    """Read-only, time-limited query. headers=True returns (column_names, rows)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")  # a few Spider DBs hold non-UTF-8 bytes
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)  # kill runaway cross joins
    try:
        cur = con.execute(sql)
        rows = cur.fetchall()
        return ([d[0] for d in cur.description or []], rows) if headers else rows
    finally:
        con.close()


def exec_match(db_path, pred, gold):
    """Returns (correct, error). Row order only counts when the gold query has ORDER BY."""
    try:
        p = run(db_path, pred)
    except Exception as e:
        return False, str(e) or type(e).__name__
    g = run(db_path, gold)
    return same_result(p, g, ordered=bool(re.search(r"\border\s+by\b", gold, re.I))), None


def same_result(p, g, ordered):
    """Equal up to column order (like the official Spider test-suite eval): `SELECT a, b` == `SELECT b, a`."""
    if not p or not g:
        return p == g
    if len(p[0]) != len(g[0]) or Counter(v for r in p for v in r) != Counter(v for r in g for v in r):
        return False  # cheap reject before trying permutations
    eq = (lambda a, b: a == b) if ordered else (lambda a, b: Counter(a) == Counter(b))
    n = len(p[0])
    # ponytail: brute-force column orders, capped at 6 columns (720 tries); wider results must match as-is
    for perm in permutations(range(n)) if n <= 6 else [range(n)]:
        if eq([tuple(r[i] for i in perm) for r in p], g):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--db-dir", default="spider_data/database")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.preds)]
    by = defaultdict(lambda: [0, 0])  # hardness -> [correct, total]
    valid, failures = 0, []
    for r in rows:
        pred = clean(r["pred"])
        ok, err = exec_match(Path(a.db_dir) / r["db_id"] / f"{r['db_id']}.sqlite", pred, r["gold"])
        valid += err is None
        for k in (r["hardness"], "all"):
            by[k][0] += ok
            by[k][1] += 1
        if not ok:
            failures.append({k: r[k] for k in ("db_id", "question", "gold", "hardness")} | {"pred": pred, "error": err})

    name = Path(a.preds).stem
    order = ["easy", "medium", "hard", "extra", "all"]
    out = {"name": name, "n": len(rows),
           "exec_acc": round(100 * by["all"][0] / len(rows), 1),
           "valid_sql": round(100 * valid / len(rows), 1),
           "by_hardness": {h: {"n": by[h][1], "acc": round(100 * by[h][0] / by[h][1], 1)} for h in order if by[h][1]},
           "failures": failures}
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open(f"results/{name}.json", "w"), indent=1)

    print(f"{name}: exec acc {out['exec_acc']}%  valid SQL {out['valid_sql']}%  (n={len(rows)})")
    for h, v in out["by_hardness"].items():
        print(f"  {h:<7} {v['acc']:5.1f}%  (n={v['n']})")


if __name__ == "__main__":
    main()
