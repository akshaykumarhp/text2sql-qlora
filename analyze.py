"""Bucket failures from results/<name>.json into error categories (rule-based, checked by hand on samples).

Usage: python analyze.py base_zeroshot_test ft_r16_nall_test
Writes results/error_analysis.json and prints a comparison table.
"""
import json
import re
import sys
from collections import Counter

AGG = r"\b(count|avg|sum|min|max)\s*\(|\bgroup\s+by\b|\bhaving\b"
NEST = r"\(\s*select\b|\b(intersect|except|union)\b"


def n(pattern, sql):
    return len(re.findall(pattern, sql, re.I))


def select_width(sql):
    """Number of columns in the outermost SELECT list (top-level commas between SELECT and FROM)."""
    m = re.search(r"\bselect\b(.*?)\bfrom\b", sql, re.I | re.S)
    if not m:
        return 0
    depth, cols = 0, 1
    for ch in m.group(1):
        depth += (ch == "(") - (ch == ")")
        cols += ch == "," and depth == 0
    return cols


def category(f):
    err, g, p = f["error"], f["gold"], f["pred"]
    if err:
        if "no such column" in err:
            return "Invented / wrong column"
        if "no such table" in err:
            return "Invented / wrong table"
        return "Other SQL error"
    # Valid SQL, wrong result: first structural difference wins (most to least structural).
    if n(NEST, g) != n(NEST, p):
        return "Nesting / set operation"
    if n(r"\bjoin\b", g) != n(r"\bjoin\b", p):
        return "Wrong joins"
    if n(AGG, g) != n(AGG, p):
        return "Aggregation / grouping"
    if select_width(g) != select_width(p):
        return "Wrong SELECT columns"
    if any(n(k, g) != n(k, p) for k in (r"\border\s+by\b", r"\blimit\b", r"\bdistinct\b")):
        return "Ordering / LIMIT / DISTINCT"
    return "Same shape, wrong values or columns"


if __name__ == "__main__":
    names = sys.argv[1:] or ["base_zeroshot_test", "ft_r16_nall_test"]
    out = {}
    for name in names:
        r = json.load(open(f"results/{name}.json"))
        out[name] = {"n": r["n"], "counts": Counter(category(f) for f in r["failures"])}
    cats = sorted({c for v in out.values() for c in v["counts"]}, key=lambda c: -out[names[-1]]["counts"][c])
    print(f"{'category':<38}" + "".join(f"{k:>22}" for k in names))
    for c in cats:
        print(f"{c:<38}" + "".join(f"{out[k]['counts'][c]:>22}" for k in names))
    print(f"{'total failures':<38}" + "".join(f"{sum(out[k]['counts'].values()):>22}" for k in names))
    json.dump(out, open("results/error_analysis.json", "w"), indent=1)


def _check():
    assert select_width("SELECT a, count(b, c) FROM t") == 2
    assert category({"error": "no such column: x", "gold": "", "pred": ""}) == "Invented / wrong column"
    assert category({"error": None, "gold": "SELECT a FROM t WHERE a IN (SELECT b FROM u)",
                     "pred": "SELECT a FROM t JOIN u"}) == "Nesting / set operation"
    assert category({"error": None, "gold": "SELECT a FROM t", "pred": "SELECT a, b FROM t"}) == "Wrong SELECT columns"


_check()
