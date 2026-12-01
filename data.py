"""Spider -> chat-format JSONL for SFT (train) and eval (dev).

Usage: python data.py [spider_data_dir]   (default: spider_data)
Writes data/train.jsonl, data/dev.jsonl and data/test.jsonl (Spider test: 40 DBs unseen in train/dev). Same prompt for both, so training and eval match.
"""
import json
import sqlite3
import sys
from pathlib import Path

SYSTEM = ("You are a SQLite expert. Given a database schema and a question, "
          "write one SQLite query that answers it. Reply with only the SQL.")


def schema(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL").fetchall()
    con.close()
    # Tidy whitespace: Spider's CREATE statements are full of blank lines and tabs (wasted tokens).
    return "\n\n".join("\n".join(l.strip() for l in s.splitlines() if l.strip()) for (s,) in rows)


def messages(schema_text, question, sql=None):
    m = [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"Schema:\n{schema_text}\n\nQuestion: {question}"}]
    return m + [{"role": "assistant", "content": sql}] if sql else m


# --- Difficulty buckets: copied verbatim from the official Spider evaluator
# (github.com/taoyds/spider/blob/master/evaluation.py, Apache-2.0) so our
# easy/medium/hard/extra numbers are comparable with published results.
WHERE_OPS = ('not', 'between', '=', '>', '<', '>=', '<=', '!=', 'in', 'like', 'is', 'exists')
AGG_OPS = ('none', 'max', 'min', 'count', 'sum', 'avg')


def has_agg(unit):
    return unit[0] != AGG_OPS.index('none')


def count_agg(units):
    return len([unit for unit in units if has_agg(unit)])


def get_nestedSQL(sql):
    nested = []
    for cond_unit in sql['from']['conds'][::2] + sql['where'][::2] + sql['having'][::2]:
        if type(cond_unit[3]) is dict:
            nested.append(cond_unit[3])
        if type(cond_unit[4]) is dict:
            nested.append(cond_unit[4])
    for k in ('intersect', 'except', 'union'):
        if sql[k] is not None:
            nested.append(sql[k])
    return nested


def count_component1(sql):
    count = 0
    if len(sql['where']) > 0:
        count += 1
    if len(sql['groupBy']) > 0:
        count += 1
    if len(sql['orderBy']) > 0:
        count += 1
    if sql['limit'] is not None:
        count += 1
    if len(sql['from']['table_units']) > 0:  # JOIN
        count += len(sql['from']['table_units']) - 1
    ao = sql['from']['conds'][1::2] + sql['where'][1::2] + sql['having'][1::2]
    count += len([token for token in ao if token == 'or'])
    cond_units = sql['from']['conds'][::2] + sql['where'][::2] + sql['having'][::2]
    count += len([cond_unit for cond_unit in cond_units if cond_unit[1] == WHERE_OPS.index('like')])
    return count


def count_others(sql):
    count = 0
    agg_count = count_agg(sql['select'][1])
    agg_count += count_agg(sql['where'][::2])
    agg_count += count_agg(sql['groupBy'])
    if len(sql['orderBy']) > 0:
        agg_count += count_agg([unit[1] for unit in sql['orderBy'][1] if unit[1]] +
                               [unit[2] for unit in sql['orderBy'][1] if unit[2]])
    agg_count += count_agg(sql['having'])
    if agg_count > 1:
        count += 1
    if len(sql['select'][1]) > 1:
        count += 1
    if len(sql['where']) > 1:
        count += 1
    if len(sql['groupBy']) > 1:
        count += 1
    return count


def hardness(sql):
    c1, c2, co = count_component1(sql), len(get_nestedSQL(sql)), count_others(sql)
    if c1 <= 1 and co == 0 and c2 == 0:
        return "easy"
    if (co <= 2 and c1 <= 1 and c2 == 0) or (c1 <= 2 and co < 2 and c2 == 0):
        return "medium"
    if (co > 2 and c1 <= 2 and c2 == 0) or (2 < c1 <= 3 and co <= 2 and c2 == 0) or \
            (c1 <= 1 and co == 0 and c2 <= 1):
        return "hard"
    return "extra"
# --- end official code


def build(root, split_file, out, with_answer, db_dir="database"):
    cache = {}
    with open(out, "w") as f:
        for ex in json.load(open(root / split_file)):
            db = ex["db_id"]
            if db not in cache:
                cache[db] = schema(root / db_dir / db / f"{db}.sqlite")
            row = {"db_id": db, "question": ex["question"], "gold": ex["query"],
                   "hardness": hardness(ex["sql"]),
                   "messages": messages(cache[db], ex["question"], ex["query"] if with_answer else None)}
            f.write(json.dumps(row) + "\n")
    print(f"{out}: {sum(1 for _ in open(out))} rows, {len(cache)} databases")


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "spider_data")
    Path("data").mkdir(exist_ok=True)
    build(root, "train_spider.json", "data/train.jsonl", with_answer=True)
    build(root, "dev.json", "data/dev.jsonl", with_answer=False)
    build(root, "test.json", "data/test.jsonl", with_answer=False, db_dir="test_database")
