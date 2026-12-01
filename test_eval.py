"""Run: python test_eval.py"""
import sqlite3
import tempfile
from pathlib import Path

from data import hardness, schema
from eval import clean, exec_match

db = Path(tempfile.mkdtemp()) / "t.sqlite"
con = sqlite3.connect(db)
con.executescript("CREATE TABLE p (name TEXT, age INT); INSERT INTO p VALUES ('a', 30), ('b', 20);")
con.commit()
con.close()

# cleaning model output
assert clean("```sql\nSELECT 1;\n```") == "SELECT 1"
assert clean("SELECT 1; SELECT 2") == "SELECT 1"

# order ignored without ORDER BY, enforced with it
assert exec_match(db, "SELECT name FROM p ORDER BY age", "SELECT name FROM p") == (True, None)
assert exec_match(db, "SELECT name FROM p", "SELECT name FROM p ORDER BY age")[0] is False
# duplicates count (multiset, not set)
assert exec_match(db, "SELECT 1 FROM p", "SELECT 1 FROM p LIMIT 1")[0] is False
# column order doesn't matter, but values must still line up per row
assert exec_match(db, "SELECT age, name FROM p", "SELECT name, age FROM p") == (True, None)
assert exec_match(db, "SELECT age, name FROM p ORDER BY age", "SELECT name, age FROM p ORDER BY age") == (True, None)
assert exec_match(db, "SELECT name, 1 FROM p", "SELECT name, age FROM p")[0] is False
# invalid SQL -> not correct, error reported
ok, err = exec_match(db, "SELEC name FROM p", "SELECT name FROM p")
assert not ok and err
# runaway query is interrupted, not hung
ok, err = exec_match(db, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c",
                     "SELECT 1")
assert not ok and "interrupt" in err.lower()

assert "CREATE TABLE p" in schema(db)

# hardness on Spider's parsed-SQL format: `SELECT count(*) FROM singer`
easy = {"select": [False, [[3, [0, [0, 0, False], None]]]], "from": {"table_units": [["table_unit", 0]], "conds": []},
        "where": [], "groupBy": [], "having": [], "orderBy": [], "limit": None,
        "intersect": None, "union": None, "except": None}
assert hardness(easy) == "easy"
assert hardness(easy | {"union": easy}) == "hard"
print("all checks passed")
