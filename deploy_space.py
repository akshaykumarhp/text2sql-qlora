"""Build the static demo (web/ + Spider dev DBs + schemas) and upload it as a free static HF Space.

Usage:
  .venv/bin/python deploy_space.py --serve           # build + serve locally on :8000 (with COOP/COEP headers)
  .venv/bin/python deploy_space.py <hf_username>     # build + upload (needs `hf auth login`)
"""
import http.server
import json
import shutil
import sys
import tempfile
from pathlib import Path

from data import SYSTEM, schema

HEADERS = {  # cross-origin isolation -> SharedArrayBuffer -> multi-threaded wasm
    "cross-origin-embedder-policy": "require-corp",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "cross-origin",
}

README = """---
title: Text-to-SQL (fine-tuned 1.5B, in-browser)
emoji: 🗄️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: cc-by-sa-4.0
custom_headers:
{headers}
---

A Qwen2.5-Coder-1.5B model fine-tuned with QLoRA on Spider, quantized to 4-bit GGUF and run **in the browser**
with [wllama](https://github.com/ngxson/wllama) (llama.cpp → WebAssembly). The SQL runs in the browser with
[sql.js](https://github.com/sql-js/sql.js). The databases are from the Spider dev split (Yu et al., 2018, CC BY-SA 4.0),
which the model never saw in training.
"""


def build():
    out = Path(tempfile.mkdtemp()) / "site"
    shutil.copytree("web", out)
    (out / "dbs").mkdir()
    dbs = {}
    for line in open("data/dev.jsonl"):
        r = json.loads(line)
        db = r["db_id"]
        if db == "wta_1":  # 100 MB database; too big to ship to a browser
            continue
        if db not in dbs:
            path = Path(f"spider_data/database/{db}/{db}.sqlite")
            shutil.copy(path, out / "dbs")
            dbs[db] = {"schema": schema(path), "examples": []}
        if len(dbs[db]["examples"]) < 5 and r["question"] not in dbs[db]["examples"]:
            dbs[db]["examples"].append(r["question"])
    json.dump({"system": SYSTEM, "dbs": dbs}, open(out / "data.json", "w"))
    (out / "README.md").write_text(README.format(headers="\n".join(f"  {k}: {v}" for k, v in HEADERS.items())))
    print(f"built {out}: {len(dbs)} databases")
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        for k, v in HEADERS.items():
            self.send_header(k, v)
        super().end_headers()


if __name__ == "__main__":
    site = build()
    if sys.argv[1:] == ["--serve"]:
        http.server.ThreadingHTTPServer(("localhost", 8000), lambda *a: Handler(*a, directory=site)).serve_forever()
    else:
        from huggingface_hub import HfApi
        space = f"{sys.argv[1]}/text2sql-demo"
        api = HfApi()
        api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(folder_path=site, repo_id=space, repo_type="space")
        print(f"https://huggingface.co/spaces/{space}")
