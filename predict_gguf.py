"""Predict with the exported 4-bit GGUF (llama.cpp), same prompt + greedy decoding as the Kaggle runs.

Usage: .venv/bin/python predict_gguf.py dev|test   -> preds/gguf_q4[_test].jsonl, then score with eval.py
"""
import json
import sys

from llama_cpp import Llama

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
llm = Llama.from_pretrained("akshaykumarhp/qwen2.5-coder-1.5b-text2sql-gguf", "text2sql-q4_k_m.gguf",
                            n_ctx=4096, n_gpu_layers=-1, verbose=False)  # GPU/Metal if available: only accuracy matters here
name = "gguf_q4" + ("_test" if split == "test" else "")
with open(f"preds/{name}.jsonl", "w") as f:
    for i, line in enumerate(open(f"data/{split}.jsonl")):
        r = json.loads(line)
        out = llm.create_chat_completion(r["messages"], temperature=0, max_tokens=256)
        f.write(json.dumps({k: r[k] for k in ("db_id", "question", "gold", "hardness")}
                           | {"pred": out["choices"][0]["message"]["content"]}) + "\n")
        if i % 100 == 0:
            print(i, flush=True)
print(f"wrote preds/{name}.jsonl")
