# Fine-tuning a 1.5B LLM for Text-to-SQL (QLoRA, $0)

A small open model (**Qwen2.5-Coder-1.5B-Instruct**), fine-tuned with **QLoRA** on the
[Spider](https://yale-lily.github.io/spider) benchmark, turns English questions into SQL for databases it has never seen.
Everything runs on free compute: training on a Kaggle T4, and the demo as a static page where the model runs **in your browser**.

**[▶ Live demo](https://huggingface.co/spaces/akshaykumarhp/text2sql-demo)** ·
[GGUF model](https://huggingface.co/akshaykumarhp/qwen2.5-coder-1.5b-text2sql-gguf) ·
[LoRA adapter](https://huggingface.co/akshaykumarhp/qwen2.5-coder-1.5b-text2sql-lora)

| | Base model | Fine-tuned | Change |
|---|---|---|---|
| **Execution accuracy, Spider test** (2,147 questions, 40 unseen DBs) | 58.8% | **72.0%** | **+13.2 pts** |
| Hard + extra-hard questions (test) | 46.3% | **59.5%** | +13.2 pts |
| Output is valid, runnable SQL (test) | 80.5% | **90.6%** | +10.1 pts |
| Total failures (test) | 884 | **601** | −32% |
| Training cost | | | **$0** (62 min, one free T4) |
| Shipped model | | 986 MB 4-bit GGUF, **2.3 s** median per answer on a laptop CPU | |

<sub>Fine-tuned = LoRA rank 16, ~6.7k training examples, 2 epochs. That variant was chosen on the dev set.
The rank-64 variant scored 73.9% on test (see [Ablations](#ablations)).</sub>

![Accuracy by difficulty](charts/accuracy_by_difficulty.png)

## How it works

```
Spider train (7k Q→SQL)  ──►  data.py: schema (CREATE TABLEs) + question → chat prompt, SQL as the answer
                                │
                                ▼
train.ipynb (Kaggle T4): baselines → QLoRA (Unsloth + TRL, loss on SQL tokens only) → greedy predictions
                                │
                                ▼
eval.py: run predicted SQL and gold SQL on the real SQLite DB → compare result sets   (execution accuracy)
analyze.py / charts.py: error categories, charts
                                │
                                ▼
export.ipynb: merge LoRA → 4-bit GGUF → Hugging Face Hub  ──►  web/: wllama (llama.cpp→WASM) + sql.js, static Space
```

**Evaluation design**
- **Execution accuracy.** The SQL is actually run, and a prediction counts as correct when it returns the same rows as the gold query. Row order counts only if the gold query has `ORDER BY`. Column order doesn't count, as in the official Spider evaluator.
- **No leakage.** Spider's dev and test splits use databases that never appear in training: 20 dev DBs and 40 test DBs. I report both splits.
- **Same conditions for every model.** Every model (base, few-shot, each fine-tune) uses the same prompt and greedy decoding. The base model's predictions were byte-identical across two runs. The fine-tuned run varied by about ±0.5 pts.
- **Validated scorer.** Gold SQL fed back in as the prediction scores 100% on both splits, and `test_eval.py` covers the edge cases (ordering, duplicates, column order, timeouts).

## Results

| Model | Dev (1,034) | Test (2,147) |
|---|---|---|
| Base, zero-shot | 58.3% | 58.8% |
| Base, 3-shot prompting | 55.0% | — |
| **Fine-tuned (QLoRA r16)** | **72.3%** | **72.0%** |
| Fine-tuned (QLoRA r64) | 71.6% | 73.9% |
| Shipped 4-bit GGUF (r64, merged) | 72.4% | — |

**Few-shot prompting made the base model worse** (−3.3 pts). The examples come with schemas unrelated to the target database, and a 1.5B model gets distracted by them. That result is the case for fine-tuning over prompting here.

**4-bit quantization cost no accuracy** (72.4% vs 71.6% on dev, within noise) and shrank the model to 986 MB.

## Ablations

Same seed and the same 200-example validation slice for every run.

| Training examples | LoRA rank | Train time | Val loss | Dev | Test |
|---|---|---|---|---|---|
| 0 (base) | — | — | — | 58.3% | 58.8% |
| 800 | 16 | 7 min | 0.196 | 62.4% | 63.9% |
| 2,800 | 16 | 30 min | 0.152 | 65.9% | 69.0% |
| ~6,700 | 16 | 62 min | 0.091 | 72.3% | 72.0% |
| ~6,700 | 64 | 67 min | 0.078 | 71.6% | 73.9% |

![Accuracy vs training data](charts/data_scaling.png)

- **Data matters most, and it hasn't plateaued.** Each step up in data size added roughly 3–5 points.
- **LoRA rank barely matters.** Going from rank 16 to 64 changed dev by −0.7 pts and test by +1.9 pts, for 4× the adapter parameters. After merging, rank has no effect on inference cost.
- **800 examples and 7 minutes of free GPU time** already give +5.1 pts on test.

![Loss curve](charts/loss_curve.png)

## Error analysis

[`analyze.py`](analyze.py) sorts every test failure into a category by rule (the first structural difference with the gold query). I checked the categories by reading samples.

![Error categories](charts/error_categories.png)

- **Schema grounding improved most.** Made-up or wrong column names fell from 379 to 149 (−61%).
- **Complex structure improved.** Nesting and set operations (`EXCEPT`, `IN (SELECT …)`) fell from 119 to 57 (−52%).
- **What's left.** The remaining errors are mostly the model choosing between similarly named columns or join paths, and exact literal values (`'blackberry'` vs `'Blackberry'`). Some "failures" are label noise in Spider itself (inconsistent `DISTINCT`, `LIKE "John"` with no wildcards).
- **A lesson from the process.** Reading failures showed that my first scorer marked correct answers wrong when their columns were in a different order. I fixed it to match the official evaluator's behavior and re-scored every run. All models went up 2–4 pts, and the fine-tuning gain held.

## What I'd do next

1. **More data.** Add Spider's `train_others` (+1.6k examples). The scaling curve hasn't flattened yet.
2. **Self-correction loop.** Run the SQL, and on an error feed the message back to the model for one retry. That targets the 201 test failures (a third of all failures) where the SQL doesn't even run.
3. **Value-aware prompts.** Include a few sample rows per table, which targets the literal-value and similar-column errors.
4. **A harder benchmark.** Evaluate on BIRD, which has larger, messier databases.

## Reproduce

```bash
python3 data.py                       # needs spider_data/ (official Spider zip, unzipped); writes data/*.jsonl
python3 test_eval.py                  # scorer self-checks
```
1. Upload `data/{train,dev,test}.jsonl` as a Kaggle dataset and run [`train.ipynb`](train.ipynb) on a T4. The settings for ablations are in the second cell.
2. Download `preds/*.jsonl`, then score them:
   ```bash
   python3 eval.py preds/ft_r16_nall.jsonl
   python3 eval.py preds/ft_r16_nall_test.jsonl --db-dir spider_data/test_database
   python3 analyze.py && .venv/bin/python charts.py
   ```
3. Export with [`export.ipynb`](export.ipynb) on Kaggle (needs an `HF_TOKEN` secret). Then check the 4-bit model locally with `.venv/bin/python predict_gguf.py dev`.
4. Demo: `.venv/bin/python deploy_space.py --serve` runs it locally, and `deploy_space.py <hf_user>` publishes it.

| File | Purpose |
|---|---|
| `data.py` | Spider → chat-format JSONL; official Spider difficulty buckets |
| `eval.py` | Execution accuracy (read-only, 10 s timeout), per-difficulty breakdown |
| `analyze.py`, `charts.py` | Error categories, README charts |
| `train.ipynb`, `export.ipynb` | Kaggle notebooks: train + predict; merge + GGUF + upload |
| `predict_gguf.py` | Score the exported 4-bit model locally (llama.cpp) |
| `web/`, `deploy_space.py` | In-browser demo (wllama + sql.js) and its static-Space deploy |
| `results/` | Every score in this README, as JSON (including each failure) |

**Stack:** Unsloth, TRL/PEFT (QLoRA), Transformers, llama.cpp / GGUF, wllama, sql.js, Kaggle (free T4), Hugging Face Hub and Spaces.

Spider is by Yu et al. (2018), released under CC BY-SA 4.0. The difficulty-bucket code is adapted from the official Spider evaluator (Apache-2.0).
