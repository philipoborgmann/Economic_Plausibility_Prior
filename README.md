# Economic plausibility as a prior for return predictors (Idee 6)

Can point-in-time language models tell real return predictors from data-mined noise?
Research design: `Outline_Dokument.docx`. Gate-1 protocol (draft, not frozen): `PREREG_gate1_DRAFT.md`.
Data and model sources: `DATA_SOURCES.md` (state of 29 Nov 2026).

## What is in the repo and what is not

| In the repo | Not in the repo (fetch per machine) |
|---|---|
| `code/*.py` – Gate 0 / Gate 1 pipeline | CLZ strategy returns (`data/raw/clz_drive/`, ~1.2 GB) |
| `data/gate1/` – items, mapping draft, CLZ texts | ChronoGPT checkpoints (`data/raw/chrono-gpt-*`, 2 × 7.4 GB) |
| `data/raw/osap/`, `data/raw/flex-mining_DataInput/` – small public inputs with `SOURCE.txt` | Third-party code (`code/external/*`, pinned in `code/external/SOURCES.txt`) |
| `out/` – Gate-0 report, in-sample stats, signal labels, smoke and null-test results | |
| `Unterordner_literatur/` – links, notes, bibliography, and PDFs of CLZ v7, Chen–Dim v3, He et al. (ChronoGPT, Instruct), Kelly et al. v3, Novy-Marx–Velikov (SSRN 5060022) | |

## Setup on Linux

```bash
git clone https://github.com/philipoborgmann/Economic_Plausibility_Prior.git
cd Economic_Plausibility_Prior
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt

bash scripts/fetch_external.sh            # third-party code at pinned commits
python scripts/get_models.py              # both ChronoGPT 1999 checkpoints + sha256 check
```

CLZ returns (only needed for `gate0_check.py` and later H1–H3; Gate 1 does not read returns):
download the Drive folder "DataMinedStrategies"
(https://drive.google.com/drive/folders/16RqeHNyU5gcqjRUvqSeOfQCxu_B2mfcZ, files dated 6 Mar 2023),
e.g. `pip install gdown && gdown --folder <url> -O data/raw/clz_drive`. Expected sha256 prefixes:
SignalList `37290d932f229693`, EW `e93a253a4712797f`, VW `675fab183b68a375` (see `out/gate0_report.txt`).

## Pipeline

| Step | Script | Notes |
|---|---|---|
| Gate 0 | `code/gate0_check.py` | PASSED 29 Nov 2026 (`out/gate0_report.txt`) |
| Items | `code/build_gate1_items.py` | builds `data/gate1/items_tau1999.csv`; MATCH rows only where `verified = yes` in `pub_to_clz_mapping.csv` |
| Token counts | `code/count_tokens.py` | GPT-2 token count per CLZ text, for length matching of negatives |
| Scoring | `code/llm_score.py` | `--mode instruct|base`, `--random_init --null_seed s` for the null model (R1) |
| R3 reliability | `code/rel_eval.py` | REL items only; compares against the null run (`--null`) |
| Gate 1 | `code/gate1_eval.py` | matched concordance (primary), diagnostics |

## Status (2 Dec 2026)

- Gate 1 not run. Protocol is a draft; see section 6 of `PREREG_gate1_DRAFT.md` for open items.
- Toy null-model tests showed that published-vs-random comparisons are confounded by text length and
  word familiarity, even with matched negatives (concordance 0.61 for a random-weights model).
  Next: token-matched negatives and R1 with the full-size random model and the real tokenizer.
- `pub_to_clz_mapping.csv`: 21 usable rows, `verified` column still empty.
- Next runs (CPU is enough; ~0.65 s per prompt on 16 threads):

```bash
python code/count_tokens.py
python code/llm_score.py --mode instruct --model_dir data/raw/chrono-gpt-instruct-v1-19991231 \
  --items data/gate1/items_tau1999.csv --groups REL --device cpu --dtype float32 --batch 8 \
  --out out/gate1/rel_instruct_1999.csv
python code/llm_score.py --mode instruct --model_dir data/raw/chrono-gpt-instruct-v1-19991231 \
  --items data/gate1/items_tau1999.csv --groups REL --random_init --null_seed 1 --device cpu \
  --dtype float32 --batch 8 --out out/gate1/rel_null_s1.csv
python code/rel_eval.py --scores out/gate1/rel_instruct_1999.csv --null out/gate1/rel_null_s1.csv
```
