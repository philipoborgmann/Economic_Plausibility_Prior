# Idee 6 – data and model inventory (updated 29 Nov 2026)

## 1. In the folder (done)

| Path | Contents | Source / version |
|---|---|---|
| `data/raw/clz_drive/DataMinedSignalList.csv` | 29,315 strategies: `signalid, signal_form, v1, v2` (15,730 diff(v1)/lag(v2), 13,585 v1/v2) | Drive folder "DataMinedStrategies" (https://drive.google.com/drive/folders/16RqeHNyU5gcqjRUvqSeOfQCxu_B2mfcZ), downloaded 28 Nov 2026; files dated 6 Mar 2023 |
| `data/raw/clz_drive/DataMinedLongShortReturns{EW,VW}.csv` | monthly long-short returns, **in percent**, columns `signalid, year, month, ret, nstock`; 29,314 signals; 1951-07 to 2022-12 | same; sha256 EW e93a253a…, VW 675fab18… |
| `data/raw/DataMinedStrategies-…zip` | original download (keep as archive) | same |
| `data/raw/flex-mining_DataInput/` | long names for all 242 Compustat variables; theory labels for 212 published predictors | github.com/chenandrewy/flex-mining, commit ffc5c53 |
| `data/raw/osap/SignalDoc.csv` (+ browser HTML) | 331 rows: 212 predictors, 114 placebos, 5 dropped; Year, LongDescription, Detailed Definition, sample years, OP t-stat | github.com/OpenSourceAP/CrossSection, commit 9f05339 (27 Oct 2026) |
| `code/external/` | code only: flex-mining, high-throughput-ap (EB), ChronoGPT (inference/instruct), Point-In-Time-LLM (Kelly et al.) | commits in `code/external/SOURCES.txt` |
| `out/gate0_report.txt`, `out/signal_labels.csv`, `out/insample_stats_{EW,VW}_tau1999.csv` | Gate 0 output (in-sample 1963-07 to 1999-12 only) | `code/gate0_check.py` |

**Gate 0: PASS.** All 242 variables labelled; 29,315/29,315 strategies fully labelled. 26,574 strategies have ≥ 120 in-sample months to 1999. In-sample |t| > 2: 35.1% EW, 10.3% VW.

## 2. Still to download (blocked from this environment – do it yourself)

From here only GitHub and PyPI are reachable; Hugging Face, Google Drive, arXiv, NBER and openassetpricing.com are blocked.

| # | What | Link | Where to put it | Needed for |
|---|---|---|---|---|
| D1 | ChronoGPT-Instruct 1999 (official). **First check it exists**; only 2001 was seen | https://huggingface.co/manelalab/chrono-gpt-instruct-v1-19991231 (collection: https://huggingface.co/collections/manelalab/chronogpt) | GPU server (~7.4 GB per checkpoint) | Gate 1, pilot |
| D2 | ChronoGPT base 1999 | https://huggingface.co/manelalab/chrono-gpt-v1-19991231 | GPU server | embedding measure, fallback |
| D3 | Later τ checkpoints (2004, 2009, 2014) of D1/D2 | same collection | GPU server | robustness only – not now |
| D4 | Kelly et al. PIT models (yearly 2013–2024; PIT-1B, PIT-4B, PIT-4B-FT, e.g. `Diamegs/PIT-4B-201912`) | https://huggingface.co/Diamegs | GPU server | τ ≥ 2013, second model family – not now |
| D5 | Paper PDFs | CLZ v7 https://arxiv.org/abs/2212.10317 · Chen–Dim v3 https://arxiv.org/abs/2311.10685 · He et al. https://arxiv.org/abs/2502.21206 · He et al. Instruct https://arxiv.org/abs/2510.11677 · Kelly et al. https://arxiv.org/abs/2607.11889 · Novy-Marx–Velikov (JEL, via SuUB) https://www.aeaweb.org/doi/10.1257/jel.20251821 | `Unterordner_literatur/` | full reads before freezing the protocol |
| D6 | Optional: richer Compustat variable definitions (one line per variable) | WRDS Compustat variable descriptions (needs WRDS login) | `data/raw/` | only if the decision is to extend the prompt labels |

Software on the GPU server: `torch`, `tiktoken`, `huggingface_hub`, plus `code/external/ChronoGPT/requirements` (if any) – install there, not here.

## 3. Findings to settle before Gate 1
1. **Gate 1 has only 48 positives.** OSAP adds no extra predictors published by 1999: it covers the same 212 (48 by 1999). It also has 36 placebos published by 1999 (weak published variables) – a possible middle class, not a positive. Decide the Gate-1 design before running anything.
2. **Sample start.** The 2023 vintage starts in 1951-07; the current flex-mining code floors at 1963-07. `gate0_check.py` now uses `--start 196307` by default.
3. **Vintage.** The Drive files (Mar 2023) are older than CLZ v7 (Dec 2025). Note in the protocol; compare sample/strategy counts when reading v7.
4. **Returns are in percent.**
