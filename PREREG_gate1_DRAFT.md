# Idee 6 – Gate 1 protocol (DRAFT, not frozen) – updated 1 Dec 2026

Status: DRAFT. Nothing in this file is pre-registered until the open decisions (Section 6) are settled, the file is renamed `PREREG_gate1.md` and its SHA-256 is recorded *before* any scored run of a trained model. Runs with randomly initialised weights (Section 4) are pipeline tests and are allowed.

## 1. Purpose
Gate 1 asks only whether ChronoGPT-Instruct-1999 reads accounting signals in a way that carries economic meaning. It does not test H1–H4. If no model family passes, a null result on H1–H3 is uninterpretable and the project stops (Outline, Gate 1).

## 2. Fixed inputs (verified 29–30 Nov 2026)
| Input | Version |
|---|---|
| ChronoGPT-Instruct-1999 | huggingface.co/manelalab/chrono-gpt-instruct-v1-19991231, git 297f9ba (9 Dec 2025), `pytorch_model.bin` 7,434,295,614 B, LFS oid 4f05a2ad… |
| ChronoGPT base 1999 (familiarity control) | huggingface.co/manelalab/chrono-gpt-v1-19991231, `pytorch_model.bin` 7,434,296,047 B, LFS oid 233f9c2d… |
| CLZ mined strategies | Drive "DataMinedStrategies", files dated 6 Mar 2023, SignalList sha256 37290d93…; returns not read by Gate 1 except in-sample month counts |
| Variable labels | Yan-Zheng `shortername`, flex-mining ffc5c53 |
| Published predictors / placebos | OSAP SignalDoc, CrossSection 9f05339 |
| Code | `code/build_gate1_items.py`, `code/llm_score.py` (PROMPT_VERSION gate1-v1-DRAFT), `code/rel_eval.py`, `code/gate1_eval.py` |
| Items | `data/gate1/items_tau1999.csv`, seed 20261130 (REL: seed 20261131): 21 MATCH, 499 RAND, 100 REL, 10 SMOKE, 48 PUB_PRE, 36 PLACEBO_PRE, 164 PUB_POST |
| Mapping | `data/gate1/pub_to_clz_mapping.csv` (draft by Claude 1 Dec 2026; rows count only when `verified` = yes) |

## 3. Measurement (as implemented)
- Prompt format = `extract_response()` of the official ChronoGPT-Instruct code; no generated text is used.
- Plausibility: 2 wordings × 2 option orders (P1a/P1b, P2a/P2b; "a" = Yes first). Direction: 2 wordings × 2 orders (D1a/D1b, D2a/D2b), "Answer with one word: Higher or Lower".
- Score per prompt = log P(positive) − log P(negative) at the first response token, summed over spelling variants that are single GPT-2 tokens (multi-token variants such as "Higher" = "H"+"igher" are dropped and logged); minus the same quantity for the content-free text "N/A" (contextual calibration).
- Plausibility score P = mean of per-prompt z-scores. Direction score D = mean raw log-odds.
- Familiarity control (base 1999): mean token log-likelihood of the item text after "Accounting signal: ".

## 4. Finding from the pipeline test (30 Nov 2026) – the planned primary comparison is invalid
With **randomly initialised** ChronoGPT weights (same code, 6 layers, byte-level stand-in tokenizer), the planned primary test PUB_PRE vs RAND gave **AUC 0.17** (90% CI 0.14–0.21). The random model knows no economics, so AUC should be ≈ 0.5. The cause is text format: OSAP descriptions are short (median 3 words, "Book to market"), CLZ template texts long (median 9 words, "Change in Current assets other sundry scaled by lagged Total assets"). In a logit, log(words) has z = −7.0 and the score none. Restricting RAND to ≤ 6 words brings the random model back to AUC 0.48–0.53. A trained model can therefore pass or fail the planned gate through format alone.

Consequences, proposed as fixed rules:
- **R1 Null-model check.** Every Gate-1 comparison is first run with randomly initialised weights of the same architecture and the real tokenizer. A comparison is admissible only if the null-model AUC 90% CI covers 0.5. Result files are kept.
- **R2 Same format as the main study.** The main study scores CLZ-template texts. The primary validity test must therefore score positives written in the CLZ template.

## 4b. Smoke runs with the trained model (1 Dec 2026, 10 SMOKE items, nuc-hsb3, CPU float32, 16 threads)
- Speed: 0.65 s per prompt; load 10 s from a local copy (449 s from OneDrive).
- v0: the direction score was wrong: "Higher"/"Lower" are two tokens, so only "H"/"L" were scored. Fixed in v0b (single-token rule).
- v0b: answer mass P1/P2 41%/51% ("Yes" top token); P3 (No-first) 11%; D1/D2 11%/13% (top token "The"); D3 (Lower-first) 23% with raw log-odds −3.4 → strong first-option bias. Inter-prompt rank correlations on 10 items: P1–P2 0.37, P1–P3 −0.04.
- Consequence (decided 1 Dec 2026 by Philip): order-balanced prompts (v1) and the R3 reliability check before Gate 1.

## 5. Design (decided 1 Dec 2026 unless marked open)
**R1, R2 accepted.**

**R3 Reliability (prerequisite, unlabelled items only).** Run all eight prompts on 100 REL items (random CLZ strategies disjoint from RAND and SMOKE). Order-balanced wording scores W1, W2 per question. A question is usable only if Spearman(W1, W2) ≥ 0.5 (`code/rel_eval.py`). If plausibility fails R3, Gate 1 is not run and the project switches to the embedding measure (Outline fallback). If only direction fails, G1-B and H2 are dropped.

**Toy null-model results, 1 Dec 2026 (random weights, 6 layers, byte-level stand-in tokenizer; indicative only):**
- MATCH vs RAND, unmatched: AUC 0.69 (90% CI 0.64–0.74) → R1 fails; MATCH texts are shorter (6.5 vs 9.2 words).
- Matched negatives (20 per positive, same form and scaling variable, ±1 word): concordance C = 0.61 (CI 0.53–0.69, p 0.016) → still fails R1. Published predictors use common, short terms; random strategies often long abbreviations. Word matching is not token matching.
- R3: the toy null reaches Spearman(W1, W2) ≈ 0.29 → an absolute threshold alone is not enough.

**Revisions (proposed 1 Dec 2026):** (i) negatives matched on GPT-2 token count (±1 token) within form and scaling variable (`code/count_tokens.py` on a machine with the tokenizer); (ii) R1 as a distribution: the full-size random-weights model with the real tokenizer, 5 seeds (`--random_init --null_seed s`); the G1-A design is admissible only if the mean null C over seeds lies in [0.45, 0.55] and no seed passes the gate; (iii) R3 requires Spearman ≥ 0.5 and ≥ null + 0.2 (`rel_eval.py --null`).

**Primary G1-A (format-matched, matched negatives).** Statistic = matched concordance C (`gate1_eval.py`), pass C ≥ 0.60 and one-sided bootstrap p < 0.05. The paragraph below describes the positives. Positives = MATCH: CLZ strategies that are exact (tier 1, 13) or near-exact (tier 2, 8) equivalents of OSAP accounting predictors, in the CLZ template; 7 published ≤ 1999, 14 later. Negatives = MNEG: 20 per positive, same form and same scaling variable, matched on length (`matched_sets_tau1999.csv`). Mapped strategies are removed from RAND/REL/SMOKE/MNEG and excluded from the H1–H3 samples. MATCH vs RAND (unmatched) is a diagnostic only.

Power (Hanley–McNeil, 21 vs 499): SE ≈ 0.065; the rule effectively needs AUC ≥ 0.61. Probability of passing if the true AUC is 0.60 / 0.65 / 0.70 / 0.75: 0.46 / 0.75 / 0.93 / 0.99. **The gate detects only moderately strong validity; a fail with an estimated AUC of 0.55–0.60 is inconclusive, not evidence of no validity.** Report as such.

Remaining length gap: MATCH texts 6.5 words (mean) vs RAND 9.2. R1 on the MATCH-vs-RAND comparison decides whether this matters; the logit with log(words) is reported.

**Secondary G1-B (direction).** Accuracy of sign(D) against `clz_sign` on MATCH (OSAP sign, flipped where the CLZ ratio is the inverse, e.g. EP is stored as Market equity / Income). One-sided exact binomial test. Only if direction passes R3.

**Diagnostics (no decision).** MATCH pre-1999 vs post-1999 separately; PUB_PRE vs RAND (format-confounded, shown only to document the confound); PUB_PRE vs RAND ≤ 6 words; PUB_PRE vs PLACEBO_PRE; logit with log(words) and base familiarity; answer mass.

## 5-old. Earlier proposal (30 Nov, superseded)
**Toy null-model results, 1 Dec 2026 (random weights, 6 layers, byte-level stand-in tokenizer; indicative only):**
- MATCH vs RAND, unmatched: AUC 0.69 (90% CI 0.64–0.74) → R1 fails; MATCH texts are shorter (6.5 vs 9.2 words).
- Matched negatives (20 per positive, same form and scaling variable, ±1 word): concordance C = 0.61 (CI 0.53–0.69, p 0.016) → still fails R1. Published predictors use common, short terms; random strategies often long abbreviations. Word matching is not token matching.
- R3: the toy null reaches Spearman(W1, W2) ≈ 0.29 → an absolute threshold alone is not enough.

**Revisions (proposed 1 Dec 2026):** (i) negatives matched on GPT-2 token count (±1 token) within form and scaling variable (`code/count_tokens.py` on a machine with the tokenizer); (ii) R1 as a distribution: the full-size random-weights model with the real tokenizer, 5 seeds (`--random_init --null_seed s`); the G1-A design is admissible only if the mean null C over seeds lies in [0.45, 0.55] and no seed passes the gate; (iii) R3 requires Spearman ≥ 0.5 and ≥ null + 0.2 (`rel_eval.py --null`).

**Primary G1-A (format-matched).** Positives: CLZ strategies that are exact equivalents of OSAP predictors (same numerator and denominator, or the inverse ratio, which gives the same sort), scored in the CLZ template. Negatives: 500 RAND. Mapping rule: from OSAP `Detailed Definition` only, before and blind to any model output and any return statistic; ambiguous cases excluded, not judged.
- At τ = 1999 only about 6–7 predictors map exactly (AM at/me, BM ceqt/me, Leverage lt/me, SP sale/me, EP ib/me, RoE ni/ceq; BookLeverage only approximately). That is too few for a gate (AUC SE ≈ 0.10).
- Therefore: positives = all exact equivalents of predictors published up to 2016, scored with the 1999 model; report pre-1999 (knowledge) and post-1999 (foresight) separately. Expected n ≈ 25–40 (to be counted when the mapping is built).
- Pass: AUC ≥ 0.60 and one-sided bootstrap p(AUC ≤ 0.5) < 0.05. Note on power: with 48 positives the AUC SE is ≈ 0.045, so an AUC of 0.60 is distinguishable from 0.5 (p ≈ 0.01–0.02) but the CI is ±0.09; with 30 positives SE ≈ 0.055.
- Consequence for H1: the mapped strategies are excluded from the H1–H3 samples, because the 1999 model has been checked on exactly them.

**Secondary G1-B (direction).** Accuracy of sign(D) against OSAP `Sign` on the mapped positives; one-sided exact binomial test.

**Diagnostics (no decision).** Length-matched OSAP-text comparison (RAND ≤ 6 words); PUB_PRE vs PLACEBO_PRE (same source and style; n 48/36); logit with log(words) and base familiarity; answer-token mass on SMOKE items (does the model answer in format at all?).

## 6. Open before freezing
1. Philip verifies each mapping row (`verified` = yes/no) against the OSAP definition, blind to any model output or return; tier-2 rows may be rejected. Removing rows lowers power (Section 5).
2. Confirm the R3 threshold 0.5 and the AUC threshold 0.60.
3. Run order below; then freeze this file (rename, record SHA-256) before step 4.

## 7. Run order
1. Rebuild items after mapping verification (`build_gate1_items.py`).
2. R1: null-model run (`--random_init`) on all groups → `gate1_eval.py`; every comparison must have a null AUC CI covering 0.5.
3. R3: trained model on REL only (`--groups REL`) → `rel_eval.py`.
4. Freeze protocol. 5. Trained model on MATCH, RAND and diagnostic groups; base model for familiarity. 6. `gate1_eval.py`. Report all prompts and diagnostics.

Hardware: CPU is sufficient (nuc-hsb3, float32, 16 threads: 0.65 s per prompt; ~880 items × 8 prompts ≈ 75 min). Load the model from a local, non-synced copy.
