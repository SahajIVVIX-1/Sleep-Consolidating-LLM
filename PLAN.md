# PLAN.md — Sleep-Consolidating LLM (Phases 0–1)

Status: **executed (Phases 0-4).** This file is the plan as it was written, with the outcomes appended at the end; results are in LOG.md and README.md. The go/no-go criteria were never edited after the fact.

## 0. Environment findings (checked, not assumed)
| Item | Found | Consequence |
|---|---|---|
| GPU | RTX 3050 Laptop, 4096 MiB, driver 566.07 | 4 GB budget governs everything |
| Python | only **3.12.10** installed; no 3.11 | See Decision D1 |
| WSL2 | **not installed** | Fallback for bitsandbytes costs a reboot-level install; avoid unless needed |
| git | 2.56 present, folder is not a repo | `git init` first |

## 1. Decisions I need from you
- **D1 – Python 3.11 vs 3.12.** Brief says 3.11. Options: (a) install 3.11 via `winget install Python.Python.3.11` (recommended, matches brief, ~1 min); (b) use 3.12 and pin versions accordingly. I'll do (a) unless you say otherwise.
- **D2 – bitsandbytes on Windows.** Recent bitsandbytes (>=0.43) ships Windows CUDA wheels. Plan: try it in Phase 0. If 4-bit load fails, I stop and report; I will *not* silently install WSL2 or drop to fp16 without telling you. Fallbacks in order: WSL2 (needs your OK, installation requires admin/reboot) → report.
- **D3 – Old-skill probe sources.** ARC-Easy (multiple-choice, loglik scoring), HellaSwag (loglik), GSM8K (generation, exact match; 0.5B will score low, so GSM8K-lite is a noisy signal). Proposal: 80 ARC-Easy + 80 HellaSwag + 40 GSM8K = 200 items, fixed seed, saved to `data/old_skill_probe.jsonl`, plus WikiText-2 perplexity on a fixed ~100k-token slice. OK?

## 2. Stack & versions
- venv `.venv`, `requirements.txt` pinned from what actually installs in Phase 0 (`pip freeze` of the working set, not guessed numbers).
- torch (CUDA 12.x wheel), transformers, peft, bitsandbytes, datasets, accelerate, pyyaml, pytest, sentence-transformers (for embedding dispersion; MiniLM-L6, ~90 MB, run on CPU to save VRAM), sacrebleu or own self-BLEU.
- Model: `Qwen/Qwen2.5-0.5B-Instruct` (dev), `Qwen/Qwen2.5-1.5B-Instruct` (final, not touched until after Phase 1).
- QLoRA: NF4, double-quant, bf16/fp16 compute (RTX 30-series supports bf16), r=16, alpha=32, dropout 0.05, all linear proj targets, gradient checkpointing, micro-batch 2–4 + grad accumulation, max seq len 256–384 to start. Shrink seq/batch before anything else if OOM. Never full fine-tune.
- Seeding: python/numpy/torch/cuda + `PYTHONHASHSEED`; seed stored in every result file.
- Config: `configs/*.yaml` loaded into frozen dataclasses (`config.py`), CLI override `--set a.b=c`. Logging: CSV for metrics, JSONL for samples/events; wandb off by default.

## 3. Repo layout (as specified, plus)
```
src/sleepllm/{config.py, utils.py, notebook.py, day.py, dream.py, diversity.py,
              replay.py (stub), sleep.py, eval.py, data/synthetic_world.py}
scripts/{phase0_checks.py, run_day.py, run_night.py, run_experiment.py (stub in P1), run_phase1.py}
configs/{dev_0p5b.yaml, final_1p5b.yaml}
tests/  results/  LOG.md  PLAN.md  requirements.txt
```
`run_phase1.py` is a thin orchestrator calling day → night → eval so Phase 1 is one reproducible command.

## 4. Component design

### synthetic_world.py
- Seeded generator of fictional entities: people, companies, cities, products, with attributes (role, employer, birthplace, founding year, HQ, product price, etc.). Names built from syllable generators so the base model has no prior (also verify: ask the base model a sample of questions and confirm ~chance accuracy → saved as a baseline number).
- Per day: 20–50 new facts as structured triples `(subject, relation, object)`; a configurable fraction (~20% from day 2 onward) are **updates** to earlier facts (e.g. CEO changed), which makes the "latest value wins" check meaningful.
- Each day also yields: source documents (templated prose, several surface forms per fact, with some distractor sentences), canonical QA, and **held-out QA phrasings**: question templates split into `train_templates` (usable by dreams) and `heldout_templates` (never shown to dream generator or trainer). Held-out templates are enforced by a test.
- Answers are exact strings, scored by normalised exact-match / containment.

### notebook.py
- JSONL append-only store `{day, id, text, subject, relation, source_doc, ts}`; read, filter by day, simple retrieval (BM25-style/keyword overlap, no extra dependency) → top-k notes formatted into the prompt. Update handling: later note on same (subject, relation) supersedes in retrieval.

### day.py
- For each document the base/current model, prompted (few-shot), extracts atomic fact notes → notebook. Extraction quality by a 0.5B model will be imperfect. I'll **measure it** (note-level recall vs the world's ground-truth facts) and report it. Fallback if too poor: rule-based/oracle extraction as an explicit, labelled ablation ("oracle notes"), never silently.

### dream.py (naive, Phase 1)
- From notes, the model generates: (a) QA pairs, (b) paraphrases, (c) counterfactual variations (clearly marked, trained as "if X were Y" so they don't overwrite the true fact — design detail to settle in Phase 2; in Phase 1 I generate them and **report their effect separately** via ablation if time allows).
- Plain sampling (temperature ~0.8), N samples per note. Dream QA is validated against the note (answer must appear in the note) — filtering stats logged. Only train-template phrasings are allowed.

### diversity.py
- distinct-1/2/3, self-BLEU (sampled pairs, capped), embedding dispersion (mean pairwise cosine distance via MiniLM). Pure functions on `list[str]`, unit-tested on hand-built cases (identical set → distinct≈low, self-BLEU≈1, dispersion≈0).
- Regulariser: **not implemented in Phase 1.**

### replay.py
- Stub: interface `ReplayBuffer.sample(n)` returning `[]`. Phase 1 trains on dreams only (as the brief says "no regulariser yet"; replay is Phase 2). I'll mention that the old-skill delta in Phase 1 therefore measures *unprotected* forgetting.

### sleep.py
- QLoRA SFT on dream samples, chat-template formatting, loss on answer tokens only. Epochs/LR from config (start: 3 epochs, lr 2e-4, cosine). Adapter saved per night. Merge-vs-stack: Phase 1 implements **stack-then-merge into a fresh adapter lineage is out of scope**; Phase 1 saves the adapter and evaluates with it loaded (no merge). Merge into a 4-bit base is lossy, so merging will be done to an fp16 copy only if needed later.

### eval.py
- New-knowledge QA (no notebook): held-out phrasings; also report on train phrasings separately. Conditions: **before night** (base, no notebook), **after night** (adapter, no notebook), **with notebook** (base + retrieved notes — upper bound). Updated facts scored separately.
- Old-skill: the 200-item probe + WikiText perplexity, before/after night.
- Greedy decoding, fixed seed, raw per-item outputs saved to `results/`.

## 5. Phase 0 (concrete checks)
1. Install 3.11 (D1), create `.venv`, install torch+deps.
2. Print `torch.cuda.is_available()`, GPU name, VRAM.
3. Load 0.5B in 4-bit, generate once, report peak VRAM (`torch.cuda.max_memory_allocated` and reserved).
4. 20-step QLoRA run on dummy data; report peak VRAM + wall time.
Output → `results/phase0.json`, summary in `LOG.md`. If bitsandbytes fails: stop, report, ask (D2).

## 6. Phase 1 run & report
`run_phase1.py` (seed fixed) → `results/phase1/` containing: world day-1 files, notes, dreams, adapter, eval raw outputs, `metrics.json`, `night_timing.json`.
Summary table I will give you (all numbers from the run):

| Metric | Value |
|---|---|
| Note extraction recall | |
| QA acc before night (no notebook), held-out / train phrasings | |
| QA acc after night (no notebook), held-out / train phrasings | |
| QA acc with notebook (upper bound) | |
| Old-skill probe before → after (per sub-task) | |
| WikiText ppl before → after | |
| Dream diversity: distinct-1/2/3, self-BLEU, dispersion | |
| Dream filter pass-rate, #samples | |
| Night wall time, peak VRAM | |

Caveats I will state with it: single seed, n=1 day, 0.5B model, so differences are indicative, not statistically established; I'll give binomial CIs for accuracies.

## 7. Tests (pytest, Phase 1)
- notebook: append/read roundtrip, supersede-on-update, retrieval ranking, persistence.
- synthetic_world: determinism by seed, fact counts in range, updates reference earlier facts, held-out templates disjoint from train templates, answers derivable from the facts.
- diversity: known-answer cases for distinct-n, self-BLEU, dispersion (with a fake embedder to avoid model download in tests).

## 8. Process rules
- `git init`; small commits (scaffold → config → world+tests → notebook+tests → diversity+tests → day → dream → sleep → eval → phase scripts → results). `.gitignore` for `.venv`, `results/**/adapter*`, HF cache. Commits end with the Co-Authored-By trailer.
- LOG.md appended after each step: command, result, failures.
- Stop after Phase 1. No regulariser, no replay content, no 30-day run.

## 9. Risks
| Risk | Mitigation |
|---|---|
| 0.5B model gives poor note extraction / dream QA | measure; oracle-notes ablation clearly labelled |
| 3 epochs on ~30 facts overfits to dream phrasing, held-out acc stays low | that is a legitimate finding; report it, don't tune on held-out set |
| bitsandbytes Windows issues | D2 above |
| Windows dataloader/multiprocessing quirks | `num_workers=0` |
| GSM8K probe too noisy at 0.5B | report per-task, don't aggregate blindly |
| Base model already knows names | syllable-generated names + measured baseline |

## 10. Time estimate
Phase 0: ~30 min incl. downloads. Phase 1 code+tests: a few hours of agent work; the night itself should be minutes on a 0.5B model (will be measured, not guessed).

**Awaiting your OK (and answers to D1–D3, or I proceed with the stated defaults).**
D1 resolved by user: use Python 3.12 (no 3.11 install).

---
# Phase 2 plan (written 2026-11-24, after Phase 1 commit bf61d7b)

## Step A: dream-QA yield (Phase 1: 30/150 = 20% valid)
1. Diagnose: regenerate 150 raw QA dreams with the *old* prompt, classify every rejection (format, truncated, ungrounded, duplicate, off-topic/trivial), save 50 rejected examples and counts to `results/phase2_stepA/`.
2. Fixes, in order: strict one-QA-per-call format with 2 rotating few-shot examples; QA temperature 0.5 (paraphrase/counterfactual 0.9); grounding check (answer string in the note); up to 2 retries of rejected slots.
3. Target >=60% valid; report first-attempt yield, final slot fill, diversity metrics and generation time before/after.

## Step B: dream-diversity regulariser (data level, in `diversity.py` + `dream.py`)
- Metrics logged every night: distinct-1/2, self-BLEU, mean pairwise embedding distance (MiniLM, CPU), vocab entropy of dreams vs source notes.
- Pipeline: over-generate 3x -> drop near-duplicates (cosine > 0.92) -> greedy max-min (farthest-point / MMR with constant relevance) selection with per-fact coverage >= k=3 and per-kind quotas (QA/paraphrase/counterfactual/multi-hop = 45/25/15/15%).
- Collapse alarm: if distinct-2 or embedding dispersion on night t is >15% (relative) below night 1, raise sampling temperature by 0.1 (cap 1.2) and unlock more few-shot prompt variants; every alarm logged.
- Training-time KL term: optional ablation only; **not implemented in this phase**.

## Step C: replay (`replay.py`)
- Fixed buffer: ARC-Easy / HellaSwag / GSM8K **train** splits (probe uses test/validation, disjointness tested) + alpaca-cleaned short instructions; plus a reservoir (cap 300) of dreams from past nights.
- Replay ratio configurable, default 30% of each night's training mix, split half old-skill / half past dreams (all old-skill while the reservoir is empty).
- Adapter strategy: **one adapter trained continuously across nights** (default, implemented). Alternative, *not implemented*: merge the adapter into the weights each night and start a fresh one (costs quantisation error when merging into a 4-bit base; would need an fp16 shadow copy).

## Step D: 5-day pilot, 0.5B, 4 arms (naive | +regulariser | +replay | +both)
- Same seed, same world. Notes extracted once per day by the base model and shared across arms, so arms differ only in the night.
- Per arm/day: held-out-phrasing QA accuracy without notebook on today's facts and on earlier days' facts, old-skill probe, WikiText ppl, diversity, night time, peak VRAM. Output in `results/phase2_pilot/`, one plot per metric, table in LOG.md.
- Caveat to state with results: one seed, 5 days; no significance claims.
- After every commit: `git push origin main`; never force-push.

---
# Phase 3 plan (written 2026-11-25, after Phase 2 commit 2f8ae98)
Rules: runs are launched hidden and detached (Start-Process -WindowStyle Hidden + .bat, one Python process per run); NO faulthandler timer (dump_traceback_later crashed runs);
commit + push after every step; if a run dies twice, stop and report. One-seed numbers stay "indicative"; Step C is the first multi-seed evidence.

## A. Replay RAM spike (5.4-5.9 GB RSS, only in replay arms)
Finding so far: in both_v2 the RSS jump (0.8 -> 5.5 GB within ~80 s of training start, back to 0.5 GB when train() returns) is inside sleep.train; the reservoir build and replay dataset
phases stay at ~0.8 GB, so there is nothing to stream there (reservoir <= 1500 short dicts, old-skill file 400 items). Hypothesis to TEST (not assume): training on the longer replay
sequences (GSM8K/alpaca, up to 256 tokens) raises GPU memory so that, on a 4 GB card shared with other apps, Windows spills GPU allocations into system RAM that shows up as process RSS.
Plan: (1) harness that reproduces a real replay night (day-5 dreams + reservoir mix) and logs RSS, torch reserved/allocated and device used memory every second; (2) cap what training holds:
compute the LM-head logits only at assistant-token positions (mathematically identical loss; avoids a (batch x seq x 152k) fp32 logits tensor), check loss/grad equality; (3) re-profile.
Target: peak RSS < 3 GB. Must pass before any 30-day run.

## B. Recover today's accuracy without losing retention (both_v2 base: lr 1e-4, past 40% / old 20% / new 40%, 3 epochs; day 5: today .212, earlier .206)
5 days, seed 0, one change at a time, same world/notes: S1 lr back to 2e-4; S2 past-dream share 25% (old 20%, new 55%); S3 two epochs on today's dreams but replay items only in the first epoch.
Target: acc today >= 0.30 AND acc earlier >= 0.20 at day 5. Pick the setting by the target; if none meets it, the best on min(today/0.30, earlier/0.20) and say so.

## C. 3 seeds
naive and the best both_v2 setting, 5 days, seeds 0,1,2 (seed also sets the world: different facts per seed). Seed 0 of naive = phase-2 pilot run, seed 0 of both = the sweep run (same code path after Step A, which keeps the loss identical).
Report mean +- std (n=3) for acc today, acc earlier, old-skill, WikiText ppl, matched-size distinct-2 at day 5 (+ mean over days 2-5 for acc earlier).

## Go / no-go for the 30-day run (fixed BEFORE seeing Phase 3 results)
GO only if ALL hold: (1) peak RSS < 3 GB in the replay arm; (2) best both_v2, mean over 3 seeds, day 5: acc earlier >= 0.20 and acc today >= 0.25;
(3) old-skill >= 0.43 (base 0.460) and WikiText ppl <= 40 at day 5; (4) matched distinct-2 of both_v2 >= naive's and no collapse alarm in >= 2 of 3 seeds; (5) no run died of an unexplained crash in Phase 3;
(6) a measured per-night time that fits a 30-night budget (state the extrapolated hours). Otherwise NO-GO, with the failing criteria listed. Known risk to state either way: a single rank-16 adapter has finite capacity (1500 facts at 30 days).


---
# Outcomes (added 2026-12-02; the plan text above is unchanged, and the go/no-go criteria were not edited after the fact)
Full tables and caveats: LOG.md (sections "Phase 3 results" and "Phase 3 follow-up ... and Phase 4") and README.md. Every number here is read from the
metrics.csv / done.json files.

## Phase 3 A (RAM spike): done
Training peak process RAM 5017 MB -> 1763 MB on a real replay night by computing the LM head only at answer-token positions (identical loss, GPU-tested).

## Phase 3 B (sweep on both_v2, seed 0, day 5): S1 chosen
| setting | today | earlier | ppl | meets the target (today >= .30 and earlier >= .20) |
|---|---|---|---|---|
| base both_v2 (lr 1e-4) | 0.212 | 0.206 | 40.7 | no |
| S1 lr 2e-4 | 0.500 | 0.408 | 52.5 | **yes** |
| S2 past share 25% | 0.288 | 0.106 | 38.0 | no |
| S3 2 epochs new / 1 replay | 0.136 | 0.099 | 30.9 | no |

## Phase 3 C (3 seeds) and the go/no-go gate
- With S1 alone (day 5, mean over 3 seeds): earlier 0.367, today 0.495, old-skill 0.458, perplexity 48.8.
  The gate as written gave **NO-GO, failing criteria 1, 3 and 4** (RSS, perplexity, collapse alarms); naive's perplexity was 44.2.
- The condition for the planned P1-P3 sweep ("if ppl is the only failure") was not met, so it was not run at that point; it was run afterwards (results committed in 7b42f09).
- P1-P3 on seed 0: ppl P1 70.9, P2 58.3, P3 (KL to the base model on replay items, weight 0.1) 41.2, P3 with weight 0.2 36.5; S1 was 52.5.
- **S1 + KL 0.1 on 3 seeds, the same gate and the same criteria: GO** (earlier 0.325, today 0.377,
  old-skill 0.475, ppl 39.63 against the limit of 40, max peak RSS 2794 MB against 3000 MB).
  This is a post-hoc fix chosen after the NO-GO, and both margins are thin; see the caveats in LOG.md.

## Phase 4 (the 30-day run): done once
Seed 0, S1 + KL 0.2 (not the gated KL 0.1 setting), arm both_v2, single run, no 30-day naive control. Day 30: earlier-day accuracy 0.288 (mean over days 2-30 0.332),
today 0.619, old-skill 0.460 (range 0.430-0.500), perplexity 49.4
(day 5: 37.2), 4 collapse alarms, 13.3 h of night time.
The plan's known risk (finite adapter capacity at ~1500+ facts) was not isolated by this run.
