<p align="center">
  <img src="docs/figures/banner.png" alt="Sleep-Consolidating LLM: day, night, morning" width="100%">
</p>

# Sleep-Consolidating LLM

> A small language model that learns new facts **by day** (it writes them into an external notebook) and **consolidates them at night** (it dreams up varied practice data from its own notes and trains a LoRA adapter on it), so that afterwards it can answer **without the notebook** and without forgetting what it knew before.

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20%2B%20CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/model-Qwen2.5--0.5B--Instruct-6f42c1)
![Training](https://img.shields.io/badge/training-4--bit%20QLoRA%20on%20a%204%20GB%20GPU-0a7ea4)
![Tests](https://img.shields.io/badge/tests-50%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

**Contents:** [TL;DR](#tldr) · [The idea](#the-idea) · [How it works](#how-it-works) · [Methods in detail](#methods-in-detail) · [Experimental setup](#experimental-setup) · [Results](#results) · [What went wrong along the way](#what-went-wrong-along-the-way) · [Limitations](#limitations) · [Reproduce](#reproduce) · [Repository map](#repository-map) · [Roadmap](#roadmap) · [Related ideas](#related-ideas) · [License](#license)

---

## TL;DR

- **The task.** Each simulated *day* the model reads 20–50 new facts about an invented world (people, companies, cities; some facts overwrite earlier ones) and may only keep them in a notebook. Each *night* it generates its own practice data from the notebook and trains **one cumulative 4-bit LoRA adapter**. The test the next morning: answer *held-out phrasings* of the questions **with no notebook**, while keeping its old skills (ARC-Easy, HellaSwag, GSM8K, WikiText perplexity).
- **The contribution.** (1) A **dream-diversity regulariser** that measures collapse in the self-generated data and counters it at the data level; (2) **replay** of old-skill data and of *past days' dreams*, plus a **KL penalty to the base model**, to limit forgetting.
- **What it does** (3 seeds, day 5, mean ± std; *naive* = identical training on the model's raw dreams, with no regulariser, replay or KL):
  accuracy on **earlier days' facts 0.325 ± 0.055 vs 0.035 ± 0.009**; on today's facts 0.377 ± 0.078 vs 0.108 ± 0.064; old-skill probe 0.475 ± 0.009 vs 0.392 ± 0.018 (base model 0.460); WikiText perplexity 39.6 ± 1.4 vs 44.2 ± 3.8 (base model 26.6).
- **30 simulated days** (one run): accuracy on earlier days' facts never decays, staying between 0.276 and 0.413 (0.288 on 1,838 questions on day 30), and the old-skill probe stays at 0.430–0.500 (base model 0.460). But WikiText perplexity creeps from 30.1 to 49.4, and only about 30% of earlier facts are recalled.
- **Honest summary.** The pre-registered 5-day go/no-go gate passes, narrowly (perplexity 39.6 against a limit of 40; seed 0 alone is 41.2). General-language drift is the unsolved cost. Everything is one small model on synthetic facts; read [Limitations](#limitations) before trusting any single number.

## The idea

Brains are thought to learn in two stages: a fast episodic store (hippocampus) takes in today's experience, and during sleep it is *replayed* so that the slow store (neocortex) can absorb it without overwriting older knowledge. This project turns that analogy into an experiment on a language model. It is an analogy, not a claim about the brain.

| in the brain | in this project |
|---|---|
| hippocampus: fast, episodic | the **notebook**: append-only JSONL notes, retrieved into the prompt |
| neocortex: slow, distributed | one **LoRA adapter** on a frozen 4-bit base model |
| sleep replay | **dreams**: generated QA, paraphrases, counterfactuals and multi-hop questions |
| interleaving old memories | **replay buffer** (old skills + past dreams) and a **KL penalty** to the base model |

Two things are known to go wrong, and they are what the project studies:

1. **Self-generated data collapses.** A model trained on its own output produces more and more repetitive data. Here: the dreams lose diversity from night to night, so the regulariser measures it every night and acts on it.
2. **Fine-tuning forgets.** Training on tonight's facts erases old skills *and* earlier days' facts. Here: replay and a KL anchor to the base model.

## How it works

```mermaid
flowchart LR
    subgraph DAY["DAY: weights frozen, knowledge lives in context"]
        D1["new documents<br/>20-50 facts"] --> D2["agent extracts<br/>subject | relation | object"]
        D2 --> D3[("notebook.jsonl<br/>updates supersede old notes")]
    end
    subgraph NIGHT["NIGHT: weights change"]
        N1["dream: QA, paraphrase,<br/>counterfactual, multi-hop"] --> N2["diversity regulariser<br/>over-generate, dedupe, select"]
        N2 --> N3["mix with replay:<br/>past dreams + old-skill data"]
        N3 --> N4["QLoRA on ONE<br/>cumulative adapter<br/>+ KL to the base model"]
    end
    subgraph MORNING["NEXT MORNING"]
        E1["answer questions<br/>WITHOUT the notebook"]
        E2["old-skill probe<br/>WikiText perplexity"]
    end
    D3 --> N1
    N4 --> E1
    N4 --> E2
    N4 -. "same adapter, next day" .-> D1
```

The night in more detail:

```mermaid
flowchart TD
    notes["today's active notes"] --> gen["generate candidates<br/>answer-first QA, paraphrase,<br/>counterfactual, multi-hop"]
    gen --> val{"validate:<br/>format, grounding,<br/>topic, duplicate"}
    val -- "rejected" --> retry["retry up to 2 times"]
    retry --> gen
    val -- "valid" --> pool["candidate pool"]
    pool --> dedup["drop near-duplicates<br/>cosine similarity above 0.92"]
    dedup --> enough{"pool at least 2x quota<br/>for every dream kind?"}
    enough -- "no, at most 3 rounds" --> gen
    enough -- "yes" --> select["farthest-point selection<br/>at least 3 dreams per fact,<br/>per-kind quotas"]
    select --> metrics["night metrics + collapse alarm<br/>raise temperature, add prompt variety"]
    select --> mix["tonight's training batch"]
    res[("reservoir of past dreams<br/>day-balanced, no counterfactuals,<br/>superseded facts pruned")] --> mix
    old[("old-skill buffer<br/>ARC, HellaSwag, GSM8K, Alpaca")] --> mix
    mix --> train["LoRA training:<br/>cross-entropy + KL to base on replay items"]
    train --> adapter[("adapter, kept for tomorrow")]
```

| stage | what it does | code |
|---|---|---|
| world | seeded fictional world, 20–50 facts per day, 20% of facts from day 2 on are updates, held-out question phrasings | `src/sleepllm/data/synthetic_world.py` |
| notebook | append-only JSONL notes with BM25 retrieval; a later note on the same (subject, relation) supersedes earlier ones | `src/sleepllm/notebook.py` |
| day | the model extracts a `subject \| relation \| object` key from each sentence (few-shot); extraction recall and precision are measured against ground truth | `src/sleepllm/day.py` |
| dream | generation, validation, retries, adaptive over-generation, selection, collapse alarm | `src/sleepllm/dream.py`, `src/sleepllm/diversity.py` |
| replay | fixed old-skill buffer (400 items from the *train* splits) and a reservoir of past dreams | `src/sleepllm/replay.py` |
| sleep | QLoRA training with answer-token loss, optional KL to the base model | `src/sleepllm/sleep.py` |
| eval | accuracy without the notebook, old-skill probe, WikiText perplexity | `src/sleepllm/eval.py` |
| driver | day/night loop, per-day checkpoints, resumable | `src/sleepllm/pilot.py`, `scripts/run_pilot.py` |

## Methods in detail

### The synthetic world

Facts are invented so the base model cannot know them and answers can be checked exactly. Names are generated from syllables; relations are below. Each relation has 3 *training* question templates (dreams may use them) and 2 *held-out* templates that never appear in any dream or training example; accuracy is always measured on the held-out phrasings. A test enforces that the two sets are disjoint.

```mermaid
erDiagram
    PERSON }o--|| COMPANY : employer
    PERSON }o--|| CITY : home_city
    COMPANY }o--|| CITY : hq
    COMPANY }o--|| PERSON : ceo
    PERSON {
        string role
        int birth_year
    }
    COMPANY {
        int founded
        string product
    }
```

From day 2 on, 20% of each day's facts overwrite an earlier fact (for example a new CEO), and the correct answer is always the latest value.

### Dreams: answer-first generation

Asking a 0.5B model for "a question and its answer" fails most of the time: it invents long answers that are not in the note, or breaks the format. The fix was to **take the answer from the note and let the model write only the question**, then validate it (mentions the subject, does not leak the answer, ends in a question mark, not truncated, not a duplicate), with up to two retries. Dream kinds: QA (45%), paraphrase (25%), counterfactual "in an alternate world" variants (15%) and two-note multi-hop questions (15%).

<p align="center"><img src="docs/figures/dream_yield.png" alt="Outcome of each dream-QA generation attempt, before and after the answer-first fix" width="85%"></p>

| generator | attempts | valid | valid per attempt | first-pass slot yield | final slot fill |
|---|---|---|---|---|---|
| Phase 1 prompt | 150 | 29 | 19.3% | 19.3% | n/a (no retries) |
| answer-first + retries | 230 | 132 | 57.4% | 68.7% | 88.0% |

### The dream-diversity regulariser

It works on the data, not on the loss, in four steps (all implemented in `dream.py` and `diversity.py`):

1. **Over-generate until the pool is big enough.** Keep generating candidates until every dream kind has at least 2× its quota of *non-duplicate* candidates (at most 3 rounds). An early version generated a fixed 3× and then threw so much away that selection had nothing to choose from.
2. **Drop near-duplicates** (cosine similarity above 0.92 on `all-MiniLM-L6-v2` embeddings, run on the CPU).
3. **Select a diverse subset** by farthest-point (max-min) selection with at least 3 dreams per fact and per-kind quotas. If a kind is short, its quota may be exceeded by at most 1.5×; the set is allowed to come out smaller instead of being topped up with one low-diversity kind.
4. **Watch for collapse.** Every night the pipeline logs distinct-1/2/3, self-BLEU, embedding dispersion and vocabulary entropy (against the source notes), plus candidates generated, kept and rejected and the diversity of kept versus rejected. If the *size-matched* distinct-2 or dispersion falls more than 15% below night 1, the next night's sampling temperature rises by 0.1 (cap 1.2) and one more few-shot prompt variant is unlocked.

Raw distinct-n depends on how many samples there are, so the alarm and all comparisons use a **size-matched** version (the mean over random subsets of 100 dreams).

<p align="center"><img src="docs/figures/dream_diversity_by_day.png" alt="Size-matched distinct-2 of the dreams by day for four arms" width="60%"></p>

### Replay and the KL penalty

Each night's training batch is **40% new dreams, 40% past-day dreams and 20% old-skill items**.

- **Old-skill buffer:** 400 items, 100 each from the *train* splits of ARC-Easy, HellaSwag and GSM8K and from `alpaca-cleaned`. A test checks that it never overlaps the evaluation items.
- **Reservoir of past dreams:** capped at 1,500, filled day by day and sampled **day-balanced** (every earlier day gets an equal share). Counterfactual dreams are excluded because they are not true, and dreams about a fact that a later note superseded are pruned.
- **KL to the base model:** on the answer tokens of replay items the loss adds `w · KL(p_base ‖ p_adapter)`, where the base model is the same network with the adapter switched off. It anchors general behaviour. `w = 0.1` was used for the three-seed gate and `w = 0.2` for the 30-day run.
- **One cumulative adapter** is trained across nights. Merging the adapter into the weights every night was considered and *not* implemented: merging into a 4-bit base is lossy and costs extra memory on a 4 GB card.

### Training and memory

QLoRA: NF4 base, rank 16, alpha 32, all attention and MLP projections, gradient checkpointing, micro-batch 2 × 8 accumulation steps, sequence length 256, 3 epochs per night with a cosine schedule. Early pilot runs were killed by running out of system RAM. The cause was not a dataset load but the full `(batch × sequence × 152k-vocabulary)` float32 logits tensor: PyTorch reserved more GPU memory than the 4 GB card has and Windows spilled the rest into system RAM. Computing the language-model head **only at answer-token positions** gives the same loss and gradients (checked by a GPU unit test) at about a third of the process RAM.

<p align="center"><img src="docs/figures/ram_fix.png" alt="Process RAM and GPU memory over one replay night, before and after the fix" width="85%"></p>

| training path | peak process RAM | peak GPU memory reserved | min free system RAM | train time |
|---|---|---|---|---|
| full logits | 5017 MB | 6870 MB | 0.00 GB | 143 s |
| logits only at answer tokens | 1763 MB | 2018 MB | 3.84 GB | 123 s |

## Experimental setup

- **Hardware and software:** Windows 11, NVIDIA RTX 3050 Laptop GPU (4 GB), Python 3.12.10, PyTorch 2.6.0 + CUDA 12.4, transformers 5.24.0, peft 0.22.0, bitsandbytes 0.50.2 (4-bit works natively on Windows; no WSL needed).
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`, 4-bit. A config for the 1.5B model exists (`configs/final_1p5b.yaml`) but has **not** been run.
- **Protocol:** each experiment simulates 5 (or 30) days. All arms of one comparison share the same seeded world and the same notes (extracted once by the base model), so they differ only in the night.
- **Seeds:** the seed also changes the world (different facts), so seed-to-seed variation includes world difficulty.

| metric | meaning |
|---|---|
| accuracy on **today's** facts | held-out phrasings of facts first stated today, answered with no notebook; 44–100 questions per day |
| accuracy on **earlier days'** facts | the same, for facts stated on any earlier day (latest value if updated); grows to 1,838 questions by day 30 |
| **old-skill probe** | 200 fixed items: 80 ARC-Easy and 80 HellaSwag (log-likelihood choice) plus 40 GSM8K (exact match). The base model scores 0.460 |
| **WikiText-2 perplexity** | first 50k tokens of the test split; base model 26.6; lower is better |
| **matched distinct-2** | distinct-2 of tonight's dreams averaged over random 100-dream subsets, so sets of different sizes compare fairly |
| **collapse alarm** | size-matched distinct-2 or dispersion more than 15% below night 1 |

## Results

```mermaid
flowchart LR
    P0["Phase 0<br/>setup check<br/>4-bit QLoRA fits:<br/>1.7 GB peak at batch 2"] --> P1["Phase 1<br/>one day and night<br/>0.00 to 0.14 without<br/>the notebook"]
    P1 --> P2["Phase 2<br/>pilot, 4 arms, then v2<br/>replay of past dreams<br/>holds earlier days"]
    P2 --> P3["Phase 3<br/>RAM fix, sweep, 3 seeds<br/>KL to base tames<br/>perplexity: gate passes"]
    P3 --> P4["Phase 4<br/>30 simulated days"]
```

Every number below is generated from the files in `results/` by `scripts/make_readme_assets.py`; the chronological lab notebook with the failures is [`LOG.md`](LOG.md).

### Phase 1: one day, one night

A single day of 50 facts and one night of naive dreaming, with no regulariser or replay. The model starts at zero (the facts are invented), learns about 14% of them into the adapter, and loses some old skill. With the notebook in the prompt it answers 73%, which is the ceiling for this approach.

| metric | value |
|---|---|
| QA accuracy before the night (no notebook) | 0.000 |
| QA accuracy after the night (no notebook), all / held-out phrasings | 0.144 / 0.130 |
| QA accuracy with the notebook in the prompt (upper bound) | 0.728 |
| old-skill probe before → after | 0.460 → 0.415 |
| WikiText-2 perplexity before → after | 26.6 → 28.8 |
| dream set: samples / distinct-1 / distinct-2 / self-BLEU | 141 / 0.157 / 0.385 / 0.711 |
| one night (dreaming + training) | 178 s |

These Phase 1 numbers come from the original Phase 1 runner (commit `bf61d7b`, now in `scripts/legacy/`), which used a first, naive dream generator. The current code does not reproduce them exactly.

### Phase 2: pilot with four arms, then a second version

Five days, seed 0. *v1* is the first implementation; *v2* adds adaptive over-generation, the day-balanced past-dream reservoir, pruning of superseded facts and a lower learning rate (1e-4). These changes were made together, so the table does not say which one matters most.

| arm (seed 0, day 5) | today | earlier days | old-skill | WikiText ppl | matched distinct-2 |
|---|---|---|---|---|---|
| naive | 0.182 | 0.025 | 0.375 | 46.2 | 0.404 |
| reg v1 | 0.106 | 0.025 | 0.390 | 62.5 | 0.364 |
| reg v2 | 0.167 | 0.043 | 0.385 | 61.1 | 0.379 |
| replay v1 | 0.364 | 0.071 | 0.465 | 37.0 | 0.413 |
| replay v2 | 0.227 | 0.195 | 0.450 | 35.6 | 0.420 |
| both v1 | 0.258 | 0.060 | 0.450 | 43.5 | 0.399 |
| both v2 (lr 1e-4) | 0.212 | 0.206 | 0.425 | 40.7 | 0.471 |
| *base model* | n/a | n/a | 0.460 | 26.6 | n/a |

<p align="center"><img src="docs/figures/retention_by_day.png" alt="Accuracy on earlier days' facts and on today's facts by day for the Phase 2 arms" width="95%"></p>

Only the v2 replay arms keep earlier days' facts (about 0.2 on each of days 2–5). v1 replay, which sampled past dreams uniformly, falls to 0.06–0.07 by day 5, close to the naive 0.03. The regulariser on its own did not improve retention or perplexity.

### Phase 3: recovering accuracy without wrecking perplexity

Raising the learning rate to 2e-4 (S1) lifted both accuracy columns but pushed perplexity to 52.5. Four attempts to fix that, each changing one thing:

| setting (seed 0, day 5) | today | earlier days | old-skill | WikiText ppl | matched distinct-2 | alarm days |
|---|---|---|---|---|---|---|
| both v2 (lr 1e-4) | 0.212 | 0.206 | 0.425 | 40.7 | 0.471 | 0 |
| S1 lr 2e-4 | 0.500 | 0.408 | 0.440 | 52.5 | 0.433 | 1 |
| S2 past share 25% | 0.288 | 0.106 | 0.445 | 38.0 | 0.442 | 1 |
| S3 2 epochs new / 1 replay | 0.136 | 0.099 | 0.475 | 30.9 | 0.503 | 0 |
| P1 text replay 12% | 0.439 | 0.401 | 0.460 | 70.9 | 0.468 | 0 |
| P2 lr floor 5e-5 | 0.515 | 0.450 | 0.440 | 58.3 | 0.441 | 1 |
| P3 KL 0.1 | 0.409 | 0.383 | 0.480 | 41.2 | 0.446 | 0 |
| P3 KL 0.2 | 0.545 | 0.408 | 0.470 | 36.5 | 0.457 | 0 |

<p align="center"><img src="docs/figures/tradeoff_map.png" alt="Scatter of perplexity versus accuracy on earlier days for every Phase 3 run" width="80%"></p>

- **P3, the KL penalty to the base model, is the only fix that worked.** On seed 0 it gives perplexity 41.2 with weight 0.1 and 36.5 with weight 0.2 (against 52.5 without it), and over three seeds 0.1 gives 39.6 on average. The price is some accuracy, and weight 0.1 only just reaches the limit of 40.
- Replaying WikiText *training* text (P1) made perplexity much *worse* (70.9); I did not investigate why. A learning-rate floor (P2) also did not help.

<p align="center"><img src="docs/figures/perplexity_by_day.png" alt="WikiText perplexity by day for the fix options and for three seeds" width="95%"></p>

### Three seeds and the go/no-go gate

`naive` against the same system without (`S1`) and with (`S1 + KL 0.1`) the KL penalty, three seeds each:

| day 5, mean ± std over 3 seeds | naive | S1 (lr 2e-4) | S1 + KL 0.1 |
|---|---|---|---|
| accuracy on today's facts | 0.108 ± 0.064 | 0.495 ± 0.127 | 0.377 ± 0.078 |
| accuracy on earlier days' facts | 0.035 ± 0.009 | 0.367 ± 0.046 | 0.325 ± 0.055 |
| old-skill probe (base model 0.460) | 0.392 ± 0.018 | 0.458 ± 0.020 | 0.475 ± 0.009 |
| WikiText-2 perplexity (base model 26.6) | 44.2 ± 3.8 | 48.8 ± 3.4 | 39.6 ± 1.4 |
| matched distinct-2 of the dreams | 0.375 ± 0.031 | 0.452 ± 0.019 | 0.469 ± 0.034 |
| peak process RAM, MB | 2114 ± 69 (seed 0 not measured) | 2492 ± 712 | 2522 ± 453 |
| mean night time, s | 287 ± 161 | 1112 ± 381 | 869 ± 104 |

<p align="center"><img src="docs/figures/final_three_seed.png" alt="Day-5 results for three seeds: accuracy, old-skill probe and perplexity" width="100%"></p>

Per seed (today / earlier / old-skill / perplexity):

| run | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| naive: today / earlier / old-skill / ppl | 0.18 / 0.02 / 0.38 / 46.2 | 0.08 / 0.04 / 0.39 / 46.5 | 0.07 / 0.04 / 0.41 / 39.9 |
| S1 (lr 2e-4): today / earlier / old-skill / ppl | 0.50 / 0.41 / 0.44 / 52.5 | 0.37 / 0.32 / 0.46 / 47.9 | 0.62 / 0.38 / 0.48 / 46.0 |
| S1 + KL 0.1: today / earlier / old-skill / ppl | 0.41 / 0.38 / 0.48 / 41.2 | 0.29 / 0.27 / 0.48 / 38.7 | 0.43 / 0.32 / 0.47 / 38.9 |

Before looking at any of these results, `PLAN.md` fixed six criteria for going on to a 30-day run. Applied unchanged to `S1 + KL 0.1`:

| # | criterion (from PLAN.md, unchanged) | result | measured |
|---|---|---|---|
| 1 | peak RSS < 3 GB in the replay arm | **PASS** | max over seeds 2794 MB |
| 2 | mean acc earlier ≥ 0.20 and acc today ≥ 0.25 (day 5) | **PASS** | earlier 0.325, today 0.377 |
| 3 | old-skill ≥ 0.43 and WikiText ppl ≤ 40 (day 5, mean) | **PASS** | old-skill 0.475, ppl 39.63 |
| 4 | matched distinct-2 ≥ naive, and no collapse alarm in ≥ 2 of 3 seeds | **PASS** | distinct-2 0.469 vs naive 0.375; alarm-free seeds 2/3 |
| 5 | no run died of an unexplained crash | **PASS** | all 3 runs finished 5 days and their logs contain no FAILED/Traceback |
| 6 | measured night time fits a 30-night budget | **PASS** | 869 s per night → 7.2 h of night time for 30 nights |

**Decision for `S1 + KL 0.1`: GO** (failing: none)

The gate passes, but **by thin margins on two criteria** (perplexity 39.63 against 40; process RAM 2,794 MB against 3,000 MB). The KL penalty also costs accuracy: against `S1` today's accuracy drops from 0.495 to 0.377 and earlier days' from 0.367 to 0.325. An earlier gate evaluation of `S1` alone (before the KL penalty existed) was a NO-GO on perplexity, RAM and alarms (its RAM failure came from two samples taken right after the laptop woke from sleep); the KL run is the one that passes.

### Thirty simulated days

One run, seed 0, `S1 + KL 0.2` (the stronger penalty gave the best seed-0 perplexity; it was not part of the three-seed gate). About 17 hours of wall-clock time.

| quantity | value |
|---|---|
| nights simulated / earlier-day questions asked on day 30 | 30 / 1838 |
| accuracy on earlier days' facts: day 2 → day 30 (mean over days 2–30) | 0.350 → 0.288 (0.332) |
| accuracy on earlier days' facts, min / max over days 2–30 | 0.276 / 0.413 |
| accuracy on today's facts, mean of days 21–30 | 0.593 |
| old-skill probe: min / max over 30 days (base model 0.460) | 0.430 / 0.500 |
| WikiText-2 perplexity: day 1 → day 5 → day 30 (base model 26.6) | 30.1 → 37.2 → 49.4 |
| matched distinct-2 of the dreams: day 1 → day 30 | 0.523 → 0.472 |
| collapse alarms (days) | 4 (7, 13, 24, 26) |
| mean night time / total night time | 1597 s / 13.3 h |
| peak process RAM / peak VRAM (4096 MB card) | 1939 MB / 2341 MB |

<p align="center"><img src="docs/figures/thirty_day.png" alt="30-day curves: accuracy, old-skill probe, perplexity and dream diversity" width="95%"></p>

Over 30 nights the adapter keeps a stable share of earlier facts and does not lose old skills, but its general-language perplexity drifts steadily away from the base model, and the dreams get less diverse. The collapse alarm fired four times (days 7, 13, 24 and 26); the first three each raised the dream temperature by 0.1, reaching the 0.3 cap, and by the fourth it was already at the cap.

## What went wrong along the way

- **Only 19% of dream QA was usable.** The model invented long, ungrounded answers. Answer-first generation took valid attempts to 57%.
- **The regulariser first looked harmful.** Part of that was a metric artefact (distinct-n depends on the number of samples, hence the size-matched metric), part a pool too small to select from, and part a quota fallback that flooded the set with counterfactuals.
- **A 5 GB RAM spike** in replay runs came from the logits tensor, not from the data (see above). Two runs were killed by the operating system before it was found.
- **A wrong crash diagnosis.** Intermittent crashes were first blamed on a bitsandbytes kernel. The real cause was a debugging watchdog (`faulthandler.dump_traceback_later`) that I had added myself. The kernel workaround stayed as an opt-in switch and was not used for any result. Details in [`results/phase2_pilot/crash_evidence/README.md`](results/phase2_pilot/crash_evidence/README.md).
- **Interruptions.** A system restart and a laptop sleep interrupted runs; the loop checkpoints the adapter and all state before it appends each day's row, so a run resumes from the last finished day.

## Limitations

- **Scale and task.** One 0.5B model; templated synthetic facts; held-out phrasings are 2 templates per relation, so this measures generalisation to new phrasings of the same kinds of fact, not open-domain knowledge.
- **Recall is modest.** Even the best system recalls only about 30% of earlier facts. For scale: in Phase 1, with one day's 50 facts in the notebook, the base model answered 73%. That is a different, easier setting, and I did not measure a notebook at 30 days, but it suggests the adapter is a slow, partial store.
- **Statistics.** Three seeds, each a different world; standard deviations are shown, but there are no significance tests. The old-skill probe has 200 items (binomial 95% interval of roughly ±0.07 per run), so differences of a few hundredths are noise.
- **Selection effects.** `S1` and the KL settings were chosen after looking at seed 0, so seed-0 numbers for them are optimistic. For `KL 0.1`, seeds 1 and 2 were run afterwards and are untouched.
- **The gate is thin and short.** The perplexity margin is 0.37; a 5-day gate does not predict day 30 (perplexity is 36–41 at day 5 and 49 at day 30).
- **The 30-day run** is a single run with `KL 0.2`, which was not three-seed validated; there is **no 30-day naive baseline**, so the 30-day numbers are not compared against a control. Adapter capacity beyond about 1,800 questions is untested.
- **Missing ablations.** There is no three-seed run of the regulariser alone, replay alone or KL alone for the final configuration, so the contribution of each part is not isolated. In the pilot the regulariser alone did not beat naive on diversity at day 5 (0.379 against 0.404); with replay it did.
- **Metrics are proxies.** Distinct-n and embedding dispersion measure variety, not usefulness; WikiText perplexity measures drift in one domain.
- **RAM for the seed-0 `naive` run** was not measured, because the logger was added later; its row in the three-seed table averages two seeds.
- **Hardware.** Everything ran on one Windows laptop; results on other hardware may differ numerically.

## Reproduce

Tested on Windows 11 with an NVIDIA GPU; the models and datasets (ARC, HellaSwag, GSM8K, WikiText-2, Alpaca) download from the Hugging Face Hub on first use.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # install torch first (CUDA 12.4 build)
pip install -r requirements.txt
pytest -q                          # 50 tests; the 2 GPU tests are skipped when CUDA is not available

python scripts/phase0_checks.py    # CUDA, 4-bit load and a 20-step QLoRA smoke test on random tokens

# The presets behind the reported numbers. Runs are resumable: re-running the same command continues after the last finished day.
python scripts/run_experiment.py --preset baseline --days 5 --seed 0   # naive: no regulariser, replay or KL
python scripts/run_experiment.py --preset gate     --days 5 --seed 0   # S1 + KL 0.1, one cell of the 3-seed gate (seeds 0, 1, 2)
python scripts/run_experiment.py --preset final                        # the 30-day run (S1 + KL 0.2)
python scripts/run_experiment.py --preset final --dry-run              # print the resolved settings; trains nothing

# Any arm or setting directly (one arm per process keeps memory low; arms: naive reg replay both reg_v2 replay_v2 both_v2)
python scripts/run_pilot.py --days 5 --arms both_v2 --set out_dir=results/mine lora.lr=0.0002 lora.kl_weight=0.1

# rebuild every figure and table in this README from results/
python scripts/make_readme_assets.py
python scripts/build_readme.py
```

Outputs of `run_experiment.py` go to `results/experiments/<preset>_seed<N>_<days>d/` (override with `--out`), with `metrics.csv`, per-day JSON, the dreams and the QA answers.
`--seed` sets both the training seed and the world seed. The Phase 1 runner now lives in [`scripts/legacy/`](scripts/legacy/README.md) and does not run on the current code; `run_pilot.py --days 1 --arms naive` is its replacement.

Any config value can be overridden with `--set section.key=value` on either entry point (see `src/sleepllm/config.py`). A 5-day arm takes roughly 1.5–2 hours on an RTX 3050 Laptop; the 30-day run took about 17 hours, of which 13.3 hours were nights. Adapters are written next to the results but are git-ignored.

## Repository map

```mermaid
flowchart LR
    run["scripts/run_pilot.py"] --> pilot
    subgraph pkg["src/sleepllm"]
        pilot["pilot.py<br/>day and night loop,<br/>arms, checkpoints"]
        day["day.py<br/>read documents,<br/>write notes"]
        notebook["notebook.py<br/>JSONL notes,<br/>retrieval"]
        dream["dream.py<br/>generate and validate<br/>dreams, regulariser"]
        diversity["diversity.py<br/>metrics, dedupe,<br/>selection, alarm"]
        replay["replay.py<br/>old-skill buffer,<br/>dream reservoir"]
        sleep["sleep.py<br/>QLoRA training,<br/>KL penalty"]
        evalm["eval.py<br/>QA accuracy, old-skill,<br/>perplexity"]
        llm["llm.py<br/>4-bit loading,<br/>batched generation"]
        world["data/synthetic_world.py<br/>world and questions"]
        cfg["config.py<br/>YAML and dataclasses"]
        utils["utils.py<br/>seeding, JSONL, CSV"]
    end
    pilot --> day & dream & sleep & evalm & replay & cfg
    day --> notebook
    dream --> diversity
    day & dream & sleep & evalm --> llm
    day & dream & evalm --> world
    notebook & replay --> utils
```

```text
.
├── README.md               this file (generated from docs/README.template.md)
├── PLAN.md                 the plan, including the go/no-go criteria fixed in advance
├── LOG.md                  lab notebook: what was run, what came out, what broke
├── configs/                dev_0p5b.yaml (0.5B), final_1p5b.yaml (1.5B, not run yet)
├── src/sleepllm/           the library (see the module map above)
├── LICENSE                 MIT (code and original text; see data/NOTICE.md for the data)
├── scripts/                run_pilot.py (main driver), run_experiment.py (presets), phase0_checks.py,
│                           aggregate_seeds.py, make_readme_assets.py, build_readme.py,
│                           profile_*.py (memory profiling), *.bat (launchers used for the long runs),
│                           legacy/ (the Phase 1 runner, kept for the record, not runnable)
├── tests/                  50 tests: notebook, world, diversity, regulariser, replay, lean logits, KL, run_experiment
├── data/                   old-skill probe items, replay pools (small JSONL files), NOTICE.md
├── docs/                   README template, figures/, tables/
└── results/                raw outputs per phase: metrics.csv, per-day JSON, dreams, QA answers, logs
    ├── phase0*.json  phase1/  phase2_stepA/  phase2_pilot/  phase3/  phase4/day30_kl02/
```

## Roadmap

- Run the **1.5B model** (config ready).
- A **30-day naive baseline** and several 30-day seeds, so the long-run numbers have a control.
- Three-seed **ablations** of the regulariser, replay and KL penalty separately.
- Find out why general-text replay *hurt* perplexity, and try other ways to stop the long-run drift.
- Test **adapter capacity** (rank, or merging the adapter every night) beyond a few thousand facts.
- Evaluate general-language drift on more than WikiText.

## Related ideas

- McClelland, McNaughton and O'Reilly (1995), *Why there are complementary learning systems in the hippocampus and neocortex*, Psychological Review.
- Shin et al. (2017), *Continual Learning with Deep Generative Replay*, NeurIPS.
- Shumailov et al. (2024), *AI models collapse when trained on recursively generated data*, Nature.

## License

The code and original text are released under the [MIT License](LICENSE). The small JSONL files in `data/` are excerpts of public datasets (ARC, HellaSwag, GSM8K, WikiText-2, alpaca-cleaned) and keep their own licenses; see [`data/NOTICE.md`](data/NOTICE.md).
