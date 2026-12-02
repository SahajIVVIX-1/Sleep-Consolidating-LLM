# LOG

## 2026-11-23/24 Phase 0
- Env: Windows 11, Python 3.12.10 (user chose 3.12 over 3.11), RTX 3050 Laptop 4096 MiB, no WSL2 needed.
- torch 2.6.0+cu124 install took ~25 min (slow link, ~1.2 MB/s). cuda_available=True.
- Unit tests (notebook, world, diversity): 15 passed.
- bitsandbytes 0.50.2 4-bit NF4 load on native Windows: **works**. transformers 5.24.0, peft 0.22.0.
- Qwen2.5-0.5B-Instruct 4-bit: VRAM after load 436 MB, peak during generate 448 MB (results/phase0.json). First load 870 s was the model download; cached load 1.3 s.
- 20-step QLoRA on random tokens (r=16, all linear, grad ckpt):
  - batch 4 x seq 384: 60.7 s, peak 3616 MB allocated / 3828 reserved -> too close to 4 GB.
  - batch 2 x seq 256: 12.6 s, peak 1748 MB allocated / 2044 reserved (results/phase0_b2s256.json).
  - Decision: default micro_batch=2, grad_accum=8, max_seq_len=256. (Large 152k vocab logits dominate memory.)
  - Loss ~13 -> 12 is on random tokens, only a smoke test.
- Note: requirements.txt is a pip freeze; torch needs the cu124 index URL (noted in file header).

## Phase 1 (one day/night cycle, seed 0, Qwen2.5-0.5B-Instruct 4-bit, results/phase1/)
- Ran `scripts/run_phase1.py` once, end to end. Raw outputs in results/phase1/ (metrics.json, qa_*.jsonl, dreams.jsonl, notebook.jsonl, train_log.csv).
- Broke: first extraction prompt parsed 5/50 sentences (model prefixes "Fact:", wrong relations). Fixed by stripping the prefix and one few-shot example per relation -> 41/50 parsed, recall 0.70, precision 0.85 vs ground truth.
- Dream QA yield is low: 30 of 150 raw QA samples passed the answer-in-note filter (20%); paraphrase 86/100; counterfactual 25/50.
- QA accuracy (250 questions = 50 facts x 5 phrasings): before 0.000, after night (no notebook) 0.144 (held-out 0.130), with notebook (base) 0.728.
- Old-skill probe overall 0.460 -> 0.415 (n=200, CIs overlap); GSM8K 0.20 -> 0.10 (n=40); WikiText ppl 26.57 -> 28.83.
- Night: 178 s (dream 58 s + train 119 s), 27 optimiser steps, peak 1.4 GB VRAM.
- Not done: ablation without counterfactuals; multiple seeds.

## Phase 2, Step A: dream-QA yield (results/phase2_stepA/)
- Diagnosis of old generator (150 raw QA at temp 0.8, no retries): ok 29 (19.3%), format 78, ungrounded 32, off_topic 8, truncated 2, duplicate 1. In the 50-sample of rejects: format 33, ungrounded 15, off_topic 2. Typical failures: the 0.5B model invents long elaborate answers ("A: The name Kriader is derived from ...") or asks about things the note does not say, so answer >14 words or answer not in note.
- First attempt at fixing (strict Q:/A: format, 2 few-shot examples, temp 0.5, grounding check, 2 retries): first-pass yield only 30%, final fill 53% (format 136 rejects, truncated 46). Format constraints alone were not enough.
- Fix that worked: **answer-first generation**. The answer span is taken from the note's extracted key (its object) and the model only writes the question; validation requires the question to mention the subject, not contain the answer, end with '?'. Consequence: only notes with a parsed key (41/50 on day 1) get QA dreams; the rest get paraphrase/counterfactual.
- Result (150 slots, qa temp 0.5): first-pass yield 68.7%, final fill 88% after <=2 retries, valid per generation attempt 57%. Old: 19.3%. Generation time 21 s (old: 30 s for 150 raw). Rejects remaining: off_topic 55, duplicate 42, format 1.
- Diversity (size-matched to the old 29 valid items, mean of 20 subsamples): distinct-2 0.634 vs old 0.503, self-BLEU 0.263 vs 0.469 (lower is better), embedding dispersion 0.743 vs 0.764 (slightly lower). On the full 132-item set distinct-2 is 0.32 simply because bigram repeats grow with set size. Qa temp sweep (0.5/0.8/1.0): yield stays 69-70%, matched-size distinct-2 0.63/0.65/0.66. Kept qa_temp=0.5 as specified.
- Caveat: "no loss in diversity" holds for distinct-n and self-BLEU; dispersion is ~0.02 lower (one old set, no variance estimate).

## Phase 2, Step D: 5-day pilot, 4 arms (results/phase2_pilot/, plots in results/phase2_pilot/plots/)
Qwen2.5-0.5B-Instruct 4-bit, seed 0, same world and same base-model notes for all arms, one adapter trained continuously over 5 nights, QA scored on held-out phrasings without notebook (n_today 66-100 per day, n_earlier up to 282). Base model: old-skill 0.460, WikiText ppl 26.57. ONE SEED, 5 DAYS: indicative only; with n~70-100 questions per cell, differences below ~0.1 are within noise.

| metric (day 1/2/3/4/5) | naive | +reg | +replay | +both |
|---|---|---|---|---|
| acc today (no notebook) | .38/.15/.23/.22/.18 | .19/.24/.21/.22/.11 | .37/.36/.35/.41/.36 | .27/.21/.20/.26/.26 |
| acc earlier days | -/.05/.05/.04/.03 | -/.09/.11/.05/.03 | -/.15/.11/.03/.07 | -/.13/.07/.06/.06 |
| old-skill overall | .425/.400/.390/.385/.375 | .390/.420/.425/.410/.390 | .450/.470/.440/.445/.465 | .405/.450/.440/.435/.450 |
| WikiText ppl | 31.1/37.2/41.8/46.5/46.2 | 31.2/40.2/46.6/54.5/62.5 | 30.4/34.3/34.9/39.7/37.0 | 30.8/36.3/40.7/42.6/43.5 |
| dream distinct-2 | .36/.39/.42/.38/.38 | .39/.36/.35/.32/.29 | .36/.34/.35/.37/.35 | .39/.34/.35/.34/.33 |
| dream embedding dispersion | .75/.76/.77/.77/.77 | .76/.76/.76/.74/.75 | .75/.75/.76/.75/.76 | .76/.76/.76/.75/.72 |
| night time day 1..5 (s) | 305/806/529/427/290 | 885/795/558/691/767 | 504/383/302/257/237 | 625/530/350/404/368 |

- Collapse alarm fired (distinct-2 > 15% below night 1): reg day 4 and 5, both day 5; naive/replay never (alarms only act in regulariser arms; temperature bump reached +0.2 and +0.1).
- Peak VRAM: naive 1.33 GB, reg 1.34 GB, replay 2.08 GB, both 2.08 GB (replay mixes in longer sequences).
- Peak process RAM (RSS): naive/reg NOT measured (run before the sampler existed); replay 5.40 GB on day 2 in the OOM-killed run (pre-fix), 2.76 GB on the resumed days 4-5; both 5.48 GB on day 2 (4.59 GB day 3, <=3.4 GB other days), min free system RAM 1.44 GB. The `_free()` before training did NOT remove the day 1-3 RAM spike. Isolated profiling (scripts/profile_*.py) showed it is inside sleep.train; the first forward adds ~0.6 GB of CUDA/bitsandbytes kernel loading, but a standalone train() peaked at only 2.2 GB, so the full 4.8-5.5 GB is unexplained (hypothesis, unverified: VRAM spill to system RAM on a 4 GB card shared with other apps).
- Incidents: pilot was OOM-killed by the memory reaper twice (replay arm; then a profiling run) while another project was using several GB. Final runs were launched detached via scripts/run_remaining.bat and completed without a kill.
- Not done: ablation of the optional KL term; multiple seeds; the 30-day run.

## Phase 2 round 2 (v2): regulariser fix (A) and cross-day retention (B)  [results/phase2_pilot/*_v2, plots in results/phase2_pilot/plots/]
Same seed / world / notes as the first pilot; 5 days; one seed => indicative only. n_earlier = 282 questions on day 5 (95% CI about +-0.05).

**A. Why reg looked bad.** (1) Full-set distinct-2 is size-dependent; at matched size (k=100) naive and reg were 0.450 vs 0.440 averaged over days. (2) The pool was too small: day 2 generated 626 valid candidates, dedupe (cos>0.92) removed 298, 328 remained for a target of 294 -> selection barely selected. (3) When QA/multihop were scarce the quota relaxation topped the set up with counterfactuals (35-40% of the set on days 4-5, distinct-2 0.27-0.31 because of the shared "In an alternate world" prefix). (4) The collapse alarm used the size-confounded metric.
Fixes: adaptive generation until each kind's deduped pool >= 2x quota (max 3 rounds), relaxation capped at 1.5x quota, alarm on size-matched distinct-2/dispersion, per-night log of candidates / dedupe-removed / selected / rejected and kept-vs-rejected diversity (rejected_day*.jsonl saved), 10 new unit tests (threshold side, scale invariance, outlier preference, quota cap, coverage, matched-size metric).

**B. Retention.** replay v2 = batch of 40% past-day dreams (day-balanced reservoir, counterfactuals excluded, dreams of superseded facts pruned) + 20% old-skill + 40% new; LR 2e-4 -> 1e-4 (3 epochs). One cumulative adapter kept, not merge-per-night: merging into a 4-bit base needs dequantise/requantise (lossy, extra RAM/VRAM on a 4 GB card) and a fresh rank-16 adapter each night forgets nothing by itself but would need the same rehearsal anyway; capacity of one r=16 adapter is the thing to watch at 30 days.

| day-5 / mean | naive | reg | reg_v2 | replay | replay_v2 | both | both_v2 |
|---|---|---|---|---|---|---|---|
| acc earlier days, day 5 | .025 | .025 | .043 | .071 | .195 | .060 | **.206** |
| acc earlier days, mean days 2-5 | .042 | .066 | .040 | .090 | .207 | .079 | .216 |
| acc today, day 5 | .182 | .106 | .167 | .364 | .227 | .258 | .212 |
| old-skill, day 5 (base .460) | .375 | .390 | .385 | .465 | .450 | .450 | .425 |
| WikiText ppl, day 5 (base 26.6) | 46.2 | 62.5 | 61.1 | 37.0 | 35.6 | 43.5 | 40.7 |
| dream distinct-2 (matched k=100), day 5 | .404 | .364 | .379 | .413 | .420 | .399 | .471 |
| matched distinct-2 days 1..5 | .47 .50 .47 .42 .40 | .51 .50 .43 .41 .36 | .52 .52 .50 .45 .38 | | | .51 .46 .43 .43 .40 | .52 .52 .49 .48 .47 |
| collapse alarm fired | - | d4,d5 (old metric) | d5 | - | - | d5 (old metric) | none |
| peak RSS (MB) / min free RAM (GB) | not measured | not measured | 2032 / 3.6 | 5395 / 0.29 (v1), 5883 / 0.37 (v2 incl. killed attempts) | | 5480 / 1.44 | 5494 / 0.26 |
| peak VRAM (GB) | 1.33 | 1.34 | 1.34 | 2.08 | 2.08 | 2.08 | 2.08 |

Targets: (A) distinct-2 >= naive and no alarm: reg_v2 yes on days 1-4, no on day 5 (0.379 vs 0.404) and the alarm fired on day 5 -> NOT fully met; both_v2 met it (0.47-0.52 vs naive 0.40-0.50, no alarm). (B) acc_earlier >= 0.2 at day 5: both_v2 .206 met; replay_v2 .195 missed by 0.005 (within noise of the target).
Trade-offs seen: acc on today's facts fell vs v1 replay (.364 -> .227), the lower LR and the smaller share of new dreams are the likely reason (not isolated: no run changes only one factor; v2 replay arms differ from v1 in LR, mix and pruning together).
Not fixed: reg-type arms still show high WikiText ppl (61 at day 5). reg_v2 trains on more dream samples per night than naive (192 vs 119 on day 5) - untested confound.

**Crash investigation (replay_v2 night 3, both_v2 day 1).** Deaths of the visible-window runs left no trace. With faulthandler on, two both_v2 deaths were access violations (0xc0000005, python312.dll offset 0x27e990) exactly 10:01 after start, each log starting with "Timeout (0:10:00)!" = my own faulthandler.dump_traceback_later watchdog; removing it let both_v2 run all 5 days. My first diagnosis (bitsandbytes fused 4-bit GEMM kernel) was wrong and was reverted to opt-in (SLEEPLLM_DISABLE_FUSED_4BIT_GEMM=1; not used for any result). The three earlier silent deaths are NOT explained. See results/phase2_pilot/crash_evidence/README.md. Observed but not investigated: the RAM spikes (5.4-5.9 GB RSS) appear only in arms with replay; reg_v2 peaked at 2.0 GB.

## Phase 3, Step A: replay RAM spike (results/phase3/profile_*)
Profiled a real replay night's training (day-5 dreams of both_v2 + reservoir/old-skill mix, n=480, max_len 256) with RSS / torch reserved / device-used sampled every second.
- Full-logits (old) path: peak RSS 5.0 GB, torch reserved 6.9 GB (> the 4 GB card), device memory pinned at 4096 MB, min system free RAM 0.0 GB, allocated only 1.2 GB.
- Cause: the (batch x seq x 152k) fp32 logits tensor, whose varying sizes make the allocator reserve far more than needed; on a 4 GB WDDM card the overflow spills into system RAM and shows up as RSS. Only replay arms have long sequences (GSM8K/alpaca), hence "replay only". Reservoir/dataset phases are at ~0.8 GB (nothing to stream).
- Fix: sleep.batch_loss computes the LM head only at assistant-token positions (lean_logits=True, default). Same loss/gradients (GPU unit test: loss rel. diff < 5e-3, grad cosine > 0.99; profile loss 4.599 -> 3.492 vs 3.493).
- After: peak RSS 1.76 GB, reserved 2.0 GB, device used 2.8 GB, min system free 3.8 GB, training 123 s vs 143 s. Target (< 3 GB) met for the training phase; full-night RSS is reported by the Step B runs (done.json).

## Phase 3 results (2026-11-25)
**B. Sweep on both_v2 (seed 0, 5 days; base both_v2 = lr 1e-4, past 40%, old 20%, 3 epochs).** Day 5:
| setting | acc today | acc earlier | old-skill | ppl | matched d2 | alarm days | peak RSS MB | meets B target (today>=.30 & earlier>=.20) |
|---|---|---|---|---|---|---|---|---|
| base both_v2 | .212 | .206 | .425 | 40.7 | .471 | 0 | (5494 before the lean-logits fix) | no |
| S1 lr 2e-4 | .500 | .408 | .440 | 52.5 | .433 | 1 | 2140 | **yes** |
| S2 past share 25% | .288 | .106 | .445 | 38.0 | .442 | 1 | 2021 | no |
| S3 2 epochs new / 1 replay | .136 | .099 | .475 | 30.9 | .503 | 0 | 2025 | no |
Chosen: S1 (the only one meeting the target). Cost: ppl 52.5 vs base model 26.6.

**C. 3 seeds (seed also changes the world; seed 0 naive = phase-2 pilot, seed 0 both = S1), day 5, mean +- std (n=3):** the same numbers are in the first two columns of docs/tables/three_seed.md (regenerate this S1-only view with `python scripts/aggregate_seeds.py`; the stand-alone results/phase3/seeds_summary.md was removed as redundant)
| | naive | both_v2 (S1) |
|---|---|---|
| acc today | 0.108 +- 0.064 | 0.495 +- 0.127 |
| acc earlier | 0.035 +- 0.009 | 0.367 +- 0.046 |
| acc earlier, mean days 2-5 | 0.059 +- 0.015 | 0.351 +- 0.017 |
| old-skill (base .460) | 0.392 +- 0.018 | 0.458 +- 0.020 |
| WikiText ppl (base 26.6) | 44.2 +- 3.8 | 48.8 +- 3.4 |
| matched distinct-2 | 0.375 +- 0.031 | 0.452 +- 0.019 |
| peak RSS MB | 2114 +- 69 (n=2; seed 0 not measured) | 2492 +- 712 |
| mean night time | 287 s | 1112 s |
Per seed (today / earlier / old / ppl) both_v2: s0 .500/.408/.440/52.5, s1 .365/.317/.455/47.9, s2 .618/.375/.480/46.0. naive: s0 .182/.025/.375/46.2, s1 .077/.043/.390/46.5, s2 .066/.036/.410/39.9.

**Go/no-go against PLAN.md exactly as written: NO-GO. Failing 1, 3, 4.**
1. peak RSS < 3 GB: FAIL by the wording (max 3311 MB, seed 2). Context, not an exception: the 3311/3089 MB values are 2 of 293 samples taken right after the laptop woke from a 52-min sleep (falling to 2.3 GB within a minute); every training day of every seed is <= 2140 MB.
2. mean acc earlier >= .20 and today >= .25: PASS (.367 / .495).
3. old-skill >= .43 and ppl <= 40: old-skill PASS (.458), ppl FAIL (48.8). NB naive also fails the ppl bar (44.2): the ppl rise comes from training on dreams at all and is larger with the higher LR.
4. matched distinct-2 both >= naive: PASS (.452 vs .375); no alarm in >= 2 of 3 seeds: FAIL (1/3 seeds alarm-free; the alarm is also raised for naive, 4 days in seed 2, so it is a noisy criterion, but it is the criterion).
5. no unexplained crash in Phase 3: PASS (the only interruptions were a user-initiated system restart on 25 Nov 09:40 mid seed-2 naive day 4, resumed from checkpoint, and a 52-min laptop sleep; no process crashed).
6. 30 nights at the measured 1112 s/night = 9.3 h of night time, plus ~6-10 min evaluation per day (about 12 h total). Capacity risk of one rank-16 adapter at ~1500 facts is untested.
Step 3 of the instructions (P1-P3 sweep) was NOT started because its stated condition ("if ppl is the only failure") is not met: criteria 1 and 4 also fail. P1 (WikiText-train text replay 12%), P2 (lr floor 5e-5) and P3 (KL-to-base 0.1 on replay) are implemented, default off, unit/GPU tested (43 CPU + 2 GPU tests pass); launcher scripts/run_fixes.bat. Caveats if run: P1 replays WikiText-2 train text, the same domain as the ppl probe, so a ppl gain is partly domain rehearsal; P2 as specified raises the end-of-night LR (the current schedule already decays to ~0).


## Phase 3 follow-up (P1-P3 fix sweep, KL 0.1 / 0.2, three-seed KL gate) and Phase 4 (30 days)
Written up on 2026-12-02 from the committed files (results committed in 7b42f09 and aa0f6ee on 26 Nov and in 422605c on 2 Dec). The runs themselves
took place from 25 Nov 23:14 (first P1 config) to 27 Nov 07:36 (last 30-day row), by file timestamps.
Numbers below are read from the metrics.csv / done.json / resources CSV files; the three-seed, go/no-go and 30-day tables are the
generated files docs/tables/{three_seed,gonogo,thirty_day}.md (scripts/make_readme_assets.py).

### P1-P3 on seed 0 (5 days; all use S1 = lr 2e-4, past 40% / old 20%, 3 epochs; launcher scripts/run_fixes.bat)
| run (seed 0) | today | earlier | old-skill | ppl | matched d2 | alarm days | peak RSS MB | mean night s |
|---|---|---|---|---|---|---|---|---|
| S1 lr 2e-4 (reference) | 0.500 | 0.408 | 0.440 | 52.52 | 0.433 | 1 | 2140 | 1012 |
| P1 + WikiText-train text replay 12% | 0.439 | 0.401 | 0.460 | 70.92 | 0.468 | 0 | 1860 | 1025 |
| P2 + lr floor 5e-5 | 0.515 | 0.450 | 0.440 | 58.29 | 0.441 | 1 | 2083 | 877 |
| P3 + KL to base 0.1 | 0.409 | 0.383 | 0.480 | 41.25 | 0.446 | 0 | 2794 | 964 |
| P3 + KL to base 0.2 | 0.545 | 0.408 | 0.470 | 36.50 | 0.457 | 0 | 2111 | 1006 |
- Only P3 (KL to the base model on the replay items) brought perplexity down: 41.2 with weight 0.1 and 36.5 with 0.2, against 52.5 for S1.
- P1 made perplexity much worse (70.9); the cause was not investigated. P2, as specified (floor 5e-5), raises the end-of-night learning rate and also did not help.
- The source code did not change between adding these options (686ee72) and the runs; the KL code tested is the code in src/sleepllm/sleep.py.

### Three-seed KL gate (launcher scripts/run_p3_seeds.bat: KL 0.1 on seeds 1 and 2, KL 0.2 on seed 0)
Seed also changes the world. Seed 0 of `naive` is the phase-2 pilot run, seed 0 of `S1` is the sweep run, seed 0 of `S1 + KL 0.1` is fix_P3.

| day 5, mean ± std over 3 seeds | naive | S1 (lr 2e-4) | S1 + KL 0.1 |
|---|---|---|---|
| accuracy on today's facts | 0.108 ± 0.064 | 0.495 ± 0.127 | 0.377 ± 0.078 |
| accuracy on earlier days' facts | 0.035 ± 0.009 | 0.367 ± 0.046 | 0.325 ± 0.055 |
| old-skill probe (base model 0.460) | 0.392 ± 0.018 | 0.458 ± 0.020 | 0.475 ± 0.009 |
| WikiText-2 perplexity (base model 26.6) | 44.2 ± 3.8 | 48.8 ± 3.4 | 39.6 ± 1.4 |
| matched distinct-2 of the dreams | 0.375 ± 0.031 | 0.452 ± 0.019 | 0.469 ± 0.034 |
| peak process RAM, MB | 2114 ± 69 (seed 0 not measured) | 2492 ± 712 | 2522 ± 453 |
| mean night time, s | 287 ± 161 | 1112 ± 381 | 869 ± 104 |

Go/no-go criteria from PLAN.md, applied unchanged to `S1 + KL 0.1`:

| # | criterion (from PLAN.md, unchanged) | result | measured |
|---|---|---|---|
| 1 | peak RSS < 3 GB in the replay arm | **PASS** | max over seeds 2794 MB |
| 2 | mean acc earlier ≥ 0.20 and acc today ≥ 0.25 (day 5) | **PASS** | earlier 0.325, today 0.377 |
| 3 | old-skill ≥ 0.43 and WikiText ppl ≤ 40 (day 5, mean) | **PASS** | old-skill 0.475, ppl 39.63 |
| 4 | matched distinct-2 ≥ naive, and no collapse alarm in ≥ 2 of 3 seeds | **PASS** | distinct-2 0.469 vs naive 0.375; alarm-free seeds 2/3 |
| 5 | no run died of an unexplained crash | **PASS** | all 3 runs finished 5 days and their logs contain no FAILED/Traceback |
| 6 | measured night time fits a 30-night budget | **PASS** | 869 s per night → 7.2 h of night time for 30 nights |

**Decision for `S1 + KL 0.1`: GO** (failing: none)

Caveats that the table does not show:
- The KL penalty was added AFTER the S1 gate came out NO-GO (criteria 1, 3, 4; see above), so choosing it is a post-hoc fix. Its seed-0 result is
  therefore optimistic; seeds 1 and 2 were run afterwards and were not used for the choice.
- The pass is thin: mean perplexity 39.63 against a limit of 40, and peak RSS 2794 MB against 3000 MB (seed 0). Per seed, perplexity is
  41.2 / 38.7 / 38.9, so seed 0 alone is above 40.
- Against S1 the KL penalty lowers accuracy (see the three_seed table).

### Phase 4: 30 simulated days (scripts/run_30day.bat; seed 0, S1 + KL 0.2, arm both_v2)
KL 0.2 was NOT part of the three-seed gate (it gave the best seed-0 perplexity); there is no 30-day naive baseline and only this one run.
Wall clock from the file timestamps: config written 26 Nov 14:30, last row 27 Nov 07:36 (about 17 h; night time 13.3 h).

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

- Perplexity day 1 / 5 / 30: 30.1 / 37.2 / 49.4 (base model 26.6), so a 5-day gate does not predict day 30.
- Collapse alarms on days 7, 13, 24, 26; the dream temperature bump reached 0.3.
- Memory: peak process RSS 1939 MB, peak VRAM 2341 MB. done.json also records a minimum of
  0.05 GB free SYSTEM RAM; free RAM was below 1 GB in 31 of 2783 resource samples, but at those samples the
  training process itself was only 37-538 MB, so the pressure came from other programs on the laptop, not from this run.
- Earlier-day accuracy is measured on 1838 questions on day 30; only about 30% are answered correctly.
