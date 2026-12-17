# 30-day NAIVE baseline (seed 0), control for results/phase4/day30_kl02

Same model, data, world (copied `shared/` folder: world, notes, base-model baseline), seed, days (30), evaluation and
config as `day30_kl02`; only the ARM differs: `naive` (no regulariser, no replay, no KL) instead of `both_v2`.

`lora.kl_weight=0.2` is set on purpose so that `config.json` is identical to `day30_kl02/config.json` apart from `out_dir`.
It has NO effect here: the KL penalty acts only on replay items and the naive arm has none (`sleep.batch_loss`, rep_mask).
Launched with:
    python scripts/run_experiment.py --preset baseline --days 30 --seed 0 --out results/phase4/day30_naive --set lora.kl_weight=0.2
