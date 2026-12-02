"""Thin wrapper around scripts/run_pilot.py for the configurations the project actually uses.

  python scripts/run_experiment.py --preset final                 # the 30-day run (both_v2, lr 2e-4, KL to base 0.2)
  python scripts/run_experiment.py --preset gate --days 5 --seed 1  # one cell of the 3-seed gate (KL 0.1)
  python scripts/run_experiment.py --preset baseline --days 5       # naive: no regulariser, replay or KL
  python scripts/run_experiment.py --preset final --dry-run         # print what would run; trains nothing

Presets (the settings behind the numbers in README.md):
  final     arm both_v2, lora.lr=2e-4, lora.kl_weight=0.2   (results/phase4/day30_kl02)
  gate      arm both_v2, lora.lr=2e-4, lora.kl_weight=0.1   (results/phase3/fix_P3*)
  baseline  arm naive                                       (the "naive" rows)
--seed sets both the training seed and the world seed (a different seed means a different world).
Extra --set section.key=value overrides are applied last and win over the preset.
Runs are resumable: re-running the same command continues after the last finished day.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PRESETS = {
    "final": ("both_v2", ["lora.lr=0.0002", "lora.kl_weight=0.2"]),
    "gate": ("both_v2", ["lora.lr=0.0002", "lora.kl_weight=0.1"]),
    "baseline": ("naive", []),
}


def build_run(argv=None) -> dict:
    """Resolve the command line into {cfg, arm, days, sets}. Pure: loads configs, touches no model or GPU."""
    from sleepllm.config import load_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="final")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/dev_0p5b.yaml")
    ap.add_argument("--out", default=None, help="output folder (default: results/experiments/<preset>_seed<N>_<days>d)")
    ap.add_argument("--set", nargs="*", default=[], help="extra section.key=value overrides, applied last")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved run and exit without training")
    a = ap.parse_args(argv)
    arm, preset_sets = PRESETS[a.preset]
    out = a.out or f"results/experiments/{a.preset}_seed{a.seed}_{a.days}d"
    sets = [f"out_dir={out}", f"seed={a.seed}", f"world.seed={a.seed}"] + preset_sets + list(a.set)
    cfg = load_config(a.config, sets)
    return {"cfg": cfg, "arm": arm, "days": a.days, "sets": sets, "preset": a.preset, "dry_run": a.dry_run}


def main(argv=None) -> None:
    run = build_run(argv)
    cfg = run["cfg"]
    print(f"preset={run['preset']} arm={run['arm']} days={run['days']} out={cfg.out_dir} seed={cfg.seed} world.seed={cfg.world.seed} "
          f"lr={cfg.lora.lr} kl_weight={cfg.lora.kl_weight}", flush=True)
    if run["dry_run"]:
        print("dry run: nothing started. overrides:", " ".join(run["sets"]))
        return
    import faulthandler

    from sleepllm.pilot import run_pilot
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    faulthandler.enable(file=open(Path(cfg.out_dir) / f"faulthandler_{run['arm']}.log", "a", buffering=1), all_threads=True)
    run_pilot(cfg, run["days"], [run["arm"]], run["sets"])


if __name__ == "__main__":
    main()
