"""scripts/run_experiment.py: the presets resolve to the settings behind the reported results (no training)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("run_experiment", Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py")
re_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(re_mod)


def test_final_preset_is_the_30_day_run():
    r = re_mod.build_run(["--preset", "final"])
    c = r["cfg"]
    assert (r["arm"], r["days"]) == ("both_v2", 30)
    assert c.lora.lr == 2e-4 and c.lora.kl_weight == 0.2 and c.seed == 0 and c.world.seed == 0


def test_gate_preset_and_seed_sets_world_too():
    r = re_mod.build_run(["--preset", "gate", "--days", "5", "--seed", "2"])
    c = r["cfg"]
    assert r["arm"] == "both_v2" and r["days"] == 5
    assert c.lora.kl_weight == 0.1 and c.lora.lr == 2e-4 and c.seed == 2 and c.world.seed == 2
    assert c.out_dir == "results/experiments/gate_seed2_5d"


def test_baseline_is_naive_with_defaults_and_extra_set_wins():
    r = re_mod.build_run(["--preset", "baseline", "--days", "5"])
    assert r["arm"] == "naive" and r["cfg"].lora.kl_weight == 0.0
    r = re_mod.build_run(["--preset", "final", "--set", "lora.kl_weight=0.3", "--out", "results/x"])
    assert r["cfg"].lora.kl_weight == 0.3 and r["cfg"].out_dir == "results/x"


def test_dry_run_trains_nothing(capsys):
    re_mod.main(["--preset", "final", "--dry-run"])
    out = capsys.readouterr().out
    assert "dry run: nothing started" in out and "kl_weight=0.2" in out


def test_unknown_preset_is_rejected():
    with pytest.raises(SystemExit):
        re_mod.build_run(["--preset", "nope"])
