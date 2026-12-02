@echo off
cd /d D:\03_Projects\Sleep-Consolidating-LLM
for %%S in (1 2) do (
  mkdir results\phase3\fix_P3_seed%%S 2>nul
  .venv\Scripts\python.exe scripts\run_pilot.py --days 5 --arms both_v2 --set out_dir=results/phase3/fix_P3_seed%%S seed=%%S world.seed=%%S lora.lr=0.0002 lora.kl_weight=0.1 > results\phase3\fix_P3_seed%%S\run.log 2>&1
)
mkdir results\phase3\fix_P3_kl02 2>nul
.venv\Scripts\python.exe scripts\run_pilot.py --days 5 --arms both_v2 --set out_dir=results/phase3/fix_P3_kl02 lora.lr=0.0002 lora.kl_weight=0.2 > results\phase3\fix_P3_kl02\run.log 2>&1
echo P3 SEEDS DONE >> results\phase3\fix_P3_kl02\run.log