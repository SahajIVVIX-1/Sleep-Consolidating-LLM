@echo off
cd /d D:\03_Projects\Sleep-Consolidating-LLM
mkdir results\phase4\day30_naive 2>nul
.venv\Scripts\python.exe scripts\run_experiment.py --preset baseline --days 30 --seed 0 --out results/phase4/day30_naive --set lora.kl_weight=0.2 >> results\phase4\day30_naive\run.log 2>&1
if errorlevel 1 (echo 30DAY NAIVE FAILED >> results\phase4\day30_naive\run.log & exit /b 1)
echo 30DAY NAIVE DONE >> results\phase4\day30_naive\run.log
