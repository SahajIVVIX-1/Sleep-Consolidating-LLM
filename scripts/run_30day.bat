@echo off
cd /d D:\03_Projects\Sleep-Consolidating-LLM
mkdir results\phase4\day30_kl02 2>nul
.venv\Scripts\python.exe scripts\run_pilot.py --days 30 --arms both_v2 --set out_dir=results/phase4/day30_kl02 lora.lr=0.0002 lora.kl_weight=0.2 >> results\phase4\day30_kl02\run.log 2>&1
if errorlevel 1 (echo 30DAY FAILED >> results\phase4\day30_kl02\run.log & exit /b 1)
echo 30DAY DONE >> results\phase4\day30_kl02\run.log