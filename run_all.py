"""Run every step in order: python run_all.py"""
import runpy
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(SCRIPTS))  # so each step can import common.py

STEPS = [
    "step0_explore_data.py",
    "step1_replicate_and_fix_leakage.py",
    "step2_good_wine_models.py",
    "step3_explain_good_wine.py",
]

start = time.time()
for step in STEPS:
    print(f"\n>>> Running {step}")
    runpy.run_path(str(SCRIPTS / step), run_name="__main__")
print(f"\nAll steps finished in {time.time() - start:.0f} seconds. See the outputs folder.")
