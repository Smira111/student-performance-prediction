"""
main.py — Run all pipeline steps in sequence:
  1. Generate synthetic data
  2. Train & save model
  3. Launch Streamlit dashboard
"""
import os
import subprocess
import sys

BASE = os.path.dirname(__file__)

def step(msg):
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print('='*55)

if __name__ == "__main__":
    # Step 1: Generate data
    step("Step 1/3 — Generating synthetic dataset")
    subprocess.run([sys.executable, os.path.join(BASE, "data", "generate_data.py")],
                   cwd=os.path.join(BASE, "data"), check=True)

    # Step 2: Train model
    step("Step 2/3 — Training ML model (this takes ~1 min)")
    subprocess.run([sys.executable, os.path.join(BASE, "src", "train.py")],
                   cwd=BASE, check=True)

    # Step 3: Launch dashboard
    step("Step 3/3 — Launching Streamlit Dashboard")
    print("  → Open http://localhost:8501 in your browser\n")
    subprocess.run(["streamlit", "run", os.path.join(BASE, "dashboard.py")],
                   cwd=BASE, check=True)
