"""
Master Project Runner
=====================
Single-command launcher that executes:
  1. Automated test suite (pytest)
  2. Complete Eight-Stage Machine Learning Pipeline
  3. Interactive Streamlit Web Application
"""

import sys
import subprocess
import argparse


def run_command(command, description):
    print("\n" + "=" * 70)
    print(f"  {description}")
    print("=" * 70)
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed with exit code {result.returncode}: {command}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Unified Master Runner for Credit Card Fraud Detection")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running pytest")
    parser.add_argument("--skip-pipeline", action="store_true", help="Skip running the 8-stage ML pipeline")
    parser.add_argument("--skip-app", action="store_true", help="Skip launching the Streamlit app")
    args = parser.parse_args()

    # 1. Run Tests
    if not args.skip_tests:
        success = run_command("python -m pytest tests/ -q", "STEP 1/3: Running Test Suite (31 Tests)")
        if not success:
            print("Tests failed! Exiting.")
            sys.exit(1)

    # 2. Run Complete 8-Stage Pipeline
    if not args.skip_pipeline:
        success = run_command("python main.py --quick", "STEP 2/3: Executing Eight-Stage ML Pipeline")
        if not success:
            print("Pipeline execution failed! Exiting.")
            sys.exit(1)

    # 3. Launch Web Application
    if not args.skip_app:
        print("\n" + "=" * 70)
        print("  STEP 3/3: Launching Interactive Streamlit Web Application")
        print("=" * 70)
        print("App is opening at: http://localhost:8501 (Press Ctrl+C to stop)")
        cmd = f'"{sys.executable}" -m streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0'
        subprocess.run(cmd, shell=True)


if __name__ == "__main__":
    main()
