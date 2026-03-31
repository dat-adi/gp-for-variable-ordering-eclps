"""
Run this first to confirm ECLiPSe subprocess invocation works before running trace_collector.py.
Usage: python diagnose_eclipse.py
"""
import subprocess
import shutil
from pathlib import Path

SOLVER_ECL = Path(__file__).parent / "solver_trace.ecl"

CANDIDATE_BINS = ["eclipse", "eclipse_64", "eclipse.exe", "/usr/local/eclipse/bin/eclipse", "/home/datadi/Code/coursework/declarative_programming/eclipse/bin/x86_64_linux/eclipse"]

TINY_GRAPH_INPUT = "0.\n4.\n[e(1,2), e(1,3), e(2,3), e(3,4)].\n"


def find_eclipse_bin() -> str | None:
    for candidate in CANDIDATE_BINS:
        if shutil.which(candidate):
            print(f"  Found: {candidate}")
            return candidate
    return None


def test_invocation(eclipse_bin: str) -> bool:
    print(f"\nTesting: {eclipse_bin} -f {SOLVER_ECL}")
    print(f"stdin input:\n{TINY_GRAPH_INPUT}")

    try:
        proc = subprocess.run(
            [eclipse_bin, "-f", str(SOLVER_ECL), "--"],
            input=TINY_GRAPH_INPUT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        print(f"Return code: {proc.returncode}")
        print(f"stdout:\n{proc.stdout or '(empty)'}")
        print(f"stderr:\n{proc.stderr[:500] or '(empty)'}")
        return "RESULT" in proc.stdout
    except subprocess.TimeoutExpired:
        print("TIMEOUT — ECLiPSe did not terminate within 10s")
        return False
    except FileNotFoundError:
        print(f"Binary not found: {eclipse_bin}")
        return False


if __name__ == "__main__":
    print("=== Searching for ECLiPSe binary ===")
    eclipse_bin = find_eclipse_bin()

    if eclipse_bin is None:
        print("\nNo ECLiPSe binary found in PATH.")
        print("Set ECLIPSE_BIN in trace_collector.py to the full path of your ECLiPSe executable.")
    else:
        success = test_invocation(eclipse_bin)
        if success:
            print("\n✓ ECLiPSe invocation works. Update ECLIPSE_BIN in trace_collector.py if needed.")
        else:
            print("\n✗ ECLiPSe ran but produced no RESULT line — check solver_trace.ecl for errors above.")
