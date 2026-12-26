import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from sort import run_trial  # noqa: E402


def test_one_trial_sorts_all_blocks():
    r = run_trial(0)
    assert r["sorted"] == r["blocks"]
    assert max(r["errors_mm"]) < 10
