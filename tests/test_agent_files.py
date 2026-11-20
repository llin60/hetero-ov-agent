import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agent_files_follow_the_rules():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "check_agent_files.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
