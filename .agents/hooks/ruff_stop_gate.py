"""Antigravity Stop hook: enforces a clean `ruff check src tests` before turn end.

Contract (see Antigravity `hooks.json` docs):
- Reads a camelCase JSON payload on stdin (`terminationReason`, `continuationActive`,
  `cwd`, ...).
- Writes a JSON decision object on stdout:
    - `{"decision": "allow"}` to let the agent finish its turn.
    - `{"decision": "continue", "reason": "..."}` to block the stop and prompt
      the agent to fix the reported lint issues first.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def _find_ruff(repo_root: Path) -> str | None:
    """Locate the project virtualenv ruff binary, falling back to PATH."""
    candidates = [
        repo_root / ".venv" / "Scripts" / "ruff.exe",
        repo_root / ".venv" / "bin" / "ruff",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ruff")


def main() -> int:
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}

    # Only gate normal turn completions, and never loop if already continuing.
    if payload.get("terminationReason") not in (None, "", "NO_TOOL_CALL"):
        print(json.dumps({"decision": "allow"}))
        return 0
    if payload.get("continuationActive"):
        print(json.dumps({"decision": "allow"}))
        return 0

    repo_root = Path(__file__).resolve().parents[2]
    ruff_bin = _find_ruff(repo_root)
    if ruff_bin is None:
        print(json.dumps({"decision": "allow"}))
        return 0

    proc = subprocess.run(
        [ruff_bin, "check", "src", "tests"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode == 0:
        print(json.dumps({"decision": "allow"}))
        return 0

    output = (proc.stdout + "\n" + proc.stderr).strip()
    if len(output) > 2000:
        output = output[:2000] + "\n... (truncated)"

    print(
        json.dumps(
            {
                "decision": "continue",
                "reason": (
                    "Ruff Stop-gate found lint errors in src/ or tests/. "
                    "Please fix them before completing the turn:\n\n"
                    f"{output}"
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
