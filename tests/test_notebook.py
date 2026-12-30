"""Runs transformer.ipynb top to bottom in smoke mode and checks what it printed."""
import os
import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent


def _run():
    env = dict(os.environ, SMOKE="1")
    proc = subprocess.run(
        [sys.executable, "tools/run_notebook.py"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + "\n" + proc.stderr[-3000:]
    return proc.stdout, nbformat.read(str(ROOT / "transformer.executed.ipynb"), as_version=4)


def _cell_outputs(nb):
    out = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for o in cell.get("outputs", []):
            if o.get("output_type") == "stream":
                out.append(o.get("text", ""))
            elif o.get("output_type") == "error":
                raise AssertionError(f"{o.get('ename')}: {o.get('evalue')}")
    return out


def test_the_notebook_runs_and_learns():
    stdout, nb = _run()
    text = "\n".join(_cell_outputs(nb)) + stdout

    assert "causality ok" in text, "the causality check did not run"
    assert "smoke: True" in text

    m = re.search(r"train ([0-9.]+) -> ([0-9.]+)", text)
    assert m, "no loss summary found"
    first, last = float(m.group(1)), float(m.group(2))
    assert last < first - 0.5, f"loss barely moved: {first} -> {last}"

    assert "saved model.pt" in text, "the checkpoint was not saved"
    assert (ROOT / "model.pt").exists()

    longest = max(_cell_outputs(nb), key=len)
    assert len(longest) > 200, "the model did not generate anything"
