#!/usr/bin/env python3
"""Execute transformer.ipynb top to bottom in a fresh kernel.

    SMOKE=1 python3 tools/run_notebook.py        # the quick run the tests use
    python3 tools/run_notebook.py                # the full 800 steps
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

nb = nbformat.read("transformer.ipynb", as_version=4)
client = NotebookClient(nb, timeout=int(os.environ.get("NB_TIMEOUT", "900")),
                        kernel_name="python3",
                        resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, "transformer.executed.ipynb")

# print the text outputs so the run is readable in a terminal
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            sys.stdout.write(out.get("text", ""))
        elif out.get("output_type") == "error":
            print("ERROR", out.get("ename"), out.get("evalue"))
            sys.exit(1)
print("\nnotebook executed cleanly")
