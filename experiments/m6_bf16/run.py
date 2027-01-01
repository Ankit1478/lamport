"""Take the three captures with the base M4's launcher and its gate (#486).

Only the folder differs. Run with a Python that has MLX. The gate needs nothing else.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location("m4_run", HERE.parent / "m4_bf16" / "run.py")
assert _spec and _spec.loader
m4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m4)
m4.HERE = HERE  # its main() starts HERE/capture.py and saves to HERE by default

MAX_LOAD, conditions, load_pro, refusal = m4.MAX_LOAD, m4.conditions, m4.load_pro, m4.refusal

if __name__ == "__main__":
    m4.main()
