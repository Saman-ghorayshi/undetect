"""Make `src` importable for tests without requiring `pip install -e .`."""
import sys
from pathlib import Path

# __file__ is .../tests/conftest.py; go up one to repo root.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
