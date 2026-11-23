# ensure the repo root is importable when tests run without installing the package
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
