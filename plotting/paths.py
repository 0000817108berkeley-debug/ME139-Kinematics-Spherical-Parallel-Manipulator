"""Output locations shared by standalone plotting commands."""
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = REPOSITORY_ROOT / "plots"
