"""Small console entry points; the scripts directory remains convenient for notebooks."""
from __future__ import annotations
import runpy
from pathlib import Path

def prepare(): runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "prepare_corpus.py"), run_name="__main__")
def evaluate(): runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "evaluate.py"), run_name="__main__")
