"""Rebuild the simulation figure (no LLM needed): paper/figures/fig_theory.pdf."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layertrust.analyze_rq1 import apply_style, fig_theory  # noqa: E402
apply_style()
fig_theory("paper/figures")
print("wrote paper/figures/fig_theory.pdf")
