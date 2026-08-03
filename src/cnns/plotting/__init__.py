"""Provided plotting subpackage (task figures) — no student code, not graded.

One file per plot kind; the dispatcher ``scripts/plot.py`` selects the kind via
an argparse subcommand and imports only the one module it needs.  This keeps
``matplotlib`` out of the training/grading path — nothing here is imported by
``cnns.train`` or the grader.

Kept intentionally light: no eager ``from .curves import ...`` so importing the
package never pulls in ``matplotlib``.
"""
