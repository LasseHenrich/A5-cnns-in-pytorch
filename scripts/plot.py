"""Figure dispatcher (provided): ``plot.py <kind> ...`` selects one plotter.

Only the chosen subcommand's ``cnns.plotting.<kind>`` module is imported, so
``matplotlib`` is pulled in lazily and never by the training/grading path.

Examples
--------
::

    uv run python scripts/plot.py curves --runs DIR:label ... --metrics val_loss val_acc --out f.png
    uv run python scripts/plot.py layer-heatmap --run DIR --metric grad_norm weight_norm update_ratio --out f.png
    uv run python scripts/plot.py timing --data results/figures/timing.json --out f.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

_FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"


def _parse_runs(items: list[str]) -> list[tuple[str, str]]:
    """Parse ``DIR:label`` tokens into ``(run_dir, label)`` pairs."""
    runs = []
    for item in items:
        run_dir, _, label = item.partition(":")
        runs.append((run_dir, label or Path(run_dir).name))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="A5 figure dispatcher.")
    sub = parser.add_subparsers(dest="kind", required=True)

    p_curves = sub.add_parser("curves")
    p_curves.add_argument("--runs", nargs="+", required=True, help="DIR:label tokens")
    p_curves.add_argument("--metrics", nargs="+", required=True)
    p_curves.add_argument("--out", required=True)
    p_curves.add_argument("--title", default=None, help="figure title (optional)")

    p_lh = sub.add_parser("layer-heatmap")
    p_lh.add_argument("--run", required=True, help="single run directory")
    p_lh.add_argument("--label", default=None)
    p_lh.add_argument(
        "--metric",
        nargs="+",
        default=["grad_norm"],
        help="one or more metric names; multiple metrics stack as separate panels",
    )
    p_lh.add_argument("--out", required=True)
    p_lh.add_argument("--title", default=None, help="figure title (optional)")

    for kind in ("timing", "lr-sweep", "quantization", "filter-grid"):
        p = sub.add_parser(kind)
        p.add_argument("--data", required=True)
        p.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.kind == "curves":
        from cnns.plotting.curves import plot_curves

        out = plot_curves(_parse_runs(args.runs), args.metrics, out=args.out, title=args.title)
    elif args.kind == "layer-heatmap":
        from cnns.plotting.layer_profiles import plot_layer_profile_heatmap

        out = plot_layer_profile_heatmap(args.run, args.metric, out=args.out, label=args.label, title=args.title)
    elif args.kind == "timing":
        from cnns.plotting.timing import plot_timing

        out = plot_timing(args.data, out=args.out)
    elif args.kind == "lr-sweep":
        from cnns.plotting.lr_sweep import plot_lr_sweep

        out = plot_lr_sweep(args.data, out=args.out)
    elif args.kind == "quantization":
        from cnns.plotting.quantization import plot_quantization

        out = plot_quantization(args.data, out=args.out)
    elif args.kind == "filter-grid":
        from cnns.plotting.filter_grid import plot_filter_grid

        out = plot_filter_grid(args.data, out=args.out)
    else:  # pragma: no cover - argparse enforces choices
        raise SystemExit(f"unknown kind {args.kind!r}")

    print(f"Saved figure → {out}")


if __name__ == "__main__":
    main()
