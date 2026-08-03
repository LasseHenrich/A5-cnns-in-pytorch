"""plot_curves — overlay scalar histories from one or more run metrics.json.

Serves Task B (training curves + lr), Task C (ablation overlay), Task G
(pretrained vs random probe overlay).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from matplotlib.ticker import MaxNLocator

from cnns.plotting.style import color, finalize, new_fig, new_stacked_fig


def _load_metrics(run_dir: Path) -> dict:
    with open(Path(run_dir) / "metrics.json") as fh:
        return json.load(fh)


def _is_acc(metric: str) -> bool:
    """Accuracy metrics share a bounded [0, 1] scale, unlike loss/lr."""
    return "acc" in metric


def _is_lr(metric: str) -> bool:
    """The learning-rate schedule lives on its own (log) scale, not with loss."""
    return metric == "lr" or "learning_rate" in metric


def _series_for(data: dict, metric: str) -> list | None:
    """Resolve *metric* to its per-epoch series, or ``None`` if unavailable.

    Beyond the raw keys stored in ``metrics.json`` this understands two
    families of derived overfitting-gap metrics:

    ``gap_<base>``
        ``|train_<base> - val_<base>|`` — standard train/val gap (e.g.
        ``gap_loss``, ``gap_acc``).  Confounded by augmentation noise because
        ``train_<base>`` is measured with augmentation active.

    ``cleangap_<base>``
        ``|val_<base> - train_clean_<base>|`` — de-confounded gap that
        compares val against the training set evaluated without augmentation
        (``train_clean_*`` keys, produced when ``--eval-train-clean`` is
        used).  This is the Task C primary metric.
    """
    if metric in data:
        return data[metric]
    # --- gap_<base>: standard augmented train/val gap ----------------------
    base = metric.removeprefix("gap_")
    if base != metric:
        train, val = data.get(f"train_{base}"), data.get(f"val_{base}")
        if train is not None and val is not None:
            return [abs(t - v) for t, v in zip(train, val, strict=True)]
    # --- cleangap_<base>: de-confounded clean-train/val gap ----------------
    base = metric.removeprefix("cleangap_")
    if base != metric:
        train_clean, val = data.get(f"train_clean_{base}"), data.get(f"val_{base}")
        if train_clean is not None and val is not None:
            return [abs(tc - v) for tc, v in zip(train_clean, val, strict=True)]
    return None


def _axis_label(metrics: Sequence[str]) -> str:
    """Collapse ``train_``/``val_`` splits into one name, deduped in order.

    The train/val distinction is carried by line style, so the axis label
    only needs the base quantity (e.g. ``train_loss``, ``val_loss`` → ``loss``).
    Derived gap metrics render as a human-readable absolute-difference expression:

    - ``gap_loss``      → ``|val_loss - train_loss|``
    - ``cleangap_loss`` → ``|val_loss - train_clean_loss|``
    """
    seen: list[str] = []
    for m in metrics:
        base = m.removeprefix("train_").removeprefix("val_")
        if base.startswith("cleangap_"):
            q = base.removeprefix("cleangap_")
            base = f"|val_{q} - train_clean_{q}|"
        elif base.startswith("gap_"):
            q = base.removeprefix("gap_")
            base = f"|val_{q} - train_{q}|"
        if base not in seen:
            seen.append(base)
    return ", ".join(seen)


def plot_curves(
    runs: Sequence[tuple[str | Path, str]],
    metrics: Sequence[str],
    *,
    out: str | Path,
    title: str | None = None,
) -> Path:
    """Overlay *metrics* histories versus epoch for each run.

    Parameters
    ----------
    runs:
        Ordered ``(run_dir, label)`` pairs — the label names the run in the
        legend.
    metrics:
        Top-level ``metrics.json`` keys to plot (``train_loss``, ``val_loss``,
        ``train_acc``, ``val_acc``, ``lr``).  Multiple runs × multiple metrics
        are distinguished by color (run) and line style (metric).
    out:
        Output PNG path.
    """
    styles = ["-", "--", ":", "-."]

    # The learning-rate schedule spans a very different (often order-of-
    # magnitude) range, so it gets its own log-scaled strip beneath the main
    # curves instead of a third crowded y-axis.
    main_metrics = [m for m in metrics if not _is_lr(m)]
    lr_only = bool(main_metrics == []) and any(_is_lr(m) for m in metrics)
    show_lr = any(_is_lr(m) for m in metrics) and bool(main_metrics)
    if show_lr:
        fig, (ax, ax_lr) = new_stacked_fig()
        ax_lr.set_yscale("log")
        ax_lr.set_ylabel("learning rate")
    elif lr_only:
        # Nothing but lr metrics requested (e.g. comparing schedules): the
        # main panel *is* the lr panel, no stacked strip needed.
        fig, ax = new_fig()
        ax.set_yscale("log")
        ax_lr = ax
    else:
        fig, ax = new_fig()
        ax_lr = None

    # Accuracy is bounded to [0, 1]; loss is not.  When both kinds appear on
    # the main panel, give accuracy its own right-hand axis.
    acc_metrics = [m for m in main_metrics if _is_acc(m)]
    acc_gap_only = bool(acc_metrics) and all(m.startswith("gap_") for m in acc_metrics)
    has_acc = bool(acc_metrics)
    has_loss = any(not _is_acc(m) for m in main_metrics)
    ax2 = ax.twinx() if has_acc and has_loss else None
    # Fix the axis to [0, 1] for real accuracy; a gap is small, so let it
    # autoscale instead of being squashed at the bottom of the full range.
    if ax2 is not None and not acc_gap_only:
        ax2.set_ylim(0, 1)

    for r_i, (run_dir, label) in enumerate(runs):
        data = _load_metrics(Path(run_dir))
        for m_i, metric in enumerate(metrics):
            series = _series_for(data, metric)
            if series is None:
                continue
            epochs = list(range(len(series)))
            lbl = f"{label} · {metric}" if len(metrics) > 1 else label
            if _is_lr(metric):
                target = ax_lr
            elif ax2 is not None and _is_acc(metric):
                target = ax2
            else:
                target = ax
            if target is None:
                continue
            target.plot(epochs, series, styles[m_i % len(styles)], color=color(r_i), label=lbl)

    if lr_only:
        ax.set_ylabel("learning rate")
    else:
        ax.set_ylabel(_axis_label([m for m in main_metrics if not _is_acc(m)]) or "accuracy")
    if ax2 is not None:
        ax2.set_ylabel(_axis_label(acc_metrics) if acc_gap_only else "accuracy")
        ax2.grid(False)  # avoid a second grid overlapping the primary one

    # Epochs are whole numbers; the bottom-most panel carries the shared x-axis.
    bottom = ax_lr if ax_lr is not None else ax
    bottom.set_xlabel("epoch")
    bottom.xaxis.set_major_locator(MaxNLocator(integer=True))

    # twinx splits artists across two axes — merge into one legend on the
    # main panel (the lr strip's colors match the runs already listed there).
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, fontsize=8)
    return finalize(fig, Path(out), title=title or "Training curves")
