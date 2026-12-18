#!/usr/bin/env python3
"""Plot training loss and strength from checkpoints/loss_history.jsonl.

train.py appends one {"kind": "train", ...} row per progress window (~2 s)
and {"kind": "eval", ...} rows at checkpoint cadence, both keyed by the
cumulative number of samples trained.  This script renders the loss against
that count with faint raw train rows, a trailing mean over one million
training samples and a separate eval series.  When strength rows are
available, a second plot shows the latest benchmark over training.

Usage:
    python plot_loss.py
    python plot_loss.py --smooth 20 --out curve.png
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, FuncFormatter, MaxNLocator, PercentFormatter

HISTORY_PATH = os.path.join("checkpoints", "loss_history.jsonl")


def positive_int(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot training loss and strength when available")
    parser.add_argument(
        "--history",
        default=HISTORY_PATH,
        help="loss history written by train.py (default: checkpoints/loss_history.jsonl)",
    )
    parser.add_argument("--out", help="loss image path (also writes a sibling image with _strength added)")
    parser.add_argument(
        "--smooth",
        type=positive_int,
        help="override the default 1M-sample mean with a window of N train rows (1 disables smoothing)",
    )
    return parser.parse_args(argv)


def history_rows(path):
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def read_history(path):
    train_rows, eval_rows, strength_rows = [], [], []
    for row in history_rows(path):
        if row.get("kind") == "strength":
            strength_rows.append(row)
        elif row.get("loss") is not None:
            series = eval_rows if row.get("kind") == "eval" else train_rows
            series.append((row["samples"], row["loss"]))
    return train_rows, eval_rows, strength_rows


def rolling_mean(values, window):
    return [sum(values[max(0, i - window + 1) : i + 1]) / len(values[max(0, i - window + 1) : i + 1]) for i in range(len(values))]


def sample_rolling_mean(rows, window):
    """Weight each logged mean by the samples it covers inside the window."""
    samples, losses = np.asarray(rows, dtype=float).T
    # History can start mid-run. Estimate the first interval from the next one.
    start = max(0, samples[0] - (samples[1] - samples[0]))
    edges = np.insert(samples, 0, start)
    totals = np.insert(np.cumsum(losses * np.diff(edges)), 0, 0.0)
    left = np.maximum(start, samples - window)
    # Interpolate the cumulative loss when the window cuts through a row.
    means = (totals[1:] - np.interp(left, edges, totals)) / (samples - left)
    return list(zip(samples, means))


def plot_rows(axis, rows, **kwargs):
    axis.plot([x for x, _ in rows], [y for _, y in rows], **kwargs)


def plot_strength(rows):
    latest = rows[-1]
    rows = [r for r in rows if r["benchmark"] == latest["benchmark"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=150, sharex=True)
    fig.suptitle(f"{latest['positions']:,} positions · {latest['benchmark']}")
    metrics = [
        ("acpl", "Average centipawn loss"),
        ("score_loss", "Expected score loss"),
        ("blunder_rate", "Blunder rate"),
        ("best_move_rate", "Stockfish first choice"),
    ]
    for axis, (key, title) in zip(axes.flat, metrics):
        for rating in latest["levels"]:
            points = [(row["samples"], row["levels"][rating][key]) for row in rows]
            plot_rows(axis, points, label=f"Elo {rating}", marker="o", markersize=3)
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        if key != "acpl":
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend()
    axes[1, 0].xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes[1, 0].xaxis.set_major_formatter(EngFormatter(sep=""))
    fig.supxlabel("samples trained")
    return fig


def plot_loss(args, train_rows, eval_rows):
    fig, axis = plt.subplots(figsize=(10, 6), dpi=150)
    if len(train_rows) >= 2:
        plot_rows(axis, train_rows, color="#94a3b8", linewidth=0.8, alpha=0.6, label="train")
        if args.smooth != 1:
            if args.smooth is None:
                smooth = sample_rolling_mean(train_rows, 1_000_000)
                label = "train (1M-sample mean)"
            else:
                smooth = list(zip((x for x, _ in train_rows), rolling_mean([y for _, y in train_rows], args.smooth)))
                label = f"train ({args.smooth}-row mean)"
            plot_rows(axis, smooth, color="#2563eb", linewidth=1.8, label=label)
    if eval_rows:
        plot_rows(
            axis,
            eval_rows,
            color="#dc2626",
            linewidth=1.2,
            marker="o",
            markersize=3,
            label="eval (checkpoints)",
        )
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value / 1e6:g}M"))
    axis.set_xlabel("samples trained")
    axis.set_ylabel("loss")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper right")
    return fig


def save_plot(fig, path, details):
    fig.tight_layout()
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path} ({details})")


def main():
    args = parse_args()
    if not os.path.isfile(args.history):
        raise SystemExit(f"error: loss history not found at {args.history}; run train.py first")
    train_rows, eval_rows, strength_rows = read_history(args.history)
    if not (train_rows or eval_rows or strength_rows):
        raise SystemExit(f"error: {args.history} contains no loss or strength rows yet")
    if train_rows or eval_rows:
        details = f"{len(train_rows)} train rows, {len(eval_rows)} eval rows"
        save_plot(plot_loss(args, train_rows, eval_rows), args.out or "plots/loss_curve.png", details)
    if strength_rows:
        path = "plots/strength_curve.png"
        if args.out:
            stem, ext = os.path.splitext(args.out)
            path = f"{stem}_strength{ext}"
        save_plot(plot_strength(strength_rows), path, strength_rows[-1]["benchmark"])
    else:
        print(f"no strength rows yet in {args.history}")


if __name__ == "__main__":
    main()
