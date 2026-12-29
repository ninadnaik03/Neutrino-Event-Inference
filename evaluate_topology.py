"""Evaluate event-level topology models using nested, cross-fitted probabilities."""

import argparse
import json
from pathlib import Path

from event_data import load_events
from probability_metrics import probability_report
from robustness import energy_summary, quality_stress
from topology_models import cross_fit


def run(path, n_splits=5, seed=42):
    events = load_events(path)
    predictions, fitted = cross_fit(events.features, events.track, n_splits, seed)
    stress = quality_stress(events.features, events.track, fitted, seed=seed)
    return {
        "seed": seed, "outer_folds": n_splits, "n_events": len(events.track),
        "models": {
            name: {
                "out_of_fold": probability_report(events.track, scores, n_bins=5),
                "energy_summary": energy_summary(events.energy, events.track, scores),
                "quality_stress": stress[name],
            }
            for name, scores in predictions.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.table, args.folds, args.seed), indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
