import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from threadpoolctl import threadpool_limits

from .data import (
    DECEMBER_FIELDS, PREDICTION_FIELDS, check_output, december_loads, load_inputs, write_csv,
)
from .evaluate import evaluate, fit_candidates
from .model import predict_routed

PROJECT = Path(__file__).resolve().parents[1]


def generate(root, *, official, report_python, compare_catboost):
    train, validation, template_ids, december_rows = load_inputs(root)
    with threadpool_limits(limits=2):
        selected, core, summary = evaluate(train, validation, include_catboost=compare_catboost)
        print(f"Refitting on {len(train):,} labeled loads", flush=True)
        models = fit_candidates([selected, core], train)
        validation_rates = predict_routed(selected, models[selected], models[core], validation)
        december_rates = models[core].predict(december_loads(december_rows))

    by_id = {row["load_id"]: rate for row, rate in zip(validation, validation_rates)}
    predictions = [{"load_id": load_id, "predicted_rate": f"{by_id[load_id]:.2f}"}
                   for load_id in template_ids]
    december = [{**row, "predicted_rate": f"{rate:.2f}"} for row, rate in zip(december_rows, december_rates)]
    check_output(predictions, december)
    prediction_path = root / "validation_predictions.csv"
    december_path = root / "data" / "december_chart_inputs.csv"
    write_csv(prediction_path, predictions, PREDICTION_FIELDS)
    write_csv(december_path, december, DECEMBER_FIELDS)

    outputs = root / "outputs"
    outputs.mkdir(exist_ok=True)
    values = [float(row["predicted_rate"]) for row in december]
    summary["december_range"] = {"min": min(values), "max": max(values)}
    summary_path = outputs / "evaluation.json"
    summary["official_chart"] = False
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if official:
        scorer_dir = root / "scorer_results"
        subprocess.run([
            sys.executable, str(PROJECT / "score.py"), "--predictions", str(prediction_path),
            "--december-predictions", str(december_path), "--output-dir", str(scorer_dir),
        ], check=True)
        chart = scorer_dir / "candidate_december.png"
        summary["official_chart"] = True
    else:
        from .offline_chart import save_chart

        chart = outputs / "december_preview.png"
        save_chart(december, chart)
        print("Created local December chart preview; the supplied scorer was skipped.", flush=True)

    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    subprocess.run([
        report_python, str(PROJECT / "freight" / "report.py"),
        str(summary_path), str(chart), str(outputs / "assessment_report.docx"),
    ], check=True)
    print(f"Results written to {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train, evaluate, and score the freight submissions.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Folder containing assessment CSVs")
    parser.add_argument("--catboost", action="store_true", help="Include CatBoost in model selection")
    parser.add_argument("--offline-preview", action="store_true",
                        help="Render a local preview when the scorer dependencies are unavailable")
    parser.add_argument("--report-python", default=sys.executable, help="Python executable with python-docx")
    args = parser.parse_args()
    if args.catboost and importlib.util.find_spec("catboost") is None:
        parser.error("--catboost requires requirements-catboost.txt")
    generate(args.root.resolve(), official=not args.offline_preview, report_python=args.report_python,
             compare_catboost=args.catboost)


if __name__ == "__main__":
    main()
