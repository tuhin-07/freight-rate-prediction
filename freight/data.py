import csv
import math
from datetime import date, timedelta
from pathlib import Path
from statistics import median

DECEMBER_FIELDS = ("pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate")
PREDICTION_FIELDS = ("load_id", "predicted_rate")
DECEMBER_DATES = [date(2025, 12, 1) + timedelta(days=offset) for offset in range(31)]
EXPECTED_IDS = {f"TE-{index:06d}" for index in range(1, 12_001)}
COORDINATES = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")
FIXED_DECEMBER = {"pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360.0,
                  "equipment": "Dry Van", "weight": 32_000.0}
CORE_FIELDS = set(DECEMBER_FIELDS) - {"predicted_rate"}
LOAD_FIELDS = CORE_FIELDS | set(COORDINATES) | {"load_id", "market_index", "quote_signal"}


def find_input(root, canonical, *alternates):
    for path in (root / "data" / canonical, root / canonical, *(root / name for name in alternates)):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing input {canonical} under {root}")


def read_csv(path, *, required=(), exact=None):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        if not set(required).issubset(fields) or (exact is not None and fields != exact):
            raise ValueError(f"{path}: unexpected columns {fields}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: empty file or malformed CSV row")
    return rows


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def number(value, *, optional=False):
    if optional and value == "":
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Nonfinite numeric value {value!r}")
    return parsed


def read_loads(path, *, labeled):
    raw = read_csv(path, required=LOAD_FIELDS | ({"posted_rate"} if labeled else set()))
    rows = []
    for line, record in enumerate(raw, start=2):
        row = record.copy()
        try:
            row["date"] = date.fromisoformat(record["date"])
            for key in ("distance", "quote_signal", *COORDINATES):
                row[key] = number(record[key])
            for key in ("weight", "market_index"):
                row[key] = number(record[key], optional=True)
            if labeled:
                row["posted_rate"] = number(record["posted_rate"])
            if row["distance"] <= 0 or (labeled and row["posted_rate"] <= 0):
                raise ValueError("distance and labeled rates must be positive")
            if any(not row[key].strip() for key in ("load_id", "pickup", "delivery", "equipment")):
                raise ValueError("empty identifier or category")
        except ValueError as error:
            raise ValueError(f"{path}:{line}: {error}") from error
        rows.append(row)
    if len({row["load_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate load IDs")
    return rows


def check_december_inputs(rows):
    days = [date.fromisoformat(row["date"]) for row in rows]
    if sorted(days) != DECEMBER_DATES:
        raise ValueError("December CSV must contain each date exactly once")
    for row in rows:
        for key, expected in FIXED_DECEMBER.items():
            actual = float(row[key]) if isinstance(expected, float) else row[key]
            if actual != expected:
                raise ValueError(f"December CSV has unexpected {key}: {actual!r}")


def december_loads(rows):
    check_december_inputs(rows)
    return [
        {**row, "distance": float(row["distance"]), "weight": float(row["weight"]),
         "date": date.fromisoformat(row["date"]), "market_index": None}
        for row in rows
    ]


def check_output(predictions, december):
    ids = [row["load_id"] for row in predictions]
    if len(ids) != len(EXPECTED_IDS) or set(ids) != EXPECTED_IDS:
        raise ValueError("Prediction IDs must match all 12,000 validation IDs")
    check_december_inputs(december)
    for row in [*predictions, *december]:
        if number(row["predicted_rate"]) <= 0:
            raise ValueError("Predicted rates must be finite and positive")


def load_inputs(root):
    train = read_loads(find_input(root, "train_test.csv", "train-test.csv"), labeled=True)
    validation = read_loads(find_input(root, "validation.csv"), labeled=False)
    template = read_csv(find_input(root, "validation_predictions_template.csv",
                                   "validation-predictions-template.csv"), exact=PREDICTION_FIELDS)
    december_path = find_input(root, "december_chart_inputs.csv", "december-chart-inputs.csv")
    december_rows = read_csv(december_path, exact=DECEMBER_FIELDS)
    ids = [row["load_id"] for row in template]
    if len(ids) != len(EXPECTED_IDS) or set(ids) != EXPECTED_IDS:
        raise ValueError("Template needs each expected validation ID exactly once")
    if {row["load_id"] for row in validation} != EXPECTED_IDS:
        raise ValueError("Validation IDs do not match the prediction template")
    if (min(row["date"] for row in train), max(row["date"] for row in train)) != (
        date(2025, 1, 1), date(2025, 10, 31)
    ) or (min(row["date"] for row in validation), max(row["date"] for row in validation)) != (
        date(2025, 11, 1), date(2025, 12, 31)
    ):
        raise ValueError("Unexpected development or validation date range")
    return train, validation, ids, december_rows


def profile(rows):
    weights = [row["weight"] for row in rows]
    markets = [row["market_index"] for row in rows]
    return {
        "rows": len(rows),
        "missing_weight": sum(value is None for value in weights),
        "nonpositive_weight": sum(value is not None and value <= 0 for value in weights),
        "missing_market": sum(value is None for value in markets),
        "median_market": median(value for value in markets if value is not None),
    }
