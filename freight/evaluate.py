from datetime import date

import numpy as np

from .data import profile
from .model import Candidate, Features, predict_routed

BASELINE = Candidate("Equipment median")
COMPARISON_MONTHS = (7, 8, 9)
AUDIT_MONTH = 10
SIMPLICITY_TOLERANCE = 0.01


def candidates(include_catboost):
    kinds = ["Ridge", "Histogram boosting"]
    if include_catboost:
        kinds.append("CatBoost")
    return [BASELINE, *(Candidate(kind, market) for kind in kinds for market in (False, True))]


def month_split(rows, month):
    first = date(2025, month, 1)
    train = [row for row in rows if row["date"] < first]
    test = [row for row in rows if row["date"] >= first and row["date"].month == month]
    if not train or not test or max(row["date"] for row in train) >= min(row["date"] for row in test):
        raise ValueError(f"Could not construct chronological split for month {month}")
    return train, test


def errors(rows, predictions):
    return predictions - np.asarray([row["posted_rate"] for row in rows])


def metrics(residuals):
    return {
        "rows": len(residuals),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(np.square(residuals)))),
        "bias": float(np.mean(residuals)),
    }


def fit_candidates(configs, train):
    features = Features(train)
    return {config: config.fit(train, features) for config in dict.fromkeys(configs)}


def choose(configs, pooled):
    best = min(pooled[config.name]["mae"] for config in configs)
    return next(config for config in configs if pooled[config.name]["mae"] <= best * (1 + SIMPLICITY_TOLERANCE))


def city_set(rows):
    return {row[key] for row in rows for key in ("pickup", "delivery")}


def touches(rows, cities):
    return [row["pickup"] in cities or row["delivery"] in cities for row in rows]


def evaluate(train, submission, *, include_catboost):
    configs = candidates(include_catboost)
    core_configs = [candidate for candidate in configs if not candidate.market]
    collected = {config: [] for config in configs}
    monthly = {}
    for month in COMPARISON_MONTHS:
        print(f"Comparing candidates on 2025-{month:02d}", flush=True)
        prior, current = month_split(train, month)
        models = fit_candidates(configs, prior)
        # Compare each market model with its own core model for missing-market rows.
        for config in configs:
            prediction = predict_routed(config, models[config], models[Candidate(config.kind)], current)
            collected[config].append(errors(current, prediction))
        monthly[f"2025-{month:02d}"] = {
            config.name: metrics(collected[config][-1]) for config in configs
        }

    pooled = {config.name: metrics(np.concatenate(collected[config])) for config in configs}
    core = choose(core_configs, pooled)
    # Recheck routed scores with the actual production fallback, including when model families differ.
    for config in (config for config in configs if config.market and config.kind != core.kind):
        for index, month in enumerate(COMPARISON_MONTHS):
            prior, current = month_split(train, month)
            missing = np.asarray([row["market_index"] is None for row in current])
            residuals = collected[config][index]
            residuals[missing] = collected[core][index][missing]
            monthly[f"2025-{month:02d}"][config.name] = metrics(residuals)
        pooled[config.name] = metrics(np.concatenate(collected[config]))
    selected = choose(configs, pooled)

    print(f"Auditing {selected.name} on October; fallback is {core.name}", flush=True)
    prior, october = month_split(train, AUDIT_MONTH)
    audit_models = fit_candidates([BASELINE, selected, core], prior)
    audit_prediction = predict_routed(selected, audit_models[selected], audit_models[core], october)
    october_errors = errors(october, audit_prediction)
    tail_threshold = float(np.quantile([row["posted_rate"] for row in prior], 0.99))
    tail = np.asarray([row["posted_rate"] > tail_threshold for row in october])

    held_cities = sorted(city_set(prior))[::8][:8]
    stress_train = [row for row, unseen in zip(prior, touches(prior, held_cities)) if not unseen]
    stress_test = [row for row, unseen in zip(october, touches(october, held_cities)) if unseen]
    assert city_set(stress_train).isdisjoint(held_cities)
    stress_models = fit_candidates([selected, core], stress_train)
    stress_predictions = predict_routed(selected, stress_models[selected], stress_models[core], stress_test)

    unseen = city_set(submission) - city_set(train)
    quote_correlations = {}
    for month in range(1, 11):
        month_rows = [row for row in train if row["date"].month == month]
        quote_correlations[f"2025-{month:02d}"] = float(np.corrcoef(
            [row["quote_signal"] for row in month_rows],
            [row["posted_rate"] / row["distance"] for row in month_rows],
        )[0, 1])
    summary = {
        "selected": selected.name,
        "december_model": core.name,
        "training": profile(train),
        "submission": {**profile(submission), "unseen_cities": sorted(unseen),
                       "unseen_city_loads": sum(touches(submission, unseen))},
        "monthly_comparison": monthly,
        "pooled_comparison": pooled,
        "october_audit": {
            "selected": metrics(october_errors),
            "baseline": metrics(errors(october, audit_models[BASELINE].predict(october))),
            "tail_threshold": tail_threshold,
            "tail": metrics(october_errors[tail]),
            "other": metrics(october_errors[~tail]),
        },
        "city_holdout": {"cities": held_cities, "train_rows": len(stress_train),
                         **metrics(errors(stress_test, stress_predictions))},
        "quote_correlations": quote_correlations,
        "catboost_compared": include_catboost,
    }
    return selected, core, summary
