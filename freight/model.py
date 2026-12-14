from collections import defaultdict
from dataclasses import dataclass
from statistics import median

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORIES = ("equipment", "pickup", "delivery")
CATEGORY_COUNT = len(CATEGORIES) + 1  # Day of week
SEED = 41


class Features:
    def __init__(self, rows):
        self.categories = {
            key: {value: index for index, value in enumerate(sorted({row[key] for row in rows}))}
            for key in CATEGORIES
        }
        equipment_weights = defaultdict(list)
        locations = {}
        for row in rows:
            if row["weight"] is not None and row["weight"] > 0:
                equipment_weights[row["equipment"]].append(row["weight"])
            for endpoint in ("pickup", "delivery"):
                locations[row[endpoint]] = (row[f"{endpoint}_lat"], row[f"{endpoint}_lon"])
        self.weights = {key: median(values) for key, values in equipment_weights.items()}
        self.default_weight = median(weight for values in equipment_weights.values() for weight in values)
        self.locations = locations
        self.default_location = tuple(median(values) for values in zip(*locations.values()))

    def coordinates(self, row, endpoint):
        if f"{endpoint}_lat" in row:
            return row[f"{endpoint}_lat"], row[f"{endpoint}_lon"]
        return self.locations.get(row[endpoint], self.default_location)

    def matrix(self, rows, *, market=False):
        matrix = []
        for row in rows:
            category_codes = [self.categories[key].get(row[key], -1) for key in CATEGORIES]
            weight = row["weight"]
            bad_weight = weight is None or weight <= 0
            if bad_weight:
                weight = self.weights.get(row["equipment"], self.default_weight)
            pickup_lat, pickup_lon = self.coordinates(row, "pickup")
            delivery_lat, delivery_lon = self.coordinates(row, "delivery")
            distance = row["distance"]
            values = [
                *category_codes, row["date"].weekday(),
                np.log(distance), 100 / distance, weight, float(bad_weight),
                pickup_lat, pickup_lon, delivery_lat, delivery_lon,
                abs(delivery_lat - pickup_lat), abs(delivery_lon - pickup_lon),
            ]
            if market:
                values.append(row["market_index"])
            matrix.append(values)
        return np.asarray(matrix, dtype=float)


@dataclass(frozen=True)
class Candidate:
    kind: str
    market: bool = False

    @property
    def name(self):
        return self.kind + (" + market" if self.market else "")

    def fit(self, rows, features):
        if self.kind == "Equipment median":
            return EquipmentMedian(rows)
        fit_rows = [row for row in rows if row["market_index"] is not None] if self.market else rows
        x = features.matrix(fit_rows, market=self.market)
        y = np.log([row["posted_rate"] / row["distance"] for row in fit_rows])
        estimator = make_estimator(self.kind, x.shape[1])
        if self.kind == "CatBoost":
            x = catboost_matrix(x)
        estimator.fit(x, y)
        return Regression(estimator, features, self)


class EquipmentMedian:
    def __init__(self, rows):
        by_equipment = defaultdict(list)
        for row in rows:
            by_equipment[row["equipment"]].append(row["posted_rate"] / row["distance"])
        self.equipment_rates = {key: median(values) for key, values in by_equipment.items()}
        self.default_rate = median(rate for values in by_equipment.values() for rate in values)

    def predict(self, rows):
        return np.asarray([
            row["distance"] * self.equipment_rates.get(row["equipment"], self.default_rate)
            for row in rows
        ])


@dataclass
class Regression:
    estimator: object
    features: Features
    config: Candidate

    def predict(self, rows):
        matrix = self.features.matrix(rows, market=self.config.market)
        if self.config.kind == "CatBoost":
            matrix = catboost_matrix(matrix)
        return np.exp(self.estimator.predict(matrix)) * np.asarray([row["distance"] for row in rows])


def catboost_matrix(values):
    matrix = values.astype(object)
    matrix[:, :CATEGORY_COUNT] = values[:, :CATEGORY_COUNT].astype(int).astype(str)
    return matrix


def make_estimator(kind, width):
    categorical = list(range(CATEGORY_COUNT))
    if kind == "Ridge":
        preprocessor = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("number", StandardScaler(), list(range(CATEGORY_COUNT, width))),
        ])
        return make_pipeline(preprocessor, Ridge(alpha=10, solver="lsqr"))
    if kind == "Histogram boosting":
        return HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.07, max_leaf_nodes=23, min_samples_leaf=35,
            l2_regularization=2.0, categorical_features=categorical, early_stopping=False,
            random_state=SEED,
        )
    if kind == "CatBoost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=450, depth=6, learning_rate=0.06, l2_leaf_reg=5, random_seed=SEED,
            thread_count=2, verbose=False, allow_writing_files=False, cat_features=categorical,
        )
    raise ValueError(f"Unknown candidate {kind!r}")


def predict_routed(candidate, model, core_model, rows):
    if not candidate.market:
        return model.predict(rows)
    has_market = np.asarray([row["market_index"] is not None for row in rows], dtype=bool)
    result = np.empty(len(rows))
    for mask, predictor in ((has_market, model), (~has_market, core_model)):
        if mask.any():
            result[mask] = predictor.predict([row for row, use_row in zip(rows, mask) if use_row])
    return result
