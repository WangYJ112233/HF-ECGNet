"""Comparator models, combination and thresholds.

Super Learner: 6 base learners, median imputation, no missingness indicators; the meta-weights come from out-of-fold predictions on the shared 5 folds
within the training set (log loss, non-negative, summing to 1).
Conventional ECG model: logistic regression; age and continuous measurements use 3-knot restricted cubic splines (knots at the 10th/50th/90th percentiles
of the training set), axes use sin/cos, and sex and the machine diagnostic statement indicators are binary.
Stacking: logit p = a + b1·logit p_ECG + b2·logit p_clin, fitted only on the MIMIC validation set; the ECG also has a 2-parameter logistic recalibration.
Thresholds: set on the validation set by Youden, 90% sensitivity or 90% specificity; 1,000 outcome-stratified resamples give the threshold uncertainty.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier

import config as C
from lib.inference import fuse
from lib.metrics import sensitivity_threshold, specificity_threshold, youden

EPS = 1e-6


def lg(p):
    return logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))


def candidates(y):
    """The 6 base learners of the Super Learner (Logistic, ExtraTrees, HistGradientBoosting, XGBoost, LightGBM, MLP);
    all with median imputation first and no missingness indicators."""
    scale = float(len(y) - np.sum(y)) / max(float(np.sum(y)), 1)
    imp = lambda: SimpleImputer(strategy="median", add_indicator=False)  # noqa: E731
    return {
        "logistic": Pipeline([("impute", imp()), ("scale", RobustScaler()), ("model", LogisticRegression(C=.5, max_iter=3000, class_weight="balanced", random_state=C.SEED))]),
        "extra_trees": Pipeline([("impute", imp()), ("model", ExtraTreesClassifier(n_estimators=700, min_samples_leaf=18, max_features=.8, class_weight="balanced", n_jobs=8, random_state=C.SEED))]),
        "hist_gradient_boosting": Pipeline([("impute", imp()), ("model", HistGradientBoostingClassifier(max_iter=250, learning_rate=.035, max_leaf_nodes=15, min_samples_leaf=35, l2_regularization=1.0, random_state=C.SEED))]),
        "xgboost": Pipeline([("impute", imp()), ("model", XGBClassifier(n_estimators=450, max_depth=3, learning_rate=.025, subsample=.85, colsample_bytree=.9, min_child_weight=10, reg_lambda=2, reg_alpha=.1, scale_pos_weight=scale, eval_metric="logloss", n_jobs=8, random_state=C.SEED))]),
        "lightgbm": Pipeline([("impute", imp()), ("model", LGBMClassifier(n_estimators=450, num_leaves=15, learning_rate=.025, min_child_samples=35, subsample=.85, colsample_bytree=.9, reg_lambda=2, reg_alpha=.1, class_weight="balanced", verbosity=-1, random_state=C.SEED, n_jobs=8))]),
        "mlp": Pipeline([("impute", imp()), ("scale", StandardScaler()), ("model", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=.01, learning_rate_init=.001, batch_size=128, max_iter=500, early_stopping=True, validation_fraction=.15, n_iter_no_change=25, random_state=C.SEED))]),
    }


def _weights(matrix, y):
    k = matrix.shape[1]
    solved = minimize(lambda w: log_loss(y, np.clip(matrix @ w, EPS, 1 - EPS)), np.repeat(1 / k, k), method="SLSQP",
                      bounds=[(0, 1)] * k, constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    w = np.clip(solved.x, 0, 1)
    return w / w.sum()


def fit_super_learner_cv(train: pd.DataFrame, features, target: str, folds: np.ndarray) -> dict:
    """folds: shared fold number of each row of train.
    Returns a dictionary with keys such as features, models, base_names and weights (usable with lib.inference.clinical_predict)."""
    X, y = train[features].astype(float), train[target].astype(int).to_numpy()
    names = list(candidates(y))
    oof = np.zeros((len(y), len(names)))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        models = candidates(y[tr])
        for j, n in enumerate(names):
            oof[te, j] = models[n].fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    weights = _weights(oof, y)
    models = candidates(y)
    for n in names:
        models[n].fit(X, y)
    return {"features": list(features), "models": models, "base_names": names, "weights": weights, "target": target,
            "oof": oof @ weights, "meta_weights_from": "5-fold OOF within MIMIC train (shared v2 folds)"}


def sl_predict(bundle: dict, table: pd.DataFrame) -> np.ndarray:
    X = table[bundle["features"]].astype(float)
    return np.column_stack([bundle["models"][n].predict_proba(X)[:, 1] for n in bundle["base_names"]]) @ bundle["weights"]


# ---------------------------------------------------------------- conventional ECG
class RCSPrep(BaseEstimator, TransformerMixin):
    AXES = ("ecg_p_axis", "ecg_qrs_axis", "ecg_t_axis")
    BINARY = ("sex_male",)
    FLAG = "flag_"          # 0/1 indicators of the machine diagnostic statements (hflib.statements)

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=self.columns).astype(float)
        self.median_ = X.median()
        self.knots_ = {c: np.nanpercentile(X[c], [10, 50, 90]) for c in self.columns if c not in self.AXES + self.BINARY and not c.startswith(self.FLAG)}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns).astype(float).fillna(self.median_)
        out = []
        for c in self.columns:
            x = X[c].to_numpy()
            if c in self.AXES:
                r = np.deg2rad(x)
                out += [np.sin(r), np.cos(r)]
            elif c in self.BINARY or c.startswith(self.FLAG):
                out.append(x)
            else:
                k1, k2, k3 = self.knots_[c]
                pos = lambda v: np.maximum(v, 0) ** 3  # noqa: E731
                scale = (k3 - k1) ** 2 if k3 > k1 else 1.0
                out += [x, (pos(x - k1) - pos(x - k2) * (k3 - k1) / (k3 - k2) + pos(x - k3) * (k2 - k1) / (k3 - k2)) / scale]
        return np.column_stack(out)


def fit_conventional(table: pd.DataFrame, features, target: str, weights=None):
    model = Pipeline([("prep", RCSPrep(list(features))), ("scale", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=5000))])
    return model.fit(table[list(features)], table[target].astype(int), lr__sample_weight=weights)


def fit_age_sex(table: pd.DataFrame, target: str):
    model = Pipeline([("scale", StandardScaler()), ("logistic", LogisticRegression(C=1, max_iter=2000))])
    return model.fit(table[["age", "sex_male"]], table[target].astype(int))


# ---------------------------------------------------------------- validation-set fits
def fit_logistic(columns: list, y) -> dict:
    """Unpenalized logistic regression (stacking or recalibration). columns: list of inputs on the logit scale."""
    X = np.column_stack(columns)
    m = LogisticRegression(penalty=None, max_iter=5000).fit(X, np.asarray(y, int))
    return {"intercept": float(m.intercept_[0]), "coef": [float(c) for c in m.coef_[0]]}


def apply_logistic(spec: dict, columns: list) -> np.ndarray:
    return expit(spec["intercept"] + np.column_stack(columns) @ np.asarray(spec["coef"]))


def calibration(y, p) -> dict:
    y, z = np.asarray(y, int), lg(p)
    slope = LogisticRegression(penalty=None, max_iter=5000).fit(z.reshape(-1, 1), y).coef_[0][0]
    a = 0.0
    for _ in range(100):
        mu = expit(a + z)
        step = np.sum(y - mu) / np.sum(mu * (1 - mu))
        a += step
        if abs(step) < 1e-10:
            break
    return {"o_e": float(y.mean() / np.mean(p)), "cal_intercept": float(a), "cal_slope": float(slope)}


RULES = {"youden": youden, "sens90": sensitivity_threshold, "spec90": specificity_threshold}


def thresholds(y, p, rules, reps=1000):
    """Thresholds on the validation set (point estimates) and thresholds from reps outcome-stratified resamples."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    rng = np.random.default_rng(C.SEED)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    point = {r: float(RULES[r](y, p)) for r in rules}
    draws = {r: [] for r in rules}
    for _ in range(reps):
        i = np.concatenate([rng.choice(neg, len(neg)), rng.choice(pos, len(pos))])
        for r in rules:
            draws[r].append(float(RULES[r](y[i], p[i])))
    return point, draws


def convex_weight(y, ecg, clin):
    """Weight of the convex combination w·ECG + (1−w)·clinical: the one with the highest validation-set AUROC
    on a grid of 101 points over 0–1 (ties: higher AUPRC)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    grid = np.round(np.linspace(0, 1, 101), 2)
    s = pd.DataFrame([{"w": w, "auroc": roc_auc_score(y, fuse(ecg, clin, w)), "auprc": average_precision_score(y, fuse(ecg, clin, w))} for w in grid])
    return float(s.sort_values(["auroc", "auprc"], ascending=False).iloc[0].w)
