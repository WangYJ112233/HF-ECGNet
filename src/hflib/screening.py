"""Variable screening for the clinical model: five methods, each using only the training table passed in and its fold numbers.

Each method returns (list of selected variables, record). All preprocessing is done within folds: median imputation from the training folds, and
standardization by the mean and standard deviation of the training folds.
1. lasso        L1 logistic regression; penalty strength by the 1-SE rule on the 5-fold cross-validated log loss; selected = non-zero coefficient.
2. elastic_net  Elastic net; the L1 ratio with the smallest cross-validated log loss, then the 1-SE rule for the penalty strength; selected = non-zero coefficient.
3. boruta       Random forest + Boruta (Kursa and Rudnicki 2010): in each iteration every variable is permuted to give shadow variables, and an importance
                above the maximum of the shadow variables counts as one hit;
                variables judged confirmed by the binomial test (Bonferroni correction, α=0.01) are selected.
4. xgb_shap     XGBoost + SHAP recursive elimination: each step removes the variable with the smallest out-of-fold mean |SHAP|; the smallest subset whose
                cross-validated AUROC is no lower than the best value − 0.005 is selected.
5. svm_rfe      Linear support vector machine recursive elimination (Guyon 2002): each step removes the variable with the smallest |weight|; same subset rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binom
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.svm import LinearSVC

SEED = 20261125
C_GRID = np.logspace(-3, 0.5, 30)          # C of the logistic regression (inverse of the penalty strength), from strong to weak
L1_RATIOS = (0.1, 0.3, 0.5, 0.7, 0.9)
RFE_TOLERANCE = 0.005
BORUTA_ITER, BORUTA_ALPHA = 100, 0.01
XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  tree_method="hist", n_jobs=16, random_state=SEED, eval_metric="logloss")
METHODS = ("lasso", "elastic_net", "boruta", "xgb_shap", "svm_rfe")
METHOD_LABELS = {"lasso": "LASSO", "elastic_net": "Elastic net", "boruta": "Random forest (Boruta)", "xgb_shap": "XGBoost (SHAP elimination)",
                 "svm_rfe": "Support-vector machine (recursive elimination)"}


def prepare(X: pd.DataFrame, fit_rows: np.ndarray) -> np.ndarray:
    """Median imputation and standardization by mean and standard deviation, all computed on fit_rows; returns the matrix for all rows."""
    A = X.to_numpy(float)
    med = np.nanmedian(A[fit_rows], axis=0)
    A = np.where(np.isnan(A), med, A)
    mu, sd = A[fit_rows].mean(axis=0), A[fit_rows].std(axis=0)
    return (A - mu) / np.where(sd > 0, sd, 1.0)


def _fold_data(X, y, folds):
    out = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        out.append((prepare(X, tr), tr, te))
    return out


def _penalised(X, y, folds, l1_ratios) -> tuple[list, dict]:
    data = _fold_data(X, y, folds)
    cols = list(X.columns)
    loss = np.zeros((len(l1_ratios), len(C_GRID), len(data)))
    for k, (A, tr, te) in enumerate(data):
        for i, r in enumerate(l1_ratios):
            m = LogisticRegression(penalty="elasticnet", l1_ratio=r, solver="saga", C=C_GRID[0], max_iter=4000, tol=1e-4, warm_start=True, random_state=SEED)
            for j, c in enumerate(C_GRID):                          # From strong to weak penalty, warm start
                m.set_params(C=c)
                m.fit(A[tr], y[tr])
                loss[i, j, k] = log_loss(y[te], m.predict_proba(A[te])[:, 1])
    mean, se = loss.mean(axis=2), loss.std(axis=2, ddof=1) / np.sqrt(loss.shape[2])
    i = int(np.argmin(mean.min(axis=1)))                            # L1 ratio: smallest cross-validated loss
    j_min = int(np.argmin(mean[i]))
    j = int(np.min(np.where(mean[i] <= mean[i, j_min] + se[i, j_min])[0]))   # 1-SE: strongest penalty with loss within one standard error
    A = prepare(X, np.ones(len(X), bool))
    m = LogisticRegression(penalty="elasticnet", l1_ratio=l1_ratios[i], solver="saga", C=C_GRID[j], max_iter=8000, tol=1e-5, random_state=SEED).fit(A, y)
    coef = dict(zip(cols, m.coef_[0]))
    sel = [c for c in cols if abs(coef[c]) > 1e-8]
    return sel, {"l1_ratio": float(l1_ratios[i]), "C_min": float(C_GRID[j_min]), "C_1se": float(C_GRID[j]),
                 "cv_logloss_min": float(mean[i, j_min]), "cv_logloss_1se": float(mean[i, j]), "coefficients": {c: float(v) for c, v in coef.items()}}


def lasso(X, y, folds):
    return _penalised(X, y, folds, (1.0,))


def elastic_net(X, y, folds):
    return _penalised(X, y, folds, L1_RATIOS)


def boruta(X, y, folds=None):
    cols = list(X.columns)
    A = prepare(X, np.ones(len(X), bool))
    rng = np.random.default_rng(SEED)
    p = len(cols)
    hits = np.zeros(p, int)
    status = np.zeros(p, int)                                       # 0 undecided, 1 confirmed, -1 rejected
    for it in range(1, BORUTA_ITER + 1):
        active = np.where(status >= 0)[0]                           # Variables already rejected no longer enter the forest
        real = A[:, active]
        shadow = np.column_stack([rng.permutation(real[:, k]) for k in range(real.shape[1])])
        rf = RandomForestClassifier(n_estimators=500, max_depth=7, class_weight="balanced", n_jobs=16, random_state=SEED + it).fit(np.column_stack([real, shadow]), y)
        imp = rf.feature_importances_
        hits[active[imp[:len(active)] > imp[len(active):].max()]] += 1
        und = np.where(status == 0)[0]
        if len(und) == 0:
            break
        status[und[binom.sf(hits[und] - 1, it, 0.5) < BORUTA_ALPHA / p]] = 1
        und = np.where(status == 0)[0]
        status[und[binom.cdf(hits[und], it, 0.5) < BORUTA_ALPHA / p]] = -1
    sel = [c for c, s in zip(cols, status) if s == 1]
    return sel, {"iterations": it, "hits": dict(zip(cols, hits.tolist())), "status": {c: {1: "confirmed", 0: "tentative", -1: "rejected"}[int(s)] for c, s in zip(cols, status)}}


def _rfe(X, y, folds, rank_fold) -> tuple[list, dict]:
    """rank_fold(A_train, y_train, A_test) -> (scores on the test fold, importance of each variable).
    Each step removes the variable with the smallest mean importance across folds."""
    cols = list(X.columns)
    data = _fold_data(X, y, folds)
    current = list(range(len(cols)))
    path = []
    while current:
        score = np.zeros(len(y))
        imp = np.zeros(len(current))
        for A, tr, te in data:
            s, w = rank_fold(A[np.ix_(tr, current)], y[tr], A[np.ix_(te, current)])
            score[te] = s
            imp += w
        aucs = [roc_auc_score(y[te], score[te]) for _, _, te in data]
        path.append({"k": len(current), "variables": [cols[i] for i in current], "cv_auroc": float(np.mean(aucs))})
        current.pop(int(np.argmin(imp)))
    best = max(r["cv_auroc"] for r in path)
    chosen = min((r for r in path if r["cv_auroc"] >= best - RFE_TOLERANCE), key=lambda r: r["k"])
    return chosen["variables"], {"best_cv_auroc": best, "chosen_k": chosen["k"], "chosen_cv_auroc": chosen["cv_auroc"],
                                 "path": [{"k": r["k"], "cv_auroc": r["cv_auroc"], "removed_next": (set(r["variables"]) - set(n["variables"])).pop()}
                                          for r, n in zip(path[:-1], path[1:])] + [{"k": 1, "cv_auroc": path[-1]["cv_auroc"], "removed_next": path[-1]["variables"][0]}]}


def xgb_shap(X, y, folds):
    def rank(Atr, ytr, Ate):
        m = xgb.XGBClassifier(**XGB_PARAMS).fit(Atr, ytr)
        contrib = m.get_booster().predict(xgb.DMatrix(Ate), pred_contribs=True)[:, :-1]
        return m.predict_proba(Ate)[:, 1], np.abs(contrib).mean(axis=0)
    return _rfe(X, y, folds, rank)


def svm_rfe(X, y, folds):
    def rank(Atr, ytr, Ate):
        m = LinearSVC(C=0.1, class_weight="balanced", dual=False, max_iter=10000, random_state=SEED).fit(Atr, ytr)
        return m.decision_function(Ate), np.abs(m.coef_[0])
    return _rfe(X, y, folds, rank)


def screen(X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, min_votes: int = 3) -> tuple[pd.DataFrame, dict]:
    """Returns (0/1 table of variables × methods, with the two columns votes and selected; record of each method)."""
    y = np.asarray(y, int)
    funcs = {"lasso": lasso, "elastic_net": elastic_net, "boruta": boruta, "xgb_shap": xgb_shap, "svm_rfe": svm_rfe}
    table = pd.DataFrame({"variable": list(X.columns)})
    logs = {}
    for name in METHODS:
        sel, logs[name] = funcs[name](X, y, folds)
        table[name] = table.variable.isin(sel).astype(int)
        print(f"  {name}: {len(sel)} of {X.shape[1]} selected", flush=True)
    table["votes"] = table[list(METHODS)].sum(axis=1)
    table["selected"] = (table.votes >= min_votes).astype(int)
    return table, logs
