"""Compare models x imbalance strategies, tune threshold, save model.  python -m src.train"""
import json, os, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_recall_curve, precision_score, recall_score, fbeta_score,
                             roc_auc_score, average_precision_score, roc_curve, confusion_matrix)
from .features import build, COLUMNS

SEED = 42
MODELS = {"Logistic Regression": lambda: LogisticRegression(max_iter=1000),
          "Random Forest": lambda: RandomForestClassifier(150, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
          "Gradient Boosting": lambda: HistGradientBoostingClassifier(random_state=SEED)}

def smote(X, y, rng, k=5):
    P = X[y == 1]; m = int(.5 * (y == 0).sum()) - len(P)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P, return_distance=False)[:, 1:]
    i = rng.integers(0, len(P), m); j = idx[i, rng.integers(0, k, m)]
    new = P[i] + rng.random((m, 1)) * (P[j] - P[i])
    return np.vstack([X, new]), np.concatenate([y, np.ones(m, int)])

def apply(strategy, X, y):
    rng = np.random.default_rng(SEED); w = None
    if strategy == "class weights":
        w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    elif strategy == "SMOTE":
        X, y = smote(X, y, rng)
    elif strategy == "undersampling":
        keep = np.concatenate([np.where(y == 1)[0], rng.choice(np.where(y == 0)[0], 4 * (y == 1).sum(), replace=False)])
        X, y = X[keep], y[keep]
    return X, y, w

def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f2 = 5 * pr[:-1] * rc[:-1] / np.clip(4 * pr[:-1] + rc[:-1], 1e-9, None)
    return float(th[np.argmax(f2)]), float(f2.max())

def metrics(y, p, t):
    yh = (p >= t).astype(int)
    return dict(precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh),
                f2=fbeta_score(y, yh, beta=2), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))

def main():
    os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
    X, y, df = build(pd.read_csv("data/transactions.csv", parse_dates=["timestamp"]))
    n = len(X); a, b = int(.6 * n), int(.8 * n)          # time-ordered split
    sc = StandardScaler().fit(X[:a]); Z = sc.transform(X)
    Ztr, ytr, Zva, yva, Zte, yte = Z[:a], y[:a], Z[a:b], y[a:b], Z[b:], y[b:]
    rows, fitted = [], {}
    for mn, mk in MODELS.items():
        for st in ["none", "class weights", "SMOTE", "undersampling"]:
            Xs, ys, w = apply(st, Ztr, ytr)
            m = mk(); m.fit(Xs, ys, sample_weight=w) if w is not None else m.fit(Xs, ys)
            pv = m.predict_proba(Zva)[:, 1]; t, f2 = best_threshold(yva, pv)
            rows.append(dict(model=mn, strategy=st, threshold=t, val_f2=f2, val_roc_auc=roc_auc_score(yva, pv)))
            fitted[(mn, st)] = (m, t); print(f"{mn:20s} {st:14s} val F2={f2:.3f}")
    comp = pd.DataFrame(rows).sort_values("val_f2", ascending=False); comp.to_csv("models/comparison.csv", index=False)
    mn, st = comp.iloc[0].model, comp.iloc[0].strategy; m, t = fitted[(mn, st)]
    pt = m.predict_proba(Zte)[:, 1]; res = metrics(yte, pt, t)
    base = ((X.log_amt_ratio.values[b:] > np.log(5)) & (X.new_payee.values[b:] == 1)).astype(float)
    res_base = metrics(yte, base, .5)
    out = dict(best_model=mn, strategy=st, threshold=t, test=res, rule_baseline=res_base, test_rows=len(yte),
               test_frauds=int(yte.sum()), train_rows=a)
    json.dump(out, open("models/metrics.json", "w"), indent=2)
    joblib.dump(dict(model=m, scaler=sc, threshold=t, name=f"{mn} + {st}", columns=COLUMNS), "models/model.joblib")
    fpr, tpr, _ = roc_curve(yte, pt)
    plt.figure(figsize=(5, 4)); plt.plot(fpr, tpr, label=f"AUC {res['roc_auc']:.3f}"); plt.plot([0, 1], [0, 1], "--", c="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC (test set)"); plt.legend(); plt.tight_layout()
    plt.savefig("reports/roc_curve.png", dpi=150); plt.close()
    cm = confusion_matrix(yte, (pt >= t).astype(int)); plt.figure(figsize=(4, 4)); plt.imshow(cm, cmap="Purples")
    for (i, j), v in np.ndenumerate(cm): plt.text(j, i, v, ha="center", va="center")
    plt.xticks([0, 1], ["Legit", "Fraud"]); plt.yticks([0, 1], ["Legit", "Fraud"]); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion matrix (test)"); plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()
    top = comp.groupby("model").val_f2.max(); plt.figure(figsize=(6, 3.5)); top.plot.barh(color="#5b3fd1")
    plt.xlabel("Best validation F2"); plt.title("Model comparison"); plt.tight_layout()
    plt.savefig("reports/model_comparison.png", dpi=150); plt.close()
    print(f"\nBest: {mn} + {st}  threshold={t:.3f}\nTEST", {k: round(v, 3) for k, v in res.items()},
          "\nRULE BASELINE", {k: round(v, 3) for k, v in res_base.items()})

if __name__ == "__main__":
    main()
