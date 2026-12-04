import os, joblib, pandas as pd
from .features import vectorise
_P = os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib")
_bundle = None

def bundle():
    global _bundle
    if _bundle is None and os.path.exists(_P):
        _bundle = joblib.load(_P)
    return _bundle

def reasons(p, amount, typical):
    r = []
    if amount / max(typical, 1) >= 4: r.append(f"Amount is {amount / max(typical, 1):.0f}x this user's usual payment")
    if p["is_new_payee"]: r.append("Paying someone new")
    if p["is_new_device"]: r.append("Unrecognised device")
    if p["is_new_city"]: r.append("Unusual location")
    if p["hour"] < 6 or p["hour"] >= 23: r.append("Late-night payment")
    if p["txns_last_hour"] >= 2: r.append(f"{p['txns_last_hour']} payments in the last hour")
    if p["txn_type"] == "collect_request": r.append("Collect request (often used in scams)")
    return r

def score(p):
    b = bundle()
    if b is None: raise RuntimeError("No model found. Run: python -m src.train")
    typical = p.get("typical_amount") or p["amount"]
    d = pd.DataFrame([dict(amount=p["amount"], typical=typical, hour=p["hour"], txn_type=p["txn_type"],
                           new_payee=p["is_new_payee"], new_device=p["is_new_device"], new_city=p["is_new_city"],
                           txns_1h=p["txns_last_hour"])])
    prob = float(b["model"].predict_proba(b["scaler"].transform(vectorise(d)))[:, 1][0])
    t = b["threshold"]
    risk = "high" if prob >= t else "medium" if prob >= t / 2 else "low"
    return dict(probability=round(prob, 4), risk=risk, flagged=prob >= t, threshold=round(t, 4),
                reasons=reasons(p, p["amount"], typical), model=b["name"])
