"""Feature engineering. History features use only earlier payments of the same sender (no leakage)."""
import numpy as np, pandas as pd
TYPES = ["p2p", "merchant", "collect_request", "qr_scan"]
COLUMNS = ["log_amount", "log_amt_ratio", "hour", "is_night", "new_payee", "new_device", "new_city",
           "txns_last_hour"] + [f"type_{t}" for t in TYPES]

def vectorise(d):
    """d needs: amount, typical, hour, txn_type, new_payee, new_device, new_city, txns_1h"""
    X = pd.DataFrame(index=d.index)
    X["log_amount"] = np.log1p(d.amount)
    X["log_amt_ratio"] = np.log(np.clip(d.amount / np.clip(d.typical, 1, None), .01, 1000))
    X["hour"] = d.hour
    X["is_night"] = ((d.hour < 6) | (d.hour >= 23)).astype(int)
    for c in ("new_payee", "new_device", "new_city"):
        X[c] = d[c].astype(int)
    X["txns_last_hour"] = d.txns_1h
    for t in TYPES:
        X[f"type_{t}"] = (d.txn_type == t).astype(int)
    return X[COLUMNS]

def build(df):
    df = df.sort_values("timestamp").reset_index(drop=True)
    g = df.groupby("sender_id")
    n = g.cumcount()
    typical = ((g.amount.cumsum() - df.amount) / n.replace(0, np.nan)).fillna(df.amount)
    first = n == 0
    d = pd.DataFrame(dict(amount=df.amount, typical=typical, hour=df.timestamp.dt.hour, txn_type=df.txn_type))
    d["new_payee"] = (df.groupby(["sender_id", "receiver_id"]).cumcount() == 0) & ~first
    d["new_device"] = (df.groupby(["sender_id", "device_id"]).cumcount() == 0) & ~first
    d["new_city"] = (df.groupby(["sender_id", "city"]).cumcount() == 0) & ~first
    sec = df.timestamp.astype("int64") // 10**9
    d["txns_1h"] = 0
    for _, ix in g.indices.items():
        t = sec.values[ix]
        d.loc[ix, "txns_1h"] = np.arange(len(t)) - np.searchsorted(t, t - 3600, "left")
    return vectorise(d), df.is_fraud.values, df
