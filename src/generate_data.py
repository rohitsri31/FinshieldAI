"""Synthetic UPI transactions.  python -m src.generate_data"""
import numpy as np, pandas as pd, os
CITIES = ["Mumbai","Delhi","Bengaluru","Hyderabad","Chennai","Kolkata","Pune","Jaipur","Lucknow","Ahmedabad"]
TYPES = ["p2p", "merchant", "collect_request", "qr_scan"]

def generate(n=40000, users=800, fraud_rate=0.02, seed=42):
    r = np.random.default_rng(seed)
    typical = r.lognormal(6.2, 0.7, users)
    home = r.integers(0, len(CITIES), users)
    ts = r.uniform(0, 120 * 86400, n)
    s = r.integers(0, users, n)
    typ = r.choice(TYPES, n, p=[.45, .35, .1, .1])
    amount = typical[s] * r.lognormal(0, .5, n)
    big = r.random(n) < .05
    amount[big] *= r.uniform(3, 8, big.sum())                     # honest large payments
    recv = s * 17 + r.integers(0, 12, n)
    odd = r.random(n) < .04
    recv[odd] = r.integers(20000, 30000, odd.sum())               # honest new payees
    dev = s.copy()
    city = home[s].copy()
    trav = r.random(n) < .03
    city[trav] = r.integers(0, len(CITIES), trav.sum())
    fraud = r.random(n) < fraud_rate
    f = np.where(fraud)[0]
    mild = r.random(len(f)) < .15                                 # fraud that looks fairly normal
    hard = f[~mild]
    amount[f] = typical[s[f]] * np.where(mild, r.uniform(1.5, 3, len(f)), r.uniform(4, 40, len(f)))
    recv[hard] = r.integers(5000, 9000, len(hard))
    dev[hard] = np.where(r.random(len(hard)) < .7, users + r.integers(0, 3000, len(hard)), s[hard])
    city[hard] = np.where(r.random(len(hard)) < .6, r.integers(0, len(CITIES), len(hard)), home[s[hard]])
    typ[hard] = r.choice(["collect_request", "qr_scan", "p2p"], len(hard), p=[.5, .3, .2])
    night = hard[r.random(len(hard)) < .6]
    ts[night] = np.floor(ts[night] / 86400) * 86400 + r.uniform(0, 6 * 3600, len(night))
    df = pd.DataFrame(dict(timestamp=pd.Timestamp("2026-01-01") + pd.to_timedelta(ts, "s"), sender_id=s,
                           receiver_id=recv, amount=amount.round(2), txn_type=typ, device_id=dev,
                           city=np.array(CITIES)[city], is_fraud=fraud.astype(int)))
    burst = df[df.is_fraud == 1].sample(frac=.3, random_state=seed).copy()   # rapid repeat attempts
    for k in (1, 2):
        b = burst.copy()
        b["timestamp"] += pd.to_timedelta(r.uniform(30, 900, len(b)) * k, "s")
        b["receiver_id"] = r.integers(5000, 9000, len(b))
        b["amount"] = (b.amount * r.uniform(.8, 1.2, len(b))).round(2)
        df = pd.concat([df, b])
    return df.sort_values("timestamp").reset_index(drop=True)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    d = generate(); d.to_csv("data/transactions.csv", index=False)
    print(f"{len(d)} rows, fraud rate {d.is_fraud.mean():.2%} -> data/transactions.csv")
