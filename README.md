# FinShield AI — UPI Fraud Detection

Synthetic UPI transactions, behavioural feature engineering, model comparison under class imbalance,
a Flask scoring API and a dashboard. Everything runs offline (no CDN).

## Run

The included trained model and dataset are ready to use; the generation and training steps below are optional unless you want to rebuild them. The login logo slides in on page load and the dashboard logo stays static in its header. Both are self-contained and support light and dark themes.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_data     # data/transactions.csv
python -m src.train             # models/, reports/ (about a minute)
python app.py                   # http://127.0.0.1:8000
python -m unittest discover -s tests
```

## Structure

| Path | Purpose |
| --- | --- |
| `src/generate_data.py` | Synthetic payments with normal and fraud behaviour |
| `src/features.py` | 12 features; history features use only earlier payments |
| `src/train.py` | 3 models x 4 imbalance strategies, F2 selection, threshold tuning, charts |
| `src/predict.py` | Loads the model, scores one payment, gives plain-language reasons |
| `app.py` | Flask API with SQLite logging, serves the dashboard |
| `static/index.html` | Dashboard (light and dark mode, mobile friendly, sign-out button) |
| `static/login.html` | Sign-in / create-account page shown before the dashboard |

## Sign in

Opening http://127.0.0.1:8000 redirects to `/login`. A default account is created on first run:
**admin / admin123** (change it before sharing; set `SECRET_KEY` in the environment for production).
"Create account" adds an analyst account. API routes need a signed-in session, except login, register, logout and health.

## API

`POST /api/score` (only `amount` is required): `amount`, `txn_type` (`p2p`, `merchant`, `collect_request`, `qr_scan`),
`timestamp` (ISO-8601), `hour`, plus optional identity/context (`sender_id`, `receiver_id`, `device_id`, `city`) or
explicit behavioural overrides (`typical_amount`, `is_new_payee`, `is_new_device`, `is_new_city`, `txns_last_hour`).
When `sender_id` is provided, omitted behavioural signals are derived automatically from prior records in `data/app.db`.
Other routes: `POST /api/feedback` (`{"id": 1, "is_fraud": true, "note": "..."}`), `GET /api/export?labeled=1` (CSV
matching the training schema), `GET /api/transactions?flagged=1&limit=25`, `GET /api/stats`, `GET /api/health`.

## Method

- Time-ordered split: oldest 60% train, next 20% validation, newest 20% test. No shuffling.
- Imbalance strategies: none, class weights, SMOTE (written in `train.py`), undersampling.
- The best model and strategy are picked by F2 on validation (recall counts more than precision), and the
  decision threshold is tuned there. The test set is scored once and compared with a simple rule baseline.

## Limitations

- The data is synthetic, so scores show how well models learn the generator's patterns, not real-world performance.
- If `sender_id` is omitted, callers must supply history signals (`typical_amount`, `is_new_payee`, ...); with
  `sender_id`, SQLite derives them from payments logged so far.
- The reasons shown are rule-based, not model attributions. Flask's dev server is for local use only.
- Using real data: map its columns to `timestamp, sender_id, receiver_id, amount, txn_type, device_id, city, is_fraud`.
