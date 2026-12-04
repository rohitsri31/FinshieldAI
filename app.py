"""Run:  python app.py   ->  http://127.0.0.1:8000"""
import csv, io, json, os, secrets, sqlite3, datetime as dt
from functools import wraps
from flask import Flask, Response, jsonify, redirect, request, send_from_directory, session
from werkzeug.security import check_password_hash, generate_password_hash
from src import predict

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
DB = os.path.join(HERE, "data", "app.db")
SECRET_FILE = os.path.join(HERE, "data", ".secret_key")
TYPES = ["p2p", "merchant", "collect_request", "qr_scan"]
EXTRA_COLUMNS = {
    "sender_id": "TEXT",
    "receiver_id": "TEXT",
    "device_id": "TEXT",
    "city": "TEXT",
    "typical_amount": "REAL",
    "is_new_payee": "INTEGER",
    "is_new_device": "INTEGER",
    "is_new_city": "INTEGER",
    "txns_last_hour": "INTEGER",
    "is_fraud": "INTEGER",
    "feedback_note": "TEXT",
    "feedback_ts": "TEXT",
}
HISTORY_COLUMNS = {"is_new_payee": "receiver_id", "is_new_device": "device_id", "is_new_city": "city"}


def _secret_key():
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    os.makedirs(os.path.dirname(SECRET_FILE), exist_ok=True)
    if os.path.exists(SECRET_FILE):
        with open(SECRET_FILE, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    key = secrets.token_hex(32)
    with open(SECRET_FILE, "w", encoding="utf-8") as f:
        f.write(key)
    return key


app = Flask(__name__, static_folder=None)
app.secret_key = _secret_key()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")


def db():
    """Open a SQLite connection with row access by column name."""
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def init():
    """Create and migrate the SQLite schema, indexes, and default user."""
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    with db() as c:
        c.execute("""create table if not exists scores(
            id integer primary key autoincrement, ts text, amount real, txn_type text, hour int,
            prob real, risk text, flagged int, reasons text, sender_id text, receiver_id text,
            device_id text, city text, typical_amount real, is_new_payee int, is_new_device int,
            is_new_city int, txns_last_hour int, is_fraud int, feedback_note text, feedback_ts text
        )""")
        existing = {r["name"] for r in c.execute("pragma table_info(scores)")}
        for col, col_type in EXTRA_COLUMNS.items():
            if col not in existing:
                c.execute(f"alter table scores add column {col} {col_type}")
        c.execute("create index if not exists idx_scores_sender_ts on scores(sender_id, ts)")
        c.execute("create index if not exists idx_scores_flagged on scores(flagged)")
        c.execute("""create table if not exists users(
            id integer primary key autoincrement, account_id text unique not null,
            password_hash text not null, role text not null default 'analyst', created_at text not null
        )""")
        if c.execute("select count(*) from users").fetchone()[0] == 0:
            c.execute(
                "insert into users(account_id, password_hash, role, created_at) values(?,?,?,?)",
                ("admin", generate_password_hash("admin123"), "admin",
                 dt.datetime.now().isoformat(timespec="seconds")),
            )


def login_required(fn):
    """Require an authenticated session for API endpoints."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("account_id"):
            return jsonify(error="Authentication required"), 401
        return fn(*args, **kwargs)
    return wrapper


def _opt_str(val):
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _is_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def clean(j):
    """Validate and normalize an incoming /api/score JSON payload."""
    if not isinstance(j, dict) or not _is_num(j.get("amount")) or j["amount"] <= 0:
        raise ValueError("amount must be a number greater than 0")
    raw_ts = j.get("timestamp")
    if raw_ts is not None:
        try:
            parsed_ts = dt.datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError as exc:
            raise ValueError("timestamp must be a valid ISO-8601 datetime") from exc
        ts_iso = parsed_ts.isoformat(timespec="seconds")
    else:
        parsed_ts = None
        ts_iso = dt.datetime.now().isoformat(timespec="seconds")

    hour = j.get("hour")
    if hour is None:
        hour = parsed_ts.hour if parsed_ts is not None else 12
    elif not _is_int(hour) or not 0 <= hour <= 23:
        raise ValueError("hour must be a whole number from 0 to 23")

    typ = j.get("txn_type", "p2p")
    if typ not in TYPES:
        raise ValueError("txn_type must be one of " + ", ".join(TYPES))

    n1 = j.get("txns_last_hour")
    if n1 is not None and (not _is_int(n1) or n1 < 0):
        raise ValueError("txns_last_hour must be 0 or more")

    typical = j.get("typical_amount")
    if typical is not None and (not _is_num(typical) or typical <= 0):
        raise ValueError("typical_amount must be greater than 0")

    return dict(
        ts=ts_iso,
        amount=float(j["amount"]),
        typical_amount=float(typical) if typical is not None else None,
        hour=hour,
        txn_type=typ,
        txns_last_hour=n1,
        sender_id=_opt_str(j.get("sender_id")),
        receiver_id=_opt_str(j.get("receiver_id")),
        device_id=_opt_str(j.get("device_id")),
        city=_opt_str(j.get("city")),
        **{k: (bool(j[k]) if k in j and j[k] is not None else None) for k in HISTORY_COLUMNS},
    )


def derive_history(conn, p):
    """Fill omitted behavioral features from prior SQL records for the same sender_id."""
    sender = p["sender_id"]
    if sender is not None:
        prior_count, avg_amt = conn.execute(
            "select count(*), avg(amount) from scores where sender_id = ? and ts <= ?",
            (sender, p["ts"]),
        ).fetchone()
        if p["typical_amount"] is None:
            p["typical_amount"] = float(avg_amt) if prior_count > 0 else p["amount"]
        for flag, col in HISTORY_COLUMNS.items():
            if p[flag] is None:
                val = p[col]
                if val is not None and prior_count > 0:
                    seen = conn.execute(
                        f"select 1 from scores where sender_id = ? and {col} = ? and ts <= ? limit 1",
                        (sender, val, p["ts"]),
                    ).fetchone()
                    p[flag] = seen is None
                else:
                    p[flag] = False
        if p["txns_last_hour"] is None:
            cutoff = (dt.datetime.fromisoformat(p["ts"]) - dt.timedelta(hours=1)).isoformat(timespec="seconds")
            p["txns_last_hour"] = conn.execute(
                "select count(*) from scores where sender_id = ? and ts >= ? and ts <= ?",
                (sender, cutoff, p["ts"]),
            ).fetchone()[0]
    else:
        if p["typical_amount"] is None:
            p["typical_amount"] = p["amount"]
        for flag in HISTORY_COLUMNS:
            if p[flag] is None:
                p[flag] = False
        if p["txns_last_hour"] is None:
            p["txns_last_hour"] = 0
    return p


@app.get("/")
def home():
    if not session.get("account_id"):
        return redirect("/login")
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/login")
def login_page():
    if session.get("account_id"):
        return redirect("/")
    return send_from_directory(STATIC_DIR, "login.html")


def _parse_credentials(j):
    if not isinstance(j, dict):
        raise ValueError("account_id and password are required")
    account_id = _opt_str(j.get("account_id"))
    password = j.get("password")
    if not account_id or len(account_id) < 3:
        raise ValueError("account_id must be at least 3 characters")
    if not isinstance(password, str) or len(password) < 4:
        raise ValueError("password must be at least 4 characters")
    return account_id, password


@app.post("/api/login")
def api_login():
    """Authenticate an account ID and password against the SQLite users table."""
    try:
        account_id, password = _parse_credentials(request.get_json(silent=True))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    with db() as c:
        user = c.execute(
            "select account_id, password_hash, role from users where account_id = ?",
            (account_id,),
        ).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        return jsonify(error="Invalid account ID or password"), 401
    session["account_id"] = user["account_id"]
    session["role"] = user["role"]
    return jsonify(account_id=user["account_id"], role=user["role"])


@app.post("/api/register")
def api_register():
    """Create a new account in SQLite and sign the user in."""
    try:
        account_id, password = _parse_credentials(request.get_json(silent=True))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    now = dt.datetime.now().isoformat(timespec="seconds")
    try:
        with db() as c:
            c.execute(
                "insert into users(account_id, password_hash, role, created_at) values(?,?,?,?)",
                (account_id, generate_password_hash(password), "analyst", now),
            )
    except sqlite3.IntegrityError:
        return jsonify(error="Account ID already exists"), 409
    session["account_id"] = account_id
    session["role"] = "analyst"
    return jsonify(account_id=account_id, role="analyst"), 201


@app.post("/api/logout")
def api_logout():
    session.clear()
    return jsonify(ok=True)


@app.get("/api/me")
@login_required
def api_me():
    return jsonify(account_id=session["account_id"], role=session.get("role", "analyst"))


@app.post("/api/score")
@login_required
def score():
    try:
        p = clean(request.get_json(silent=True))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    with db() as c:
        p = derive_history(c, p)
        try:
            r = predict.score(p)
        except RuntimeError as e:
            return jsonify(error=str(e)), 503
        cur = c.execute(
            """insert into scores(
                ts, amount, txn_type, hour, prob, risk, flagged, reasons,
                sender_id, receiver_id, device_id, city, typical_amount,
                is_new_payee, is_new_device, is_new_city, txns_last_hour
            ) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                p["ts"], p["amount"], p["txn_type"], p["hour"], r["probability"], r["risk"],
                int(r["flagged"]), json.dumps(r["reasons"]), p["sender_id"], p["receiver_id"],
                p["device_id"], p["city"], p["typical_amount"], int(p["is_new_payee"]),
                int(p["is_new_device"]), int(p["is_new_city"]), p["txns_last_hour"],
            ),
        )
    return jsonify(id=cur.lastrowid, **r)


@app.post("/api/feedback")
@login_required
def feedback():
    """Record confirmed fraud/legit label for a scored transaction."""
    j = request.get_json(silent=True)
    if not isinstance(j, dict) or not _is_int(j.get("id")):
        return jsonify(error="id must be an integer"), 400
    raw_fraud = j.get("is_fraud")
    if isinstance(raw_fraud, bool):
        is_fraud = int(raw_fraud)
    elif _is_int(raw_fraud) and raw_fraud in (0, 1):
        is_fraud = raw_fraud
    else:
        return jsonify(error="is_fraud must be a boolean or 0/1"), 400
    note = _opt_str(j.get("note"))
    fb_ts = dt.datetime.now().isoformat(timespec="seconds")
    with db() as c:
        cur = c.execute(
            "update scores set is_fraud = ?, feedback_note = ?, feedback_ts = ? where id = ?",
            (is_fraud, note, fb_ts, j["id"]),
        )
        if cur.rowcount == 0:
            return jsonify(error="transaction not found"), 404
    return jsonify(id=j["id"], is_fraud=bool(is_fraud), feedback_note=note, feedback_ts=fb_ts)


@app.get("/api/transactions")
@login_required
def transactions():
    q = "select * from scores " + ("where flagged=1 " if request.args.get("flagged") == "1" else "") + "order by id desc limit ?"
    try:
        limit = max(1, min(int(request.args.get("limit", 25)), 200))
    except ValueError:
        limit = 25
    with db() as c:
        rows = c.execute(q, (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["flagged"] = bool(d["flagged"])
        d["reasons"] = json.loads(d["reasons"])
        for col in HISTORY_COLUMNS:
            if d.get(col) is not None:
                d[col] = bool(d[col])
        if d.get("is_fraud") is not None:
            d["is_fraud"] = bool(d["is_fraud"])
        out.append(d)
    return jsonify(out)


@app.get("/api/export")
@login_required
def export_csv():
    """Export logged transactions as CSV matching the training schema."""
    labeled_only = request.args.get("labeled") == "1"
    where = "where is_fraud is not null " if labeled_only else ""
    with db() as c:
        rows = c.execute(
            f"select ts, sender_id, receiver_id, amount, txn_type, device_id, city, is_fraud "
            f"from scores {where}order by ts asc, id asc"
        ).fetchall()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp", "sender_id", "receiver_id", "amount", "txn_type", "device_id", "city", "is_fraud"])
    for r in rows:
        w.writerow([
            r["ts"], r["sender_id"] or "", r["receiver_id"] or "", r["amount"],
            r["txn_type"], r["device_id"] or "", r["city"] or "",
            "" if r["is_fraud"] is None else r["is_fraud"],
        ])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=transactions_export.csv"})


@app.get("/api/stats")
@login_required
def stats():
    with db() as c:
        t, f, a, labeled, confirmed = c.execute(
            "select count(*), coalesce(sum(flagged),0), coalesce(avg(prob),0), "
            "count(is_fraud), coalesce(sum(case when is_fraud=1 then 1 else 0 end),0) from scores"
        ).fetchone()
        lv = {r[0]: r[1] for r in c.execute("select risk, count(*) from scores group by risk")}
    return jsonify(
        total=t, flagged=f, flag_rate=round(f / t, 4) if t else 0, avg_probability=round(a, 4),
        labeled=labeled, confirmed_fraud=confirmed,
        levels={k: lv.get(k, 0) for k in ("low", "medium", "high")},
    )


@app.get("/api/health")
def health():
    b = predict.bundle()
    return jsonify(
        status="ok" if b else "no_model",
        model=b["name"] if b else None,
        threshold=b["threshold"] if b else None,
        authenticated=bool(session.get("account_id")),
    )


init()
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
