import csv, io, os, sqlite3, tempfile, unittest
import app as flask_app


class AppSqlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_db = flask_app.DB
        flask_app.DB = os.path.join(self.tmp.name, "test.db")
        flask_app.init()
        self.client = flask_app.app.test_client()
        self.client.post("/api/login", json={"account_id": "admin", "password": "admin123"})

    def tearDown(self):
        flask_app.DB = self.orig_db
        self.tmp.cleanup()

    def test_auth_required_and_login_flow(self):
        anon = flask_app.app.test_client()
        self.assertEqual(anon.post("/api/score", json={"amount": 500}).status_code, 401)
        self.assertEqual(anon.get("/").status_code, 302)
        self.assertEqual(anon.post("/api/login", json={"account_id": "admin", "password": "wrong"}).status_code, 401)
        self.assertEqual(anon.post("/api/login", json={"account_id": "admin", "password": "admin123"}).status_code, 200)
        self.assertEqual(anon.get("/api/me").get_json()["account_id"], "admin")
        anon.post("/api/logout")
        self.assertEqual(anon.get("/api/me").status_code, 401)

    def test_register_creates_account_and_rejects_duplicate(self):
        c = flask_app.app.test_client()
        self.assertEqual(c.post("/api/register", json={"account_id": "riya", "password": "secret1"}).status_code, 201)
        self.assertEqual(flask_app.app.test_client().post(
            "/api/register", json={"account_id": "riya", "password": "other12"}).status_code, 409)

    def test_migrates_legacy_schema_without_losing_rows(self):
        legacy_db = os.path.join(self.tmp.name, "legacy.db")
        with sqlite3.connect(legacy_db) as c:
            c.execute("create table scores(id integer primary key autoincrement, ts text, amount real,"
                      "txn_type text, hour int, prob real, risk text, flagged int, reasons text)")
            c.execute("insert into scores(ts,amount,txn_type,hour,prob,risk,flagged,reasons) "
                      "values('2026-01-01T10:00:00', 500, 'p2p', 10, 0.05, 'low', 0, '[]')")
        flask_app.DB = legacy_db
        flask_app.init()
        with flask_app.db() as c:
            cols = {r["name"] for r in c.execute("pragma table_info(scores)")}
            self.assertIn("sender_id", cols)
            self.assertIn("is_fraud", cols)
            self.assertEqual(c.execute("select count(*) from scores").fetchone()[0], 1)

    def test_sql_history_derivation_and_feedback_export(self):
        # 1st payment for u1: baseline establishes typical_amount=500 and known payee/device/city
        r1 = self.client.post("/api/score", json={
            "timestamp": "2026-01-01T10:00:00",
            "sender_id": "u1",
            "receiver_id": "m1",
            "device_id": "d1",
            "city": "Pune",
            "amount": 500,
            "txn_type": "merchant",
        })
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertFalse(d1["flagged"])

        # 2nd payment 15 mins later: huge amount, new payee/device/city -> derived from SQL history
        r2 = self.client.post("/api/score", json={
            "timestamp": "2026-01-01T10:15:00",
            "sender_id": "u1",
            "receiver_id": "scammer_9",
            "device_id": "d_unknown",
            "city": "Delhi",
            "amount": 20000,
            "txn_type": "collect_request",
        })
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        self.assertGreater(d2["probability"], d1["probability"])
        self.assertTrue(d2["flagged"])

        # 3rd payment 2 hours later repeating original payee/device/city -> not new, 0 in last hour
        r3 = self.client.post("/api/score", json={
            "timestamp": "2026-01-01T12:30:00",
            "sender_id": "u1",
            "receiver_id": "m1",
            "device_id": "d1",
            "city": "Pune",
            "amount": 600,
            "txn_type": "merchant",
        })
        self.assertEqual(r3.status_code, 200)

        txns = self.client.get("/api/transactions?limit=10").get_json()
        by_id = {t["id"]: t for t in txns}
        self.assertEqual(by_id[d1["id"]]["typical_amount"], 500.0)
        self.assertFalse(by_id[d1["id"]]["is_new_payee"])
        self.assertEqual(by_id[d2["id"]]["typical_amount"], 500.0)
        self.assertTrue(by_id[d2["id"]]["is_new_payee"])
        self.assertTrue(by_id[d2["id"]]["is_new_device"])
        self.assertTrue(by_id[d2["id"]]["is_new_city"])
        self.assertEqual(by_id[d2["id"]]["txns_last_hour"], 1)
        self.assertFalse(by_id[r3.get_json()["id"]]["is_new_payee"])
        self.assertEqual(by_id[r3.get_json()["id"]]["txns_last_hour"], 0)

        # Label payment #2 as fraud and verify stats + CSV export
        fb = self.client.post("/api/feedback", json={"id": d2["id"], "is_fraud": True, "note": "User reported scam"})
        self.assertEqual(fb.status_code, 200)
        self.assertTrue(fb.get_json()["is_fraud"])

        st = self.client.get("/api/stats").get_json()
        self.assertEqual(st["total"], 3)
        self.assertEqual(st["labeled"], 1)
        self.assertEqual(st["confirmed_fraud"], 1)

        exp = self.client.get("/api/export?labeled=1")
        self.assertEqual(exp.status_code, 200)
        rows = list(csv.DictReader(io.StringIO(exp.get_data(as_text=True))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sender_id"], "u1")
        self.assertEqual(rows[0]["receiver_id"], "scammer_9")
        self.assertEqual(rows[0]["is_fraud"], "1")

    def test_manual_payload_without_sender_and_feedback_validation(self):
        r = self.client.post("/api/score", json={"amount": 500, "typical_amount": 600, "hour": 12, "txn_type": "merchant"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.post("/api/feedback", json={"id": 9999, "is_fraud": False}).status_code, 404)
        self.assertEqual(self.client.post("/api/feedback", json={"id": 1, "is_fraud": "yes"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
