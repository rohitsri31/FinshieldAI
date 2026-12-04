import unittest, pandas as pd
from src.features import build
from src import predict

class T(unittest.TestCase):
    def test_no_leakage_first_payment_has_no_history_flags(self):
        df = pd.DataFrame(dict(timestamp=pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:10"]), sender_id=[1, 1],
                               receiver_id=[5, 6], amount=[100., 100.], txn_type=["p2p"] * 2, device_id=[1, 1],
                               city=["Pune"] * 2, is_fraud=[0, 0]))
        X, _, _ = build(df)
        self.assertEqual(X.new_payee.iloc[0], 0); self.assertEqual(X.new_payee.iloc[1], 1)
        self.assertEqual(X.txns_last_hour.tolist(), [0, 1])

    def test_risky_scores_above_safe(self):
        if predict.bundle() is None: self.skipTest("train first")
        base = dict(amount=500, typical_amount=600, hour=12, txn_type="merchant", is_new_payee=False,
                    is_new_device=False, is_new_city=False, txns_last_hour=0)
        bad = dict(base, amount=24000, hour=3, txn_type="p2p", is_new_payee=True, is_new_device=True, is_new_city=True, txns_last_hour=3)
        self.assertGreater(predict.score(bad)["probability"], predict.score(base)["probability"])
        self.assertTrue(predict.score(bad)["flagged"]); self.assertFalse(predict.score(base)["flagged"])

if __name__ == "__main__":
    unittest.main()
