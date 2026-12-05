import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from digital_twin.simulation import SCENARIOS, apply_scenario, component_states, sensor_status
from models.pca_health_index import PCAHealthIndex
from preprocessing.cleaning import clean, detect_regime_break
from preprocessing.feature_engineering import build_features, chrono_split
from utils.metrics import classification_metrics, monotonicity, regression_metrics


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1min")
    df = pd.DataFrame({"Date": idx, "Torque": 75 + rng.normal(0, 2, n), "Vibration": 6 + rng.normal(0, .3, n),
                       "Temp_Solid": 68 + rng.normal(0, 1, n), "Temp_Liquid": 62 + rng.normal(0, 1, n)})
    return df


class TestCleaning(unittest.TestCase):
    def test_zero_liquid_invalid_and_small_gap_only(self):
        df = synthetic()
        df.loc[100:130, "Temp_Liquid"] = 0.0           # longue série de zéros -> invalides, non interpolée
        df.loc[200:203, "Torque"] = np.nan               # petite lacune (4) -> interpolée
        df.loc[400:430, "Vibration"] = np.nan            # longue lacune (31) -> conservée
        c, info = clean(df)
        self.assertTrue(c.loc[df.Date[100], "Temp_Liquid_zero"])
        self.assertTrue(np.isnan(c.loc[df.Date[100], "Temp_Liquid"]))
        self.assertFalse(np.isnan(c.loc[df.Date[201], "Torque"]))
        self.assertTrue(c.loc[df.Date[201], "Torque_imputed"])
        self.assertTrue(c.loc[df.Date[410], "Vibration"] != c.loc[df.Date[410], "Vibration"])

    def test_extremes_not_removed(self):
        df = synthetic(); df.loc[50, "Vibration"] = 19.5
        c, _ = clean(df)
        self.assertEqual(c.loc[df.Date[50], "Vibration"], 19.5)

    def test_regime_break(self):
        idx = pd.date_range("2023-01-01", periods=20 * 1440, freq="1min")
        v = pd.Series(0.3, index=idx); v[idx >= "2023-01-12"] = 7.8
        self.assertEqual(str(detect_regime_break(v).date()), "2023-01-12")


class TestFeatures(unittest.TestCase):
    def test_no_future_leakage(self):
        df = synthetic().set_index("Date")
        f1 = build_features(df)
        d2 = df.copy(); d2.iloc[2000:, :] = d2.iloc[2000:, :] * 5     # on modifie le futur
        f2 = build_features(d2)
        pd.testing.assert_frame_equal(f1.iloc[:2000], f2.iloc[:2000])

    def test_chrono_split_order(self):
        a, b, c = chrono_split(pd.RangeIndex(100))
        self.assertTrue(a[-1] < b[0] and b[-1] < c[0])


class TestHealthIndex(unittest.TestCase):
    def test_hi_high_on_reference_low_on_shift(self):
        df = synthetic().set_index("Date")
        m = PCAHealthIndex().fit(df)
        hi_ref = m.transform(df)["HI_raw"].median()
        shifted = df.copy(); shifted["Vibration"] += 6; shifted["Temp_Solid"] += 15
        self.assertGreater(hi_ref, 75)
        self.assertLess(m.transform(shifted)["HI_raw"].median(), hi_ref - 40)


class TestMetricsAndSim(unittest.TestCase):
    def test_metrics(self):
        r = regression_metrics([1, 2, 3], [1, 2, 4])
        self.assertAlmostEqual(r["MAE"], 1 / 3)
        self.assertIn("note", classification_metrics([0, 0, 0], [0, 1, 0]))   # pas de F1 sans positifs
        self.assertEqual(monotonicity([1, 2, 3, 4]), 1.0)

    def test_sim(self):
        self.assertEqual(sensor_status("Vibration", 12.5), "critical")
        self.assertEqual(sensor_status("Temp_Liquid", float("nan")), "unknown")
        base = {"Torque": 70, "Vibration": 6, "Temp_Solid": 65, "Temp_Liquid": 60}
        v = apply_scenario(base, "Augmentation des vibrations", 1.0)
        self.assertEqual(v["Vibration"], 10.0)
        self.assertEqual(component_states(v)["Carter"], "watch")
        self.assertEqual(len(SCENARIOS), 5)


if __name__ == "__main__":
    unittest.main()
