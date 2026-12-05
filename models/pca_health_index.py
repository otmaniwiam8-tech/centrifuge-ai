"""Health Index par PCA : T² de Hotelling + Q-residual (SPE), D = a*T² + b*Q, HI = 100*(1-D_norm)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from utils.config import MODELS_DIR, SENSORS


class PCAHealthIndex:
    def __init__(self, var_target=0.90, alpha=0.5, beta=0.5, smooth_window=60, cols=None):
        self.var_target, self.alpha, self.beta, self.smooth_window = var_target, alpha, beta, smooth_window
        self.cols = list(cols or SENSORS)

    def fit(self, X_ref: pd.DataFrame):
        """Ajustement sur la période de référence uniquement (bornes de calibration incluses)."""
        X = X_ref[self.cols].values
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        full = PCA().fit(Z)
        self.explained_variance_ratio_ = full.explained_variance_ratio_
        self.k = int(max(2, np.searchsorted(np.cumsum(full.explained_variance_ratio_), self.var_target) + 1))
        self.pca = PCA(n_components=self.k).fit(Z)
        t2, q = self._t2q(Z)
        self.t2_ref, self.q_ref = float(np.quantile(t2, 0.99)), float(np.quantile(q, 0.99))
        d = self._d(t2, q)
        self.d_max = float(np.quantile(d, 0.999))
        return self

    def _t2q(self, Z):
        T = self.pca.transform(Z)
        t2 = (T ** 2 / self.pca.explained_variance_).sum(axis=1)
        q = ((Z - self.pca.inverse_transform(T)) ** 2).sum(axis=1)
        return t2, q

    def _d(self, t2, q):
        return self.alpha * t2 / self.t2_ref + self.beta * q / self.q_ref

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self.scaler.transform(X[self.cols].values)
        t2, q = self._t2q(Z)
        d = self._d(t2, q)
        hi = 100 * (1 - np.clip(d / self.d_max, 0, 1))
        return pd.DataFrame({"T2": t2, "Q": q, "D": d, "HI_raw": hi}, index=X.index)

    def smooth(self, s: pd.Series) -> pd.Series:
        """Lissage causal (fenêtre arrière) sur l'index temporel."""
        return s.rolling(self.smooth_window, min_periods=max(5, self.smooth_window // 6)).mean()

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Contribution par variable à T² (exacte) et à Q (résidu²)."""
        Z = self.scaler.transform(X[self.cols].values)
        P = self.pca.components_.T
        M = P @ np.diag(1 / self.pca.explained_variance_) @ P.T
        c_t2 = Z * (Z @ M)
        c_q = (Z - self.pca.inverse_transform(self.pca.transform(Z))) ** 2
        return pd.DataFrame(0.5 * c_t2 / self.t2_ref + 0.5 * c_q / self.q_ref, index=X.index, columns=self.cols)

    def individual_indicators(self, X: pd.DataFrame, z_max=4.0) -> pd.DataFrame:
        """Indicateurs d'écart par capteur vs référence (0-100). N'est PAS une santé mécanique indépendante."""
        Z = np.abs(self.scaler.transform(X[self.cols].values))
        return pd.DataFrame(100 * (1 - np.clip(Z / z_max, 0, 1)), index=X.index, columns=[f"SI_{c}" for c in self.cols])

    def save(self, path=None):
        joblib.dump(self, path or MODELS_DIR / "pca_health_index.joblib")

    @staticmethod
    def load(path=None):
        return joblib.load(path or MODELS_DIR / "pca_health_index.joblib")
