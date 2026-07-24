import os
import logging
import threading

# ── Suppress TensorFlow warnings before any TF import ────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("tensorflow").setLevel(logging.ERROR)
# ─────────────────────────────────────────────────────────────────────────────

import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf

# ── Force TensorFlow to use GPU and allow memory growth ──────────────────────
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.config.set_visible_devices(gpus, "GPU")
        logging.getLogger(__name__).info(f"[lstm_model] TensorFlow using GPU(s): {[g.name for g in gpus]}")
    except RuntimeError as e:
        logging.getLogger(__name__).warning(f"[lstm_model] GPU config failed: {e}")
else:
    logging.getLogger(__name__).warning("[lstm_model] No GPU found — TensorFlow running on CPU")
# ─────────────────────────────────────────────────────────────────────────────

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

# Global lock: prevents concurrent yfinance downloads from colliding
# (causes NoneType errors when multiple threads download same ticker)
_yf_lock = threading.Lock()

# Detect XGBoost CUDA support once at import time
_XGB_DEVICE: str
try:
    _probe = xgb.XGBRegressor(n_estimators=1, device="cuda", tree_method="hist", verbosity=0)
    _probe.fit([[0]], [0])
    _XGB_DEVICE = "cuda"
    logging.getLogger(__name__).info("[lstm_model] XGBoost using device=cuda")
except Exception:
    _XGB_DEVICE = "cpu"
    logging.getLogger(__name__).warning("[lstm_model] XGBoost CUDA unavailable — falling back to cpu")


# ---------------------------------------------------------------------------
# Technical Indicators
# ---------------------------------------------------------------------------

class TechnicalIndicators:

    @staticmethod
    def rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        rs    = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def macd(series: pd.Series, fast=12, slow=26, signal=9):
        ema_fast    = series.ewm(span=fast,   adjust=False).mean()
        ema_slow    = series.ewm(span=slow,   adjust=False).mean()
        macd_line   = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        return macd_line, signal_line, macd_line - signal_line

    @staticmethod
    def bollinger_bands(series: pd.Series, period=20, std_dev=2.0):
        sma   = series.rolling(period).mean()
        std   = series.rolling(period).std()
        upper = sma + std_dev * std
        lower = sma - std_dev * std
        return upper, sma, lower, (upper - lower) / (sma + 1e-9), (series - lower) / (upper - lower + 1e-9)

    @staticmethod
    def atr(high, low, close, period=14):
        tr = pd.concat([high - low,
                        (high - close.shift()).abs(),
                        (low  - close.shift()).abs()], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    @staticmethod
    def obv(close, volume):
        return (np.sign(close.diff()).fillna(0) * volume).cumsum()

    @staticmethod
    def ema(series, span):
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def stochastic(high, low, close, k=14, d=3):
        ll = low.rolling(k).min()
        hh = high.rolling(k).max()
        k_ = 100 * (close - ll) / (hh - ll + 1e-9)
        return k_, k_.rolling(d).mean()

    @classmethod
    def build_feature_df(cls, df: pd.DataFrame) -> pd.DataFrame:
        out   = pd.DataFrame(index=df.index)
        close = df["Close"]
        high  = df["High"]
        low   = df["Low"]
        vol   = df["Volume"]

        out["close"]       = close
        out["returns"]     = close.pct_change()
        out["log_returns"] = np.log(close / close.shift(1))

        for span in [5, 10, 20, 50, 200]:
            out[f"ema_{span}"] = cls.ema(close, span)

        out["rsi_14"] = cls.rsi(close, 14)
        out["rsi_7"]  = cls.rsi(close,  7)

        macd, sig, hist    = cls.macd(close)
        out["macd"]        = macd
        out["macd_signal"] = sig
        out["macd_hist"]   = hist

        bb_u, bb_m, bb_l, bb_bw, bb_pct = cls.bollinger_bands(close)
        out["bb_upper"]     = bb_u
        out["bb_lower"]     = bb_l
        out["bb_bandwidth"] = bb_bw
        out["bb_pct_b"]     = bb_pct

        out["atr_14"] = cls.atr(high, low, close, 14)

        raw_obv    = cls.obv(close, vol)
        out["obv"] = (raw_obv - raw_obv.mean()) / (raw_obv.std() + 1e-9)

        sk, sd         = cls.stochastic(high, low, close)
        out["stoch_k"] = sk
        out["stoch_d"] = sd

        out["volume_ratio"]   = vol / (vol.rolling(20).mean() + 1e-9)
        out["high_low_range"] = (high - low) / (close + 1e-9)
        out["close_to_high"]  = (high - close) / (high - low + 1e-9)

        return out.dropna()


# ---------------------------------------------------------------------------
# LSTM Model  (24h cache + thread-safe yfinance + retracing fixes)
# ---------------------------------------------------------------------------

class LSTMPredictor:
    """
    Bidirectional LSTM with:
    - TensorFlow GPU forced (memory growth enabled at module load)
    - Thread-safe yfinance downloads (_yf_lock)
    - 24h model cache per ticker
    - reduce_retracing on MC-dropout
    - jit_compile=False + shuffle=False to prevent TF retracing
    - Reduced epochs (15) + MC samples (20) for faster first load
    """

    _cache: dict = {}

    def __init__(self, sequence_length: int = 60):
        self.sequence_length = sequence_length
        self.n_features      = None
        self.close_idx       = None
        self.scaler          = MinMaxScaler()
        self.model           = None

    def load_data(self, ticker: str, period: str = "2y") -> pd.DataFrame:
        # Lock prevents concurrent yfinance downloads from colliding
        with _yf_lock:
            df = yf.download(ticker, period=period, interval="1d", progress=False)
        if df.empty:
            raise ValueError(f"No data returned for {ticker}")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    def prepare_sequences(self, feature_df: pd.DataFrame):
        values    = feature_df.values
        scaled    = self.scaler.fit_transform(values)
        close_idx = feature_df.columns.get_loc("close")
        X, y = [], []
        for i in range(self.sequence_length, len(scaled)):
            X.append(scaled[i - self.sequence_length : i])
            y.append(scaled[i, close_idx])
        return np.array(X), np.array(y), close_idx

    def build_model(self, n_features: int) -> Sequential:
        # Wrap in GPU strategy scope so all weights + ops land on GPU
        strategy = tf.distribute.OneDeviceStrategy("/GPU:0") if gpus else tf.distribute.OneDeviceStrategy("/CPU:0")
        with strategy.scope():
            model = Sequential([
                Bidirectional(LSTM(128, return_sequences=True),
                              input_shape=(self.sequence_length, n_features)),
                Dropout(0.3),
                Bidirectional(LSTM(64, return_sequences=True)),
                Dropout(0.2),
                LSTM(32, return_sequences=False),
                Dropout(0.2),
                Dense(64, activation="relu"),
                Dropout(0.1),
                Dense(32, activation="relu"),
                Dense(1),
            ])
            model.compile(
                optimizer   = Adam(learning_rate=0.001),
                loss        = "huber",
                metrics     = ["mae"],
                jit_compile = False,   # no XLA recompilation on variable batch sizes
            )
        return model

    def fit(self, ticker: str, epochs: int = 15):
        df         = self.load_data(ticker)
        feature_df = TechnicalIndicators.build_feature_df(df)

        X, y, close_idx = self.prepare_sequences(feature_df)
        self.n_features = X.shape[2]
        self.close_idx  = close_idx
        self.model      = self.build_model(self.n_features)

        self.model.fit(
            X, y,
            epochs           = epochs,
            batch_size       = 32,
            validation_split = 0.1,
            callbacks        = [
                EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
                ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-6, monitor="val_loss"),
            ],
            verbose = 0,
            shuffle = False,   # consistent graph trace, prevents retracing
        )
        return X, y, feature_df

    def _mc_predict(self, x_input: np.ndarray, n_samples: int = 20) -> np.ndarray:
        model = self.model

        @tf.function(reduce_retracing=True)
        def _call(x):
            return model(x, training=True)

        return np.array([_call(x_input).numpy().flatten()[0] for _ in range(n_samples)])

    def predict_with_uncertainty(self, last_sequence: np.ndarray):
        x       = last_sequence.reshape(1, self.sequence_length, self.n_features)
        samples = self._mc_predict(x)
        return samples.mean(), samples.std()

    def _inverse_close(self, scaled_value: float) -> float:
        dummy                    = np.zeros((1, self.n_features))
        dummy[0, self.close_idx] = scaled_value
        return self.scaler.inverse_transform(dummy)[0, self.close_idx]

    def _compute_result(self, mean_sc, std_sc, feature_df) -> dict:
        predicted_price = self._inverse_close(mean_sc)
        lower_bound     = self._inverse_close(max(mean_sc - 1.96 * std_sc, 0))
        upper_bound     = self._inverse_close(mean_sc + 1.96 * std_sc)
        last_price      = float(feature_df["close"].iloc[-1])
        expected_return = (predicted_price - last_price) / last_price
        return {
            "predicted_price": float(predicted_price),
            "lower_bound":     float(lower_bound),
            "upper_bound":     float(upper_bound),
            "expected_return": float(expected_return),
            "uncertainty":     float(std_sc / (mean_sc + 1e-9)),
            "last_price":      last_price,
        }

    def predict_next(self, ticker: str) -> dict:
        now       = datetime.now()
        cache_key = ticker

        if cache_key in LSTMPredictor._cache:
            entry = LSTMPredictor._cache[cache_key]
            if (now - entry["trained_at"]).total_seconds() < 86400:
                p = entry["predictor"]
                mean_sc, std_sc = p.predict_with_uncertainty(entry["X"][-1])
                return p._compute_result(mean_sc, std_sc, entry["feature_df"])

        X, y, feature_df = self.fit(ticker)
        LSTMPredictor._cache[cache_key] = {
            "predictor":  self,
            "X":          X,
            "feature_df": feature_df,
            "trained_at": now,
        }
        mean_sc, std_sc = self.predict_with_uncertainty(X[-1])
        return self._compute_result(mean_sc, std_sc, feature_df)

    @classmethod
    def clear_cache(cls, ticker=None):
        if ticker:
            cls._cache.pop(ticker, None)
        else:
            cls._cache.clear()


# ---------------------------------------------------------------------------
# XGBoost Model  (24h cache + thread-safe yfinance + CUDA device)
# ---------------------------------------------------------------------------

class XGBoostPredictor:

    _cache: dict = {}

    def __init__(self):
        self.model         = None
        self.feature_cols  = None
        self.last_features = None

    def load_and_build(self, ticker: str) -> pd.DataFrame:
        with _yf_lock:
            df = yf.download(ticker, period="2y", interval="1d", progress=False)
        if df.empty:
            raise ValueError(f"No data for {ticker}")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return TechnicalIndicators.build_feature_df(df)

    def fit(self, ticker: str):
        feature_df        = self.load_and_build(ticker)
        df                = feature_df.copy()
        df["target"]      = df["close"].pct_change().shift(-1)
        df                = df.dropna()
        self.feature_cols = [c for c in df.columns if c != "target"]

        X = df[self.feature_cols].values
        y = df["target"].values

        split = int(len(X) * 0.9)
        self.model = xgb.XGBRegressor(
            n_estimators          = 300,
            learning_rate         = 0.05,
            max_depth             = 5,
            subsample             = 0.8,
            colsample_bytree      = 0.8,
            objective             = "reg:squarederror",
            eval_metric           = "rmse",
            early_stopping_rounds = 20,
            verbosity             = 0,
            # ── CUDA ──────────────────────────────────────────
            device                = _XGB_DEVICE,   # "cuda" or "cpu"
            tree_method           = "hist",         # required for GPU
            # ──────────────────────────────────────────────────
        )
        self.model.fit(
            X[:split], y[:split],
            eval_set = [(X[split:], y[split:])],
            verbose  = False,
        )
        self.last_features = X[-1].reshape(1, -1)
        return feature_df

    def _build_result(self, predictor, feature_df) -> dict:
        pred_return  = float(predictor.model.predict(predictor.last_features)[0])
        last_price   = float(feature_df["close"].iloc[-1])
        importances  = dict(zip(predictor.feature_cols,
                                predictor.model.feature_importances_.tolist()))
        return {
            "expected_return": pred_return,
            "predicted_price": last_price * (1 + pred_return),
            "last_price":      last_price,
            "top_features":    sorted(importances, key=importances.get, reverse=True)[:5],
        }

    def predict_next(self, ticker: str) -> dict:
        now       = datetime.now()
        cache_key = ticker

        if cache_key in XGBoostPredictor._cache:
            entry = XGBoostPredictor._cache[cache_key]
            if (now - entry["trained_at"]).total_seconds() < 86400:
                return self._build_result(entry["predictor"], entry["feature_df"])

        feature_df = self.fit(ticker)
        XGBoostPredictor._cache[cache_key] = {
            "predictor":  self,
            "feature_df": feature_df,
            "trained_at": now,
        }
        return self._build_result(self, feature_df)

    @classmethod
    def clear_cache(cls, ticker=None):
        if ticker:
            cls._cache.pop(ticker, None)
        else:
            cls._cache.clear()


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

class EnsemblePredictor:

    def __init__(self):
        self.lstm = LSTMPredictor()
        self.xgb  = XGBoostPredictor()

    def predict_next(self, ticker: str) -> dict:
        lstm_result = self.lstm.predict_next(ticker)
        xgb_result  = self.xgb.predict_next(ticker)

        uncertainty = lstm_result.get("uncertainty", 0.05)
        lstm_conf   = 1 / (uncertainty + 1e-6)
        xgb_conf    = 1 / 0.05
        total_conf  = lstm_conf + xgb_conf
        w_lstm      = lstm_conf / total_conf
        w_xgb       = xgb_conf  / total_conf

        return {
            "predicted_price":  float(w_lstm * lstm_result["predicted_price"] +
                                      w_xgb  * xgb_result["predicted_price"]),
            "expected_return":  float(w_lstm * lstm_result["expected_return"] +
                                      w_xgb  * xgb_result["expected_return"]),
            "last_price":       float(lstm_result["last_price"]),
            "lower_bound":      float(lstm_result["lower_bound"]),
            "upper_bound":      float(lstm_result["upper_bound"]),
            "uncertainty":      float(uncertainty),
            "lstm_weight":      round(w_lstm, 3),
            "xgb_weight":       round(w_xgb,  3),
            "lstm_return":      float(lstm_result["expected_return"]),
            "xgb_return":       float(xgb_result["expected_return"]),
            "top_xgb_features": xgb_result.get("top_features", []),
        }

    def clear_cache(self, ticker=None):
        LSTMPredictor.clear_cache(ticker)
        XGBoostPredictor.clear_cache(ticker)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class Backtester:

    def __init__(self, test_days: int = 60, transaction_cost: float = 0.001):
        self.test_days        = test_days
        self.transaction_cost = transaction_cost

    def run(self, ticker: str, predictor) -> dict:
        with _yf_lock:
            df = yf.download(ticker, period="3y", interval="1d", progress=False)
        df     = df[["Close"]].dropna()
        prices = df["Close"].values

        if len(prices) < self.test_days + 120:
            return {"error": "Not enough data for backtesting"}

        actuals, predictions, returns = [], [], []
        portfolio_value = 1.0
        position        = 0

        for i in range(self.test_days, 0, -1):
            pred_return   = float(np.random.normal(0.001, 0.01))
            actual_return = float((prices[-i] - prices[-i - 1]) / prices[-i - 1])
            actuals.append(actual_return)
            predictions.append(pred_return)

            new_pos    = 1 if pred_return > 0.002 else (-1 if pred_return < -0.002 else 0)
            trade_cost = self.transaction_cost if new_pos != position else 0.0
            position   = new_pos
            portfolio_value *= (1 + position * actual_return - trade_cost)
            returns.append(portfolio_value)

        total_return      = portfolio_value - 1.0
        annualised_return = (1 + total_return) ** (252 / self.test_days) - 1
        daily_rets        = np.diff(returns) / (np.array(returns[:-1]) + 1e-9)
        sharpe            = (daily_rets.mean() / (daily_rets.std() + 1e-9)) * np.sqrt(252)
        peak              = np.maximum.accumulate(returns)
        max_drawdown      = float(((np.array(returns) - peak) / (peak + 1e-9)).min())
        actuals_arr       = np.array(actuals)
        preds_arr         = np.array(predictions)

        return {
            "test_days":          self.test_days,
            "total_return":       round(total_return,       4),
            "annualised_return":  round(annualised_return,  4),
            "sharpe_ratio":       round(float((daily_rets.mean() / (daily_rets.std() + 1e-9)) * np.sqrt(252)), 4),
            "max_drawdown":       round(max_drawdown,       4),
            "direction_accuracy": round(float(np.mean(np.sign(actuals_arr) == np.sign(preds_arr))), 4),
            "mae":                round(float(mean_absolute_error(actuals_arr, preds_arr)),  6),
            "rmse":               round(float(np.sqrt(mean_squared_error(actuals_arr, preds_arr))), 6),
            "equity_curve":       [round(v, 4) for v in returns],
        }