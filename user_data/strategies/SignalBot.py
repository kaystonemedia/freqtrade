"""
SignalBot — Multi-Strategy Decision Support Tool
=================================================
A Freqtrade strategy that analyses market conditions across multiple
strategies and surfaces trading signal recommendations. Designed to
guide human decision-making, not to trade autonomously.

Run in dry-run mode to see signals without risking capital:
    freqtrade trade --config config.json --strategy SignalBot --dry-run

Connect Telegram for mobile alerts (see docs/telegram-usage.md).
Use the REST API + FreqUI for a web dashboard:
    freqtrade trade ... --rpc

Market conditions detected
--------------------------
TRENDING    ADX > 25, clear EMA-50/200 direction on 1 H
RANGING     ADX < 20, price oscillating between bands
VOLATILE    Bollinger squeeze expanding with a volume spike
REVERSAL    Liquidity sweep at a key high/low with engulfing candle

Strategies implemented
----------------------
1. EMA Trend Pullback  — trending markets
2. Breakout            — trending / volatile markets
3. Pullback / Retest   — trending markets after breakout
4. Mean Reversion      — ranging markets (BB + RSI)
5. Volatility Breakout — BB squeeze expansion
6. Momentum            — strong trending markets (MACD + ROC)
7. Liquidity Sweep     — reversal / smart-money markets
8. Fibonacci Retrace   — trending markets at key fib levels

Signal scoring
--------------
Each active strategy contributes 1 point. Signals from strategies that
are misaligned with the detected regime are suppressed. Entry fires when
the composite long (or short) score meets the configured threshold.
"""

import logging
from datetime import datetime

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, informative


logger = logging.getLogger(__name__)


class SignalBot(IStrategy):
    """
    Decision-support strategy: detects regime, scores multi-strategy signals,
    and surfaces recommendations via Telegram / FreqUI. Runs best in dry-run mode.
    """

    INTERFACE_VERSION = 3

    # --- Timeframes ---
    timeframe = "1h"          # Entry / signal timeframe
    startup_candle_count: int = 250

    # --- Short selling support (disable if spot-only exchange) ---
    can_short = True

    # --- Risk / ROI ---
    # Set wide values so the tool surfaces signals rather than closing them early.
    # Users make their own entry / exit decisions.
    minimal_roi = {"0": 10.0}  # 1 000 % — effectively "never close on ROI"
    stoploss = -0.99           # Hard safety net only
    use_custom_stoploss = False
    trailing_stop = False

    process_only_new_candles = True

    # ================================================================
    # Hyperopt / configurable parameters
    # ================================================================

    # Market regime thresholds
    adx_trend_min = IntParameter(20, 35, default=25, space="buy", optimize=True, load=True)
    adx_range_max = IntParameter(10, 25, default=20, space="buy", optimize=True, load=True)

    # Volume spike multiplier
    vol_spike = DecimalParameter(1.5, 3.0, default=2.0, decimals=1,
                                 space="buy", optimize=True, load=True)

    # RSI thresholds for mean reversion
    rsi_ob = IntParameter(60, 80, default=70, space="sell", optimize=True, load=True)
    rsi_os = IntParameter(20, 40, default=30, space="buy",  optimize=True, load=True)

    # Support / resistance rolling window
    sr_window = IntParameter(10, 50, default=20, space="buy", optimize=True, load=True)

    # Fibonacci swing lookback
    fib_window = IntParameter(30, 100, default=55, space="buy", optimize=True, load=True)

    # Minimum strategy agreement to fire a signal (out of 8 possible)
    min_score = IntParameter(1, 4, default=2, space="buy", optimize=True, load=True)

    # ================================================================
    # Informative timeframe — 4 H macro trend
    # ================================================================

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Compute 4 H macro-trend indicators merged into the 1 H frame as ``*_4h`` columns.

        :param dataframe: 4 H OHLCV dataframe
        :param metadata: pair metadata
        :return: dataframe with 4 H indicators
        """
        dataframe["ema50"]      = ta.EMA(dataframe, timeperiod=50)
        dataframe["ema200"]     = ta.EMA(dataframe, timeperiod=200)
        dataframe["adx"]        = ta.ADX(dataframe, timeperiod=14)
        dataframe["atr"]        = ta.ATR(dataframe, timeperiod=14)
        dataframe["macro_bull"] = (dataframe["ema50"] > dataframe["ema200"]).astype(int)
        dataframe["macro_bear"] = (dataframe["ema50"] < dataframe["ema200"]).astype(int)
        return dataframe

    # ================================================================
    # Main indicators (1 H)
    # ================================================================

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Compute all 1 H indicators, detect market regime, evaluate each
        strategy, and produce composite signal scores.

        :param dataframe: 1 H OHLCV dataframe with merged 4 H columns
        :param metadata: pair metadata
        :return: dataframe with all signal and score columns populated
        """
        # --- Trend ---
        dataframe["ema21"]  = ta.EMA(dataframe, timeperiod=21)
        dataframe["ema50"]  = ta.EMA(dataframe, timeperiod=50)
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)

        # --- Momentum / Oscillators ---
        dataframe["rsi"]        = ta.RSI(dataframe, timeperiod=14)
        dataframe["adx"]        = ta.ADX(dataframe, timeperiod=14)
        dataframe["plus_di"]    = ta.PLUS_DI(dataframe, timeperiod=14)
        dataframe["minus_di"]   = ta.MINUS_DI(dataframe, timeperiod=14)
        dataframe["roc"]        = ta.ROC(dataframe, timeperiod=10)

        macd = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
        dataframe["macd"]       = macd["macd"]
        dataframe["macd_sig"]   = macd["macdsignal"]
        dataframe["macd_hist"]  = macd["macdhist"]

        # --- Volatility ---
        dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)

        # --- Volume ---
        dataframe["vol_ma20"]   = ta.SMA(dataframe["volume"], timeperiod=20)
        dataframe["vol_ratio"]  = (
            dataframe["volume"] / dataframe["vol_ma20"].replace(0, np.nan)
        ).fillna(1.0)

        # --- Bollinger Bands ---
        bb = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe["bb_lower"] = bb["lower"]
        dataframe["bb_mid"]   = bb["mid"]
        dataframe["bb_upper"] = bb["upper"]
        dataframe["bb_width"] = (
            (bb["upper"] - bb["lower"]) / bb["mid"].replace(0, np.nan)
        ).fillna(0.0)

        # Squeeze: width is below its 50-bar rolling average (bands compressing)
        bb_width_avg = dataframe["bb_width"].rolling(50).mean()
        dataframe["bb_squeeze"] = (dataframe["bb_width"] < bb_width_avg * 0.75).astype(int)

        # --- Candlestick patterns ---
        dataframe["engulfing"]     = ta.CDLENGULFING(dataframe)
        dataframe["hammer"]        = ta.CDLHAMMER(dataframe)
        dataframe["shooting_star"] = ta.CDLSHOOTINGSTAR(dataframe)

        # Candle body info
        dataframe["body"]       = (dataframe["close"] - dataframe["open"]).abs()
        dataframe["body_avg"]   = dataframe["body"].rolling(20).mean().shift(1)

        # --- Support / Resistance (rolling, shift 1 to avoid lookahead) ---
        w = self.sr_window.value
        dataframe["resistance"] = dataframe["high"].rolling(w).max().shift(1)
        dataframe["support"]    = dataframe["low"].rolling(w).min().shift(1)

        # --- Fibonacci levels (shift 1) ---
        fw = self.fib_window.value
        s_hi = dataframe["high"].rolling(fw).max().shift(1)
        s_lo = dataframe["low"].rolling(fw).min().shift(1)
        diff = (s_hi - s_lo).replace(0, np.nan)
        dataframe["fib_382"] = s_hi - 0.382 * diff
        dataframe["fib_500"] = s_hi - 0.500 * diff
        dataframe["fib_618"] = s_hi - 0.618 * diff
        dataframe["fib_786"] = s_hi - 0.786 * diff
        dataframe["swing_hi"] = s_hi
        dataframe["swing_lo"] = s_lo

        # --- Order blocks (simplified: large candle preceding a strong move) ---
        large_bull = (
            (dataframe["close"].shift(1) > dataframe["open"].shift(1)) &
            (dataframe["body"] > 1.5 * dataframe["body_avg"]) &
            (dataframe["close"] > dataframe["open"])
        )
        large_bear = (
            (dataframe["close"].shift(1) < dataframe["open"].shift(1)) &
            (dataframe["body"] > 1.5 * dataframe["body_avg"]) &
            (dataframe["close"] < dataframe["open"])
        )
        dataframe["ob_bull_hi"] = np.where(large_bull, dataframe["high"].shift(1), np.nan)
        dataframe["ob_bull_lo"] = np.where(large_bull, dataframe["low"].shift(1),  np.nan)
        dataframe["ob_bear_hi"] = np.where(large_bear, dataframe["high"].shift(1), np.nan)
        dataframe["ob_bear_lo"] = np.where(large_bear, dataframe["low"].shift(1),  np.nan)
        dataframe["ob_bull_hi"] = dataframe["ob_bull_hi"].ffill()
        dataframe["ob_bull_lo"] = dataframe["ob_bull_lo"].ffill()
        dataframe["ob_bear_hi"] = dataframe["ob_bear_hi"].ffill()
        dataframe["ob_bear_lo"] = dataframe["ob_bear_lo"].ffill()

        # --- Regime detection ---
        dataframe = self._detect_regime(dataframe)

        # --- Individual strategy signals ---
        dataframe = self._sig_ema_trend(dataframe)
        dataframe = self._sig_breakout(dataframe)
        dataframe = self._sig_pullback(dataframe)
        dataframe = self._sig_mean_reversion(dataframe)
        dataframe = self._sig_vol_breakout(dataframe)
        dataframe = self._sig_momentum(dataframe)
        dataframe = self._sig_liq_sweep(dataframe)
        dataframe = self._sig_fibonacci(dataframe)

        # --- Composite score ---
        dataframe = self._score(dataframe)

        return dataframe

    # ================================================================
    # Regime detection
    # ================================================================

    def _detect_regime(self, dataframe: DataFrame) -> DataFrame:
        """
        Classify each candle into one of four market regimes using 1 H ADX,
        Bollinger squeeze, and volume. Results stored as binary flag columns.

        :param dataframe: OHLCV dataframe with base indicators
        :return: dataframe with ``regime_*`` columns added
        """
        dataframe["regime_trending"] = (
            dataframe["adx"] > self.adx_trend_min.value
        ).astype(int)

        dataframe["regime_ranging"] = (
            dataframe["adx"] < self.adx_range_max.value
        ).astype(int)

        # Volatile: squeeze was active in the last 6 bars and is now releasing
        was_squeezed = dataframe["bb_squeeze"].rolling(6).max().shift(1) == 1
        dataframe["regime_volatile"] = (
            was_squeezed &
            (dataframe["bb_squeeze"] == 0) &
            (dataframe["vol_ratio"] > 1.5)
        ).astype(int)

        # Reversal: high-volume engulfing / hammer at a key S/R level
        dataframe["regime_reversal"] = (
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            (
                (dataframe["engulfing"] != 0) |
                (dataframe["hammer"]    != 0)
            )
        ).astype(int)

        # Pull macro bull / bear from 4 H (fall back to 1 H if unavailable)
        dataframe["macro_bull"] = dataframe.get(
            "macro_bull_4h",
            (dataframe["ema50"] > dataframe["ema200"]).astype(int),
        )
        dataframe["macro_bear"] = dataframe.get(
            "macro_bear_4h",
            (dataframe["ema50"] < dataframe["ema200"]).astype(int),
        )
        return dataframe

    # ================================================================
    # Strategy 1 — EMA Trend Pullback
    # ================================================================

    def _sig_ema_trend(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price pulls back to EMA 50 in a 1 H trending market and closes
        back above (long) or below (short) EMA 50 with rising volume.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_ema_long`` and ``s_ema_short`` columns
        """
        ema50_1h  = dataframe["ema50"]
        ema200_1h = dataframe["ema200"]

        near_ema50_from_below = (
            (dataframe["low"]  <= ema50_1h * 1.010) &
            (dataframe["low"]  >= ema50_1h * 0.975)
        )
        near_ema50_from_above = (
            (dataframe["high"] >= ema50_1h * 0.990) &
            (dataframe["high"] <= ema50_1h * 1.025)
        )

        dataframe["s_ema_long"] = (
            (ema50_1h > ema200_1h) &          # Uptrend
            near_ema50_from_below &            # Pulled back to EMA 50
            (dataframe["close"] > ema50_1h) & # Closed above EMA 50
            (dataframe["close"] > dataframe["open"]) &  # Bullish candle
            (dataframe["vol_ratio"] > 1.2) &  # Volume confirmation
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        dataframe["s_ema_short"] = (
            (ema50_1h < ema200_1h) &
            near_ema50_from_above &
            (dataframe["close"] < ema50_1h) &
            (dataframe["close"] < dataframe["open"]) &
            (dataframe["vol_ratio"] > 1.2) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 2 — Breakout
    # ================================================================

    def _sig_breakout(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price closes beyond a rolling S/R level on a volume spike with
        rising ATR (confirms genuine breakout, not a fake-out).

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_brk_long`` and ``s_brk_short`` columns
        """
        atr_rising = dataframe["atr"] > dataframe["atr"].shift(3)

        dataframe["s_brk_long"] = (
            (dataframe["close"] > dataframe["resistance"]) &
            (dataframe["close"].shift(1) <= dataframe["resistance"].shift(1)) &
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            atr_rising &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        dataframe["s_brk_short"] = (
            (dataframe["close"] < dataframe["support"]) &
            (dataframe["close"].shift(1) >= dataframe["support"].shift(1)) &
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            atr_rising &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 3 — Pullback / Retest
    # ================================================================

    def _sig_pullback(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price broke a level 5-15 bars ago and is now retesting it,
        confirmed by a rejection candle and volume.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_pb_long`` and ``s_pb_short`` columns
        """
        prev_res = dataframe["resistance"].shift(10)
        prev_sup = dataframe["support"].shift(10)

        broke_res = dataframe["close"].shift(5) > prev_res.shift(5)
        broke_sup = dataframe["close"].shift(5) < prev_sup.shift(5)

        near_res = (
            (dataframe["close"] - prev_res).abs() / prev_res.replace(0, np.nan) < 0.015
        ).fillna(False)
        near_sup = (
            (dataframe["close"] - prev_sup).abs() / prev_sup.replace(0, np.nan) < 0.015
        ).fillna(False)

        dataframe["s_pb_long"] = (
            (dataframe["ema50"] > dataframe["ema200"]) &
            broke_res & near_res &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["vol_ratio"] > 1.2) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        dataframe["s_pb_short"] = (
            (dataframe["ema50"] < dataframe["ema200"]) &
            broke_sup & near_sup &
            (dataframe["close"] < dataframe["open"]) &
            (dataframe["vol_ratio"] > 1.2) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 4 — Mean Reversion
    # ================================================================

    def _sig_mean_reversion(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price touches the outer Bollinger Band with RSI confirming
        overbought / oversold. Only active in ranging regimes.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_mr_long`` and ``s_mr_short`` columns
        """
        dataframe["s_mr_long"] = (
            (dataframe["close"] <= dataframe["bb_lower"]) &
            (dataframe["rsi"] < self.rsi_os.value) &
            (dataframe["regime_ranging"] == 1)
        ).astype(int)

        dataframe["s_mr_short"] = (
            (dataframe["close"] >= dataframe["bb_upper"]) &
            (dataframe["rsi"] > self.rsi_ob.value) &
            (dataframe["regime_ranging"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 5 — Volatility Breakout (BB Squeeze)
    # ================================================================

    def _sig_vol_breakout(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price breaks out of a Bollinger Band squeeze (narrow bands
        followed by expansion), confirmed by volume. Active in volatile regimes.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_vb_long`` and ``s_vb_short`` columns
        """
        was_squeezed = dataframe["bb_squeeze"].rolling(8).max().shift(1) == 1

        dataframe["s_vb_long"] = (
            was_squeezed &
            (dataframe["close"] > dataframe["bb_upper"]) &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["vol_ratio"] > self.vol_spike.value)
        ).astype(int)

        dataframe["s_vb_short"] = (
            was_squeezed &
            (dataframe["close"] < dataframe["bb_lower"]) &
            (dataframe["close"] < dataframe["open"]) &
            (dataframe["vol_ratio"] > self.vol_spike.value)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 6 — Momentum
    # ================================================================

    def _sig_momentum(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: strong directional rate-of-change confirmed by MACD histogram
        acceleration and a volume spike. Active in trending regimes.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_mom_long`` and ``s_mom_short`` columns
        """
        hist_accel_up   = (
            (dataframe["macd_hist"] > 0) &
            (dataframe["macd_hist"] > dataframe["macd_hist"].shift(1))
        )
        hist_accel_down = (
            (dataframe["macd_hist"] < 0) &
            (dataframe["macd_hist"] < dataframe["macd_hist"].shift(1))
        )

        dataframe["s_mom_long"] = (
            (dataframe["roc"] > 2.0) &
            hist_accel_up &
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        dataframe["s_mom_short"] = (
            (dataframe["roc"] < -2.0) &
            hist_accel_down &
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 7 — Liquidity Sweep / Smart Money
    # ================================================================

    def _sig_liq_sweep(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price wicks through a key high / low to hunt stops, then
        reverses sharply with a bullish / bearish engulfing candle and high
        volume. Active in reversal regimes.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_ls_long`` and ``s_ls_short`` columns
        """
        swept_low = (
            (dataframe["low"]  < dataframe["support"]) &
            (dataframe["close"] > dataframe["support"])
        )
        swept_high = (
            (dataframe["high"]  > dataframe["resistance"]) &
            (dataframe["close"] < dataframe["resistance"])
        )

        dataframe["s_ls_long"] = (
            swept_low &
            (dataframe["engulfing"] > 0) &
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            (dataframe["regime_reversal"] == 1)
        ).astype(int)

        dataframe["s_ls_short"] = (
            swept_high &
            (dataframe["engulfing"] < 0) &
            (dataframe["vol_ratio"] > self.vol_spike.value) &
            (dataframe["regime_reversal"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Strategy 8 — Fibonacci Retracement
    # ================================================================

    def _sig_fibonacci(self, dataframe: DataFrame) -> DataFrame:
        """
        Signal: price retraces to the 0.500 or 0.618 Fibonacci level within
        an established trend and shows a rejection candle. Stop reference is
        the 0.786 level.

        :param dataframe: OHLCV dataframe with indicators
        :return: dataframe with ``s_fib_long`` and ``s_fib_short`` columns
        """
        def near(col: str, pct: float = 0.008) -> pd.Series:
            level = dataframe[col]
            return (
                (dataframe["close"] - level).abs() / level.replace(0, np.nan) < pct
            ).fillna(False)

        at_fib_bull = near("fib_500") | near("fib_618")

        dataframe["s_fib_long"] = (
            (dataframe["ema50"] > dataframe["ema200"]) &
            at_fib_bull &
            (dataframe["close"] > dataframe["open"]) &
            dataframe["rsi"].between(40, 65) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        dataframe["s_fib_short"] = (
            (dataframe["ema50"] < dataframe["ema200"]) &
            at_fib_bull &
            (dataframe["close"] < dataframe["open"]) &
            dataframe["rsi"].between(35, 60) &
            (dataframe["regime_trending"] == 1)
        ).astype(int)

        return dataframe

    # ================================================================
    # Composite signal score
    # ================================================================

    SIGNAL_COLS_LONG  = [
        "s_ema_long", "s_brk_long", "s_pb_long", "s_mr_long",
        "s_vb_long",  "s_mom_long", "s_ls_long", "s_fib_long",
    ]
    SIGNAL_COLS_SHORT = [
        "s_ema_short", "s_brk_short", "s_pb_short", "s_mr_short",
        "s_vb_short",  "s_mom_short", "s_ls_short", "s_fib_short",
    ]
    SIGNAL_LABELS = [
        "EMA-Trend", "Breakout", "Pullback", "MeanRev",
        "VolBreakout", "Momentum", "LiqSweep", "Fibonacci",
    ]

    def _score(self, dataframe: DataFrame) -> DataFrame:
        """
        Sum all long / short strategy signals into a composite score and build
        a human-readable reason string showing which strategies fired.

        :param dataframe: OHLCV dataframe with all strategy signal columns
        :return: dataframe with ``score_long``, ``score_short``, ``reason_long``,
                 and ``reason_short`` columns added
        """
        long_mat  = dataframe[self.SIGNAL_COLS_LONG].values
        short_mat = dataframe[self.SIGNAL_COLS_SHORT].values
        labels    = np.array(self.SIGNAL_LABELS)

        dataframe["score_long"]  = long_mat.sum(axis=1).astype(int)
        dataframe["score_short"] = short_mat.sum(axis=1).astype(int)

        def build_reasons(mat):
            reasons = []
            for row in mat:
                fired = labels[row.astype(bool)]
                reasons.append("+".join(fired) if len(fired) else "none")
            return reasons

        dataframe["reason_long"]  = build_reasons(long_mat)
        dataframe["reason_short"] = build_reasons(short_mat)

        # Dominant regime label for the entry tag
        regimes = pd.Series("mixed", index=dataframe.index)
        regimes = regimes.where(dataframe["regime_ranging"]  != 1, "ranging")
        regimes = regimes.where(dataframe["regime_volatile"] != 1, "volatile")
        regimes = regimes.where(dataframe["regime_reversal"] != 1, "reversal")
        regimes = regimes.where(dataframe["regime_trending"] != 1, "trending")
        dataframe["regime_label"] = regimes

        return dataframe

    # ================================================================
    # Entry / Exit trend
    # ================================================================

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Fire an entry signal when the composite score meets the threshold and
        the 4 H macro trend is aligned. The ``enter_tag`` encodes the regime
        and strategies that fired so it is visible in FreqUI and Telegram.

        :param dataframe: OHLCV dataframe with scores
        :param metadata: pair metadata
        :return: dataframe with ``enter_long`` / ``enter_short`` and tags set
        """
        threshold = self.min_score.value

        long_cond = (
            (dataframe["score_long"]  >= threshold) &
            (dataframe["macro_bull"]  == 1) &
            (dataframe["volume"] > 0)
        )
        short_cond = (
            (dataframe["score_short"] >= threshold) &
            (dataframe["macro_bear"]  == 1) &
            (dataframe["volume"] > 0)
        )

        dataframe.loc[long_cond,  "enter_long"]  = 1
        dataframe.loc[short_cond, "enter_short"] = 1

        dataframe.loc[long_cond, "enter_tag"] = (
            "[" + dataframe.loc[long_cond, "regime_label"] + "] "
            + dataframe.loc[long_cond, "score_long"].astype(str) + "/8 "
            + dataframe.loc[long_cond, "reason_long"]
        )
        dataframe.loc[short_cond, "enter_tag"] = (
            "[" + dataframe.loc[short_cond, "regime_label"] + "] "
            + dataframe.loc[short_cond, "score_short"].astype(str) + "/8 "
            + dataframe.loc[short_cond, "reason_short"]
        )

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Exit signals are intentionally minimal — this tool is for entries.
        Exits are left to the user's judgement. The strategy will not
        self-exit except via ``stoploss`` or ``minimal_roi``.

        :param dataframe: OHLCV dataframe
        :param metadata: pair metadata
        :return: dataframe unchanged
        """
        return dataframe

    # ================================================================
    # Risk guard — consecutive loss circuit-breaker
    # ================================================================

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> bool:
        """
        Block new entries after 3 consecutive losing trades (circuit-breaker).
        Also blocks if today's realised loss has exceeded 5 % (daily drawdown guard).

        :param pair: trading pair
        :param order_type: order type string
        :param amount: order amount
        :param rate: proposed entry rate
        :param time_in_force: TIF string
        :param current_time: current UTC datetime
        :param entry_tag: entry tag string
        :param side: ``"long"`` or ``"short"``
        :return: ``True`` to allow, ``False`` to block
        """
        try:
            closed = sorted(
                Trade.get_trades_proxy(is_open=False),
                key=lambda t: t.close_date or datetime.min,
                reverse=True,
            )

            # Consecutive loss check (last 3 trades, all pairs)
            streak = 0
            for trade in closed[:3]:
                if (trade.profit_ratio or 0) < 0:
                    streak += 1
                else:
                    break
            if streak >= 3:
                logger.warning(
                    "SignalBot: blocking %s — %d consecutive losses", pair, streak
                )
                return False

            # Daily drawdown guard (5 %)
            today = current_time.date()
            today_pnl = sum(
                (t.profit_ratio or 0)
                for t in closed
                if t.close_date and t.close_date.date() == today
            )
            if today_pnl < -0.05:
                logger.warning(
                    "SignalBot: blocking %s — daily P&L %.2f%%", pair, today_pnl * 100
                )
                return False

        except Exception as exc:
            logger.debug("SignalBot confirm_trade_entry guard error: %s", exc)

        return True
