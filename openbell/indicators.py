"""Technical indicators and the swing-setup detector, computed from daily bars.

WHAT: `ema` (exponential moving average), `atr` (Average True Range) and
      `build_daily_context`, which turns a symbol's daily history into a
      `models.DailyContext`: yesterday's prices, volatility, trend, recent returns and,
      if present, the swing strategy's buy trigger.
      `ema_series`, `sma_series` and `vwap_series` return a value for every bar instead
      of only the latest one; the dashboard's price charts (charts.py) draw them as lines.
HOW:  Pure arithmetic over lists of completed bars; no I/O, no clock, no state.
      The last bar in the list is treated as "yesterday" (the previous session).
WHY:  The same function must give the same answer live, in a historical replay, in the
      simulation and in the scanner. Making it pure (same input -> same output) is what
      guarantees that, and makes it trivial to unit-test.
      Callers are responsible for passing only bars *before* the session being traded
      (see `replay.contexts_for`); otherwise the indicators would "see the future".
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from .models import Bar, DailyContext
from .config import SwingCfg


def ema(values: Sequence[float], period: int) -> float:
    """Exponential moving average of `values`, returning only the latest value.

    How it works: an EMA is an average that weights recent values more heavily.
      1. Seed it with a simple average of the first `period` values.
      2. For every later value: ema = value * k + previous_ema * (1 - k),
         where k = 2 / (period + 1). For period 20, k is about 0.095, so each new day
         contributes about 9.5% and the past fades out geometrically.
    Why EMA (not a simple average): it reacts faster to a change in trend, while still
    smoothing day-to-day noise."""
    if len(values) < period:
        raise ValueError("not enough values for EMA")
    k = 2.0 / (period + 1)
    e = sum(values[:period]) / period
    for v in values[period:]:
        e = v * k + e * (1 - k)
    return e


def ema_series(values: Sequence[float], period: int) -> list:
    """The same EMA as `ema`, but one value per input value (None while warming up).

    Identical seeding and smoothing, so `ema_series(v, p)[-1] == ema(v, p)`: the line a
    chart draws ends exactly where the strategy's EMA is. The first `period - 1` entries
    are None because the seed (a simple average of `period` values) is not known yet."""
    out: list = [None] * len(values)
    if len(values) < period:
        return out
    k = 2.0 / (period + 1)
    e = sum(values[:period]) / period
    out[period - 1] = e
    for i in range(period, len(values)):
        e = values[i] * k + e * (1 - k)
        out[i] = e
    return out


def sma_series(values: Sequence[float], period: int) -> list:
    """Simple moving average per value (None while warming up). Used for the average
    volume line under the candles: a bar well above it is unusually active.
    Keeps a running sum (add the newest value, subtract the one leaving the window)
    instead of re-adding `period` values at every step."""
    out: list = [None] * len(values)
    run = 0.0
    for i, v in enumerate(values):
        run += v
        if i >= period:
            run -= values[i - period]
        if i >= period - 1:
            out[i] = run / period
    return out


def vwap_series(bars: Sequence[Bar], key: Callable[[Bar], object]) -> list:
    """Volume-weighted average price after each bar, restarting whenever `key(bar)`
    changes (pass the bar's session date, so every session starts a fresh VWAP).

    Same formula as the engine (`IntradayState.vwap`): running sum of typical price
    (h+l+c)/3 times volume, divided by running volume. None until volume has traded."""
    out: list = []
    current, pv, vol = object(), 0.0, 0.0    # object(): a key no bar can equal
    for b in bars:
        k = key(b)
        if k != current:                     # new session: reset the running sums
            current, pv, vol = k, 0.0, 0.0
        pv += (b.h + b.l + b.c) / 3 * b.v
        vol += b.v
        out.append(pv / vol if vol > 0 else None)
    return out


def atr(bars: Sequence[Bar], period: int) -> float:
    """Wilder ATR over completed bars.

    What it measures: how much the stock typically moves in a day, in dollars. Stops and
    targets are set in ATR units so they scale with each stock's volatility: a 2-ATR
    stop is "wide" for a calm utility and for a jumpy chip stock alike.

    How:
      * True Range of a day = the largest of
          high - low                     (the day's own range),
          |high - previous close|        (a gap up counts),
          |low  - previous close|        (a gap down counts).
        Plain high-low would miss overnight gaps.
      * Seed with the simple average of the first `period` true ranges, then apply
        Wilder's smoothing: atr = (atr * (period - 1) + tr) / period. This is an EMA with
        k = 1/period, the original definition by J. Welles Wilder."""
    if len(bars) < period + 1:          # each TR needs the previous bar, hence the +1
        raise ValueError("not enough bars for ATR")
    trs = []
    # zip(bars, bars[1:]) pairs each bar with the next one: (b0,b1), (b1,b2), ...
    for prev, cur in zip(bars, bars[1:]):
        trs.append(max(cur.h - cur.l, abs(cur.h - prev.c), abs(cur.l - prev.c)))
    a = sum(trs[:period]) / period
    for tr in trs[period:]:
        a = (a * (period - 1) + tr) / period
    return a


def rsi(values: Sequence[float], period: int) -> float:
    """Wilder RSI of the latest value: 100 - 100 / (1 + avg gain / avg loss).

    The average gain and loss start as simple averages over the first `period` changes,
    then are smoothed like the ATR: avg = (avg * (period - 1) + today) / period. RSI(2)
    reacts to two or three days, so a reading under 10 means a sharp short dip.
    No losses at all gives 100."""
    if len(values) < period + 1:
        raise ValueError("not enough values for RSI")
    ch = [b - a for a, b in zip(values, values[1:])]
    gain = sum(max(c, 0.0) for c in ch[:period]) / period
    loss = sum(max(-c, 0.0) for c in ch[:period]) / period
    for c in ch[period:]:
        gain = (gain * (period - 1) + max(c, 0.0)) / period
        loss = (loss * (period - 1) + max(-c, 0.0)) / period
    return 100.0 if loss == 0 else 100.0 - 100.0 / (1.0 + gain / loss)


def build_daily_context(symbol: str, bars: Sequence[Bar], cfg: SwingCfg) -> Optional[DailyContext]:
    """Facts from completed daily bars (last bar = previous session). None if too short."""
    # Enough history for the slowest indicator (EMA50), ATR (period + 1 bars) and the
    # 20-day return (21 closes), plus one spare. Too-short histories (new listings,
    # data gaps) are skipped rather than producing unreliable numbers.
    need = max(cfg.ema_slow, cfg.atr_period + 1, 21,
               cfg.breakout_days if cfg.entry == "breakout" else 0,
               cfg.trend_sma if cfg.entry == "meanrev" else 0) + 1
    if len(bars) < need:
        return None
    closes = [b.c for b in bars]
    last = bars[-1]                     # yesterday's bar
    a = atr(bars, cfg.atr_period)
    ef = ema(closes, cfg.ema_fast)
    es = ema(closes, cfg.ema_slow)
    hi = max(closes[-252:])             # highest close of roughly the last trading year
    ctx = DailyContext(
        symbol=symbol, prev_close=last.c, prev_high=last.h, prev_low=last.l,
        atr=a, ema_fast=ef, ema_slow=es,
        # closes[-6] is the close 5 sessions before yesterday, closes[-21] is 20 before.
        ret_5d=(closes[-1] / closes[-6] - 1) * 100,
        ret_20d=(closes[-1] / closes[-21] - 1) * 100,
        dist_from_high_pct=(1 - closes[-1] / hi) * 100,
    )
    # Trend-pullback setup: uptrend, yesterday dipped toward the fast EMA and
    # held above the slow EMA. Entry is a buy-stop above yesterday's high.
    #
    # The idea in plain words: in a stock that is trending up, buy a short-term dip, but
    # only once the price proves the dip is over by trading above yesterday's high.
    #   uptrend     - price above the 50-day EMA and the 20-day EMA above the 50-day:
    #                 both the price and the short-term average sit above the long one.
    #   pulled_back - yesterday's low came down to (or within 1 ATR above) the 20-day
    #                 EMA. A stock far above its EMA is "extended", not pulling back.
    #   held        - yesterday still closed above the 50-day EMA, so the dip did not
    #                 break the trend.
    uptrend = last.c > es and ef > es
    if cfg.entry == "meanrev":
        # RSI(2) mean reversion: a long-term uptrend (close above the trend_sma-day simple
        # average) with a sharp two- or three-day dip (RSI under rsi_entry). Buy at market
        # (trigger 0); the trade ends once a close is back above the exit_sma-day average.
        trend = sum(closes[-cfg.trend_sma:]) / cfg.trend_sma
        ctx.exit_sma = sum(closes[-cfg.exit_sma:]) / cfg.exit_sma
        r = rsi(closes, cfg.rsi_period)
        if last.c > trend and r < cfg.rsi_entry and a > 0:
            ctx.swing_trigger = 0.0
            ctx.swing_reason = (f"close {last.c:.2f} > SMA{cfg.trend_sma} {trend:.2f}, "
                                f"RSI({cfg.rsi_period}) {r:.1f} < {cfg.rsi_entry:g}; buy at market")
        return ctx
    if cfg.entry == "breakout":
        # Breakout setup: in an uptrend, yesterday closed within breakout_near_atr ATRs of
        # the highest high of the last breakout_days sessions; buy if today trades above
        # that high. Far below the high there is no setup, so the scanner does not fill
        # the swing list with triggers that cannot fire.
        top = max(b.h for b in bars[-cfg.breakout_days:])
        if uptrend and a > 0 and top - last.c <= cfg.breakout_near_atr * a:
            ctx.swing_trigger = round(top + 0.01, 2)
            ctx.swing_reason = (f"uptrend (close {last.c:.2f} > EMA{cfg.ema_slow} {es:.2f}), "
                                f"near the {cfg.breakout_days}-day high {top:.2f}; buy-stop {ctx.swing_trigger:.2f}")
        return ctx
    pulled_back = last.l <= ef + cfg.pullback_atr * a
    held = last.c > es
    if uptrend and pulled_back and held and a > 0:
        # One cent above yesterday's high: the engine buys only if today trades through it.
        ctx.swing_trigger = round(last.h + 0.01, 2)
        ctx.swing_reason = (f"uptrend (close {last.c:.2f} > EMA{cfg.ema_slow} {es:.2f}), "
                            f"pullback to EMA{cfg.ema_fast} {ef:.2f}; buy-stop {ctx.swing_trigger:.2f}")
    return ctx
