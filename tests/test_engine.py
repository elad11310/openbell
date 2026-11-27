"""Unit tests for the core: calendar, indicators, engine strategies, risk limits,
restart recovery, timestamp parsing and a whole-system simulation.

WHAT: Each test builds a tiny, hand-made situation (a few bars or ticks with round
      numbers), feeds it to the real code and checks the exact outcome: whether a
      position opened, its size, stop and target, how it closed and what was logged.
HOW:  `make()` creates a fresh Config + Journal (in pytest's temporary folder) + Engine
      with slippage switched off, so prices in the assertions are exact. The helpers
      `ctx()`, `bar()` and `feed_opening_range()` build DailyContexts and minute bars
      for one fixed session (Tue 2026-11-10, open 14:30 UTC).
WHY:  The engine is the part that would lose money if it were wrong. Because it is a
      pure event processor (no clock, no network), every rule can be tested exactly and
      quickly, with no keys and no market data. Read these tests alongside engine.py:
      each one is a worked example of a rule.
"""
from datetime import datetime, timedelta, timezone

import pytest

from openbell import scanner
from openbell.agent import parse_plan
from openbell.alpaca import parse_ts
from openbell.config import Config
from openbell.engine import Engine
from openbell.indicators import atr, ema, rsi, build_daily_context
from openbell.journal import Journal
from openbell.market_calendar import MarketCalendar
from openbell.models import Bar, Tick, Session, DailyContext, DayPlan, SymbolPlan
from openbell.replay import run_simulation

UTC = timezone.utc
OPEN = datetime(2026, 11, 10, 14, 30, tzinfo=UTC)          # 09:30 New York (winter time)
SESS = Session(OPEN.date(), OPEN, OPEN + timedelta(hours=6, minutes=30))   # closes 21:00 UTC


def make(tmp_path, **risk):
    """Fresh engine with two symbols and zero slippage. Keyword args override risk
    settings, e.g. make(tmp_path, max_positions=1)."""
    cfg = Config(symbols=["AAA", "BBB"])
    for k, v in risk.items():
        setattr(cfg.risk, k, v)
    cfg.risk.slippage_bps = 0
    j = Journal(str(tmp_path / "t.db"))
    return cfg, j, Engine(cfg, j)


def ctx(sym="AAA", close=100.0, atr_=2.0, trigger=None):
    """A DailyContext: yesterday closed at `close`, ATR 2.0, EMAs below the price.
    Positional fields: prev_close, prev_high, prev_low, atr, ema_fast, ema_slow,
    ret_5d, ret_20d, dist_from_high_pct. `trigger` sets a swing buy-stop level."""
    return DailyContext(sym, close, close + 1, close - 1, atr_, close - 1, close - 5, 1, 3, 2,
                        swing_trigger=trigger, swing_reason="test")


def bar(i, o, h, l, c, v=1000, sym="AAA"):
    """The minute bar starting `i` minutes after the open."""
    return Bar(sym, OPEN + timedelta(minutes=i), o, h, l, c, v)


def feed_opening_range(e, sym="AAA"):
    """15 identical bars covering the opening range: range high 101, range low 99.5,
    volume 1000 each (so the average bar volume is 1000)."""
    for i in range(15):
        e.on_bar(bar(i, 100, 101, 99.5, 100.5, sym=sym))


# ---------------------------------------------------------------- calendar
def test_calendar_regular_holiday_halfday_weekend():
    cal = MarketCalendar()
    # Early morning UTC on a Tuesday -> that day's session, regular hours.
    s = cal.current_or_next(datetime(2026, 11, 10, 5, 17, tzinfo=UTC))
    assert (s.open, s.close, s.early_close) == (OPEN, SESS.close, False)
    assert cal.is_open(datetime(2026, 11, 10, 15, 0, tzinfo=UTC))
    assert not cal.is_open(SESS.close)               # the close itself is "closed"
    # Thanksgiving is closed; the Friday after is a 13:00 ET half day
    s = cal.current_or_next(datetime(2026, 11, 26, 15, 0, tzinfo=UTC))
    assert s.day.isoformat() == "2026-11-27" and s.early_close
    assert s.close == datetime(2026, 11, 27, 18, 0, tzinfo=UTC)   # 13:00 New York = 18:00 UTC
    # Saturday rolls to Monday
    assert cal.current_or_next(datetime(2026, 11, 14, 12, tzinfo=UTC)).day.isoformat() == "2026-11-16"
    # summer time: the open is 13:30 UTC
    assert cal.current_or_next(datetime(2026, 7, 1, 0, tzinfo=UTC)).open.hour == 13


# ---------------------------------------------------------------- indicators
def test_indicators():
    # With exactly `period` values the EMA is just their simple average: (1+2+3+4+5)/5.
    assert ema([1, 2, 3, 4, 5], 5) == 3
    # Every bar spans 9..11 and closes at 10, so every true range is 2 -> ATR 2.
    bars = [Bar("A", OPEN + timedelta(days=i), 10, 11, 9, 10, 1) for i in range(20)]
    assert atr(bars, 14) == pytest.approx(2.0)
    # 10 bars is far too short for EMA50 -> no context.
    assert build_daily_context("A", bars[:10], Config().swing) is None


def test_swing_setup_detected_only_in_uptrend():
    cfg = Config().swing
    # `up` rises $1 a day for 80 days; `down` falls $1 a day.
    up = [Bar("A", OPEN + timedelta(days=i), 100 + i, 101 + i, 99 + i, 100.5 + i, 1) for i in range(80)]
    down = [Bar("A", OPEN + timedelta(days=i), 200 - i, 201 - i, 199 - i, 199.5 - i, 1) for i in range(80)]
    # A steady rise leaves the price well above its 20-day EMA: extended, not a pullback.
    assert build_daily_context("A", up, cfg).swing_trigger is None        # extended, no pullback
    # Add a day that dips down to the EMA (low 172) but closes high: now it is a setup,
    # and the trigger is one cent above that day's high of 180.
    dip = up + [Bar("A", OPEN + timedelta(days=80), 179, 180, 172, 178, 1)]
    assert build_daily_context("A", dip, cfg).swing_trigger == pytest.approx(180.01)
    assert build_daily_context("A", down, cfg).swing_trigger is None


# ---------------------------------------------------------------- ORB
def test_orb_entry_sizing_target_and_stop(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx()}, DayPlan())
    feed_opening_range(e)
    # Breakout bar: closes 101.5 > range high 101, volume 2000 = 2x the average, above VWAP.
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000))
    p = e.positions["AAA"]
    # stop = max(range low 99.5, 101.5 - 0.5*ATR) = 100.5 -> risk 1.00/share, 0.5% of 100k = 500
    # 500 shares would be $50,750, over the 20% position cap ($20,000 / 101.5 = 197 shares).
    # target = 101.5 + 2R = 103.5
    assert (p.stop, p.target, p.qty) == (100.5, 103.5, 197)   # capped by 20% position limit
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=20), 103.6))
    assert "AAA" not in e.positions
    t = j.trades()[0]
    # A target fills exactly at the target price (limit order), so the result is exactly +2R.
    assert t["exit_reason"] == "target" and t["exit_px"] == 103.5 and t["r_multiple"] == 2.0
    assert e.cash == pytest.approx(100_000 + 197 * 2.0)


def test_orb_stop_fills_at_tick_through_stop(tmp_path):
    cfg, j, e = make(tmp_path, max_position_pct=100)    # lift the size cap: full 500 shares
    e.start_day(SESS, {"AAA": ctx()}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000))
    assert e.positions["AAA"].qty == 500
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=20), 100.2))   # gaps through 100.5
    t = j.trades()[0]
    # Filled at the tick (100.2), not at the stop (100.5): (100.2 - 101.5) / 1.0 = -1.3R.
    assert t["exit_reason"] == "stop" and t["exit_px"] == 100.2 and t["r_multiple"] == -1.3


def test_orb_trail_exit_moves_the_stop_behind_the_high(tmp_path):
    cfg, j, e = make(tmp_path, max_position_pct=100)
    cfg.intraday.exit = "trail"                      # breakeven at +1R, then 1R behind the high
    e.start_day(SESS, {"AAA": ctx()}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000))   # entry 101.5, stop 100.5, R = 1.00
    p = e.positions["AAA"]
    assert p.target is None and p.stop == 100.5
    e.on_bar(bar(16, 101.5, 102.4, 101.4, 102.3))   # high +0.9R: not yet
    assert p.stop == 100.5
    e.on_bar(bar(17, 102.3, 103.0, 102.2, 102.9))   # high 103.0 = +1.5R: stop 102.0
    assert p.stop == 102.0 and j.load_positions()["AAA"].stop == 102.0   # saved for a restart
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=18, seconds=5), 104.0))   # no 2R target any more
    assert "AAA" in e.positions
    e.on_bar(bar(18, 102.9, 104.2, 102.8, 104.0))   # stop 103.2
    e.on_bar(bar(19, 104.0, 104.1, 103.4, 103.5))   # lower high: the stop never moves down
    assert p.stop == 103.2
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=20, seconds=5), 103.1))
    t = j.trades()[0]
    assert t["exit_reason"] == "stop" and t["r_multiple"] == 1.6


def test_in_play_orb_buy_stop_above_a_bullish_five_minute_range(tmp_path):
    cfg, j, e = make(tmp_path, max_position_pct=100)
    ic = cfg.intraday
    ic.mode, ic.opening_range_minutes, ic.exit = "in_play", 5, "close"
    cfg.symbols = ["AAA", "BBB", "CCC"]
    plan = DayPlan(symbols={"CCC": SymbolPlan(allow_intraday=False, note="not in play")})
    e.start_day(SESS, {s: ctx(s) for s in cfg.symbols}, plan, cfg.symbols)
    for s in ("AAA", "CCC"):              # range 99.5-101, opened 100, closed 100.5: bullish
        for i in range(5):
            e.on_bar(bar(i, 100, 101, 99.5, 100.5, sym=s))
    for i in range(5):                    # BBB's range closed below its open: bearish
        e.on_bar(bar(i, 100.5, 101, 99.5, 100, sym="BBB"))
    t = lambda s, m, px: e.on_tick(Tick(s, OPEN + timedelta(minutes=m), px))
    t("AAA", 5, 100.8)                    # range over, but below the 101.01 trigger
    assert not e.positions
    t("AAA", 6, 101.4)                    # trades through it: fills at the trigger
    p = e.positions["AAA"]
    # stop 0.1 x ATR 2.0 = 0.20 below the entry; no VWAP or volume filter; no target
    assert (p.entry_px, p.stop, p.target) == (101.01, 100.81, None)
    t("BBB", 6, 101.4)
    t("CCC", 6, 101.4)                    # not in play: no entry and no SKIP
    assert set(e.positions) == {"AAA"}
    skips = [r["message"] for r in j.rows("SELECT message FROM events WHERE kind='SKIP'")]
    assert skips == ["ORB: opening range did not close above its open"]
    t("AAA", 7, 101.0)                    # 0.2 below is the stop, not reached: still held
    e.on_clock(SESS.close - timedelta(minutes=10))
    assert j.trades()[0]["exit_reason"] == "end-of-day flatten"


def test_in_play_orb_range_stop_sits_under_the_opening_range_low(tmp_path):
    cfg, j, e = make(tmp_path, max_position_pct=100)
    ic = cfg.intraday
    ic.mode, ic.opening_range_minutes, ic.exit, ic.in_play_stop = "in_play", 5, "close", "range"
    e.start_day(SESS, {"AAA": ctx("AAA")}, DayPlan(), ["AAA"])
    for i in range(5):
        e.on_bar(bar(i, 100, 101, 99.5, 100.5))
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=5), 100.8))
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=6), 101.4))
    assert (e.positions["AAA"].entry_px, e.positions["AAA"].stop) == (101.01, 99.49)


def test_stocks_in_play_ranks_opening_volume_against_its_own_past():
    hist = {"A": [100] * 14, "B": [100] * 14, "C": [100] * 14, "NEW": [0] * 12 + [50, 50]}
    today = {"A": 300, "B": 150, "C": 90, "NEW": 5000}
    # C is below its normal opening volume; NEW has only 2 sessions with trades.
    assert scanner.stocks_in_play(today, hist, top=5, min_rvol=1.0) == [("A", 3.0), ("B", 1.5)]
    assert scanner.stocks_in_play(today, hist, top=1, min_rvol=1.0) == [("A", 3.0)]


def test_swing_breakout_setup_needs_an_uptrend_near_the_high():
    cfg = Config().swing
    cfg.entry = "breakout"
    up = [Bar("A", OPEN + timedelta(days=i), 100 + i, 101 + i, 99 + i, 100.5 + i, 1) for i in range(80)]
    # Closed 0.5 below the 50-day high of 180 (ATR about 2): buy-stop one cent above it.
    c = build_daily_context("A", up, cfg)
    assert c.swing_trigger == pytest.approx(180.01) and "50-day high" in c.swing_reason
    # Still an uptrend, but 8 below the high: too far, no setup.
    off = up + [Bar("A", OPEN + timedelta(days=80), 175, 176, 171, 172, 1)]
    assert build_daily_context("A", off, cfg).swing_trigger is None
    down = [Bar("A", OPEN + timedelta(days=i), 200 - i, 201 - i, 199 - i, 199.5 - i, 1) for i in range(80)]
    assert build_daily_context("A", down, cfg).swing_trigger is None


def test_rsi_two_reads_a_sharp_dip_low_and_a_rally_high():
    assert rsi([1, 2, 3, 4], 2) == 100.0              # no losses at all
    # changes +1, +1 seed gain 1 / loss 0; then -2: gain 0.5, loss 1 -> 100 - 100/1.5
    assert rsi([10, 11, 12, 10], 2) == pytest.approx(100 - 100 / 1.5)


def test_swing_meanrev_setup_needs_a_dip_above_the_200_day_average():
    cfg = Config().swing
    cfg.entry = "meanrev"
    up = [Bar("A", OPEN + timedelta(days=i), 100 + i, 101 + i, 99 + i, 100 + i, 1) for i in range(220)]
    assert build_daily_context("A", up, cfg).swing_trigger is None          # RSI 100: no dip
    dip = up + [Bar("A", OPEN + timedelta(days=220 + i), 0, 0, 0, c, 1)
                for i, c in enumerate((316, 312))]                        # two down closes
    c = build_daily_context("A", [Bar(b.symbol, b.ts, b.c, b.c + 1, b.c - 1, b.c, 1) for b in dip], cfg)
    assert c.swing_trigger == 0.0 and "RSI(2)" in c.swing_reason
    assert c.exit_sma == pytest.approx(sum((317, 318, 319, 316, 312)) / 5)
    assert build_daily_context("A", up[:150], cfg) is None                 # too short for SMA200
    down = [Bar("A", OPEN + timedelta(days=i), 0, 0, 0, 400 - i, 1) for i in range(220)]
    down = [Bar(b.symbol, b.ts, b.c, b.c + 1, b.c - 1, b.c, 1) for b in down]
    assert build_daily_context("A", down, cfg).swing_trigger is None       # below its SMA200


def test_swing_meanrev_buys_at_market_and_sells_after_a_close_above_sma5(tmp_path):
    cfg, j, e = make(tmp_path)
    cfg.swing.entry, cfg.swing.max_hold_days = "meanrev", 10
    c = ctx(trigger=0.0)
    e.start_day(SESS, {"AAA": c}, DayPlan())
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=2), 95.0))      # opening wait still applies
    assert not e.positions
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=6), 95.0))      # far below "trigger": no chase rule
    p = e.positions["AAA"]
    assert (p.entry_px, p.stop, p.target) == (95.0, 91.0, None)    # 2 x ATR disaster stop
    e.on_clock(SESS.close)
    e.end_day()
    day = lambda k: Session(SESS.day + timedelta(days=k), OPEN + timedelta(days=k), SESS.close + timedelta(days=k))
    still = ctx(close=110.0)
    still.exit_sma, still.ema_slow = 111.0, 120.0                  # under SMA5; EMA exit ignored
    e.start_day(day(1), {"AAA": still}, DayPlan())
    assert e.positions["AAA"].stop == 91.0 and not e.positions["AAA"].exit_flag   # no trail
    e.end_day()
    done = ctx(close=112.0)
    done.exit_sma = 111.0
    e.start_day(day(2), {"AAA": done}, DayPlan())
    e.on_tick(Tick("AAA", day(2).open + timedelta(seconds=5), 112.5))
    assert not e.positions and j.trades()[0]["exit_reason"] == "close above SMA5"


# Two cases: (volume 1000 = only 1x average) -> rejected with a "volume" SKIP;
# (close 100.9, not above the range high 101) -> not a breakout at all, so no SKIP event.
@pytest.mark.parametrize("vol,close,why", [(1000, 101.5, "volume"), (2000, 100.9, None)])
def test_orb_filters(tmp_path, vol, close, why):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx()}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.0, 100.4, close, v=vol))
    assert not e.positions
    skips = [x for x in j.rows("SELECT * FROM events WHERE kind='SKIP'")]
    assert (len(skips) == 1 and why in skips[0]["message"]) if why else not skips


def test_one_orb_attempt_per_day_and_cutoff(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx()}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=100))       # rejected: light volume
    e.on_bar(bar(16, 101.5, 102.6, 101.4, 102.5, v=5000))      # no second attempt
    assert not e.positions
    feed_opening_range(e, "BBB")
    # Minute 340 ends at 341 minutes, past the cutoff 390 - 60 = 330.
    e.on_bar(bar(340, 100.5, 101.6, 100.4, 101.5, v=5000, sym="BBB"))   # inside last hour
    assert not e.positions


def test_end_of_day_flatten_keeps_swing(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx(), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000))        # AAA: ORB entry
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=10), 101.2))  # BBB: swing entry
    assert set(e.positions) == {"AAA", "BBB"}
    e.on_clock(SESS.close - timedelta(minutes=10))               # flatten time
    assert set(e.positions) == {"BBB"}                           # the swing position stays
    assert j.trades()[0]["exit_reason"] == "end-of-day flatten"


# ---------------------------------------------------------------- swing
def test_swing_trigger_wait_chase_and_trailing(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx(trigger=101.0), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=2), 101.2))     # too early
    assert not e.positions
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=6), 101.2))
    p = e.positions["AAA"]
    assert p.strategy == "SWING" and p.stop == 97.2 and p.target is None   # 2 x ATR
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=6), 103.0))     # > trigger + 0.5 ATR
    assert "BBB" not in e.positions
    e.on_clock(SESS.close)
    e.end_day()
    # next day: close 110 -> trail = 110 - 3*2 = 104; then a close under the slow EMA exits at the open
    d2 = Session(SESS.day + timedelta(days=1), OPEN + timedelta(days=1), SESS.close + timedelta(days=1))
    e.start_day(d2, {"AAA": ctx(close=110.0)}, DayPlan())
    assert e.positions["AAA"].stop == 104.0
    e.end_day()
    d3 = Session(SESS.day + timedelta(days=2), OPEN + timedelta(days=2), SESS.close + timedelta(days=2))
    weak = ctx(close=108.0)
    weak.ema_slow = 109.0                                          # closed below the 50-day EMA
    e.start_day(d3, {"AAA": weak}, DayPlan())                      # sets exit_flag pre-market
    e.on_tick(Tick("AAA", d3.open + timedelta(seconds=5), 107.5))  # first trade -> sold
    assert not e.positions and "EMA" in j.trades()[0]["exit_reason"]


# ---------------------------------------------------------------- risk
def test_daily_loss_limit_halts_and_flattens(tmp_path):
    # Loss limit 0.3% of 100k = $300.
    cfg, j, e = make(tmp_path, max_position_pct=100, daily_loss_limit_pct=0.3)
    e.start_day(SESS, {"AAA": ctx(), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000))        # 500 shares at 101.5
    e.last["AAA"] = 100.8                                          # -350 unrealised on 500 shares
    e.on_clock(OPEN + timedelta(minutes=20))
    assert e.halted and not e.positions
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=30), 101.2))   # valid swing signal, but halted
    assert not e.positions


def test_plan_restricts_but_never_raises_risk(tmp_path):
    cfg, j, e = make(tmp_path, max_position_pct=100)
    # A plan built directly (skipping parse_plan) with multiplier 5: the engine itself
    # must still clamp it to 1. BBB is barred from intraday trades.
    plan = DayPlan(risk_multiplier=5.0, symbols={"BBB": SymbolPlan(allow_intraday=False)})
    e.start_day(SESS, {"AAA": ctx(), "BBB": ctx("BBB")}, plan)
    for s in ("AAA", "BBB"):
        feed_opening_range(e, s)
        e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000, sym=s))
    assert set(e.positions) == {"AAA"} and e.positions["AAA"].qty == 500   # not 2500
    # parse_plan: an unknown regime becomes neutral, 7 is clamped to 1, and an unknown
    # ticker (ZZZ) is dropped. (The schema cannot express these limits, so the parser does.)
    p = parse_plan('{"regime":"panic","risk_multiplier":7,"summary":"","symbols":['
                   '{"ticker":"ZZZ"},{"ticker":"AAA","allow_intraday":true,"allow_swing":false,"note":"x"}]}',
                   ["AAA"])
    assert (p.regime, p.risk_multiplier, list(p.symbols)) == ("neutral", 1.0, ["AAA"])
    assert p.symbols["AAA"].allow_swing is False
    assert parse_plan('{"risk_multiplier": -3}', []).risk_multiplier == 0.0
    with pytest.raises(ValueError):                    # not JSON -> error (caller falls back)
        parse_plan("I think today looks fine", [])
    with pytest.raises(ValueError):                    # cut-off JSON -> error, not a partial plan
        parse_plan('{"regime":"risk_on","risk_multiplier":0.5,"symbols":[{"ticker":"AAA"', ["AAA"])


def test_plan_session_switches_stop_new_entries_only(tmp_path):
    cfg, j, e = make(tmp_path, max_position_pct=100)
    e.start_day(SESS, {"AAA": ctx(trigger=101.0), "BBB": ctx("BBB")}, DayPlan(), ["AAA", "BBB"])
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=6), 101.2))      # swing entry on a normal plan
    assert e.positions["AAA"].strategy == "SWING"
    e.end_day()
    # Next day the agent switches both strategies off: no new ORB or swing entry anywhere,
    # but the swing position from yesterday is still managed (its stop still works).
    d2 = Session(SESS.day + timedelta(days=1), OPEN + timedelta(days=1), SESS.close + timedelta(days=1))
    e.start_day(d2, {"AAA": ctx(), "BBB": ctx("BBB", trigger=101.0)},
                DayPlan(allow_intraday=False, allow_swing=False), ["AAA", "BBB"])
    assert not e.can_still_enter("BBB")
    for i in range(15):
        e.on_bar(Bar("BBB", d2.open + timedelta(minutes=i), 100, 101, 99.5, 100.5, 1000))
    e.on_bar(Bar("BBB", d2.open + timedelta(minutes=15), 100.5, 101.6, 100.4, 101.5, 2000))   # breakout
    e.on_tick(Tick("BBB", d2.open + timedelta(minutes=17), 101.2))                            # swing trigger
    assert set(e.positions) == {"AAA"}
    skips = [r["message"] for r in j.rows("SELECT message FROM events WHERE kind='SKIP'")]
    assert skips == ["ORB: intraday off in today's plan", "SWING: swing off in today's plan"]
    e.on_tick(Tick("AAA", d2.open + timedelta(minutes=20), 97.0))   # below the 97.2 stop
    assert not e.positions and j.trades()[0]["exit_reason"] == "stop"


def test_parse_plan_session_switches_only_switch_off():
    p = parse_plan('{"allow_intraday": false, "allow_swing": true}', [])
    assert (p.allow_intraday, p.allow_swing) == (False, True)
    assert parse_plan('{}', []).allow_intraday is True                       # missing -> on
    assert parse_plan('{"allow_swing": "false"}', []).allow_swing is True    # only a real false
    # The plan survives the trip through the journal (a restart reuses it).
    plan = DayPlan(regime="risk_off", risk_multiplier=0.4, allow_intraday=False, source="agent",
                   symbols={"AAA": SymbolPlan(allow_swing=False, note="x")}, summary="s")
    assert DayPlan.from_dict(plan.to_dict()) == plan
    assert DayPlan.from_dict({"regime": "neutral"}).allow_swing is True      # plans saved before the field


def test_warmup_marks_swing_triggers_already_reached(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx(trigger=101.0), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    # Mid-session start: today's bars are replayed with warmup on. AAA reached its trigger
    # at minute 10 (missed while the app was down); BBB only poked above it during the
    # opening wait, when no entry would have been taken anyway.
    e.warmup = True
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=10), 101.3))
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=11), 100.6))
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=2), 101.3))
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=11), 100.6))
    e.warmup = False
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=12), 101.2))     # not bought late
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=12), 101.2))     # a real crossing: bought
    assert set(e.positions) == {"BBB"}
    assert j.rows("SELECT symbol, message FROM events WHERE kind='SKIP'") == [
        {"symbol": "AAA", "message": "SWING: trigger reached before a mid-session start"}]


def test_journal_adds_new_columns_to_an_old_database(tmp_path):
    import sqlite3
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE days (day TEXT PRIMARY KEY, start_equity REAL, end_equity REAL, pnl REAL, "
                "trades INTEGER, benchmark_close REAL, plan TEXT, review TEXT)")
    con.commit()
    con.close()
    j = Journal(path)
    assert j.day_setup("2026-11-10") is None
    j.upsert_day("2026-11-10", watchlist=["AAA"])
    assert j.day_setup("2026-11-10") is None                        # no plan yet -> no reuse
    j.upsert_day("2026-11-10", plan=DayPlan().to_dict())
    assert j.day_setup("2026-11-10") == (["AAA"], DayPlan().to_dict())


def test_max_positions_and_stale_feed(tmp_path):
    cfg, j, e = make(tmp_path, max_positions=1)
    e.start_day(SESS, {"AAA": ctx(trigger=101.0), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    e.feed_ok = False                                  # as if the stream went silent
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=6), 101.2))
    assert not e.positions
    e.feed_ok = True
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=6), 101.2))
    assert set(e.positions) == {"BBB"}


def test_swing_positions_have_their_own_cap(tmp_path):
    cfg, j, e = make(tmp_path, max_swing_positions=1)
    e.start_day(SESS, {"AAA": ctx(trigger=101.0), "BBB": ctx("BBB", trigger=101.0),
                       "CCC": ctx("CCC", trigger=101.0)}, DayPlan(), ["AAA", "BBB", "CCC"])
    e.on_tick(Tick("AAA", OPEN + timedelta(minutes=6), 101.2))     # takes the only swing slot
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=6), 101.2))     # swing refused...
    assert set(e.positions) == {"AAA"}
    assert j.rows("SELECT message FROM events WHERE kind='SKIP'")[0]["message"] == "SWING: max swing positions"
    feed_opening_range(e, "BBB")
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000, sym="BBB"))   # ...but its ORB still enters
    assert e.positions["BBB"].strategy == "ORB"
    # The feed planner sees the cap too: CCC's ORB is used, and no swing slot is free.
    e.state["CCC"].orb_taken = True
    assert not e.can_still_enter("CCC")
    cfg.risk.max_swing_positions = 2
    assert e.can_still_enter("CCC")


# ---------------------------------------------------------------- durability
def test_restart_restores_state_and_day_counters(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx(), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    feed_opening_range(e)
    e.on_bar(bar(15, 100.5, 101.6, 100.4, 101.5, v=2000))
    e.on_tick(Tick("BBB", OPEN + timedelta(minutes=10), 101.2))
    cash = e.cash
    e2 = Engine(cfg, Journal(str(tmp_path / "t.db")))               # process restart
    assert e2.cash == cash and set(e2.positions) == {"AAA", "BBB"}
    e2.start_day(SESS, {"AAA": ctx(), "BBB": ctx("BBB", trigger=101.0)}, DayPlan())
    # Both entries count toward today's limit, the morning equity is kept, the intraday
    # position opened today is NOT flagged as "carried overnight", and AAA's single ORB
    # attempt stays used.
    assert e2.trades_today == 2 and e2.day_start_equity == 100_000
    assert e2.positions["AAA"].exit_flag is None and e2.state["AAA"].orb_taken


def test_ticks_outside_session_are_ignored(tmp_path):
    cfg, j, e = make(tmp_path)
    e.start_day(SESS, {"AAA": ctx(trigger=101.0)}, DayPlan())
    e.on_tick(Tick("AAA", OPEN - timedelta(minutes=30), 105.0))       # pre-market print
    e.on_tick(Tick("AAA", SESS.close + timedelta(minutes=1), 105.0))  # after-hours print
    assert not e.positions and e.last["AAA"] == 100.0                  # still yesterday's close


def test_parse_ts_nanoseconds():
    # 9 fractional digits are truncated to 6 (microseconds).
    assert parse_ts("2026-11-10T14:30:00.123456789Z") == datetime(2026, 11, 10, 14, 30, 0, 123456, tzinfo=UTC)
    assert parse_ts("2026-11-10T05:00:00Z").hour == 5


# ---------------------------------------------------------------- whole system
def test_simulation_is_deterministic_and_books_balance(tmp_path):
    """Run the same 10-day simulation twice and check system-wide invariants."""
    results = []
    for n in range(2):
        cfg = Config()
        j = Journal(str(tmp_path / f"s{n}.db"))
        e = Engine(cfg, j)
        sessions = MarketCalendar().sessions_between("2025-01-01", "2026-06-30")
        run_simulation(cfg, e, sessions[-10:], sessions[-310:-10], seed=3)
        # Accounting identity: final equity = starting cash + closed P&L + open P&L.
        # (0.5 tolerance for P&L rounded to cents per trade.)
        realised = sum(t["pnl"] for t in j.trades(limit=10_000))
        open_pnl = sum((e.last[p.symbol] - p.entry_px) * p.qty for p in e.positions.values())
        assert e.equity() == pytest.approx(cfg.starting_equity + realised + open_pnl, abs=0.5)
        assert all(p.strategy == "SWING" for p in e.positions.values())      # nothing intraday overnight
        assert len(e.positions) <= cfg.risk.max_positions
        days = j.rows("SELECT * FROM days")
        assert len(days) == 10 and all(d["trades"] <= cfg.risk.max_trades_per_day for d in days)
        worst = min(d["pnl"] / d["start_equity"] for d in days)
        assert worst > -0.035       # loss limit 2% plus gap slack
        results.append((round(e.equity(), 2), len(j.trades(limit=10_000))))
    # Same seed -> identical result, and at least one trade actually happened.
    assert results[0] == results[1] and results[0][1] > 0
