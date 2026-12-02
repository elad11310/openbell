"""Tests for the forward test of the agent (openbell/forward.py).

WHAT: The scores are saved before the open and only then, on their own database; a broken
      reply is refused; the results use the right window, benchmark and costs; the verdict
      waits for TEST_DAYS.
HOW:  Alpaca, Finnhub and the Anthropic client are stubs, so no network and no keys.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from openbell import forward as F
from openbell import runner as R
from openbell.config import Config
from openbell.journal import Journal
from openbell.market_calendar import MarketCalendar
from openbell.models import Bar
from tests.test_scanner import StubData, StubFinnhub, market

UTC = timezone.utc


class FakeAnthropic:
    """Approves all but HOTA at the gate; scores tickers in alphabetical order, 50 upwards."""
    fail_scores = 0                                  # how many scoring replies to cut off

    def __init__(self, **kw):
        self.messages = self

    def create(self, **kw):
        rows = json.loads(kw["messages"][0]["content"])
        stop = "end_turn"
        if kw["system"] == F.SCORE_SYSTEM:
            # A failed assert here would look like a failed call, and the test would see no rows.
            assert all("rank" not in r for r in rows)          # the scanner's order is hidden
            assert [r["ticker"] for r in rows] == sorted(r["ticker"] for r in rows)
            if FakeAnthropic.fail_scores > 0:
                FakeAnthropic.fail_scores -= 1
                stop = "max_tokens"
            d = {"scores": [{"ticker": r["ticker"], "score": 50 + i, "reason": "x"}
                            for i, r in enumerate(rows)]}
        else:
            d = {"decisions": [{"ticker": r["ticker"], "approve": r["ticker"] != "HOTA", "reason": "x"}
                               for r in rows]}
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=json.dumps(d))])


@pytest.fixture
def morning(tmp_path, monkeypatch):
    """(session, config, database path, a function that sets the time)."""
    sess = MarketCalendar().current_or_next(datetime(2026, 11, 10, 5, tzinfo=UTC))
    for k in ("ALPACA_API_KEY", "ALPACA_API_SECRET", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(k, "k")
    monkeypatch.setattr("anthropic.Anthropic", FakeAnthropic)
    monkeypatch.setattr(R, "AlpacaData", lambda *a: StubData(market(sess)))
    monkeypatch.setattr(R, "Finnhub", lambda *a: StubFinnhub())
    monkeypatch.setattr(FakeAnthropic, "fail_scores", 0)
    cfg = Config()
    cfg.db_path = str(tmp_path / "live.db")

    def at(when):
        monkeypatch.setattr(R, "utcnow", when if callable(when) else lambda: when)
    at(sess.open - timedelta(minutes=20))
    return sess, cfg, str(tmp_path / "forward.db"), at


def saved(db):
    j = Journal(db)
    j.db.execute(F.SCHEMA)
    return {r["symbol"]: r for r in j.rows("SELECT * FROM forecast")}


def test_record_saves_scores_and_gate_once_and_leaves_the_live_database_alone(morning, tmp_path):
    sess, cfg, db, _ = morning
    assert asyncio.run(F.record(cfg, db)) == 0
    rows = saved(db)
    assert set(rows) == {"HOT" + x for x in "ABCDEF"}
    assert rows["HOTA"]["score"] == 50 and rows["HOTF"]["score"] == 55
    assert rows["HOTA"]["gate"] == 0 and rows["HOTB"]["gate"] == 1
    assert rows["HOTF"]["rank"] == 1 and rows["HOTF"]["made_at"] < sess.open.isoformat()
    assert asyncio.run(F.record(cfg, db)) == 0         # a second run the same day changes nothing
    assert saved(db) == rows
    assert not (tmp_path / "live.db").exists()


def test_record_refuses_anything_after_the_open(morning):
    sess, cfg, db, at = morning
    at(sess.open)
    assert asyncio.run(F.record(cfg, db)) == 1
    # Started in time, but the open passes while the scan and the model are working.
    calls = iter([sess.open - timedelta(minutes=20)] * 5)
    at(lambda: next(calls, sess.open + timedelta(seconds=1)))
    assert asyncio.run(F.record(cfg, db)) == 1
    assert saved(db) == {}


def test_record_does_nothing_far_from_a_session_and_dry_run_saves_nothing(morning):
    sess, cfg, db, at = morning
    at(sess.open - timedelta(hours=10))
    assert asyncio.run(F.record(cfg, db)) == 0
    at(sess.open - timedelta(minutes=20))
    assert asyncio.run(F.record(cfg, db, dry_run=True)) == 0
    assert saved(db) == {}


def test_scoring_is_tried_twice(morning):
    _, cfg, db, _ = morning
    FakeAnthropic.fail_scores = 2
    assert asyncio.run(F.record(cfg, db)) == 1 and saved(db) == {}
    FakeAnthropic.fail_scores = 1
    assert asyncio.run(F.record(cfg, db)) == 0 and len(saved(db)) == 6


def test_parse_scores_clamps_drops_unknown_and_refuses_gaps():
    names = [f"S{i}" for i in range(10)]

    def row(t, s):
        return {"ticker": t, "score": s, "reason": "r"}
    reply = [row(n, 50) for n in names[:8]] + [row("S8", 400), row("FAKE", 99), row("S9", True)]
    out = F.parse_scores(json.dumps({"scores": reply}), names)
    assert len(out) == 9 and out["S8"][0] == 100 and "FAKE" not in out and "S9" not in out
    with pytest.raises(ValueError):
        F.parse_scores(json.dumps({"scores": reply[:8]}), names)
    with pytest.raises(ValueError):
        F.parse_scores("[]", names)


def test_setup_changes_with_the_model_or_scanner_but_not_with_the_swing_switch():
    a, b, c, d = Config(), Config(), Config(), Config()
    b.swing.enabled = not a.swing.enabled
    c.agent.model = "another"
    d.scanner.min_gap_pct += 1
    assert F.setup_id(a) == F.setup_id(b)
    assert len({F.setup_id(x) for x in (a, c, d)}) == 3


def test_day_results_use_open_to_close_minus_spy_and_costs():
    days = [s.day for s in MarketCalendar().sessions_between("2026-11-09", "2026-11-11")]

    def bars(sym, *oc):
        return [Bar(sym, datetime(d.year, d.month, d.day, 5, tzinfo=UTC), o, max(o, c), min(o, c), c, 1e6)
                for d, (o, c) in zip(days, oc)]
    # S0 gains 0% on the first day, S1 1%, ... S9 9%; SPY gains 1%.
    daily = {f"S{i}": bars(f"S{i}", (100, 100 + i), (200, 200)) for i in range(10)}
    daily["SPY"] = bars("SPY", (100, 101), (102, 102), (103, 103))
    rows = [{"day": days[0].isoformat(), "symbol": f"S{i}", "score": i * 10, "rank": 10 - i,
             "gate": int(i >= 5)} for i in range(10)]
    rows.append({"day": days[0].isoformat(), "symbol": "GONE", "score": 99, "rank": 11, "gate": 1})
    (d,), missing = F.day_results(rows, daily, "SPY", days, 1)
    assert missing == 1 and d["corr"] == pytest.approx(1)
    assert d["top_net"] == pytest.approx(7 - 1 - F.COST_PCT)          # S5..S9 average 7%
    assert d["top_vs_list"] == pytest.approx(7 - 4.5) and d["list_vs_spy"] == pytest.approx(3.5)
    assert d["gate"] == pytest.approx(5)
    # Three sessions: the stocks stop trading after the second, so their last close counts.
    (d,), _ = F.day_results(rows, daily, "SPY", days, 3)
    assert d["list_vs_spy"] == pytest.approx(100 - 3)
    assert F.day_results(rows, daily, "SPY", days, 4) == ([], 0)      # window not over yet


def test_statistics_and_verdict():
    assert F.rank_corr([1, 2, 3], [9, 5, 1]) == pytest.approx(-1)
    assert F.rank_corr([5, 5, 5], [1, 2, 3]) == 0
    assert F._ranks([7, 3, 7]) == [1.5, 0, 1.5]
    m, t = F.mean_t([1.0, 3.0] * 50, 0)
    assert m == 2 and t == pytest.approx(20)                          # sd 1, n 100
    good = [{"corr": 0.05 + (0.1 if i % 2 else -0.1), "top_net": 0.1} for i in range(F.TEST_DAYS)]
    assert "too early" in F.verdict(good[:-1])
    assert F.verdict(good).startswith("PASS")
    assert F.verdict([dict(d, top_net=-0.1) for d in good]).startswith("FAIL")
    assert F.verdict([dict(d, corr=d["corr"] - 0.05) for d in good]).startswith("FAIL")
    # Only the first TEST_DAYS count: later days cannot change the verdict.
    assert F.verdict(good + [dict(good[0], top_net=-99)] * 50).startswith("PASS")


def test_report_reads_saved_scores_and_prices(morning, monkeypatch, capsys):
    sess, cfg, db, at = morning
    assert asyncio.run(F.report(cfg, db)) == 0
    assert "No forecasts" in capsys.readouterr().out
    asyncio.run(F.record(cfg, db))
    prices = market(sess)
    for s, bars in prices.items():                                    # add the session itself
        ts = datetime(sess.day.year, sess.day.month, sess.day.day, 5, tzinfo=UTC)
        bars.append(Bar(s, ts, 100, 102, 99, 101, 1e6))
    monkeypatch.setattr(F, "AlpacaData", lambda *a: StubData(prices))
    at(sess.close + timedelta(minutes=5))
    asyncio.run(F.report(cfg, db))
    assert "No finished session" in capsys.readouterr().out
    at(sess.close + timedelta(hours=1))
    monkeypatch.setattr(F, "TOP", 3)                                  # six names are in this market
    assert asyncio.run(F.report(cfg, db)) == 0
    out = capsys.readouterr().out
    assert "Sessions missed: 0" in out and "1 finished days, 0 stock-days" in out and "Day 1 of 120" in out
