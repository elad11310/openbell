"""Tests for the replay's experiment plumbing: the bar cache and the point-in-time universe.

WHAT: * `BarCache` serves repeated and covered requests from disk, stores empty answers,
        and keeps the first asset list;
      * `weekly_universes` ranks each week from the 45 days before it, so a stock that
        faded later is in the early pool and one that became liquid later is not, and
        bars from the week itself are never used;
      * `pick_watchlist` scans only that day's universe when one is given.
HOW:  A counting stub stands in for AlpacaData; daily bars are synthetic.
WHY:  Strategy experiments are judged on replays, so the replay must not see the future
      (survivorship) and must give identical bars on every run.
"""
import asyncio
from datetime import date, datetime, timedelta, timezone

from openbell import scanner
from openbell.bar_cache import BarCache
from openbell.config import Config
from openbell.engine import Engine
from openbell.journal import Journal
from openbell.market_calendar import MarketCalendar
from openbell.models import Bar, Session
from openbell.replay import pick_watchlist, weekly_universes
from tests.test_scanner import series

UTC = timezone.utc


class CountingSource:
    """AlpacaData stand-in: serves bars from a dict and counts what it was asked for."""
    feed = "iex"

    def __init__(self, daily: dict) -> None:
        self.daily, self.asked, self.asset_calls = daily, [], 0

    async def bars(self, symbols, timeframe, start, end, feed=None):
        self.asked += list(symbols)
        return {s: [b for b in self.daily.get(s, []) if start <= b.ts <= end] for s in symbols}

    async def assets(self):
        self.asset_calls += 1
        return [{"symbol": s, "tradable": True, "status": "active", "exchange": "NYSE", "name": f"{s} Inc"}
                for s in self.daily]


def days_bars(sym, first, last, vol_before, vol_after, switch):
    """One daily bar per weekday at $100; volume changes from `vol_before` to `vol_after` on `switch`."""
    out, d = [], first
    while d <= last:
        if d.weekday() < 5:
            v = vol_before if d < switch else vol_after
            out.append(Bar(sym, datetime(d.year, d.month, d.day, 5, tzinfo=UTC), 100, 101, 99, 100, v))
        d += timedelta(days=1)
    return out


def test_bar_cache_serves_repeats_and_covered_ranges_from_disk(tmp_path):
    src = CountingSource({"AAA": series("AAA", 30), "BBB": series("BBB", 30)})
    t0, t1 = datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC)
    first = asyncio.run(BarCache(src, str(tmp_path / "c.db")).bars(["AAA", "BBB", "NONE"], "1Day", t0, t1))
    assert sorted(src.asked) == ["AAA", "BBB", "NONE"] and first["NONE"] == []
    cache = BarCache(src, str(tmp_path / "c.db"))                 # a later run, same file
    src.asked = []
    again = asyncio.run(cache.bars(["AAA", "BBB", "NONE"], "1Day", t0, t1))
    assert src.asked == [] and again == first                     # nothing downloaded, same bars
    inner = asyncio.run(cache.bars(["AAA"], "1Day", t0 + timedelta(days=5), t0 + timedelta(days=9)))
    assert src.asked == [] and [b.ts.day for b in inner["AAA"]] == [6, 7, 8, 9]  # noon bars; the 10th is past the end
    asyncio.run(cache.bars(["AAA", "CCC"], "1Day", t0, t1))      # only the unknown name is fetched
    assert src.asked == ["CCC"] and (cache.hits, cache.fetched) == (5, 1)
    assert asyncio.run(cache.assets()) == asyncio.run(cache.assets()) and src.asset_calls == 1


def test_weekly_universe_uses_only_data_from_before_each_week(tmp_path):
    first, last, switch = date(2024, 10, 1), date(2025, 6, 30), date(2025, 4, 15)
    src = CountingSource({
        "FADE": days_bars("FADE", first, last, 5e6, 1e3, switch),      # liquid, then forgotten
        "RISE": days_bars("RISE", first, last, 1e3, 5e6, switch),      # thin, then liquid
        # liquid only from the first day of the June week: that week must not see it
        "LATE": days_bars("LATE", first, last, 1e3, 9e6, date(2025, 6, 2)),
    })
    cal = MarketCalendar()
    sessions = cal.sessions_between("2025-03-03", "2025-03-07") + cal.sessions_between("2025-06-02", "2025-06-06")
    got = asyncio.run(weekly_universes(src, Config(), sessions, datetime(2024, 10, 1, tzinfo=UTC)))
    assert {got[s.day][0] for s in sessions[:5]} == {"FADE"} and len(got[sessions[0].day]) == 1
    assert {tuple(got[s.day]) for s in sessions[5:]} == {("RISE",)}


def test_pick_watchlist_scans_only_the_given_universe(tmp_path):
    cfg = Config()
    daily = {"PULL": series("PULL", last=(142, 143, 136, 138, 2e6)),
             "HOT": series("HOT", last=(145, 152, 144.5, 151.5, 6e6)),
             "SPY": series("SPY", step=0.1)}
    day = date(2026, 8, 31)                                      # the session after the last bar
    sess = Session(day, datetime(2026, 8, 31, 13, 30, tzinfo=UTC), datetime(2026, 8, 31, 20, tzinfo=UTC), False)
    j = Journal(str(tmp_path / "a.db"))
    assert set(pick_watchlist(cfg, Engine(cfg, j), daily, sess)) == {"PULL", "HOT"}
    j2 = Journal(str(tmp_path / "b.db"))
    assert pick_watchlist(cfg, Engine(cfg, j2), daily, sess, ["HOT"]) == ["HOT"]
    assert {r["symbol"] for r in j2.scan_rows()} == {"HOT"}
