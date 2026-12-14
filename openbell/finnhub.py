"""Optional Finnhub lookups: next earnings date and a profitability flag.
Everything here degrades to 'unknown' on any error or when no key is set.

WHAT: `Finnhub.earnings()` returns each symbol's next report date in the coming two
      weeks (`earnings_calendar()` adds whether it is before the open or after the
      close); `Finnhub.profitable()` says whether each candidate is profitable on a
      trailing-twelve-month basis.
HOW:  Plain async HTTP calls to the Finnhub REST API with `httpx`. Every method returns
      an empty dict (meaning "unknown") when there is no key or anything goes wrong.
WHY:  * Earnings dates feed the engine's swing blackout: no new multi-day position just
        before a report, which can gap the stock past any stop. The agent gate also
        sees them, with the timing, to tell an intraday catalyst from a pending risk.
      * Profitability is extra context for the agent gate (e.g. hype on a loss-maker).
      Both are nice-to-have, never required, so a missing key or a Finnhub outage must
      never stop the scan; hence the "degrade to unknown" design.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, timedelta
from typing import Optional

import httpx

log = logging.getLogger("openbell.finnhub")
BASE = "https://finnhub.io/api/v1"           # module-level so tests can redirect it
# Finnhub's "hour" field: bmo = before market open, amc = after market close,
# dmh = during market hours. Empty or anything else = unknown (None).
TIMING = {"bmo": "before_open", "amc": "after_close", "dmh": "during_market"}


class Finnhub:
    def __init__(self, key: str) -> None:
        self.key = key

    @property
    def active(self) -> bool:
        return bool(self.key)

    async def earnings(self, start: date, days: int = 14) -> dict:
        """symbol -> next report date within the window."""
        return {sym: d for sym, (d, _) in (await self.earnings_calendar(start, days)).items()}

    async def earnings_calendar(self, start: date, days: int = 14) -> dict:
        """symbol -> (next report date, timing) within the window.

        timing is "before_open", "after_close", "during_market" or None (unknown). It
        matters to the agent gate: a report released before today's open is already
        known (a catalyst for an intraday trade), one due after the close is not."""
        if not self.active:
            return {}
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                # One call returns the whole market's earnings calendar for the window.
                r = await c.get(f"{BASE}/calendar/earnings", params={
                    "from": start.isoformat(), "to": (start + timedelta(days=days)).isoformat(),
                    "token": self.key})
                r.raise_for_status()
                out: dict = {}
                for row in r.json().get("earningsCalendar") or []:
                    try:
                        d = date.fromisoformat(row["date"])
                    except (KeyError, ValueError, TypeError):   # missing or malformed date: skip the row
                        continue
                    # Keep the EARLIEST future date per symbol (the calendar can list
                    # several rows for one company), together with that report's timing.
                    if d >= start and (row["symbol"] not in out or d < out[row["symbol"]][0]):
                        out[row["symbol"]] = (d, TIMING.get(row.get("hour") or ""))
                return out
        except Exception as e:
            log.warning("earnings calendar unavailable (%s)", type(e).__name__)
            return {}

    async def industries(self, symbols: list) -> dict:
        """symbol -> Finnhub's industry name (e.g. "Utilities"). Missing = unknown. Sequential
        and paced like `profitable`, for the same rate limit."""
        if not self.active:
            return {}
        out: dict = {}
        async with httpx.AsyncClient(timeout=20) as c:
            for sym in symbols:
                try:
                    r = await c.get(f"{BASE}/stock/profile2", params={"symbol": sym, "token": self.key})
                    if r.status_code == 429:
                        await asyncio.sleep(5)
                        continue
                    r.raise_for_status()
                    name = (r.json() or {}).get("finnhubIndustry")
                    if name:
                        out[sym] = name
                except Exception as e:
                    log.warning("profile lookup failed for %s (%s)", sym, type(e).__name__)
                await asyncio.sleep(1.1)        # stay under 60 calls a minute
        return out

    async def profitable(self, symbols: list) -> dict:
        """symbol -> True/False from trailing net margin (or EPS). Missing = unknown."""
        if not self.active:
            return {}
        out: dict = {}
        # httpx.AsyncClient is a context manager, so we can reuse the same connection for all symbols. Each symbol is a separate call because Finnhub has no batch endpoint for this metric.
        # It's the async version of requests: an HTTP client whose calls can be awaited.
        # It keeps a connection pool. The first request opens a connection (DNS, TCP, TLS handshake). 
        # Later requests to the same host reuse it, which is much faster than reconnecting 400 times. That's why the client is created once, outside the loop.
        # async with guarantees the client is closed when the block ends, even if an exception happens, so no sockets leak.
        # timeout=20 means 20 seconds for each phase (connecting, sending, waiting for data, getting a pooled connection). It is not a 20-second total.
        # Important: this loop is sequential, on purpose
        # Each await finishes before the next symbol starts. So async does not make this function faster. 
        # What it buys is that the rest of the program stays alive during all the waiting: 
        # other coroutines (a heartbeat, a dashboard, another data fetch) can run while this one waits on the network or sleeps.
        # That's also why it's asyncio.sleep(1.1), not time.sleep(1.1). The latter would freeze the entire event loop, along with everything else in the program, for that second.
        # Running all symbols at once with asyncio.gather would be much faster, but would blow through the rate limit and trigger 429s. 
        # The sequential design with sleeps is the deliberate trade-off. 
        # The cost is time: 400 symbols at about 1.4 s each is roughly 9 minutes, so this is presumably called on a shortlist rather than the whole universe.
        async with httpx.AsyncClient(timeout=20) as c:
            for sym in symbols:
                try:
                    r = await c.get(f"{BASE}/stock/metric",
                                    params={"symbol": sym, "metric": "all", "token": self.key})
                    if r.status_code == 429:
                        # Rate limited: pause and move on. This symbol stays "unknown"
                        # rather than delaying the whole pre-market scan.
                        await asyncio.sleep(5)
                        continue
                    r.raise_for_status() #raise_for_status() raises on other 4xx and 5xx errors.
                    m = r.json().get("metric") or {}
                    # Prefer net profit margin; fall back to earnings per share. Either
                    # one above zero means the company made money over the last 12 months.
                    # TTM = trailing twelve months, the last four quarters. 
                    v = m.get("netProfitMarginTTM") # net income ÷ revenue, A company earning $12 on every $100 of sales has 12%.
                    if v is None:
                        v = m.get("epsTTM") # net income ÷ number of shares. It's the fallback when margin is missing. 
                    if v is not None:
                        out[sym] = v > 0
                except Exception as e:
                    log.warning("metric lookup failed for %s (%s)", sym, type(e).__name__)
                await asyncio.sleep(1.1)        # stay under 60 calls a minute
        return out
