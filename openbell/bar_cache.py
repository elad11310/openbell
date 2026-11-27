"""A disk cache in front of `AlpacaData.bars()` and `assets()`, for replays.

WHAT: `BarCache(source, path)` has the same `bars()` and `assets()` calls as AlpacaData.
      Each (symbol, timeframe, feed, start, end) answer is stored in a SQLite file; a later
      request that the stored range covers is served from disk, and only the symbols not
      stored are fetched. A symbol with no bars is stored too, so it is not asked for again.
      The asset list is stored on first use, so every replay picks from the same list.
HOW:  Bars are kept as zlib-compressed JSON rows [epoch_seconds, o, h, l, c, v].
WHY:  Strategy experiments replay the same history many times. Past bars do not change,
      so downloading them again only costs time and requests.
      One caveat: prices are split-adjusted as of the day they were downloaded. Delete
      the cache file to start fresh after a split in a cached name.
"""
from __future__ import annotations

import json
import sqlite3
import zlib
from datetime import datetime, timezone
from typing import Optional

from .models import Bar


def _iso(ts: datetime) -> str:
    # Fixed-width UTC text, so SQLite string comparison orders it like time.
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pack(bars: list) -> bytes:
    return zlib.compress(json.dumps([[int(b.ts.timestamp()), b.o, b.h, b.l, b.c, b.v]
                                     for b in bars], separators=(",", ":")).encode())


def _unpack(sym: str, blob: bytes) -> list:
    return [Bar(sym, datetime.fromtimestamp(t, timezone.utc), o, h, l, c, v)
            for t, o, h, l, c, v in json.loads(zlib.decompress(blob))]


class BarCache:
    def __init__(self, source, path: str) -> None:
        self.src = source
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS bars (symbol TEXT, timeframe TEXT, feed TEXT,"
                        " start TEXT, end TEXT, data BLOB, PRIMARY KEY (symbol, timeframe, feed, start, end))")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self.db.commit()
        self.hits = self.fetched = 0          # symbols served from disk / downloaded

    def _lookup(self, sym: str, tf: str, feed: str, start: str, end: str) -> Optional[list]:
        # Exact range first; otherwise any stored range that covers the request.
        row = self.db.execute("SELECT start, end, data FROM bars WHERE symbol=? AND timeframe=? AND feed=?"
                              " AND start<=? AND end>=? ORDER BY (start=? AND end=?) DESC LIMIT 1",
                              (sym, tf, feed, start, end, start, end)).fetchone()
        if row is None:
            return None
        bars = _unpack(sym, row[2])
        if (row[0], row[1]) == (start, end):
            return bars
        return [b for b in bars if start <= _iso(b.ts) <= end]

    async def bars(self, symbols: list, timeframe: str, start: datetime, end: datetime,
                   feed: Optional[str] = None) -> dict:
        f = feed or self.src.feed
        s, e = _iso(start), _iso(end)
        out, missing = {}, []
        for sym in symbols:
            got = self._lookup(sym, timeframe, f, s, e)
            if got is None:
                missing.append(sym)
            else:
                out[sym] = got
        self.hits += len(symbols) - len(missing)
        if missing:
            fresh = await self.src.bars(missing, timeframe, start, end, feed=feed)
            self.db.executemany("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?)",
                                [(sym, timeframe, f, s, e, _pack(fresh.get(sym, []))) for sym in missing])
            self.db.commit()
            self.fetched += len(missing)
            for sym in missing:
                out[sym] = fresh.get(sym, [])
        return {sym: out[sym] for sym in symbols}

    async def assets(self) -> list:
        row = self.db.execute("SELECT value FROM meta WHERE key='assets'").fetchone()
        if row:
            return json.loads(row[0])
        assets = await self.src.assets()
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('assets', ?)", (json.dumps(assets),))
        self.db.commit()
        return assets
