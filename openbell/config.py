"""Configuration: every tunable number in one typed object, plus secret loading.

WHAT: Defines `Config`, a tree of dataclasses (risk, intraday, swing, agent, feed,
      scanner, api), and `load_config()`, which builds it from defaults + config.yaml +
      environment variables.
HOW:  1. `load_dotenv()` copies KEY=VALUE lines from `.env` into the process
         environment (without overwriting variables that are already set).
      2. `Config()` is created with the defaults written in the dataclasses below.
      3. `_merge()` walks the YAML dict and overwrites matching fields, recursing into
         nested sections. An unknown key raises an error instead of being ignored.
      4. `validate()` normalises symbols and rejects settings that cannot work.
      Secrets are never stored on the object: they are read from `os.environ` on demand
      through properties (`cfg.alpaca_key`, ...).
WHY:  * Typed defaults mean the app runs even with an empty config.yaml, and every
        module reads settings as attributes (`cfg.risk.max_positions`) instead of
        fragile dictionary lookups.
      * Failing on unknown keys catches typos: `max_postions: 3` would otherwise be
        silently ignored and the app would trade with the default 6.
      * Keeping secrets out of YAML means config.yaml can be committed and shared.
      * Some settings (e.g. `min_range_bars`, `pullback_atr`, `max_chase_atr`,
        `premarket_lead_minutes`) exist only here as defaults; they can still be set in
        config.yaml because the merge accepts any field defined below.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class RiskCfg:
    """Hard limits enforced by the engine on every entry, whatever the agent says."""
    risk_per_trade_pct: float = 0.5      # % of equity lost if the stop is hit
    max_position_pct: float = 20.0       # % of equity in one name
    max_gross_exposure_pct: float = 100.0  # total market value of positions / equity (100 = no leverage)
    max_positions: int = 15 #6
    # Swing entries start 5 minutes after the open, before any ORB can (the opening range
    # ends at 9:45), and swing positions are held for days. Without their own cap they
    # fill the slots first; this keeps max_positions - max_swing_positions free for ORB.
    max_swing_positions: int = 6
    max_trades_per_day: int = 8 #8
    daily_loss_limit_pct: float = 2.0    # halt new entries + flatten intraday
    slippage_bps: float = 2.0            # 1 bp = 0.01%; added to buys, taken off sells


@dataclass
class IntradayCfg:
    """Opening-range breakout (ORB) settings. All positions are closed before the bell."""
    enabled: bool = True
    opening_range_minutes: int = 15
    min_range_bars: int = 3              # bars needed for a valid opening range
    rvol_min: float = 1.2                # breakout bar volume vs session average
    target_r: float = 2.0                # take profit at 2x the risk taken (exit: target)
    # exit: "target" sells at target_r; "trail" has no target: once the high since entry
    # is trail_start_r above the entry, the stop follows trail_r below that high
    # (1 and 1: breakeven at +1R, then 1R behind). Checked once per minute bar.
    # "close" has no target either: held until the stop or the end-of-day flatten.
    exit: str = "target"
    trail_start_r: float = 1.0
    trail_r: float = 1.0
    # mode: "classic" = the rules above. "in_play" = stocks-in-play ORB (after Zarattini,
    # Barbon & Aziz, 2024), replay only for now: only the in_play_top names with the
    # highest opening volume vs their last in_play_lookback sessions (at least
    # in_play_min_rvol x) may trade. Buy-stop one cent above the opening-range high if the
    # range closed above its open; stop in_play_stop_atr x ATR below the entry
    # (in_play_stop: atr) or one cent under the opening-range low (range); no VWAP
    # or breakout-volume filter. Meant for opening_range_minutes: 5 and exit: close.
    mode: str = "classic"
    in_play_top: int = 20
    in_play_min_rvol: float = 1.0
    in_play_lookback: int = 14
    in_play_stop: str = "atr"
    in_play_stop_atr: float = 0.1
    max_stop_atr: float = 0.5            # stop no further than this x daily ATR
    no_entry_minutes_before_close: int = 60
    flatten_minutes_before_close: int = 10


@dataclass
class SwingCfg:
    """Trend-pullback settings. Positions are held for days with a trailing stop."""
    enabled: bool = True
    ema_fast: int = 20
    ema_slow: int = 50
    atr_period: int = 14
    pullback_atr: float = 1.0            # prior low within this x ATR of fast EMA
    stop_atr: float = 2.0
    trail_atr: float = 3.0
    max_chase_atr: float = 0.5           # skip if price is this far past trigger
    max_hold_days: int = 30              # calendar days
    # entry: "pullback" (dip to the fast EMA in an uptrend, buy-stop above yesterday's
    # high) or "breakout" (uptrend closing within breakout_near_atr of its
    # breakout_days high, buy-stop above that high). Stops and exits are the same.
    # "meanrev": RSI(2) mean reversion (after Connors): yesterday closed above its
    # trend_sma-day average with RSI(rsi_period) below rsi_entry; buy at market after the
    # opening wait (no trigger to chase), sell at the next open once a close is above the
    # exit_sma-day average, or at max_hold_days. stop_atr is a disaster stop, no trail,
    # and the EMA exit does not apply.
    entry: str = "pullback"
    breakout_days: int = 50
    breakout_near_atr: float = 1.0
    rsi_period: int = 2
    rsi_entry: float = 10.0
    trend_sma: int = 200
    exit_sma: int = 5
    wait_minutes_after_open: int = 5     # let the opening auction noise settle first


@dataclass
class AgentCfg:
    """The LLM that writes the day plan, screens scanner candidates and reviews the day."""
    enabled: bool = True
    model: str = "claude-haiku-5-5"
    # Thinking is on by default on current models and its tokens count against this
    # cap, so it must leave room for the full JSON reply (45 candidates) after thinking.
    max_tokens: int = 16000
    effort: str = "medium"               # low | medium | high | xhigh | max: depth of thinking


@dataclass
class FeedCfg:
    """Live market-data settings. The first `stream_limit` names (plus the benchmark) get
    the real-time websocket; the rest of the watchlist is polled over REST (feeds.py)."""
    feed: str = "iex"                    # "iex" (free) or "sip" (paid)
    stream_limit: int = 29               # websocket names besides the benchmark (free IEX: 30 in all)
    poll_seconds: float = 5.0            # how often polled names' latest trades are fetched
    stale_seconds: int = 45              # block entries if the stream (or polling) goes silent
    premarket_lead_minutes: int = 25     # how long before the open to wake up and scan


@dataclass
class ScannerCfg:
    """Pre-market scanner settings: which stocks get watched today."""
    enabled: bool = True
    universe_size: int = 400             # most liquid US stocks kept for scanning
    universe_refresh_days: int = 7
    min_price: float = 10.0
    min_dollar_volume: float = 50e6      # 20-day average daily dollar volume
    min_rel_strength_pct: float = 0.0    # swing only: 3-month return minus the benchmark's
    min_gap_pct: float = 1.0             # intraday: pre-market gap up that counts as 'in play'
    min_premarket_share: float = 0.005   # ... with pre-market dollar volume >= this share of a normal day
    candidates: int = 45                 # shortlist shown to the agent
    max_watchlist: int = 45              # names watched per day; beyond feed.stream_limit they are polled
    news_lookback_hours: int = 48
    earnings_blackout_days: int = 3      # no new swing entry this many sessions before a report


@dataclass
class ApiCfg:
    """Read-only dashboard server."""
    host: str = "127.0.0.1"              # localhost only: the dashboard has no login
    port: int = 8000
    display_tz: str = "Asia/Jerusalem"   # the browser shows times in this zone


@dataclass
class Config:
    """Root of the settings tree. `field(default_factory=...)` gives every Config its
    own fresh sub-objects; a plain default would share one instance between all
    Configs, so changing `cfg.risk` in one test would leak into the next."""
    # Used only when the scanner is disabled or fails.
    symbols: list = field(default_factory=lambda: [
        "NVDA", "AVGO", "MRVL", "INTC", "AMD", "CAT", "MU",
        "GOOGL", "IBM", "PLTR", "CRWD", "IONQ", "BE"])
    benchmark: str = "SPY"               # market proxy: always streamed, never traded
    starting_equity: float = 100_000.0   # paper cash on the very first run
    db_path: str = "openbell.db"         # SQLite journal file
    risk: RiskCfg = field(default_factory=RiskCfg)
    intraday: IntradayCfg = field(default_factory=IntradayCfg)
    swing: SwingCfg = field(default_factory=SwingCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)
    feed: FeedCfg = field(default_factory=FeedCfg)
    scanner: ScannerCfg = field(default_factory=ScannerCfg)
    api: ApiCfg = field(default_factory=ApiCfg)

    # secrets come from the environment only, never from the YAML file
    @property
    def alpaca_key(self) -> str:
        return os.environ.get("ALPACA_API_KEY", "")

    @property
    def alpaca_secret(self) -> str:
        return os.environ.get("ALPACA_API_SECRET", "")

    @property
    def finnhub_key(self) -> str:
        return os.environ.get("FINNHUB_API_KEY", "")

    @property
    def anthropic_key(self) -> str:
        return os.environ.get("ANTHROPIC_API_KEY", "")

    def validate(self) -> None:
        """Normalise and sanity-check settings. Raises ValueError so the app refuses to
        start rather than trade with a broken configuration."""
        if not self.symbols:
            raise ValueError("config: symbols is empty")
        # Upper-case, then de-duplicate while keeping order (dict keys keep insertion order;
        # a set would scramble it).
        self.symbols = [s.upper() for s in self.symbols]
        self.symbols = list(dict.fromkeys(self.symbols))
        # The free IEX websocket accepts at most 30 symbols; one slot is the benchmark.
        # Watchlist names beyond the stream are polled, so max_watchlist is not capped here.
        if self.feed.feed == "iex" and self.feed.stream_limit > 29:
            raise ValueError("config: the free IEX stream allows 30 symbols (stream_limit 29 + benchmark)")
        if self.feed.stream_limit < 1 or self.scanner.max_watchlist < 1:
            raise ValueError("config: feed.stream_limit and scanner.max_watchlist must be at least 1")
        # One poll is one request; Alpaca's free plan allows about 200 a minute in total.
        if self.feed.poll_seconds < 1:
            raise ValueError("config: feed.poll_seconds must be at least 1")
        if len(self.symbols) > self.scanner.max_watchlist:
            raise ValueError("config: symbols is longer than scanner.max_watchlist")
        if self.intraday.exit not in ("target", "trail", "close"):
            raise ValueError("config: intraday.exit must be 'target', 'trail' or 'close'")
        if self.intraday.mode not in ("classic", "in_play"):
            raise ValueError("config: intraday.mode must be 'classic' or 'in_play'")
        if self.intraday.in_play_stop not in ("atr", "range"):
            raise ValueError("config: intraday.in_play_stop must be 'atr' or 'range'")
        if self.swing.entry not in ("pullback", "breakout", "meanrev"):
            raise ValueError("config: swing.entry must be 'pullback', 'breakout' or 'meanrev'")
        # Above 2% per trade, a few losses in a row would do serious damage.
        if not 0 < self.risk.risk_per_trade_pct <= 2:
            raise ValueError("config: risk_per_trade_pct must be in (0, 2]")


def _merge(obj, data: dict):
    """Copy values from the YAML dict onto the dataclass `obj`, recursively.

    For each YAML key: if the current attribute is itself a dataclass (a section such as
    `risk:`), recurse into it with the nested dict; otherwise overwrite the value.
    Unknown keys raise, which turns typos into a clear startup error."""
    names = {f.name for f in fields(obj)}
    for k, v in (data or {}).items():
        if k not in names:
            raise ValueError(f"config: unknown key '{k}'")
        cur = getattr(obj, k)
        if is_dataclass(cur):
            _merge(cur, v)
        else:
            setattr(obj, k, v)
    return obj


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader (avoids a python-dotenv dependency).

    Skips blank lines and comments, splits on the first '=', strips optional quotes.
    `setdefault` means a variable already set in the real environment wins, so a
    deployment can override the file."""
    p = Path(path)
    if not p.exists():
        return
    # Explicit UTF-8: the OS default code page varies by machine (see api.index).
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config(path: str | None = "config.yaml") -> Config:
    """Entry point used by every CLI command: .env -> defaults -> YAML -> validate."""
    load_dotenv()
    cfg = Config()
    if path and Path(path).exists():
        # `or {}` handles an empty YAML file, which safe_load returns as None.
        _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    cfg.validate()
    return cfg
