# OpenBell

An autonomous **paper-trading** agent for the US cash session. It wakes up for every
NYSE trading day, streams real-time prices while the market is open, trades two
rule-based strategies under hard risk limits, and has an LLM agent that plans the
day before the open and reviews it after the close.

No real orders are ever sent. Fills are simulated inside the app against live prices.

## How it is put together

```
            before the open                 9:30-16:00 New York                after the close
 daily bars ──► Agent (LLM) ──► DayPlan ──► Engine (rules + risk + paper broker) ──► Agent review
                                              ▲
              Alpaca websocket + REST polling ┘  ticks + 1-minute bars
```

| Layer | File | What it does |
|---|---|---|
| Schedule | `market_calendar.py` | NYSE sessions: weekends, holidays, half-days, daylight saving |
| Data | `alpaca.py` | Daily/minute history over REST, live trades and bars over websocket, auto-reconnect |
| Live feeds | `feeds.py` | Streams the names that need it most, polls the rest of the watchlist every 5 s |
| Scanner | `scanner.py`, `finnhub.py` | Picks the daily watchlist from the 400 most liquid stocks |
| Engine | `engine.py` | Strategies, position sizing, limits, stops/targets, simulated fills. Deterministic |
| Agent | `agent.py` | Pre-market plan and post-close review. Can only *reduce* what the engine may do |
| Journal | `journal.py` | SQLite: positions, cash, trades, events, equity curve. Survives restarts |
| Runner | `runner.py` | The loop: wait for the session, prepare, trade, review, repeat |
| Dashboard | `api.py`, `dashboard.html` | Read-only status page, works on a phone |
| Charts | `charts.py` | Candles, volume, EMA 20/50 and VWAP for any ticker on the dashboard |

**Why the LLM is not in the price loop.** A model call takes seconds and is not
repeatable; a stop has to act on the next tick, every time. So rules own execution,
and the agent owns judgement: market regime, a risk multiplier between 0 and 1, and
which symbols may trade. Its reply is parsed and clamped, and if the call fails the
engine uses the default plan. The limits in `config.yaml` hold whatever the model says.

## The scanner

Each morning, about 25 minutes before the open, the app chooses that day's watchlist:

1. **Universe (weekly).** Every tradable NYSE/Nasdaq common stock from Alpaca, cut to the
   400 most liquid (price at least $10, average daily dollar volume at least $50M).
2. **Numeric scan (daily).** Two lists, interleaved by rank:
   - `SWING`: the engine's own trend-pullback setup is present and the stock has beaten SPY
     over three months; ranked by that relative strength.
   - `INTRADAY`: in play today, by any of: gapping up at least 1% before the open on real
     pre-market volume; a company headline since the previous close; or unusual volume or
     range yesterday. Ranked by gap size (in ATRs), pre-market volume, fresh news, then
     yesterday's activity. No three-month strength test here.

   Stocks gapping down more than half an ATR are dropped from both lists (long only).
   Pre-market prices come from Alpaca's full-market bars, which the free plan serves once
   they are 15 minutes old. If that data or the news feed is unavailable, the scan uses
   what is left and says so in the activity log.
3. **Enrichment.** Up to four headlines from the last 48 hours (one bulk pull of Alpaca
   news), plus the next earnings date and a profitability flag (Finnhub, optional).
4. **Agent gate.** The agent approves or discards each of the 45 candidates with a reason.
   It is told to reject on concrete problems (offering, legal trouble, guidance cut, thin
   hype) and that no news is not a reason to reject. If the agent is off or fails, the
   top-ranked candidates are used.
5. **Watchlist.** Symbols with open positions first, then approved candidates by rank, up
   to 45 names plus SPY. The top 29 stream in real time and the rest are polled (see
   below).

Being on the watchlist triggers nothing. Entries still need the strategy rules below.
Swing entries are also blocked within 3 sessions of an earnings report.

Every candidate is stored in the `scan` table with its metrics, headlines, decision and
reason. Later runs fill in its next-day and 5-day move, and the dashboard shows the
average for approved versus rejected names, so you can check whether the gate adds value.

## Live data: streamed and polled names

Alpaca's free websocket takes 30 symbols. To watch more, the app gets prices in two ways:

| | Streamed (websocket) | Polled (REST) |
|---|---|---|
| Names | SPY plus up to `feed.stream_limit` (29) | the rest of the watchlist |
| Trades | every trade, as it happens | the latest trade, every `feed.poll_seconds` (5 s) |
| 1-minute bars | right after each minute | a few seconds after each minute |

Both kinds of event go into the same engine calls, so the strategies and limits are the
same for every name. Each poll is one request for all polled names (up to 200), plus a few
bar requests a minute: about 16 requests a minute against the free plan's 200.

Which names stream is decided again every second:

1. **Open positions** always stream, because a stop needs every tick. When a polled name
   is bought, it moves to the stream within a second.
2. **Names that can still enter today** come next: an unused ORB attempt before the
   entry cutoff (an hour before the close), or an untried swing trigger.
3. **Everything else** (attempt used, nothing left to do) is polled.

Within each group, names already streaming keep their place and the scan's rank decides
the rest, so names do not flip back and forth. Every move is written to the activity log,
the status bar shows how many names are live and polled, and the watchlist has a **Data**
column (`live` or `every 5s`).

The cost of polling is a few seconds of delay. An ORB entry on a polled name is decided
a few seconds after the minute closes, and still fills at that bar's close. A swing entry
sees the trigger crossed up to 5 s late. If polling keeps failing for `feed.stale_seconds`,
entries are blocked, as they are when the stream goes silent.

On the paid `sip` feed there is no symbol cap. Set `feed.stream_limit` to at least
`scanner.max_watchlist` and nothing is polled.

## Charts

Click any ticker on the dashboard (positions, watchlist, scan, trades, activity) to open
its price chart. You can also type a symbol in the chart's box, or open
`http://127.0.0.1:8000/#chart=NVDA`. Use the 1D, 5D, 1M, 6M and 1Y buttons to change the range.

| Range | Candles | Lines |
|---|---|---|
| 1D | 5-minute, today's (or the last) session | EMA 20, EMA 50, session VWAP |
| 5D | 15-minute, last 5 sessions | EMA 20, EMA 50, session VWAP |
| 1M, 6M, 1Y | daily | EMA 20, EMA 50 |

- Volume bars sit under the candles with a 20-bar average line.
- Green arrows mark this app's paper entries and red arrows its exits.
- Dotted lines show the open position's entry, stop and target, today's swing trigger,
  and the opening range on intraday charts.
- The legend shows open, high, low, close, volume and the indicator values under the cursor.
- The EMA periods are the swing strategy's, so the lines are the ones the engine trades on.

Charts are drawn with TradingView's open-source
[Lightweight Charts](https://github.com/tradingview/lightweight-charts) library, loaded
from a CDN. Live charts use Alpaca's full-market (SIP) bars, which the free plan serves
once they are 15 minutes old, so **live charts end 16 minutes ago** and say so. If your
account cannot read SIP, charts fall back to the configured feed (IEX), whose volume is
only one exchange's share.

Under `sim --serve`, charts show the synthetic prices. Intraday bars exist only for
days a symbol was on the watchlist.

Each chart costs one Alpaca request. It is cached for 60 s (intraday) or 10 min (daily),
and an open chart refreshes once a minute. Charts are for display only: the engine never
reads them.

## Strategies (long only)

- **ORB, intraday.** First 1-minute close above the 15-minute opening range, above
  session VWAP, on heavier-than-average volume. Stop at the range low (capped at
  0.5 daily ATR), target 2R, one attempt per symbol per day, no entries in the last
  hour, flat 10 minutes before the close (half-days included).
- **SWING, multi-day.** Uptrend (close above EMA50, EMA20 above EMA50) with a
  pullback toward EMA20. Buy-stop above yesterday's high, skipped if price gaps too
  far past it. Stop 2 ATR, then a 3 ATR trail from the highest close. Exits at the
  open after a close below EMA50 or after 30 days.

**Slots.** At most `risk.max_positions` (15) positions are open at once, and at most
`risk.max_swing_positions` (6) of them are swing. Swing entries can start at 9:35 and ORB
entries only after the opening range ends at 9:45. Swing positions also stay open for days.
Without their own cap, swing positions would fill every slot before an ORB breakout could
use one. Above the cap, new swing signals are skipped with "max swing positions" in the
activity log. Open swing positions are not sold to make room.

These are sensible, well-known rule sets, not a proven edge. Treat the first
months of paper results as the test.

**Variants for replay experiments.** Two switches change one rule each. The defaults are
the rules above:

| Setting | Default | Alternative |
|---|---|---|
| `intraday.exit` | `target` (sell at 2R) | `trail`: no target. Once the high since entry is `trail_start_r` above the entry, the stop follows `trail_r` below that high (checked each minute bar). `close`: no target, held until the stop or the end-of-day flatten |
| `swing.entry` | `pullback` | `breakout`: uptrend closing within `breakout_near_atr` ATR of its `breakout_days` high; buy-stop one cent above that high. `meanrev`: RSI(2) mean reversion after Connors: yesterday closed above its `trend_sma`-day average with RSI(`rsi_period`) under `rsi_entry`; buy at market after the opening wait, sell at the next open after a close above the `exit_sma`-day average or at `max_hold_days`; `stop_atr` is a disaster stop with no trail and no EMA exit |
| `intraday.mode` | `classic` | `in_play` (replay only): stocks-in-play ORB, after Zarattini, Barbon & Aziz (2024). Each day the `in_play_top` universe names with the highest opening volume against their last `in_play_lookback` sessions may trade ORB; no other name may. Buy-stop one cent above the opening-range high if the range closed above its open; stop `in_play_stop_atr` ATR below the entry (`in_play_stop: atr`) or one cent under the range low (`range`). Use with `opening_range_minutes: 5` and `exit: close` (no target, flat at the close) |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # Alpaca keys (free paper account); Anthropic and Finnhub keys are optional
python -m openbell doctor   # checks every outside service with your keys; paste the report if anything fails
python -m pytest -q         # no keys or network needed
python -m openbell sim --days 20 --serve    # no keys needed: synthetic data + dashboard
python -m openbell run      # live sessions, paper only; dashboard on http://127.0.0.1:8000
```

Run `doctor` while `run` is stopped. The free plan allows one stream connection per
account, so with `run` holding it, doctor's stream check fails.

`run` is meant to stay up (systemd, Docker, a small VPS). It sleeps until 25 minutes
before each open. If it restarts mid-session it rebuilds VWAP and the opening range
from today's bars and restores positions, cash and the day's counters from SQLite. It
also keeps that morning's watchlist and plan (no new scan, no new agent call), and a
swing trigger already reached earlier in the day counts as missed rather than being
bought late.

`python -m openbell replay --start 2026-09-01 --end 2026-10-30` runs the same engine
over real historical minute bars. Do this before trusting any setting. A replay uses the
numeric scan only: past headlines and agent decisions are not reproduced. The universe is
rebuilt every week from the 45 days before it, as the live build would have done then,
not from today's most liquid stocks. Alpaca lists only stocks still active today, though,
so names delisted since then are missing, which still flatters the result a little.

Downloaded bars are kept in `bars_cache.db`, so a second replay over the same days
downloads nothing (`--cache ""` turns this off). Cached prices are split-adjusted as of
the day they were downloaded; delete the file to start fresh.

## Forward test of the agent

`python -m openbell forward` asks whether the agent can rank stocks, without trading. Start
it up to 4 hours before the open. It waits until 25 minutes before, runs the live scan and
gate on up to 100 candidates (the live app keeps 45), then has the agent score each one from 0
to 100 against the others, on how well it should do against SPY from today's open to today's
close. Scores go to `forward.db`; the paper account is not touched. Scores that
arrive after the open are thrown away, and a missed day stays missed.

`python -m openbell forward --report` shows the results so far, and `--dry-run` scores now and
saves nothing. `--lessons` lists the learning agent's lesson books. `--report --day 2026-12-11` shows one recorded day in detail: each agent's top 5 with
scores, returns and reasons, the web agent's searches, the simple rules, and the day's best and
worst candidates with the main agent's place for them (returns appear 20 minutes after the close). The pass test was fixed before day 1 and is judged once, on the first 120
recorded days: the daily rank correlation between score and return needs t of at least 2, and
the top 5 must beat SPY on average after 0.08% a day in costs. Changing the model, effort,
scoring prompt, scanner or swing settings starts a new count. A pass shows ranking skill, not
proof of beating SPY.

The report also shows how the same top 5 would have done with other entries and exits, fixed
before day 1: A buys 15 minutes after the open, B buys only above the high of the first 15
minutes (not in the last hour), C buys at the open with a stop 5% below entry. D, added on day 2, buys in the pre-market at
the first minute after the scores are saved (about 21 minutes before the open). All sell at
the close. Each is measured against SPY over the minutes it holds the stock, after costs. They
are side measures and do not affect the verdict.

Beating SPY alone does not show the agent is useful: the scanner's list may beat SPY whatever
the order. So the report also runs simple one-line rules on the same candidates and days, using
the numbers the scanner saved that morning in the `scan` table (gap, pre-market volume,
yesterday's volume, 3-month strength, 5-day move, the scanner's own order; plus "any 5", the
average of all candidates). For each it shows the rank correlation, its top 5 minus SPY after
costs, and the agent minus the rule on the same days. If a rule does as well as the agent, the
agent adds nothing. With 8 rules one will look good by luck, so only a large, steady
difference counts. Side measures, not in the verdict.

The report also checks whether the main agent's result is real or luck (robustness, side
measures fixed on Dec 14 2026): the result without its best days and the median day; a score
"staircase" (each day's stocks in 5 groups by score, each against SPY); how much of it is a
sector bet (sector funds minus SPY) and how much stock picking (stocks minus their sector funds,
sectors from Finnhub, kept in the `industry` table); up against down market days; and the
themes of the agent's reasons. How to read all of it, and what to decide after day 120, is in
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

Costs: a trade at the official open or close is an auction, one price for everyone, so it
crosses no bid/ask spread; each such trade is charged 0.02% (the test's 0.08% = 4 trades: buy
the stock, sell SPY, and the reverse). A trade at any other minute (A, B and D buying, C's stop
selling, and the SPY trade beside it) pays half the real quoted spread at that minute, from
Alpaca's SIP quotes, never less than 0.02%. The spreads looked up are kept in the `spread`
table of `forward.db`. On Dec 3 2026 half the spread of the top names was about 0.05-0.17% at
9:45, against 0.0035% for SPY.

A second agent ("agent + web", added on day 2) runs at the same time on the same 100
candidates. It has the same scoring prompt plus Claude's web search tool (at most 10 searches),
and may add up to 5 stocks of its own from the liquid universe. It is saved separately
(`forecast_web` table, its own setup id), and a failure or a late answer never touches the main
test. The report shows its rank correlation and top 5, the difference from the main agent on
the same days, and how its added stocks did against SPY. Its model is `WEB_MODEL` in
`forward.py`. Every search it makes is kept in the `web_search` table: the query, and the
title, URL and age of each result (the page text comes back encrypted and is not kept).

An averaged agent (added on day 2): at the same moment, the main agent is asked the same
question 2 more times. The extra answers go to the `forecast_runs` table (run 2 and 3; run 1 is
the main answer in `forecast`), and only beside a saved main answer. The report averages each
stock's score over the 3 answers and shows how much the answers agree, the averaged agent's
rank correlation and top 5, and the difference from the main agent on the same days. Why: one
answer is noisy. On Dec 4 2026, 4 answers to the same input agreed at a rank correlation of
0.60 on average and shared only 2 of their top 5. Averaging 3 should make any real skill about
17% stronger; it cannot create skill. Extra cost about $0.34 a day.

A learning agent (added on Dec 17 2026): the main agent's question plus a lesson book, saved to
`forecast_learn` with its own setup name (`learn-`) and the version of the book it was given.
Every 5 recorded days, once 10 days are finished, a reflection call reads how the scored stocks
did against SPY on past days (up to 60): tables by score group, by each morning number (in 5
groups), by kind, earnings, news, profitability and gate, and by the theme of the agent's reason,
each with t over days; plus the 12 worst high scores and 12 best low scores as examples. It
rewrites the book: at most 8 lessons, each about something known before the open and resting on
at least 15 stocks (fewer are dropped by the code); an empty book is a valid answer. Books are
kept in `lesson_book`, the returns it read in `day_return`. Only days before today whose session
is over are read, so nothing comes from the future. It runs while the morning run waits, so it
never delays the main test; if it is late, the learning agent uses the previous book. The main
agent never sees the book, so the learning agent minus the main agent, on days with a book,
measures the lessons alone. `python -m openbell forward --lessons` lists every book. Why
lessons from many stocks and not from each miss: a single day's return is mostly noise, and a
model asked why one stock fell will always find a story. A trial on 6 days (Dec 17) wrote no
lessons and named the patterns to recheck, which is the intended behaviour.

How the agents are asked (`TRANSPORT` in `forward.py`): since Dec 8 2026 through Claude Code
without a screen (`claude -p`) on the user's Claude plan, not through the paid API. Each call
replaces Claude Code's own instructions with the agent's, offers no tools (only web search for
the web agent), runs in an empty folder and has `ANTHROPIC_API_KEY` removed, so the plan is used.
The login is `CLAUDE_CODE_OAUTH_TOKEN` in `.env` (made once with `claude setup-token` in a normal
terminal), or else the `claude /login` session. A morning (gate, 3 answers, web agent) used about
10% of a Pro plan's 5-hour limit on Dec 7; the learning agent adds one scoring call a day and a
short reflection every 5 days. Claude Code's web search is done by a small model that
summarises the results, so the web agent differs from the API one. The transport is part of the
setup name (`sub-`): answers through the API and the plan never mix, and a failed call is a missed
day, never retried through the other. `TRANSPORT = "api"` switches back.

On the development PC a Windows task named "OpenBell forward test" starts it on weekdays at
14:45 Israel time and writes to `forward.log`. In PowerShell:
`Disable-ScheduledTask "OpenBell forward test"` and `Enable-ScheduledTask "OpenBell forward test"`
turn it off and on, and `Stop-ScheduledTask` / `Start-ScheduledTask` stop or start today's run.

## What has and has not been verified

- Verified here: the engine, risk limits, calendar, journal, restart recovery, plan
  parsing, the scanner logic, the pre-market flow against stubbed services, the
  simulation and the dashboard (tests plus a rendered run).
- The Alpaca, Finnhub and websocket client code is tested against a local stand-in server
  written from the published protocols (`tests/fake_services.py`).
- **Not run against the real services** from the build environment, which could not reach
  them. `python -m openbell doctor` is the real check: it tests your keys, the market clock,
  the stock list, full-market history, pre-market bars, latest trades (polling), news, the 30-symbol stream limit,
  Finnhub and the agent model, and prints a report with no keys in it. The build environment could not reach them and had no keys.
  They follow the published protocols, but watch the first live session.
- The simulation uses random-walk prices. It proves the plumbing; its P&L means nothing.

## Known limits

- The free Alpaca stream carries **IEX trades only**, a small share of total volume.
  Prices are real-time but sparse in quiet names, and volume filters see IEX volume.
  The paid `sip` feed fixes this (`feed.feed: sip`). The free stream allows 30 symbols;
  watchlist names past that are polled, with prices up to 5 s old.
- Simulations and replays play every name from minute bars and do not model the polling
  delay, so they are slightly kinder to polled names than a live session.
- Fills are idealised: last trade price plus fixed slippage, no queue, no partial fills.
- Long only, US equities only, no pre-market or after-hours trading.
- The scan runs once, before the open. Its pre-market picture is 15 minutes old, and it
  does not rescan during the session.
- Simulations and replays have no pre-market data or headlines, so their intraday list
  rests on yesterday's activity only.
- Whether pre-market bars, Alpaca news and Finnhub's earnings calendar are included on
  free keys was not confirmed; `doctor` tells you. If one is refused, the scan carries on
  without it.
- An open swing position is not closed ahead of its earnings date; only new entries are blocked.
- The dashboard has no login. Keep it on localhost or behind a VPN/tunnel.
- Live charts lag 16 minutes (free full-market data) and need internet access for the chart library.
