# Forward test: analysis plan

Written on 2026-12-14, day 4 of the subscription setup, before any result could mean anything.
Follow it as written. Anything decided after looking at the numbers is a new idea to test on new
days, not a result.

## What is being tested

Every trading morning, about 25 minutes before the open, the agents score the scanner's 100
candidates from 0 to 100 on how well each should do against SPY from today's open to today's
close. No trades are made. Everything is saved in `forward.db` before the open; a score saved
after the open is thrown away and a missed day stays missed.

| Agent | Table | Setup name (since 2026-12-08) | Role |
|---|---|---|---|
| Main agent | `forecast` | `claude-opus-5-5/medium/sub-f4f06432` | **The test.** The only one with a verdict. |
| Averaged agent | `forecast` + `forecast_runs` | same as main | Side test: the main answer plus 2 more, averaged per stock. |
| Web agent | `forecast_web`, `web_search` | `claude-opus-5-5/medium/sub-web-908215c0` | Side test: web search, may add up to 5 stocks. |
| Learning agent (since 2026-12-18) | `forecast_learn`, `lesson_book`, `day_return` | `claude-opus-5-5/medium/sub-learn-d615cd4a` | Side test: the main question plus a lesson book rewritten every 5 days from past results. |

Also kept: the morning numbers of every candidate (`scan`), the bid/ask spreads looked up for the
entry/exit versions (`spread`), and each picked stock's industry (`industry`).

Days recorded with the API before 2026-12-08 (Dec 3, 4, 7) belong to other setups. The report
leaves them out. Do not mix them in.

Run the analysis with:

```
python -m openbell forward --report
```

Each section below matches a section of that report. To look into a single day (which stocks each agent picked, how each
did, and where the agent placed the day's best and worst movers):

```
python -m openbell forward --report --day 2026-12-11
```

A single day is for understanding, never for judging: one day is noise.

## 1. Data health (check first, every time)

Before reading any result:

- **Missed days.** "Sessions missed" in the report, and why (`forward.log`; the PC asleep or
  offline at 14:45-16:30 Israel time is the usual cause). A few are fine; many in a row are not.
- **Every answer saved before the open.** `made_at` is earlier than the open (the code refuses
  later ones; check nothing slipped).
- **Stocks without prices.** "stock-days without prices" should stay near 0.
- **One setup only.** The header names the setup; other setups are listed as left out.
- **Scores spread out.** Each day's scores should cover the range, not cluster at 50.
- **All four agents answered.** `forecast`, `forecast_runs` (2 answers), `forecast_web` and
  `forecast_learn` have rows for each recorded day (`forecast_learn` from Dec 18).
- **Lesson books on time.** `--lessons`: the first book after 10 finished days, then one about
  every 5. Each lesson's evidence names a table row with at least 15 stocks; a lesson that cites
  one stock or one day is a broken reflection.

If the data is broken, stop and fix that first. No result from broken data counts.

## 2. The verdict: once, on the first 120 recorded days

Fixed before day 1 (`verdict` in `forward.py`). Judged once, on the first 120 recorded days of the
main setup, which is about early to mid June 2027. Both must hold:

1. Mean daily rank correlation between score and open-to-close return, with **t of at least 2**.
2. **Top 5 minus SPY, after 0.08% a day in costs, above 0.**

PASS or FAIL is final. Interim numbers are noise until then, whatever they show. Never stop early,
change the prompt, the model, the scanner or the settings because of them: a change starts a new
setup and a new count of 120.

## 3. Where the result comes from

From the "Same day" section:

- **All candidates minus SPY.** Did the scanner's 100 beat the market on their own?
- **Top 5 minus all candidates.** The agent's own contribution. This is what the agent is for.
- **Gate approved minus rejected.** Does the gate's filter help?

If the money comes only from the list, the agent is not needed: the list alone would do.

## 4. Yardsticks: the agent against simple rules

"Simple rules" section: the top 5 by a single morning number (gap, pre-market volume, yesterday's
volume, 3-month strength, 5-day move, the scanner's own order) and "any 5" (the average of all
candidates).

- The key column is **agent minus the rule**. Positive means the agent did better.
- If a one-line rule does as well as the agent, the agent adds nothing.
- With 8 rules, one will look good by luck. Only a large difference that repeats month after
  month counts.

## 5. The side tests

- **Averaged agent.** "two answers agree" measures the noise between answers. "minus the main
  agent" says whether averaging 3 answers ranks better than one.
- **Web agent.** Its rank correlation and top 5 minus the main agent's, and whether the stocks it
  adds itself beat SPY.

- **Learning agent** (written Dec 17 2026, before its first day). "Learning agent" section.
  - Judge it on **the days with a lesson book only** ("Days with a lesson book only"): before the
    first book (expected on Dec 23, once the main setup has 10 finished days) it is just a fourth
    answer to the main question. That leaves about 110 of the main test's 120 days; judge it at the same time as the main test, by the same two measures (rank
    correlation and top 5 minus SPY), as a difference from the main agent with its t.
  - Lessons help if that difference is positive with t of at least 2. Near zero means the lessons
    change nothing; clearly negative means they teach it noise.
  - Read the books (`--lessons`) at each interim look: lessons that flip from book to book are
    noise; a lesson that survives several books with growing evidence is the interesting kind.
  - The books themselves are input for the next version of the agent's instructions after day
    120, whatever the verdict, but a lesson is a new idea until tested on new days.

They never change the verdict. A side test that is clearly and steadily better than the main
agent becomes the candidate for the next 120-day test.

## 6. Robustness: is it real or luck?

"Robustness of the main agent" section. Fixed on 2026-12-14, before the results meant anything.

1. **Without the luckiest days.** The result without the best day and without the best 3 days,
   the median day, and how many days beat SPY. A real edge stays positive without its best day;
   one that collapses was luck (one stock, one day).
2. **Score staircase.** Each day's 100 stocks in 5 groups by score, each minus SPY. With real
   skill each group does a little better than the one below ("steps up: 4 of 4"), and "highest
   minus lowest" is positive with a meaningful t. One lucky group with the rest jumbled is chance.
3. **Sectors.** How often 3 or more of the top 5 come from one sector, and the split of the result
   into **the sector bet** (their sector funds minus SPY) and **the stock picking** (the stocks
   minus their sector funds). If the sector bet explains it, one sector fund would have done the
   same without the agent. Sectors come from Finnhub's industry, mapped to the SPDR funds (XLK,
   XLF, XLV, XLY, XLP, XLC, XLI, XLB, XLE, XLU, XLRE); the mapping is approximate.
4. **Market direction.** The top 5 on days SPY rose and on days it fell. An agent that wins only
   on down days is a different strategy ("defensive when the market falls"); know which it is.
5. **The agent's reasons.** The top 5 picks grouped by the theme of their reason (defensive,
   bounce, momentum, earnings, analyst, company news), each minus SPY. Grouped by keyword, so it
   is approximate. This is the most useful input for the next version of the agent's
   instructions, not evidence on its own.

## 7. Entry and exit timing

"Entry/exit versions" section, the same top 5 traded other ways:

- **main:** buy at the open, sell at the close (the test).
- **A:** buy 15 minutes after the open. **B:** buy only above the first 15 minutes' high.
  **D:** buy pre-market, the minute after the scores. These pay half the real bid/ask spread.
- **C:** buy at the open with a stop 5% below entry.

If the agent ranks well, this shows the most practical way to trade it.

## 8. The trap of many numbers

The report has dozens of numbers: 4 agents, 8 rules, 5 versions, 5 robustness checks. Among that
many, some will always look great by chance.

- **Only the main test is a verdict.**
- Anything else that looks good is a **new idea**. It must be written down in advance and tested
  again on new days before it counts.
- Prefer results that agree across sections (for example, a positive verdict, a rising staircase,
  and a result that survives without the best day) over any single striking number.

## 9. Decisions after day 120

| Result | Decision |
|---|---|
| **PASS** | Move to the paper account with the main version, small at first. Keep recording. |
| **FAIL, but a side test was clearly and steadily better** | A new 120-day test with that side test as the main agent, its pass test written down before day 1. |
| **FAIL everywhere** | Drop the idea of an agent picking stocks. Keep the paper money in SPY. |

A PASS shows ranking skill on paper. It is not yet proof of beating SPY with real trading.

## Interim looks

Looking at the report along the way is fine, for data health (section 1) and for understanding.
Suggested points: days 20, 40, 60, 90 and 120. At those points:

- Check section 1 first.
- Read sections 3 to 7 as early signs only, and write down what you see with the date.
- Make no decision about the main test before day 120.
