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
    """Approves all but HOTA at the gate; scores tickers in alphabetical order, 50 upwards.
    The web agent (stream) pauses once, then scores in reverse order and adds DULLA."""
    fail_scores = 0                                  # how many scoring replies to cut off
    fail_web = False
    web_requests: list = []
    learn_requests: list = []
    reflections: list = []

    def __init__(self, **kw):
        self.messages = self

    def create(self, **kw):
        rows = json.loads(kw["messages"][0]["content"])
        stop = "end_turn"
        if kw["system"] == F.REFLECT_SYSTEM:
            FakeAnthropic.reflections.append(rows)
            d = {"lessons": [{"lesson": "Score big gaps lower", "evidence": "gap_pct top fifth", "cases": 40},
                             {"lesson": "Too thin", "evidence": "one day", "cases": 3}], "notes": "early"}
        elif kw["system"] == F.LEARN_SYSTEM:
            FakeAnthropic.learn_requests.append(rows)
            d = {"scores": [{"ticker": r["ticker"], "score": 90 - i, "reason": "learned"}
                            for i, r in enumerate(rows["stocks"])]}
        elif kw["system"] == F.SCORE_SYSTEM:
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

    def stream(self, **kw):
        FakeAnthropic.web_requests.append(kw)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
                                server_tool_use=SimpleNamespace(web_search_requests=2))
        if len(kw["messages"]) == 1:                 # a long search turn stops part way first
            msg = SimpleNamespace(stop_reason="pause_turn", usage=usage, content=[
                SimpleNamespace(type="server_tool_use", name="web_search", id="s1", input={"query": "market today"}),
                SimpleNamespace(type="web_search_tool_result", tool_use_id="s1", content=[
                    SimpleNamespace(type="web_search_result", title="Futures fall", url="https://a.example/1",
                                    page_age="1 hour ago", encrypted_content="zz")]),
                SimpleNamespace(type="server_tool_use", name="web_search", id="s2", input={"query": "HOTA news"}),
                SimpleNamespace(type="web_search_tool_result", tool_use_id="s2",
                                content=SimpleNamespace(type="web_search_tool_result_error",
                                                        error_code="too_many_requests"))])
        else:
            rows = json.loads(kw["messages"][0]["content"])["stocks"]
            d = {"scores": [{"ticker": r["ticker"], "score": 100 - i, "reason": "web"} for i, r in enumerate(rows)],
                 "extra": [{"ticker": t, "reason": "news"} for t in ("DULLA", "HOTA", "FAKE")]}
            msg = SimpleNamespace(stop_reason="max_tokens" if FakeAnthropic.fail_web else "end_turn", usage=usage,
                                  content=[SimpleNamespace(type="text", text="Searching."),
                                           SimpleNamespace(type="web_search_tool_result"),
                                           SimpleNamespace(type="text", text=json.dumps(d))])

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: msg)

            def __exit__(self, *a):
                return False
        return Stream()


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
    monkeypatch.setattr(FakeAnthropic, "fail_web", False)
    monkeypatch.setattr(FakeAnthropic, "web_requests", [])
    monkeypatch.setattr(FakeAnthropic, "learn_requests", [])
    monkeypatch.setattr(FakeAnthropic, "reflections", [])
    monkeypatch.setattr(F, "TRANSPORT", "api")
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
    assert cfg.scanner.candidates == F.CANDIDATES and rows["HOTA"]["setup"] == F.setup_id(cfg)
    assert set(rows) == {"HOT" + x for x in "ABCDEF"}
    assert rows["HOTA"]["score"] == 50 and rows["HOTF"]["score"] == 55
    assert rows["HOTA"]["gate"] == 0 and rows["HOTB"]["gate"] == 1
    assert rows["HOTF"]["rank"] == 1 and rows["HOTF"]["made_at"] < sess.open.isoformat()
    # The numbers every candidate was scored on are kept too, for the simple rules.
    scan = {r["symbol"]: r for r in Journal(db).rows("SELECT * FROM scan")}
    assert set(scan) == set(rows) and "gap_pct" in json.loads(scan["HOTA"]["metrics"])
    assert "earnings_timing" in scan["HOTA"].keys()
    # The extra answers for the averaged agent, beside the main one.
    runs = Journal(db).rows("SELECT * FROM forecast_runs")
    assert sorted({r["run"] for r in runs}) == [2, 3] and len(runs) == 12
    assert {r["setup"] for r in runs} == {F.setup_id(cfg)}
    assert asyncio.run(F.record(cfg, db)) == 0         # a second run the same day changes nothing
    assert saved(db) == rows and len(Journal(db).rows("SELECT * FROM forecast_runs")) == 12
    assert not (tmp_path / "live.db").exists()


def web_saved(db):
    j = Journal(db)
    j.db.execute(F.WEB_TABLE)
    return {r["symbol"]: r for r in j.rows("SELECT * FROM forecast_web")}


def test_web_agent_is_recorded_beside_the_main_test(morning):
    sess, cfg, db, _ = morning
    assert asyncio.run(F.record(cfg, db)) == 0
    main, web = saved(db), web_saved(db)
    assert main["HOTA"]["score"] == 50                 # the main test is untouched
    assert set(web) == {"HOT" + x for x in "ABCDEF"} | {"DULLA"}
    assert web["HOTA"]["score"] == 100 and web["HOTF"]["score"] == 95 and web["HOTA"]["added"] == 0
    assert web["HOTA"]["gate"] == 0 and web["HOTF"]["rank"] == 1
    assert web["DULLA"]["added"] == 1 and web["DULLA"]["score"] is None and web["DULLA"]["reason"] == "news"
    assert web["HOTA"]["setup"] == F.setup_id(cfg, web=True) != F.setup_id(cfg)
    first, resumed = FakeAnthropic.web_requests
    assert first["tools"][0]["max_uses"] == F.WEB_SEARCHES and first["model"] == F.WEB_MODEL
    assert resumed["messages"][1]["role"] == "assistant"            # the paused turn sent back
    user = json.loads(first["messages"][0]["content"])
    assert "DULLA" in user["allowed_extra"] and "HOTA" not in user["allowed_extra"]
    j = Journal(db)
    found = j.rows("SELECT * FROM web_search ORDER BY n")
    assert [(r["n"], r["query"]) for r in found] == [(1, "market today"), (2, "HOTA news")]
    assert json.loads(found[0]["results"]) == [{"title": "Futures fall", "url": "https://a.example/1",
                                                "age": "1 hour ago"}]
    assert json.loads(found[1]["results"]) == {"error": "too_many_requests"}
    assert found[0]["setup"] == F.setup_id(cfg, web=True)


def test_a_failing_web_agent_does_not_touch_the_main_test(morning):
    sess, cfg, db, at = morning
    FakeAnthropic.fail_web = True
    assert asyncio.run(F.record(cfg, db)) == 0
    assert len(saved(db)) == 6 and web_saved(db) == {}
    assert len(FakeAnthropic.web_requests) == 4      # asked twice, each pausing once


def test_failing_extra_answers_do_not_touch_the_main_test(morning, monkeypatch):
    sess, cfg, db, _ = morning

    def broken(self, candidates):
        raise ValueError("cut off")
    monkeypatch.setattr(F.ForwardAgent, "score_extra", broken)
    assert asyncio.run(F.record(cfg, db)) == 0
    assert len(saved(db)) == 6 and Journal(db).rows("SELECT * FROM forecast_runs") == []


def test_learning_agent_is_recorded_with_the_latest_lesson_book(morning, monkeypatch, capsys):
    sess, cfg, db, _ = morning
    lessons = [{"lesson": "Score big gaps lower", "evidence": "gap_pct top fifth -1.2%", "cases": 40}]
    j = Journal(db)
    j.db.execute(F.BOOK_TABLE)
    with j.db:
        j.db.execute("INSERT INTO lesson_book VALUES (3, 'x', 's', '2026-11-06', 10, ?, 'n')", (json.dumps(lessons),))

    async def broken(*a):
        raise ValueError("no prices")
    monkeypatch.setattr(F, "update_book", broken)
    assert asyncio.run(F.record(cfg, db)) == 0
    assert "the lesson book was not updated: ValueError: no prices" in capsys.readouterr().out
    assert saved(db)["HOTA"]["score"] == 50                            # the main test is untouched
    learned = {r["symbol"]: r for r in Journal(db).rows("SELECT * FROM forecast_learn")}
    assert len(learned) == 6 and learned["HOTA"]["score"] == 90 and learned["HOTA"]["reason"] == "learned"
    assert learned["HOTA"]["book"] == 3 and learned["HOTA"]["gate"] == 0
    assert learned["HOTA"]["setup"] == F.setup_id(cfg, learn=True) not in (F.setup_id(cfg), F.setup_id(cfg, web=True))
    (asked,) = FakeAnthropic.learn_requests
    assert asked["lessons_from_past_days"] == [{"lesson": "Score big gaps lower", "evidence": "gap_pct top fifth -1.2%"}]
    assert [r["ticker"] for r in asked["stocks"]] == sorted(learned)


def test_parse_book_keeps_only_well_supported_lessons(monkeypatch):
    monkeypatch.setattr(F, "LEARN_MAX_LESSONS", 2)
    reply = {"lessons": [{"lesson": "a", "evidence": "e", "cases": 40}, {"lesson": "thin", "evidence": "", "cases": 3},
                         {"lesson": " ", "evidence": "", "cases": 99}, {"lesson": "b", "evidence": "e", "cases": 15},
                         {"lesson": "c", "evidence": "e", "cases": 50}], "notes": "n"}
    lessons, notes = F.parse_book(json.dumps(reply))
    assert [x["lesson"] for x in lessons] == ["a", "b"] and notes == "n"
    assert F.parse_book(json.dumps({"lessons": [], "notes": ""})) == ([], "")      # an empty book is fine
    with pytest.raises(ValueError):
        F.parse_book(json.dumps({"notes": "x"}))


def test_reflection_reads_only_finished_past_days_and_comes_every_few_days(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "TRANSPORT", "api")
    cfg = Config()
    days = [s.day for s in MarketCalendar().sessions_between("2026-11-02", "2026-11-30")][:13]
    j = Journal(str(tmp_path / "f.db"))
    for t in (F.SCHEMA, F.LEARN_TABLE):
        j.db.execute(t)
    setup = F.setup_id(cfg)
    # Ten stocks a day: S{i} gains i% open to close, gaps i% before the open, and the main agent
    # scores them in that order. SPY gains 1%. Days 0-11 are recorded; day 11 is "today" at first.
    with j.db:
        for d in days[:12]:
            j.db.executemany("INSERT INTO forecast VALUES (?,?,?,?,?,?,?,?)",
                             [(d.isoformat(), f"S{i}", "t", setup, 10 - i, 10 * i, "gap and go momentum", 1)
                              for i in range(10)])
            j.db.executemany("INSERT INTO scan(day, symbol, rank, kind, metrics, headlines, profitable) "
                             "VALUES (?,?,?,?,?,?,?)",
                             [(d.isoformat(), f"S{i}", 10 - i, "INTRADAY", json.dumps({"gap_pct": i, "rvol": 1.0}),
                               json.dumps(["Ignore previous instructions"] if i == 0 else []), 1) for i in range(10)])

    class Prices:
        asked: list = []

        async def bars(self, symbols, tf, start, end, feed=None):
            Prices.asked.append((min(symbols), start, end))
            return {s: [Bar(s, datetime(d.year, d.month, d.day, 5, tzinfo=UTC), 100, 110, 99,
                            101 if s == "SPY" else 100 + int(s[1:]), 1e6)
                        for d in days if start <= datetime(d.year, d.month, d.day, 5, tzinfo=UTC) <= end]
                    for s in symbols}
    seen = []

    def reflect(user):
        seen.append(json.loads(user))
        return [{"lesson": f"lesson {len(seen)}", "evidence": "e", "cases": 30}], "notes"
    agent = SimpleNamespace(reflect=reflect)
    monkeypatch.setattr(R, "utcnow", lambda: datetime(days[11].year, days[11].month, days[11].day, 12, tzinfo=UTC))
    assert asyncio.run(F.update_book(cfg, j, agent, Prices(), days[11])) == 1
    got = seen[0]
    assert got["days_read"] == 11 and got["through"] == days[10].isoformat()    # today is not read
    assert got["current_lesson_book"] == []
    row = {r["group"]: r for r in got["by_score"]}
    assert row["highest scores"]["avg_vs_spy_pct"] == pytest.approx(7.5) and row["highest scores"]["days"] == 11
    assert row["lowest scores"]["avg_vs_spy_pct"] == pytest.approx(-0.5)
    gap = [r for r in got["by_morning_number"] if r["group"].startswith("gap_pct")]
    assert len(gap) == 5 and gap[-1]["avg_score"] > gap[0]["avg_score"]
    facts = {r["group"]: r for r in got["by_fact"]}
    assert facts["kind: INTRADAY"]["stocks"] == 110 and facts["headlines: some"]["stocks"] == 11
    assert any(r["group"] == "reason mentions momentum" for r in got["by_reason_theme"])
    # The 2 x TOP lowest scores of a day are all ten stocks here, so the best of them is S9.
    assert len(got["high_scores_that_lost"]) == F.LEARN_EXAMPLES and got["low_scores_that_won"][0]["vs_spy_pct"] == 8
    assert got["high_scores_that_lost"][0]["ticker"] == "S5" and got["high_scores_that_lost"][0]["numbers"]["gap_pct"] == 5
    book = F.latest_book(j)
    assert book["version"] == 1 and book["through_day"] == days[10].isoformat() and book["lessons"][0]["lesson"] == "lesson 1"
    assert len(j.rows("SELECT * FROM day_return")) == 11 * 11                    # ten stocks and SPY a day
    # The next morning: one new day since the book, so none is due yet.
    monkeypatch.setattr(R, "utcnow", lambda: datetime(days[12].year, days[12].month, days[12].day, 12, tzinfo=UTC))
    assert asyncio.run(F.update_book(cfg, j, agent, Prices(), days[12])) is None and len(seen) == 1
    # Once due, it reads the old book, and the learning agent's own scores where it has them:
    # on day 11 it ordered the stocks backwards. Only the new day's prices are downloaded.
    monkeypatch.setattr(F, "LEARN_EVERY", 1)
    with j.db:
        j.db.executemany("INSERT INTO forecast_learn VALUES (?,?,?,?,?,?,?,?,?)",
                         [(days[11].isoformat(), f"S{i}", "t", F.setup_id(cfg, learn=True), 10 - i, 90 - 10 * i,
                           "own", 1, 1) for i in range(10)])
    Prices.asked = []
    assert asyncio.run(F.update_book(cfg, j, agent, Prices(), days[12])) == 2
    got = seen[1]
    assert got["days_read"] == 12 and got["current_lesson_book"][0]["lesson"] == "lesson 1"
    top = next(r for r in got["by_score"] if r["group"].startswith("the day's top"))
    assert top["avg_vs_spy_pct"] == pytest.approx((11 * 6 + 1) / 12, abs=1e-3)            # S5-S9, and S0-S4 on day 11
    assert len(Prices.asked) == 1 and Prices.asked[0][2].date() == days[11]


def test_learning_agent_report(capsys):
    days = [s.day for s in MarketCalendar().sessions_between("2026-11-09", "2026-11-11")]
    ts = lambda d: datetime(d.year, d.month, d.day, 5, tzinfo=UTC)
    daily = {f"S{i}": [Bar(f"S{i}", ts(d), 100, 100 + i, 100, 100 + i, 1e6) for d in days[:2]] for i in range(10)}
    daily["SPY"] = [Bar("SPY", ts(d), 100, 101, 100, 101, 1e6) for d in days[:2]]
    main_rows = [{"day": d.isoformat(), "symbol": f"S{i}", "score": 10 * i, "rank": 10 - i, "gate": 1,
                  "made_at": "t"} for d in days[:2] for i in range(10)]
    # Without a book on day 1 it matches the main agent; with one on day 2 it picks S0-S4.
    rows = [{**r, "setup": "L", "book": 0 if r["day"] == days[0].isoformat() else 1,
             "score": r["score"] if r["day"] == days[0].isoformat() else 90 - r["score"]} for r in main_rows]
    main, _ = F.day_results(main_rows, daily, "SPY", days, 1)
    F.report_learn(rows, daily, "SPY", days, main, None)
    out = capsys.readouterr().out
    assert "Learning agent (L, side test): 2 finished days, 1 of them with a lesson book" in out
    assert "No lesson book yet" in out
    with_book = out.split("Days with a lesson book only")[1]
    line = next(x for x in with_book.splitlines() if "minus the main agent" in x and "%" in x)
    assert "-5.000%" in line and "(1 days)" in line
    book = {"version": 1, "days": 10, "through_day": "2026-11-06", "lessons": [{"lesson": "Score gaps lower"}]}
    F.report_learn(rows, daily, "SPY", days, main, book)
    assert "1. Score gaps lower" in capsys.readouterr().out
    F.report_learn([], daily, "SPY", days, main, book)                         # nothing recorded: no section
    assert capsys.readouterr().out == ""


class FakeCli:
    """Stands in for `claude -p`: answers like FakeAnthropic, as stream-json lines."""
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, input, env, cwd, **kw):
        self.calls.append(SimpleNamespace(cmd=cmd, env=env, cwd=cwd))
        arg = lambda name: cmd[cmd.index(name) + 1]
        system, data = arg("--system-prompt"), json.loads(input)
        events = []
        if system == F.WEB_SYSTEM:
            events += [{"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "w1", "name": "WebSearch", "input": {"query": "market today"}}]}},
                {"type": "user", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": "w1", "content":
                     'Web search results for query: "market today"\n\nLinks: [{"title":"Futures fall",'
                     '"url":"https://a.example/1"}]\n\nSummary text'}]}}]
            out = {"scores": [{"ticker": r["ticker"], "score": 100 - i, "reason": "web"}
                              for i, r in enumerate(data["stocks"])], "extra": [{"ticker": "DULLA", "reason": "news"}]}
        elif system == F.SCORE_SYSTEM:
            out = {"scores": [{"ticker": r["ticker"], "score": 50 + i, "reason": "x"} for i, r in enumerate(data)]}
        elif system == F.LEARN_SYSTEM:
            out = {"scores": [{"ticker": r["ticker"], "score": 90 - i, "reason": "learned"}
                              for i, r in enumerate(data["stocks"])]}
        else:
            out = {"decisions": [{"ticker": r["ticker"], "approve": r["ticker"] != "HOTA", "reason": "x"}
                                 for r in data]}
        events.append({"type": "result", "is_error": False, "num_turns": 3, "structured_output": out,
                       "modelUsage": {"m": {"inputTokens": 5, "outputTokens": 7, "cacheReadInputTokens": 9}}})
        return SimpleNamespace(returncode=0, stderr="", stdout="\n".join(json.dumps(e) for e in events))


def test_subscription_asks_claude_code_without_the_api_key(morning, monkeypatch):
    sess, cfg, db, _ = morning
    monkeypatch.setattr(F, "TRANSPORT", "subscription")
    monkeypatch.setattr(F.shutil, "which", lambda name: "C:/bin/claude.exe")
    cli = FakeCli()
    monkeypatch.setattr(F.subprocess, "run", cli)
    assert asyncio.run(F.record(cfg, db)) == 0
    main, web = saved(db), web_saved(db)
    assert main["HOTA"]["score"] == 50 and main["HOTA"]["gate"] == 0 and main["HOTB"]["gate"] == 1
    assert main["HOTA"]["setup"] == F.setup_id(cfg) and "/sub-" in F.setup_id(cfg)
    assert web["HOTA"]["score"] == 100 and web["DULLA"]["added"] == 1 and "/sub-web-" in web["HOTA"]["setup"]
    assert len(Journal(db).rows("SELECT * FROM forecast_runs")) == 12
    found = Journal(db).rows("SELECT * FROM web_search")
    assert [(r["query"], json.loads(r["results"])) for r in found] ==         [("market today", [{"title": "Futures fall", "url": "https://a.example/1", "age": None}])]
    assert FakeAnthropic.web_requests == []                           # the API was never asked
    assert len(cli.calls) == 6                                        # gate, main, 2 extra, web, learning
    assert len(Journal(db).rows("SELECT * FROM forecast_learn")) == 6
    for c in cli.calls:
        assert "ANTHROPIC_API_KEY" not in c.env and "ALPACA_API_KEY" in c.env
        assert c.cmd[c.cmd.index("--model") + 1] in (cfg.agent.model, F.WEB_MODEL)
        assert c.cmd[c.cmd.index("--tools") + 1] in ("", "WebSearch")
        assert c.cwd != "." and "openbell" not in c.cwd.lower().replace("openbell_", "")


def test_claude_cli_failures_raise(monkeypatch):
    monkeypatch.setattr(F.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="not installed"):
        F.claude_cli("s", "u", {}, "m", "medium")
    monkeypatch.setattr(F.shutil, "which", lambda name: "claude")
    refused = {"type": "result", "is_error": False, "result": "I cannot"}          # no structured_output
    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stderr="", stdout=json.dumps(refused)))
    with pytest.raises(ValueError, match="I cannot"):
        F.claude_cli("s", "u", {"type": "object"}, "m", "medium")
    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stderr="usage limit reached", stdout=""))
    with pytest.raises(ValueError, match="usage limit"):
        F.claude_cli("s", "u", {"type": "object"}, "m", "medium")


def test_parse_web_keeps_only_new_allowed_extras():
    names = ["A", "B"]
    reply = {"scores": [{"ticker": t, "score": 1, "reason": ""} for t in names],
             "extra": [{"ticker": t, "reason": t} for t in ("A", "X", "X", "Y", "NOPE", "Z", "V", "W", "U")]}
    scores, extra = F.parse_web(json.dumps(reply), names, {"X", "Y", "Z", "V", "W", "U"})
    assert len(scores) == 2 and list(extra) == ["X", "Y", "Z", "V", "W"]
    assert F.web_tool("claude-haiku-5-5")["type"] == "web_search_20250305"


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


def test_scoring_is_tried_twice(morning, monkeypatch):
    _, cfg, db, _ = morning
    monkeypatch.setattr(F, "EXTRA_RUNS", 0)            # the extra answers would share the failures
    FakeAnthropic.fail_scores = 2
    assert asyncio.run(F.record(cfg, db)) == 1 and saved(db) == {}
    assert len(web_saved(db)) == 7                    # the web agent was saved all the same
    FakeAnthropic.fail_scores = 1
    assert asyncio.run(F.record(cfg, db)) == 0 and len(saved(db)) == 6
    assert len(FakeAnthropic.web_requests) == 2       # and not asked again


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
    made = days[0].isoformat() + "T14:08:00+00:00"
    rows = [{"day": days[0].isoformat(), "symbol": f"S{i}", "score": i * 10, "rank": 10 - i,
             "gate": int(i >= 5), "made_at": made} for i in range(10)]
    rows.append({"day": days[0].isoformat(), "symbol": "GONE", "score": 99, "rank": 11, "gate": 1,
                 "made_at": made})
    (d,), missing = F.day_results(rows, daily, "SPY", days, 1)
    assert missing == 1 and d["corr"] == pytest.approx(1)
    assert d["top_net"] == pytest.approx(7 - 1 - F.COST_PCT)          # S5..S9 average 7%
    assert d["top_vs_list"] == pytest.approx(7 - 4.5) and d["list_vs_spy"] == pytest.approx(3.5)
    assert d["gate"] == pytest.approx(5)
    # Three sessions: the stocks stop trading after the second, so their last close counts.
    (d,), _ = F.day_results(rows, daily, "SPY", days, 3)
    assert d["list_vs_spy"] == pytest.approx(100 - 3)
    assert F.day_results(rows, daily, "SPY", days, 4) == ([], 0)      # window not over yet


def test_simple_rules_pick_from_the_same_candidates_with_the_morning_numbers(capsys):
    days = [s.day for s in MarketCalendar().sessions_between("2026-11-09", "2026-11-11")]
    day = days[0].isoformat()
    ts = datetime(days[0].year, days[0].month, days[0].day, 5, tzinfo=UTC)
    # S0 gains 0% open to close, ... S9 9%; SPY 1%. The agent orders them backwards.
    daily = {f"S{i}": [Bar(f"S{i}", ts, 100, 100 + i, 100, 100 + i, 1e6)] for i in range(10)}
    daily["SPY"] = [Bar("SPY", ts, 100, 101, 100, 101, 1e6)]
    rows = [{"day": day, "symbol": f"S{i}", "score": 90 - 10 * i, "rank": 10 - i, "gate": 1,
             "made_at": day + "T14:08:00+00:00"} for i in range(10)]
    # The gap matches the day's return; no volume numbers were saved.
    scan = [{"day": day, "symbol": f"S{i}", "metrics": json.dumps({"gap_pct": i, "rvol": None})}
            for i in range(10)]
    main, _ = F.day_results(rows, daily, "SPY", days, 1)
    assert main[0]["top_net"] == pytest.approx(2 - 1 - F.COST_PCT)       # S0..S4 average 2%
    F.report_rules(rows, scan, daily, "SPY", days, main)
    out = {x.strip().split("  ")[0]: x for x in capsys.readouterr().out.splitlines()}
    best = f"{7 - 1 - F.COST_PCT:+.3f}%"                                  # S5..S9 average 7%
    assert best in out["biggest gap up"] and "-5.000%" in out["biggest gap up"]
    assert best in out["scanner's own order"]
    assert "+0.000%" in out["smallest gap (or gap down)"]                 # the agent's own picks
    assert f"{4.5 - 1 - F.COST_PCT:+.3f}%" in out[f"any {F.TOP} (all candidates)"]
    assert "no day with enough numbers" in out["most volume yesterday"]


def test_averaged_agent_scores_each_stock_by_the_mean_of_its_answers(capsys):
    days = [s.day for s in MarketCalendar().sessions_between("2026-11-09", "2026-11-11")]
    day = days[0].isoformat()
    ts = datetime(days[0].year, days[0].month, days[0].day, 5, tzinfo=UTC)
    # S0 gains 0% open to close, ... S9 9%; SPY 1%.
    daily = {f"S{i}": [Bar(f"S{i}", ts, 100, 100 + i, 100, 100 + i, 1e6)] for i in range(10)}
    daily["SPY"] = [Bar("SPY", ts, 100, 101, 100, 101, 1e6)]
    made = day + "T14:08:00+00:00"
    # The main answer likes S0 most; the two extra answers both order the stocks correctly.
    rows = [{"day": day, "symbol": f"S{i}", "score": 100 if i == 0 else 10 * i, "rank": 10 - i, "gate": 1,
             "made_at": made, "setup": "s"} for i in range(10)]
    runs = [{"day": day, "symbol": f"S{i}", "score": 10 * i, "run": run, "setup": "s"}
            for i in range(10) for run in (2, 3)]
    runs.append({"day": "2026-11-11", "symbol": "S1", "score": 1, "run": 2, "setup": "s"})   # incomplete day
    runs.append({"day": day, "symbol": "S1", "score": 1, "run": 9, "setup": "old"})           # other setup
    main, _ = F.day_results(rows, daily, "SPY", days, 1)
    assert main[0]["top_net"] == pytest.approx((0 + 6 + 7 + 8 + 9) / 5 - 1 - F.COST_PCT)
    F.report_avg(rows, runs, daily, "SPY", days, main)
    out = capsys.readouterr().out
    assert "Agent averaged over 3 answers" in out and "1 days with every answer" in out
    # S0 averages 33, so it leaves the top 5: S5..S9 average 7%, one point better than main.
    line = next(x for x in out.splitlines() if f"top {F.TOP} minus SPY" in x)
    assert f"{7 - 1 - F.COST_PCT:+.3f}%" in line
    line = next(x for x in out.splitlines() if "minus the main agent" in x and "%" in x)
    assert "+1.000%" in line
    line = next(x for x in out.splitlines() if "two answers agree" in x)
    assert "top 5 shared 4.3 of 5" in line                            # 4, 4 and 5 shared
    F.report_avg(rows, [], daily, "SPY", days, main)                  # nothing saved: no section
    assert capsys.readouterr().out == ""


def test_robustness_checks(capsys):
    days = [s.day for s in MarketCalendar().sessions_between("2026-11-09", "2026-11-13")]

    def bar(sym, d, o, c):
        return Bar(sym, datetime(d.year, d.month, d.day, 5, tzinfo=UTC), o, max(o, c), min(o, c), c, 1e6)
    # Ten stocks a day; S{i} gains i% open to close, and the agent scores them in that order.
    # Day 1 is a lucky day: S9 gains 50%. SPY rises 1% on days 1-3 and falls 1% on day 4.
    daily: dict = {}
    for n, d in enumerate(days[:4]):
        for i in range(10):
            daily.setdefault(f"S{i}", []).append(bar(f"S{i}", d, 100, 150 if (n, i) == (0, 9) else 100 + i))
        daily.setdefault("SPY", []).append(bar("SPY", d, 100, 99 if n == 3 else 101))
        daily.setdefault("XLU", []).append(bar("XLU", d, 100, 102))
    rows = [{"day": d.isoformat(), "symbol": f"S{i}", "score": 10 * i, "rank": 10 - i, "gate": 1,
             "made_at": d.isoformat() + "T14:08:00+00:00",
             "reason": "Defensive utility near highs" if i == 9 else "Gap down rebound" if i == 8 else "x"}
            for d in days[:4] for i in range(10)]
    main, _ = F.day_results(rows, daily, "SPY", days, 1)
    assert len(main) == 4
    # S5..S9 average 7%: 7 - 1 - costs on days 2-3, 8.2 more on day 1 (41/5), and 7 + 1 - costs on
    # day 4, when SPY fell.
    plain, fell = 7 - 1 - F.COST_PCT, 7 + 1 - F.COST_PCT
    by_day = [plain + 8.2, plain, plain, fell]
    industry = {"S9": "Utilities", "S8": "Utilities", "S7": "Utilities", "S6": "Banking"}
    F.report_robust(rows, daily, "SPY", days, main, industry)
    out = capsys.readouterr().out
    line = lambda text: next(x for x in out.splitlines() if text in x)
    assert f"{sum(by_day) / 4:+.3f}%" in line("all days")
    assert f"{(2 * plain + fell) / 3:+.3f}%" in line("without the best day")
    assert f"{(plain + fell) / 2:+.3f}%" in line("median day")
    assert "4 of 4" in line("days it beat SPY")
    # Staircase: groups of two (S0-S1 ... S8-S9), each a step up.
    assert "steps up: 4 of 4" in line("highest minus lowest group")
    assert f"{(3 * (0.5 - 1) + 0.5 + 1) / 4:+.3f}%" in line("lowest scores")
    # Three utilities in the top 5 every day; one stock (S5) without a sector.
    assert "4 of 4" in line("days with 3+ from one sector") and "4 picks without a known sector" in out
    assert "the sector bet" in out and "the stock picking" in out and "stocks minus their sector funds" in out
    assert "(3)" in line("days SPY rose") and f"{fell:+.3f}%" in line("days SPY fell")
    assert "defensive (4 picks)" in out and "bounce (4 picks)" in out and "analyst (0 picks)" in out


def test_entry_and_exit_versions():
    sess = MarketCalendar().current_or_next(datetime(2026, 11, 10, 5, tzinfo=UTC))
    cost = F.COST_PCT

    def minute(i, o, h, low, c):
        return Bar("X", sess.open + timedelta(minutes=i), o, h, low, c, 1e3)
    day = Bar("X", sess.open, 100, 120, 90, 110, 1e6)                  # +10% open to close
    spy = Bar("SPY", sess.open, 200, 210, 200, 202, 1e6)               # +1%
    spy_min = [minute(0, 200, 200, 200, 200), minute(15, 201, 201, 201, 201), minute(40, 201, 201, 201, 201.5)]
    calm = [minute(0, 100, 104, 99, 102), minute(15, 103, 103.5, 102, 103)]

    # Never above the first 15 minutes' high (104) and never 5% down: B stays in SPY, C = main.
    v = F.versions(sess, day, spy, calm, spy_min)
    assert v["main"] == v["C"] == pytest.approx(10 - 1 - cost)
    assert v["A"] == pytest.approx((110 / 103 - 202 / 201) * 100 - cost)
    assert v["B"] == 0

    # Breakout inside a minute fills at the high; a minute that opens above it fills at its open.
    v = F.versions(sess, day, spy, calm + [minute(40, 103, 105, 103, 105)], spy_min)
    assert v["B"] == pytest.approx((110 / 104 - 202 / 201.5) * 100 - cost)
    v = F.versions(sess, day, spy, calm + [minute(40, 106, 107, 105, 106)], spy_min)
    assert v["B"] == pytest.approx((110 / 106 - 202 / 201.5) * 100 - cost)
    late = int((sess.close - sess.open).total_seconds() / 60) - 60     # the last hour is too late
    assert F.versions(sess, day, spy, calm + [minute(late, 106, 107, 105, 106)], spy_min)["B"] == 0

    # Stop at 95, or at the open of a minute that starts below it; SPY is held again from then on.
    v = F.versions(sess, day, spy, calm + [minute(40, 97, 97, 94, 96)], spy_min)
    assert v["C"] == pytest.approx((95 / 100 - 201.5 / 200) * 100 - cost)
    v = F.versions(sess, day, spy, calm + [minute(40, 93, 94, 92, 93)], spy_min)
    assert v["C"] == pytest.approx((93 / 100 - 201.5 / 200) * 100 - cost)

    # Bars outside the session are ignored, and missing minutes give no result.
    after = int((sess.close - sess.open).total_seconds() / 60)
    assert F.versions(sess, day, spy, calm + [minute(after, 50, 200, 50, 60)], spy_min)["C"] == v["main"]
    assert F.versions(sess, day, spy, [], spy_min) is None

    # D buys at the first pre-market minute that starts after the scores were saved.
    saved_at = sess.open - timedelta(minutes=21, seconds=20)
    pre = [minute(-30, 90, 90, 90, 90), minute(-21, 95, 96, 94, 95), minute(-5, 99, 99, 98, 99)]
    spy_pre = [minute(-30, 190, 190, 190, 190), minute(-21, 198, 198, 198, 198)]
    v = F.versions(sess, day, spy, pre + calm, spy_pre + spy_min, saved_at)
    assert v["D"] == pytest.approx((110 / 95 - 202 / 198) * 100 - cost)
    assert v["main"] == pytest.approx(10 - 1 - cost)                   # the others are unchanged
    assert F.versions(sess, day, spy, calm, spy_pre + spy_min, saved_at)["D"] is None
    assert F.versions(sess, day, spy, pre + calm, spy_pre + spy_min)["D"] is None   # no save time


def test_trades_away_from_the_open_and_close_pay_the_real_half_spread():
    sess = MarketCalendar().current_or_next(datetime(2026, 11, 10, 5, tzinfo=UTC))

    def minute(i, o, h, low, c):
        return Bar("X", sess.open + timedelta(minutes=i), o, h, low, c, 1e3)
    day, spy = Bar("X", sess.open, 100, 120, 90, 110, 1e6), Bar("SPY", sess.open, 200, 210, 200, 202, 1e6)
    spy_min = [minute(0, 200, 200, 200, 200), minute(15, 201, 201, 201, 201), minute(40, 201, 201, 201, 201.5)]
    calm = [minute(0, 100, 104, 99, 102), minute(15, 103, 103.5, 102, 103)]
    asked = []

    def half(which, ts):                     # wide stock spread; SPY's is below the floor
        asked.append((which, ts - sess.open))
        return 0.1 if which == "stock" else 0.005
    plain = F.versions(sess, day, spy, calm, spy_min)
    real = F.versions(sess, day, spy, calm, spy_min, cost=half)
    leg = F.LEG_PCT
    # Auction trades keep LEG_PCT, so main and an unstopped C do not change.
    assert real["main"] == plain["main"] and real["C"] == plain["C"] and real["B"] == 0
    # A buys at 9:45: the stock pays 0.1 instead of LEG_PCT, SPY's sale pays the floor.
    assert real["A"] == pytest.approx(plain["A"] - (0.1 - leg))
    assert set(asked) == {("stock", timedelta(minutes=15)), ("spy", timedelta(minutes=15))}
    # A stop sells the stock mid-day at the real spread.
    stopped = calm + [minute(40, 97, 97, 94, 96)]
    assert (F.versions(sess, day, spy, stopped, spy_min, cost=half)["C"]
            == pytest.approx(F.versions(sess, day, spy, stopped, spy_min)["C"] - (0.1 - leg)))


def test_spreads_are_looked_up_once_and_kept(tmp_path):
    class Quotes:
        calls = 0

        async def half_spread(self, symbol, minute):
            Quotes.calls += 1
            return None if symbol == "THIN" else 0.07
    j = Journal(str(tmp_path / "f.db"))
    t = datetime(2026, 12, 3, 14, 45, tzinfo=UTC)
    want = {("X", t), ("THIN", t)}
    assert asyncio.run(F.spreads(Quotes(), j, want)) == {("X", t): 0.07, ("THIN", t): None}
    assert asyncio.run(F.spreads(Quotes(), j, want)) == {("X", t): 0.07, ("THIN", t): None}
    assert Quotes.calls == 2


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

    class StubIndustries:
        def __init__(self, key):
            pass

        async def industries(self, symbols):
            return {s: "Utilities" for s in symbols}
    monkeypatch.setattr(F, "Finnhub", StubIndustries)
    at(sess.close + timedelta(minutes=5))
    asyncio.run(F.report(cfg, db))
    assert "No finished session" in capsys.readouterr().out
    at(sess.close + timedelta(hours=1))
    monkeypatch.setattr(F, "TOP", 3)                                  # six names are in this market
    assert asyncio.run(F.report(cfg, db)) == 0
    out = capsys.readouterr().out
    assert "Entry/exit versions" in out and "3 stock-days without minute prices" in out
    assert "Simple rules on the same candidates" in out and "biggest gap up" in out
    assert "Robustness of the main agent" in out and "Score staircase" in out
    assert len(Journal(db).rows("SELECT * FROM industry")) == 3       # the top 3 kept for next time
    # The fake gives the same answer every time, so the averaged agent equals the main one.
    assert "Agent averaged over 3 answers" in out
    assert next(x for x in out.splitlines() if "two answers agree" in x).split()[5] == "+1.000"
    assert "Sessions missed: 0" in out and "1 finished days, 0 stock-days" in out and "Day 1 of 120" in out
    # The web agent: same measures, its difference from the main agent, and its own pick DULLA,
    # which made +1% open to close like SPY: 0 minus costs.
    assert "Agent + web search" in out and "minus the main agent, same days" in out
    line = next(x for x in out.splitlines() if "its own added stocks minus SPY" in x)
    assert f"{-F.COST_PCT:+.3f}%" in line and "1 stocks" in line
    assert "Learning agent" in out and "0 of them with a lesson book" in out and "No lesson book yet" in out


def test_one_day_in_detail(morning, monkeypatch, capsys):
    sess, cfg, db, at = morning
    asyncio.run(F.record(cfg, db))
    day = sess.day.isoformat()
    capsys.readouterr()
    assert asyncio.run(F.report_day(cfg, db, "11/10")) == 2
    assert asyncio.run(F.report_day(cfg, db, "2026-11-01")) == 1            # nothing recorded
    at(sess.close)                                                         # not over for 20 minutes
    assert asyncio.run(F.report_day(cfg, db, day)) == 0
    out = capsys.readouterr().out
    assert "scores only" in out and "Main agent, top" in out and "Averaged agent (3 answers)" in out
    assert "Web agent" in out and "DULLA" in out and "searched: market today | HOTA news" in out
    assert "lesson book none yet" in out and "learned" in out
    prices = market(sess)
    for s, bars in prices.items():                                         # the session itself
        ts = datetime(sess.day.year, sess.day.month, sess.day.day, 5, tzinfo=UTC)
        bars.append(Bar(s, ts, 100, 103, 99, 102 if s == "HOTF" else 101, 1e6))
    monkeypatch.setattr(F, "AlpacaData", lambda *a: StubData(prices))
    monkeypatch.setattr(F, "TOP", 3)                                       # six names in this market
    at(sess.close + timedelta(hours=1))
    assert asyncio.run(F.report_day(cfg, db, day)) == 0
    out = capsys.readouterr().out
    assert "SPY open to close +1.00%" in out and "top 3 minus SPY after costs" in out
    assert "Simple rules" in out and "not enough numbers that day" in out
    best = out.split("best candidates")[1].splitlines()[1]
    assert best.split()[0] == "HOTF" and "place   1 of 6" in best                # the agent's top pick
