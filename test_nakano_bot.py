import asyncio, json, os
from datetime import datetime, timedelta, timezone
os.environ.setdefault("OPENROUTER_API_KEY", "x"); os.environ.setdefault("METACULUS_TOKEN", "x")
import httpx, pytest
import nakano_bot as b
DEFAULT = list(b.FORECASTERS)
b.FORECASTERS[:] = ["anthropic/claude-opus-5.6", "openai/gpt-6.3-astra", "google/gemini-3.8-flash"]
from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, NumericQuestion

NOW = datetime.now(timezone.utc)
KW = dict(question_text="Q", id_of_post=1, id_of_question=1, page_url="u", resolution_criteria="r", fine_print="", background_info="", close_time=NOW)
P = "\n".join(f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (10, 20, 40, 60, 80, 90)))

def server(answers, cost=0.01, key=None, calls=None):
    """answers: モデル名→返答のリスト"""
    n = {}
    def h(req):
        if req.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": key or {"usage": 1.0, "limit_remaining": 50.0}})
        body = json.loads(req.content)
        if calls is not None: calls.append(body)
        m = "search" if "tools" in body else body["model"]
        a = answers.get(m, "facts"); a = a if isinstance(a, list) else [a]
        i = n.get(m, 0); n[m] = i + 1; x = a[min(i, len(a) - 1)]
        if isinstance(x, int): return httpx.Response(x)
        return httpx.Response(200, json={"choices": [{"message": {"content": x}}], "usage": {"cost": cost}})
    return b.Router(httpx.MockTransport(h))

def ask(q, answers, **k):
    r = server(answers, **k)
    bot = b.NakanoBot(router=r)
    return asyncio.run(bot.forecast_question(q)), r

A, G, H = b.FORECASTERS

def test_binary_mean_and_models():
    calls = []
    rep, r = ask(BinaryQuestion(**KW), {A: "Probability: 10%", G: "x\n**Probability: 40%**", H: "Probability: 70%"}, calls=calls)
    assert rep.prediction == pytest.approx(0.4)
    assert {c["model"] for c in calls if "tools" not in c} == set(b.FORECASTERS)
    assert calls[0]["tools"][0]["type"] == "openrouter:web_search" and r.run_usd == pytest.approx(0.05)
    assert "Probability: 40%" in rep.explanation

def test_extreme_is_clamped():
    rep, _ = ask(BinaryQuestion(**KW), {m: "Probability: 100%" for m in b.FORECASTERS})
    assert rep.prediction == 0.98

def test_one_model_down_still_forecasts():
    rep, _ = ask(BinaryQuestion(**KW), {A: 500, G: "Probability: 20%", H: "Probability: 40%"})
    assert rep.prediction == pytest.approx(0.3)

def test_two_models_down_does_not_post():
    with pytest.raises(Exception): ask(BinaryQuestion(**KW), {A: 500, G: 500, H: "Probability: 40%"})

def test_broken_format_is_repaired():
    rep, _ = ask(BinaryQuestion(**KW), {A: ["maybe", "Probability: 30%"], G: "Probability: 30%", H: "Probability: 30%"})
    assert rep.prediction == pytest.approx(0.3)

def test_multiple_choice():
    o = ["0", "1-2", "3 (or more)"]
    t = "Option 0: 5%\n0: 0%\n1-2: 70%\n3 (or more): 30%"
    rep, _ = ask(MultipleChoiceQuestion(options=o, **KW), {m: t for m in b.FORECASTERS})
    v = [x.probability for x in rep.prediction.predicted_options]
    assert sum(v) == pytest.approx(1) and v[0] >= 0.0099 and v[1] > v[2]

def test_numeric_and_mixture_is_wider():
    q = NumericQuestion(upper_bound=100, lower_bound=0, open_upper_bound=False, open_lower_bound=False, **KW)
    lo = "\n".join(f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (18, 19, 20, 21, 22, 23)))
    hi = "\n".join(f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (78, 79, 80, 81, 82, 83)))
    rep, _ = ask(q, {A: lo, G: hi, H: P})
    cdf = [x.percentile for x in rep.prediction.get_cdf()]
    assert len(cdf) == 201 and cdf == sorted(cdf) and cdf[0] == 0 and cdf[-1] == 1
    assert .3 < cdf[100] < .7

def test_date():
    q = DateQuestion(upper_bound=NOW + timedelta(days=100), lower_bound=NOW, open_upper_bound=True, open_lower_bound=False, **KW)
    t = "\n".join(f"Percentile {p}: {(NOW + timedelta(days=d)):%Y-%m-%d}" for p, d in zip((10, 20, 40, 60, 80, 90), (10, 20, 40, 60, 80, 90)))
    rep, _ = ask(q, {m: t for m in b.FORECASTERS})
    c = rep.prediction.get_cdf()
    assert len(c) == 201 and .4 < c[100].percentile < .6

@pytest.mark.parametrize("t", ["Percentile 10: 5 million", P.replace("90: 90", "90: 1")])
def test_bad_numbers_rejected(t):
    with pytest.raises(ValueError): b.parse_numeric(t)

@pytest.mark.parametrize("k", [{"usage": 95.0, "limit_remaining": 50}, {"usage": 1.0, "limit_remaining": 1.0}, {}])
def test_budget_stops(k):
    with pytest.raises(b.BudgetError): asyncio.run(server({}, key=k or {"x": 1}).check_budget())

def test_question_cost_cap():
    with pytest.raises(Exception): ask(BinaryQuestion(**KW), {m: "Probability: 30%" for m in b.FORECASTERS}, cost=1.5)

def test_pick_order_and_skip():
    def q(h, done=False): return BinaryQuestion(already_forecasted=done, **{**KW, "close_time": NOW + timedelta(hours=h)})
    got = b.pick([q(5), q(1, True), q(2), q(9)], 2)
    assert [round((x.close_time - NOW).total_seconds() / 3600) for x in got] == [2, 5]

@pytest.mark.parametrize("env,want", [("", False), ("true", True)])
def test_publish_only_when_armed(monkeypatch, env, want):
    seen = {}
    async def fake(ids, armed, *_): seen["a"] = armed; return 0
    monkeypatch.setattr(b, "run", fake); monkeypatch.setenv("BOT_ARMED", env); monkeypatch.setattr("sys.argv", ["x"])
    with pytest.raises(SystemExit): b.main()
    assert seen["a"] is want


def test_second_round_and_continued_conversation():
    calls = []
    ask(BinaryQuestion(**KW), {"search": ["first notes", "better notes"], **{m: "Probability: 30%" for m in b.FORECASTERS}}, calls=calls)
    s = [c for c in calls if "tools" in c]
    assert len(s) == 2 and [m["role"] for m in s[1]["messages"]] == ["user", "assistant", "user"]
    assert {t["type"] for t in s[0]["tools"]} == {"openrouter:web_search", "openrouter:web_fetch"} and s[0]["max_tool_calls"] == b.MAX_TOOL_CALLS
    f = {c["model"]: c["messages"] for c in calls if "tools" not in c}
    assert len(f[b.RESEARCHER]) == 5 and "better notes" == f[b.RESEARCHER][3]["content"]
    assert len(f[A]) == 1 and "better notes" in f[A][0]["content"] and "first notes" not in f[A][0]["content"]

def test_second_round_failure_uses_first_notes():
    rep, _ = ask(BinaryQuestion(**KW), {"search": ["first notes", 500], **{m: "Probability: 30%" for m in b.FORECASTERS}})
    assert rep.prediction == pytest.approx(0.3)

def test_research_failure_does_not_post():
    with pytest.raises(Exception): ask(BinaryQuestion(**KW), {"search": 500, **{m: "Probability: 30%" for m in b.FORECASTERS}})

def test_two_questions_do_not_mix():
    calls = []
    r = server({"search": "n", **{m: "Probability: 30%" for m in b.FORECASTERS}}, calls=calls)
    bot = b.NakanoBot(router=r)
    qs = [BinaryQuestion(**{**KW, "question_text": x, "id_of_question": i, "id_of_post": i, "page_url": f"u{i}"}) for i, x in enumerate(("AAAA", "BBBB"), 1)]
    asyncio.run(bot.forecast_questions(qs))
    for c in calls:
        j = json.dumps(c["messages"]); assert ("AAAA" in j) != ("BBBB" in j)
    assert not bot._talk


# ---- 大会の一覧取得から投稿までを、偽のサーバーで通しで確かめる
import re, requests, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import mantic_client

def post_json(pid, kind, **q):
    t = (NOW + timedelta(hours=2)).isoformat().replace("+00:00", "Z"); o = (NOW - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    base = dict(id=pid + 1000, title="T%d" % pid, type=kind, status="open", description="", resolution_criteria="r", fine_print="", group_variable="", open_time=o, created_at=o,
                scheduled_close_time=t, actual_close_time=None, cp_reveal_time=t, scheduled_resolve_time=t, resolution=None, options=None, unit="",
                open_upper_bound=False, open_lower_bound=False, my_forecasts={"history": [], "latest": None}, include_bots_in_aggregates=True, question_weight=1.0,
                default_score_type="spot_peer", post_id=pid,
                aggregations={"recency_weighted": {"history": [], "latest": None}, "unweighted": {"history": [], "latest": None}}, scaling={})
    base.update(q)
    return dict(id=pid, title=base["title"], short_title="", url_title="", slug="", author_id=1, author_username="a", coauthors=[], projects=dict(site_main=[], tournament=[], question_series=[], default_project=dict(id=1, type="tournament", name="x", slug="series-9")),
                created_at=o, published_at=o, edited_at=o, curation_status="approved", comment_count=0, status="open", resolved=False, nr_forecasters=0, forecasts_count=0,
                scheduled_close_time=t, scheduled_resolve_time=t, open_time=o, question=base, user_permission="forecaster", vote=dict(score=0, user_vote=None))

@pytest.mark.parametrize("platform", ["metaculus", "mantic"])
def test_end_to_end(monkeypatch, platform):
    bins = 450
    posts = [post_json(1, "binary"),
             post_json(2, "multiple_choice", options=["x", "y", "z"]),
             post_json(3, "quantitative" if platform == "mantic" else "discrete", scaling=dict(range_min=0, range_max=float(bins), nominal_min=0.5, nominal_max=bins - 0.5, zero_point=None, inbound_outcome_count=bins, open_upper_bound=False, open_lower_bound=False))]
    seen = {"get": [], "post": []}
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def out(self, d, c=200):
            x = json.dumps(d).encode(); self.send_response(c); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(x))); self.end_headers(); self.wfile.write(x)
        def do_GET(self):
            seen["get"].append(self.path); off = re.search(r"offset=(\d+)", self.path)
            self.out({"results": posts if not off or off[1] == "0" else [], "next": None, "count": 3})
        def do_POST(self):
            seen["post"].append((self.path, self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"]))))); self.out({}, 201)
    s = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    monkeypatch.setattr(b, "PLATFORM", platform); monkeypatch.setattr(mantic_client, "SITE", url)
    monkeypatch.setenv("METACULUS_API_BASE_URL", url + "/api"); monkeypatch.setenv("MANTIC_TOKEN", "m"); monkeypatch.setenv("METACULUS_TOKEN", "x")
    pct = "\n".join(f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (100, 120, 150, 170, 200, 230)))
    ans = {"search": "n", **{m: f"Probability: 30%\nx: 50%\ny: 30%\nz: 20%\n{pct}" for m in b.FORECASTERS}}
    r = server(ans); monkeypatch.setattr(b, "Router", lambda: r)
    assert asyncio.run(b.run(["series-9"], True)) == 0
    f = [p for p in seen["post"] if "forecast" in p[0]]; c = [p for p in seen["post"] if "comments" in p[0]]
    assert len(f) == 3 and len(c) == 3 and all(p[1] == ("Token m" if platform == "mantic" else "Token x") for p in f)
    cdf = next(p[2][0]["continuous_cdf"] for p in f if p[2][0].get("continuous_cdf"))
    step = [y - x for x, y in zip(cdf, cdf[1:])]
    assert len(cdf) == bins + 1 and min(step) >= round(0.01 / bins, 9) - 1e-12 and cdf[0] == 0 and cdf[-1] == 1
    if platform == "mantic": assert min(step) >= 0.05 / bins * 0.9
    s.shutdown()


def test_default_uses_three_distinct_models_and_researcher_first():
    assert len(DEFAULT) == len(set(DEFAULT)) == 3
    assert DEFAULT[0] == b.RESEARCHER


def test_trial_run_is_limited_to_two_questions(monkeypatch):
    seen = {}
    async def fake(ids, armed, limit): seen.update(ids=ids, armed=armed, limit=limit); return 0
    monkeypatch.setattr(b, "run", fake)
    monkeypatch.setattr("sys.argv", ["nakano_bot.py", "--mode", "test"])
    monkeypatch.delenv("BOT_ARMED", raising=False)
    with pytest.raises(SystemExit) as e: b.main()
    assert e.value.code == 0 and seen == {"ids": ["bot-testing-area"], "armed": False, "limit": 2}


def test_costly_research_skips_second_round_and_still_forecasts():
    calls = []
    rep, r = ask(BinaryQuestion(**KW), {"search": "n", **{m: "Probability: 30%" for m in b.FORECASTERS}}, cost=0.35, calls=calls)
    assert rep.prediction == pytest.approx(0.3)
    assert sum("tools" in c for c in calls) == 1 and r.run_usd == pytest.approx(1.4)


def test_second_round_uses_half_the_tool_calls():
    calls = []
    ask(BinaryQuestion(**KW), {"search": "n", **{m: "Probability: 30%" for m in b.FORECASTERS}}, calls=calls)
    assert [c["max_tool_calls"] for c in calls if "tools" in c] == [b.MAX_TOOL_CALLS, b.MAX_TOOL_CALLS // 2]


def test_search_reads_a_limited_amount():
    calls = []
    ask(BinaryQuestion(**KW), {"search": "n", **{m: "Probability: 30%" for m in b.FORECASTERS}}, calls=calls)
    tools = {x["type"]: x["parameters"] for x in calls[0]["tools"]}
    assert tools["openrouter:web_search"]["max_characters"] == b.SEARCH_CHARS
    assert tools["openrouter:web_fetch"]["max_content_tokens"] == b.FETCH_TOKENS


def test_open_bounds_are_explained_and_closed_bounds_are_not():
    q = DateQuestion(upper_bound=datetime(2027, 5, 28, tzinfo=timezone.utc), lower_bound=datetime(2022, 5, 27, tzinfo=timezone.utc), open_upper_bound=True, open_lower_bound=False, **KW)
    up, lo = b.NakanoBot(router=server({}))._create_upper_and_lower_bound_messages(q)
    assert "ends at 2027-05-28, but" in up and "above 2027-05-28" in up and "not having happened" in up
    assert lo.startswith("The outcome can not be lower than 2022-05-27")
    q = NumericQuestion(upper_bound=100, lower_bound=0, open_upper_bound=False, open_lower_bound=True, unit_of_measure="USD", **KW)
    up, lo = b.NakanoBot(router=server({}))._create_upper_and_lower_bound_messages(q)
    assert up.startswith("The outcome can not be higher") and "ends at 0.0 USD, but" in lo and "below" in lo and "not having happened" not in lo
