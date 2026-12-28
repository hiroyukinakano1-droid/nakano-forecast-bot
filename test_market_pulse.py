from datetime import date, timedelta
import numpy as np, pytest
import market_pulse as m


def fake(symbol):
    rng = np.random.default_rng(sum(map(ord, symbol)))
    d, out, x = date(2016, 1, 1), {}, 0.0
    while d < date(2026, 12, 20):
        if d.weekday() < 5:
            if symbol in ("^VIX", "^OVX", "^GVZ", "^VXN"):
                x = 0.95 * x + rng.normal(0, 0.06); c = 18 * np.exp(x); out[d] = (c, c * 1.03)
            elif symbol == "^TNX":
                x = 0.98 * x + rng.normal(0, 0.05); out[d] = (4 + x, 0)
            elif symbol == "^MOVE": out[d] = (90.0, 90.0)
            else:
                o = x + rng.normal(0, 0.004); x = o + rng.normal(0, 0.015); out[d] = (100 * np.exp(x), 0, 100 * np.exp(o))
        d += timedelta(days=1)
    return out


DATA = m.Data(fake)
Q = " in these biweekly periods of Q3 2026?"

def test_titles_and_periods():
    assert m.kind_of("How much will Crude Oil Futures total price returns exceed S&P 500 Futures" + Q) == ("diff", "CL=F", "ES=F")
    assert m.kind_of("How much will Nvidia's stock price returns exceed Apple's" + Q) == ("diff", "NVDA", "AAPL")
    assert m.kind_of("What will be the maximum intraday value of the VIX over these biweekly periods in Q3 2026?") == ("vix",)
    assert m.kind_of("What will be the ending value of the UST 10Y Yield for these biweekly periods of Q3 2026?") == ("rate",)
    assert m.kind_of("What will the first reported revenues after June 2026 be for the following companies?") is None
    assert m.period_of("Dec 21 - Jan 1", date(2026, 12, 20)) == (date(2026, 12, 21), date(2027, 1, 1))
    assert m.period_of("Jul 13 - Jul 24", date(2026, 7, 13)) == (date(2026, 7, 13), date(2026, 7, 24))
    assert m.workdays(date(2026, 7, 13), date(2026, 7, 24)) == 10

@pytest.mark.parametrize("kind", [("diff", "CL=F", "ES=F"), ("diff", "NVDA", "AAPL"), ("rate",), ("vix",)])
@pytest.mark.parametrize("ol,oh", [(True, True), (False, True), (False, False)])
def test_cdf_follows_the_official_rules(kind, ol, oh):
    f = m.cdf_function(kind, DATA, date(2026, 7, 10), date(2026, 7, 13), date(2026, 7, 24), m.START)
    lo, hi = {"diff": (-20, 20), "rate": (3, 5), "vix": (10, 60)}[kind[0]]
    c = m.to_cdf(f, lo, hi, None, ol, oh)
    step = np.diff(c)
    assert len(c) == 201 and step.min() >= 0.01 / 200 * 0.99 and step.max() < 0.2
    assert (c[0] >= 0.001 if ol else c[0] == 0) and (c[-1] <= 0.999 if oh else c[-1] == pytest.approx(1))

def test_no_future_data_is_used():
    asof = date(2024, 5, 10)
    cut = m.Data(lambda s: {d: v for d, v in fake(s).items() if d <= asof})
    for kind in (("diff", "CL=F", "ES=F"), ("rate",), ("vix",)):
        p = {k: {**v, **({"imp": 0.5} if "imp" in v else {})} for k, v in m.START.items()}
        a, b = (m.cdf_function(kind, x, asof, date(2024, 5, 13), date(2024, 5, 24), p) for x in (DATA, cut))
        g = np.linspace(1, 40, 50)
        assert np.allclose(a(g), b(g))

def test_calibrated_on_simulated_prices():
    u = []
    for a, b in m.history(date(2018, 1, 1), date(2025, 12, 31)):
        k = ("diff", "CL=F", "ES=F")
        normal = {**m.START, "diff": {**m.START["diff"], "df": 100}}  # 試験用の値動きは正規分布
        u.append(float(m.cdf_function(k, DATA, a - timedelta(days=1), a, b, normal)(m.outcome(k, DATA, a, b))))
    assert 0.72 < np.mean([0.1 < x < 0.9 for x in u]) < 0.88

def test_score_and_bucket():
    base = m.uniform_cdf(True, True)
    assert m.gain(base, base, 50) == 0
    assert m.bucket("above_upper_bound", 0, 10, None) == 201 and m.bucket("0.0", 0, 10, None) == 1 and m.bucket("10", 0, 10, None) == 200
    assert m.mass(base, 0) == pytest.approx(0.05) and m.mass(base, 1) == pytest.approx(0.9 / 200)

def test_earnings_period():
    assert m.earnings_share("NVDA", date(2026, 8, 24), date(2026, 9, 4)) > 0.5
    assert m.earnings_share("NVDA", date(2026, 7, 13), date(2026, 7, 24)) == 0

def test_weekend_gap_moves_the_centre():
    a, b, asof = date(2024, 5, 13), date(2024, 5, 24), date(2024, 5, 12)
    k, p = ("diff", "CL=F", "ES=F"), {**m.START, "diff": {**m.START["diff"], "gap": 1.0}}
    g = m.weekend_gap(DATA, "CL=F", asof, a) - m.weekend_gap(DATA, "ES=F", asof, a)
    assert g != 0 and float(m.cdf_function(k, DATA, asof, a, b, p)(100 * g)) == pytest.approx(0.5)
    assert m.weekend_gap(DATA, "NVDA", asof, a) == 0
