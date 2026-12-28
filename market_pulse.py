"""
Market Pulse Challenge（Metaculus・3か月ごと）用の予測  版0.2  2026-12-28

AIを使わず、値動きの幅だけから予測の分布を作る。方向は当てにいかない。
  - リターンの差と10年金利：直近の値動き（指数加重）と、市場が見込む変動率（VIXなど）を混ぜて幅を決める
  - VIXの最大値：今と近い水準だった過去の日から、その後の最大値の比を集める
設定は2025年までの値動きだけで選び、2026年の実際の問題で答え合わせをした（--backtest）。
投稿するのは MARKET_ARMED=true の時だけ。それ以外は予測を表示して終わる。
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import t as student

NY = ZoneInfo("America/New_York")
UA = {"User-Agent": "Mozilla/5.0"}
SITE = "https://www.metaculus.com"
# 2018〜2025年の値動きだけで選んだ設定（12月28日の --backtest の結果）
TUNED = {
    "diff": dict(half=10, long=0.4, imp=0.6, prem=0.9, earn=1.0, df=6, gap=0.5),
    "rate": dict(half=10, long=0.4, imp=0.9, prem=1.0, df=10),
    "vix": dict(near=0.6, trend=0.08, bw=0.05, gap=2.0),
}
SYMBOL = {
    "gold futures": "GC=F", "s&p 500 futures": "ES=F", "crude oil futures": "CL=F", "nasdaq-100 futures": "NQ=F",
    "nvidia": "NVDA", "apple": "AAPL", "microsoft": "MSFT",
}
IMPLIED = {"GC=F": "^GVZ", "ES=F": "^VIX", "CL=F": "^OVX", "NQ=F": "^VXN"}
# 決算の発表がありそうな時期（月, 初日, 最終日）と、翌日の値動きの標準偏差の目安
EARNINGS = {
    "NVDA": (((2, 19, 28), (5, 20, 29), (8, 21, 29), (11, 16, 21)), 0.065),
    "AAPL": (((1, 27, 31), (4, 28, 30), (7, 29, 31), (10, 28, 31)), 0.040),
    "MSFT": (((1, 26, 31), (4, 25, 30), (7, 25, 31), (10, 25, 30)), 0.045),
}
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
YEAR = 252


# ---------------------------------------------------------------- 値動きの取得
def fetch(url: str, headers: dict | None = None) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or UA), timeout=40) as r:
        return r.read()


def yahoo(symbol: str) -> dict[date, tuple[float, float]]:
    """日付 → (終値, 高値, 始値)。先物の月曜の始値は、日曜18時（ニューヨーク時間）の最初の取引"""
    raw = json.loads(fetch(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?range=12y&interval=1d"))
    r = raw["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    zone = ZoneInfo(r["meta"].get("exchangeTimezoneName") or "America/New_York")
    out = {}
    for ts, c, h, o in zip(r["timestamp"], q["close"], q["high"], q["open"]):
        day = datetime.fromtimestamp(ts, zone).date()
        if c is not None and c > 0 and day.weekday() < 5:  # 原油は2020年4月にマイナスの日がある
            out[day] = (float(c), float(h if h is not None else c), float(o) if o else None)
    return out


class Data:
    def __init__(self, loader=yahoo):
        self.loader, self.cache = loader, {}
        self.now: dict[str, float] = {}  # 本番で使う、先物の今の値段

    def get(self, symbol: str) -> dict[date, tuple[float, float]]:
        if symbol not in self.cache:
            try:
                self.cache[symbol] = self.loader(symbol)
            except Exception as e:
                print("取得できず:", symbol, type(e).__name__, str(e)[:80])
                self.cache[symbol] = {}
        return self.cache[symbol]


# ---------------------------------------------------------------- 問題の読み取り
def kind_of(title: str):
    s = " ".join(title.lower().replace("’", "'").split())
    if m := re.search(r"how much will (.+?)(?:'s)?(?: total| stock)? price returns exceed (.+?)(?:'s)? in ", s):
        a, b = (SYMBOL.get(x.strip()) for x in m.groups())
        return ("diff", a, b) if a and b else None
    if "maximum intraday value of the vix" in s:
        return ("vix",)
    if "ending value" in s and "10y" in s:
        return ("rate",)
    return None


def period_of(label: str, near: date) -> tuple[date, date] | None:
    m = re.search(r"([A-Za-z]{3})[a-z]*\.?\s*(\d+)\s*[-–]\s*(?:([A-Za-z]{3})[a-z]*\.?\s*)?(\d+)", label)
    if not m or m[1].lower() not in MONTHS or (m[3] and m[3].lower() not in MONTHS):
        return None
    a, b = MONTHS[m[1].lower()], MONTHS[(m[3] or m[1]).lower()]
    options = []
    for y in (near.year - 1, near.year, near.year + 1):
        try:
            options.append((date(y, a, int(m[2])), date(y + (b < a), b, int(m[4]))))
        except ValueError:
            pass
    return min(options, key=lambda p: abs((p[0] - near).days)) if options else None


def workdays(a: date, b: date) -> int:
    """aからbまで（両端を含む）の平日の数"""
    return int(np.busday_count(a, b + timedelta(days=1)))


# ---------------------------------------------------------------- 予測の分布
def weekend_gap(data: "Data", symbol: str, asof: date, start: date) -> float:
    """締切（日曜23時台）までに先物がすでに動いた分。月曜が休みで始値がなければ0"""
    s, prev = data.get(symbol), latest(data.get(symbol), asof)
    if not symbol.endswith("=F") or not prev or workdays(asof + timedelta(days=1), start - timedelta(days=1)) > 0:
        return 0.0
    row = s.get(start) or ()
    price = data.now.get(symbol) or (row[2] if len(row) > 2 else None)
    if not price:
        return 0.0
    g = price / prev - 1
    return g if abs(g) < 0.2 else 0.0


def ewma_vol(x: np.ndarray, half: float) -> float:
    w = 0.5 ** (np.arange(len(x))[::-1] / half)
    return math.sqrt(float((w * x**2).sum() / w.sum()))


def earnings_share(symbol: str, a: date, b: date) -> float:
    """期間の中に決算発表が入る割合"""
    total = 0.0
    for m, d1, d2 in EARNINGS.get(symbol, ((), 0))[0]:
        for y in {a.year, b.year}:
            days = [date(y, m, d) for d in range(d1, d2 + 1)]
            days = [d for d in days if d.weekday() < 5]
            total += sum(a - timedelta(days=1) <= d < b for d in days) / len(days)
    return min(1.0, total)


def scale_diff(data: Data, a: str, b: str, asof: date, start: date, end: date, p: dict) -> float:
    pa, pb = data.get(a), data.get(b)
    days = sorted(d for d in pa.keys() & pb.keys() if d <= asof)[-756:]
    xa, xb = (np.diff(np.log([s[d][0] for d in days])) for s in (pa, pb))
    d = np.clip(xa - xb, -0.15, 0.15)
    v = (1 - p["long"]) * ewma_vol(d[-400:], p["half"]) ** 2 + p["long"] * float((d**2).mean())
    if p["imp"] and a in IMPLIED and b in IMPLIED:
        ia, ib = (latest(data.get(IMPLIED[s]), asof) for s in (a, b))
        if ia and ib:
            sa, sb = (i / 100 / math.sqrt(YEAR) * p["prem"] for i in (ia, ib))
            rho = float(np.corrcoef(xa[-120:], xb[-120:])[0, 1])
            v = (1 - p["imp"]) * v + p["imp"] * (sa**2 + sb**2 - 2 * rho * sa * sb)
    total = v * max(1, workdays(max(start, asof + timedelta(days=1)), end))
    if p["earn"]:
        total += sum(earnings_share(s, start, end) * EARNINGS[s][1] ** 2 for s in (a, b) if s in EARNINGS) * p["earn"]
    return 100 * math.sqrt(total)


def latest(series: dict, asof: date) -> float | None:
    for k in range(8):
        if v := series.get(asof - timedelta(days=k)):
            return v[0]
    return None


def scale_rate(data: Data, asof: date, end: date, p: dict) -> tuple[float, float]:
    s = data.get("^TNX")
    days = sorted(d for d in s if d <= asof)[-756:]
    x = np.array([s[d][0] for d in days])
    d = np.diff(x)
    v = (1 - p["long"]) * ewma_vol(d[-400:], p["half"]) ** 2 + p["long"] * float((d**2).mean())
    if p["imp"] and (mv := latest(data.get("^MOVE"), asof)):
        v = (1 - p["imp"]) * v + p["imp"] * (mv / 100 / math.sqrt(YEAR) * p["prem"]) ** 2
    return float(x[-1]), math.sqrt(v * max(1, workdays(days[-1] + timedelta(days=1), end)))


def vix_ratios(data: Data, asof: date, start: date, end: date, p: dict):
    s = data.get("^VIX")
    days = sorted(d for d in s if d <= asof)
    c, h = (np.array([s[d][i] for d in days]) for i in (0, 1))
    gap = max(0, workdays(days[-1] + timedelta(days=1), start - timedelta(days=1))) if start > days[-1] else 0
    n = max(1, workdays(max(start, days[-1] + timedelta(days=1)), end))
    m = len(c) - gap - n
    peak = np.lib.stride_tricks.sliding_window_view(h[gap + 1 :], n)[:m].max(axis=1)
    r = np.log(peak / c[:m])
    trend = np.log(c[20:m] / np.array([c[i - 20 : i].mean() for i in range(20, m)]))
    now_trend = math.log(c[-1] / c[-21:-1].mean())
    w = np.exp(-0.5 * (np.log(c[20:m] / c[-1]) / p["near"]) ** 2 - 0.5 * ((trend - now_trend) / p["trend"]) ** 2)
    seen = max((s[d][1] for d in days if d >= start), default=0.0)
    return c[-1], r[20:], w / w.sum(), seen


def cdf_function(kind, data: Data, asof: date, start: date, end: date, params: dict):
    """実際の値 → 累積確率 の関数を返す"""
    p = params[kind[0]]
    if kind[0] == "diff":
        s = scale_diff(data, kind[1], kind[2], asof, start, end, p)
        c = p["gap"] * 100 * (weekend_gap(data, kind[1], asof, start) - weekend_gap(data, kind[2], asof, start))
        k = s / math.sqrt(p["df"] / (p["df"] - 2))
        return lambda x: student.cdf((np.asarray(x) - c) / k, p["df"])
    if kind[0] == "rate":
        c, s = scale_rate(data, asof, end, p)
        k = s / math.sqrt(p["df"] / (p["df"] - 2))
        return lambda x: student.cdf((np.asarray(x) - c) / k, p["df"])
    now, r, w, seen = vix_ratios(data, asof, start, end, p)
    now *= math.exp(-p["gap"] * weekend_gap(data, "ES=F", asof, start))  # 株の先物が下がればVIXは上がる
    keep = np.argsort(-w)[:600]
    r, w = r[keep], w[keep] / w[keep].sum()

    def f(x):
        x = np.maximum(np.asarray(x, float), 1e-6)
        y = (student.cdf((np.log(x / now)[..., None] - r) / p["bw"], 8) * w).sum(-1)
        return np.where(x < seen, 0.0, y)

    return f


# ---------------------------------------------------------------- Metaculusの目盛り
def grid(lo: float, hi: float, zero, bins: int) -> np.ndarray:
    u = np.linspace(0, 1, bins + 1)
    if zero is None:
        return lo + (hi - lo) * u
    r = (hi - zero) / (lo - zero)
    return lo + (hi - lo) * (r**u - 1) / (r - 1)


def to_cdf(f, lo, hi, zero, open_lo, open_hi, bins=200) -> list[float]:
    """公式の決まり（1目盛りの最小と最大、開いた端の最小）に合わせる"""
    y = np.clip(np.asarray(f(grid(lo, hi, zero, bins)), float), 0, 1)
    a, z = (y[0] if open_lo else 0.0), (y[-1] if open_hi else 1.0)
    if not (open_lo and open_hi):
        y = (y - (0 if open_lo else y[0])) / max(1e-9, (1 if open_hi else y[-1]) - (0 if open_lo else y[0]))
    y = np.maximum.accumulate(np.clip(y, 0, 1))
    a, z = max(a, 0.001 if open_lo else 0.0), min(z, 0.999 if open_hi else 1.0)
    y = np.clip(y, a, z)
    u = np.linspace(a, z, bins + 1)
    return [float(v) for v in 0.985 * y + 0.015 * u]


def bucket(value: str, lo, hi, zero, bins=200) -> int:
    if value == "below_lower_bound":
        return 0
    if value == "above_upper_bound":
        return bins + 1
    v, g = float(value), grid(lo, hi, zero, bins)
    if v < lo:
        return 0
    if v > hi:
        return bins + 1
    return min(bins, max(1, int(np.searchsorted(g, v, side="left"))))


def mass(cdf, k: int) -> float:
    full = [0.0, *cdf, 1.0]
    return max(1e-9, full[k + 1] - full[k])


def at(cdf, q, lo, hi, zero, bins) -> float:
    return float(np.interp(q, cdf, grid(lo, hi, zero, bins)))


def median(cdf, lo, hi, zero, bins) -> float:
    return at(cdf, 0.5, lo, hi, zero, bins)


def width80(cdf, lo, hi, zero, bins) -> str:
    return f"{at(cdf, 0.1, lo, hi, zero, bins):.1f}〜{at(cdf, 0.9, lo, hi, zero, bins):.1f}"


def uniform_cdf(open_lo, open_hi, bins=200) -> list[float]:
    return list(np.linspace(0.05 if open_lo else 0.0, 0.95 if open_hi else 1.0, bins + 1))


def gain(cdf, base, k) -> float:
    """連続値の問題の点差（公式と同じく、対数の差×100を2で割る）"""
    return 50 * math.log(mass(cdf, k) / mass(base, k))


# ---------------------------------------------------------------- 設定を選ぶ（2025年まで）
START = {
    "diff": dict(half=30, long=0.25, imp=0.0, prem=0.9, earn=1.0, df=5, gap=0.0),
    "rate": dict(half=30, long=0.25, imp=0.0, prem=0.9, df=6),
    "vix": dict(near=0.2, trend=0.15, bw=0.04, gap=0.0),
}
CHOICES = {
    "diff": dict(half=(10, 20, 40, 80), long=(0.0, 0.2, 0.4), imp=(0.0, 0.3, 0.6, 0.9), prem=(0.8, 0.9, 1.0), earn=(0.0, 0.7, 1.0), df=(4, 6, 10, 30), gap=(0.0, 0.5, 1.0)),
    "rate": dict(half=(10, 20, 40, 80), long=(0.0, 0.2, 0.4), imp=(0.0, 0.3, 0.6, 0.9), prem=(0.8, 0.9, 1.0), df=(4, 6, 10, 30)),
    "vix": dict(near=(0.1, 0.2, 0.35, 0.6), trend=(0.08, 0.15, 0.3, 1.0), bw=(0.02, 0.035, 0.05, 0.08), gap=(0.0, 2.0, 4.0, 6.0)),
}
PAIRS = [("diff", "CL=F", "ES=F"), ("diff", "GC=F", "ES=F"), ("diff", "NQ=F", "ES=F"), ("diff", "NVDA", "AAPL"), ("diff", "NVDA", "MSFT")]


def outcome(kind, data: Data, start: date, end: date) -> float | None:
    if kind[0] == "vix":
        v = [x[1] for d, x in data.get("^VIX").items() if start <= d <= end]
        return max(v) if v else None
    if kind[0] == "rate":
        v = [(d, x[0]) for d, x in data.get("^TNX").items() if start <= d <= end]
        return max(v)[1] if v else None
    out = []
    for s in kind[1:]:
        rows = data.get(s)
        before, inside = [d for d in rows if start - timedelta(days=8) <= d < start], [d for d in rows if start <= d <= end]
        if not before or not inside:
            return None
        out.append(100 * (rows[max(inside)][0] / rows[max(before)][0] - 1))
    return out[0] - out[1]


def history(first: date, last: date):
    """2週間（月曜〜翌週金曜）の期間を、重ねずに並べる"""
    d = first + timedelta(days=(7 - first.weekday()) % 7)
    while d + timedelta(days=11) <= last:
        yield d, d + timedelta(days=11)
        d += timedelta(days=14)


def loglik(kind, data, params, periods, cache) -> list[float]:
    out = []
    for a, b in periods:
        key = (kind, a)
        if key not in cache:
            cache[key] = outcome(kind, data, a, b)
        y = cache[key]
        if y is None:
            continue
        w = {"diff": 0.1, "rate": 0.01, "vix": 0.1}[kind[0]]
        try:
            f = cdf_function(kind, data, a - timedelta(days=1), a, b, params)
            p = float(f(y + w / 2) - f(y - w / 2)) / w
        except (ValueError, IndexError):
            continue
        out.append(math.log(max(p, 1e-6)))
    return out


def tune(data: Data, first=date(2018, 1, 1), last=date(2025, 12, 31)) -> dict:
    params = {k: dict(v) for k, v in START.items()}
    periods, cache = list(history(first, last)), {}
    for name, kinds in (("diff", PAIRS), ("rate", [("rate",)]), ("vix", [("vix",)])):
        def score(p):
            return float(np.mean([np.mean(loglik(k, data, {name: p}, periods, cache)) for k in kinds]))
        best = score(params[name])
        print(f"設定選び {name}: 最初 {best:.4f}")
        for _ in range(2):
            for key, values in CHOICES[name].items():
                for v in values:
                    trial = {**params[name], key: v}
                    if trial != params[name] and (s := score(trial)) > best + 1e-4:
                        best, params[name] = s, trial
        print(f"設定選び {name}: 最後 {best:.4f} {params[name]}")
    return params


# ---------------------------------------------------------------- 実際の問題で答え合わせ
def current_price(symbol: str) -> float | None:
    """先物の今の値段。90分より古ければ使わない"""
    m = json.loads(fetch(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?range=1d&interval=5m"))["chart"]["result"][0]["meta"]
    fresh = datetime.now(timezone.utc).timestamp() - m["regularMarketTime"] < 90 * 60
    return float(m["regularMarketPrice"]) if fresh else None


def posts(slug: str, token: str) -> list[dict]:
    out, offset = [], 0
    while True:
        j = json.loads(fetch(f"{SITE}/api/posts/?tournaments={slug}&limit=50&offset={offset}&with_cp=true",
                             {**UA, "Authorization": f"Token {token}", "Accept": "application/json"}))
        out += j["results"]
        offset += 50
        if not j.get("next") or not j["results"]:
            return out


def questions(slug: str, token: str):
    for p in posts(slug, token):
        g = p.get("group_of_questions")
        for q in g["questions"] if g else [p["question"]] if p.get("question") else []:
            yield p["title"], q.get("label") or q["title"], q


def last_community(q: dict) -> list[float] | None:
    a = (q.get("aggregations") or {}).get("recency_weighted") or {}
    rows = a.get("history") or []
    v = (rows[-1] if rows else a.get("latest") or {}).get("forecast_values")
    return v if v and len(v) > 50 else None


def backtest(slugs: list[str], token: str) -> None:
    data = Data()
    params = tune(data)
    print("週末の動きを使わない場合との差（2018〜2025年、1期間あたりの対数点）")
    per, off = list(history(date(2018, 1, 1), date(2025, 12, 31))), {k: {**v, "gap": 0.0} for k, v in params.items() if "gap" in v}
    for k in [*PAIRS[:3], ("vix",)]:
        a, b = (loglik(k, data, x, per, {}) for x in (params, off))
        d = np.array(a) - np.array(b)
        print(f"   {'/'.join(k)}: {d.mean():+.4f}（標準誤差{d.std() / math.sqrt(len(d)):.4f}）")
    grand = []
    for slug in slugs:
        rows, skipped = [], {}
        for title, label, q in questions(slug, token):
            kind = kind_of(title)
            if not kind:
                skipped[title[:46]] = skipped.get(title[:46], 0) + 1
                continue
            close = datetime.fromisoformat((q.get("actual_close_time") or q["scheduled_close_time"]).replace("Z", "+00:00")).astimezone(NY)
            per = period_of(label, close.date())
            if not per:
                skipped[label] = 1
                continue
            s = q["scaling"]
            lo, hi, zero = s["range_min"], s["range_max"], s.get("zero_point")
            ol, oh, bins = q["open_lower_bound"], q["open_upper_bound"], q.get("inbound_outcome_count") or s.get("inbound_outcome_count") or 200
            asof = close.date() - timedelta(days=0 if close.hour >= 17 else 1)
            cdf = to_cdf(cdf_function(kind, data, asof, *per, params), lo, hi, zero, ol, oh, bins)
            mine = outcome(kind, data, *per) if per[1] < datetime.now(NY).date() else None
            if mine is None:
                skipped["結果なし " + label] = 1
                continue
            res = q.get("resolution") or str(mine)  # 公式の結果が見えない時は、値動きから計算した結果を使う
            k, base, cp = bucket(res, lo, hi, zero, bins), uniform_cdf(ol, oh, bins), last_community(q)
            g, c = gain(cdf, base, k), gain(cp, base, k) if cp and len(cp) == bins + 1 else None
            g0 = gain(to_cdf(cdf_function(kind, data, asof, *per, {**params, **off}), lo, hi, zero, ol, oh, bins), base, k)
            rows.append((kind, g, c, g0))
            print(f"{slug} {'/'.join(kind)} {label[:24]} 締切{close:%m-%d %H時} 結果{mine:.2f} 範囲{lo:g}〜{hi:g} 中央{median(cdf, lo, hi, zero, bins):.2f} 幅{width80(cdf, lo, hi, zero, bins)} 点{g:+.0f} みんな{'—' if c is None else f'{c:+.0f}'}")
        both = [(g, c) for _, g, c, _ in rows if c is not None]
        print(f"== {slug}: {len(rows)}問 一様との差 合計{sum(r[1] for r in rows):+.0f}（週末の動きなしなら{sum(r[3] for r in rows):+.0f}） / みんなとの差 {sum(g - c for g, c in both):+.0f}（{len(both)}問）")
        for name in sorted({'/'.join(k) for k, *_ in rows}):
            r = [(g, c) for k, g, c, _ in rows if '/'.join(k) == name]
            print(f"   {name}: {len(r)}問 平均{np.mean([g for g, _ in r]):+.1f} みんな{np.mean([c for _, c in r if c is not None]) if any(c is not None for _, c in r) else float('nan'):+.1f}")
        inside = [g for _, g, *_ in rows]
        print(f"   点の内訳: 最低{min(inside, default=0):+.0f} 最高{max(inside, default=0):+.0f}", "対象外:", sum(skipped.values()), "問")
        grand += rows
    d = [g - c for _, g, c, _ in grand if c is not None]
    if d:
        print(f"全体: みんなとの差 1問平均{np.mean(d):+.2f}（標準誤差{np.std(d) / math.sqrt(len(d)):.2f}、{len(d)}問）")
    print("選んだ設定", json.dumps(params))


# ---------------------------------------------------------------- 本番
def when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def due(q: dict, now: datetime) -> bool:
    """採点は締切時点の予測だけ。初回と、1日1回と、締切前6時間は毎回出し直す"""
    if when(q["scheduled_close_time"]) <= now or q.get("open_time") and when(q["open_time"]) > now or q.get("resolution"):
        return False
    mine = ((q.get("my_forecasts") or {}).get("latest") or {}).get("start_time")
    if not mine or when(q["scheduled_close_time"]) - now < timedelta(hours=6):
        return True
    last = datetime.fromtimestamp(mine, timezone.utc) if isinstance(mine, (int, float)) else when(mine)
    return now - last > timedelta(hours=20)


def valid(cdf: list[float], open_lo: bool, open_hi: bool, bins: int) -> bool:
    d = np.diff(cdf)
    ends = (cdf[0] >= 0.001 - 1e-9 if open_lo else abs(cdf[0]) < 1e-9) and (cdf[-1] <= 0.999 + 1e-9 if open_hi else abs(cdf[-1] - 1) < 1e-9)
    return bool(len(cdf) == bins + 1 and np.isfinite(cdf).all() and d.min() >= 0.01 / bins * 0.999 and d.max() <= 0.2 * 200 / bins and ends)


def send(question_id: int, cdf: list[float], token: str) -> None:
    body = json.dumps([{"question": question_id, "continuous_cdf": cdf, "probability_yes": None, "probability_yes_per_category": None}]).encode()
    req = urllib.request.Request(f"{SITE}/api/questions/forecast/", data=body, method="POST",
                                 headers={**UA, "Authorization": f"Token {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=40) as r:
        r.read()


def live(token: str, armed: bool, now: datetime | None = None, data: Data | None = None, price=current_price) -> int:
    now = now or datetime.now(timezone.utc)
    ny = now.astimezone(NY)
    slug = f"market-pulse-{ny:%y}q{(ny.month - 1) // 3 + 1}"
    asof = ny.date() - timedelta(days=0 if ny.hour >= 17 else 1)
    data, sent, bad, other = data or Data(), 0, 0, 0
    for symbol in IMPLIED:
        try:
            if v := price(symbol):
                data.now[symbol] = v
        except Exception as e:
            print("今の値段を取得できず:", symbol, type(e).__name__)
    for title, label, q in questions(slug, token):
        kind = kind_of(title)
        if not kind:
            other += 1
            continue
        if not due(q, now):
            continue
        name = f"{'/'.join(kind)} {label}"
        try:
            per = period_of(label, when(q["scheduled_close_time"]).astimezone(NY).date())
            if not per or not -1 <= (per[0] - when(q["scheduled_close_time"]).astimezone(NY).date()).days <= 4:
                raise ValueError(f"期間を読めない: {label}")
            for symbol in {"diff": kind[1:], "rate": ("^TNX",), "vix": ("^VIX",)}[kind[0]]:
                newest = max((d for d in data.get(symbol) if d <= asof), default=date.min)
                if (asof - newest).days > 5:
                    raise ValueError(f"値動きが古い: {symbol} {newest}")
            s = q["scaling"]
            bins = q.get("inbound_outcome_count") or s.get("inbound_outcome_count") or 200
            args = s["range_min"], s["range_max"], s.get("zero_point")
            cdf = to_cdf(cdf_function(kind, data, asof, *per, TUNED), *args, q["open_lower_bound"], q["open_upper_bound"], bins)
            if not valid(cdf, q["open_lower_bound"], q["open_upper_bound"], bins):
                raise ValueError("分布が公式の決まりに合わない")
            if armed:
                send(q["id"], cdf, token)
            sent += 1
            print(f"{'投稿' if armed else '試し'} {name} 中央{median(cdf, *args, bins):.2f} 80%の幅{width80(cdf, *args, bins)}")
        except Exception as e:
            bad += 1
            print("失敗:", name, type(e).__name__, str(e)[:200])
    print(json.dumps({"大会": slug, "投稿": armed, "予測": sent, "失敗": bad, "対象外の問題": other}, ensure_ascii=False))
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", nargs="?", const="market-pulse-26q1,market-pulse-26q2,market-pulse-26q3,market-pulse-26q4")
    a = ap.parse_args()
    if a.backtest:
        backtest(a.backtest.split(","), os.environ["METACULUS_TOKEN"])
    else:
        raise SystemExit(live(os.environ["METACULUS_TOKEN"], os.getenv("MARKET_ARMED", "").lower() == "true"))
