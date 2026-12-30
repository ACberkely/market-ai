"""
The $20 million plan: one medium-risk mix of the whole market for one year, with pretend money.
market_ai.py uses this file when you run:   python market_ai.py PLAN

How it works
  1. Most of the money goes into big funds, split so the whole mix is medium risk.
  2. A small part goes into 10 companies, picked from a shortlist by their numbers.
  3. The mix is bought in 3 monthly steps, then put back in shape every 3 months.
  4. The mix is tested on past years, including the 2008 crash.
"""
import math

import numpy as np
import pandas as pd
import yfinance as yf

from analysis import YEAR, by_day, number, percent, swing

MONEY = 20_000_000
PICKS = 10
PER_SECTOR = 2              # at most this many companies from one part of the economy
DRIFT = 0.20                # reshape the mix when a part is a fifth above or below its goal
COST = 0.0005               # each trade costs 0.05%

# The mix. "key" is a short name for the code, and "share" is the % of the money.
PARTS = [
    {"key": "us", "name": "US stocks", "share": 30, "ticker": "VTI", "fund": "Vanguard Total Stock Market",
     "why": "The main engine for growth. One fund owns thousands of US companies."},
    {"key": "world", "name": "Stocks outside the US", "share": 15, "ticker": "VEU", "fund": "Vanguard FTSE All-World ex-US",
     "why": "So the plan doesn't depend on one country."},
    {"key": "picks", "name": "10 picked companies", "share": 15, "ticker": None, "fund": None,
     "why": "The part that uses this site's numbers. It's small, because picking companies is hard."},
    {"key": "bonds", "name": "US bonds", "share": 10, "ticker": "BND", "fund": "Vanguard Total Bond Market",
     "why": "Steady interest. They often help when the economy slows down."},
    {"key": "short", "name": "Short-term bonds", "share": 10, "ticker": "BSV", "fund": "Vanguard Short-Term Bond",
     "why": "They lose less than longer bonds if interest rates keep rising."},
    {"key": "inflation", "name": "Inflation-protected bonds", "share": 5, "ticker": "TIP", "fund": "iShares TIPS Bond",
     "why": "Their value is adjusted when everyday prices go up."},
    {"key": "gold", "name": "Gold", "share": 5, "ticker": "GLD", "fund": "SPDR Gold Shares",
     "why": "It often moves differently from stocks and bonds."},
    {"key": "cash", "name": "Cash that earns interest", "share": 10, "ticker": "BIL", "fund": "SPDR 1-3 Month T-Bill",
     "why": "Very short loans to the US government. The safe part, ready for buying after a fall."},
]

# Big, well-known companies from all 11 parts of the economy. Only these are compared.
SHORTLIST = """AAPL MSFT NVDA AVGO CSCO  GOOGL META NFLX TMUS  AMZN TSLA HD MCD  WMT COST PG KO
LLY JNJ UNH ABBV  JPM BRK-B V GS  CAT GE HON UNP  XOM CVX COP  NEE SO DUK  LIN FCX SHW  PLD AMT EQIX""".split()


def get_prices(ticker, start):
    data = yf.Ticker(ticker).history(start=start, auto_adjust=False)
    now = pd.Timestamp.now(tz="America/New_York")
    if len(data) and data.index[-1].date() == now.date() and now.hour < 17:
        data = data.iloc[:-1]                      # today isn't finished, so leave it out
    return data.dropna(subset=["Close", "Adj Close"])


# ---------- Pick the companies ----------

def look_up_companies():
    """Get the numbers we compare for every company on the shortlist."""
    rows = []
    start = (pd.Timestamp.now() - pd.DateOffset(months=14)).strftime("%Y-%m-%d")
    for ticker in SHORTLIST:
        try:
            data = get_prices(ticker, start)
            info = yf.Ticker(ticker).info or {}
            price = by_day(data)
            before = price[:price.index[-1] - pd.DateOffset(years=1)]
            rows.append({"ticker": ticker, "name": info.get("longName") or ticker, "sector": info.get("sector") or "Unknown",
                         "price": round(float(data["Close"].iloc[-1]), 2),
                         "year": round(float(price.iloc[-1] / before.iloc[-1] - 1) * 100, 1),
                         "swing": round(swing(price), 1), "growth": percent(info.get("revenueGrowth")),
                         "margin": percent(info.get("profitMargins")), "next_pe": number(info.get("forwardPE"), 1)})
        except Exception as problem:
            print(f"Left {ticker} out of the shortlist: {problem}")
    return pd.DataFrame(rows)


def pick_companies(companies):
    """
    Put the companies in order five times: by growth, profit, price tag, last year's return and calmness.
    A company's score is its average place, from 0 (last at everything) to 100 (first at everything).
    """
    c = companies.copy()
    for column in ("growth", "margin", "next_pe"):
        c[column] = pd.to_numeric(c[column])
    c = c[(c["margin"] > 0) & (c["next_pe"] > 0)]   # only companies that make money
    high = c[["growth", "margin", "year"]].rank(pct=True)
    low = c[["next_pe", "swing"]].rank(pct=True, ascending=False)
    c["score"] = (pd.concat([high, low], axis=1).fillna(0.5).mean(axis=1) * 100).round().astype(int)
    c = c.sort_values(["score", "ticker"], ascending=[False, True])
    return c.groupby("sector", sort=False).head(PER_SECTOR).sort_values("score", ascending=False, kind="stable").head(PICKS), len(c)


# ---------- Follow the plan day by day ----------

def follow_mix(prices, goals, groups, cash, first):
    """
    prices: one column per holding.  goals: each holding's share, adding up to 1.
    groups: which part of the mix each holding is in.  cash: the column that holds the waiting money.
    """
    p, days = prices.to_numpy(), prices.index
    begin = days[first]
    checks = [begin + pd.DateOffset(months=m) for m in (0, 1, 2, 3, 6, 9)]
    finish = begin + pd.DateOffset(years=1)
    held = np.zeros(p.shape[1])
    held[cash] = 1.0
    part_goal = np.bincount(groups, goals)
    peak, deepest, step = 1.0, 0.0, 0
    for i in range(first, len(p)):
        if i > first:
            held = held * p[i] / p[i - 1]
        while step < len(checks) and days[i] >= checks[step]:
            step += 1
            total = held.sum()
            if step <= 3:                          # buying: one more third each month
                want = goals * step / 3
                want[cash] += 1 - want.sum()
            else:                                  # checking: only reshape if a part drifted
                parts = np.bincount(groups, held) / total
                if (np.abs(parts / part_goal - 1) <= DRIFT).all():
                    continue
                want = goals
            traded = np.abs(want * total - held).sum()
            held = want * (total - traded * COST)
        total = held.sum()
        peak = max(peak, total)
        deepest = min(deepest, total / peak - 1)
        if days[i] >= finish:
            break
    return {"change": (total - 1) * 100, "deepest": deepest * 100, "step": step, "end": i, "held": held / total}


def test_mix(funds):
    """
    Start the plan in every past month. The picked companies are swapped for the US stock fund,
    because testing today's winners on the past would be cheating.
    """
    parts = [p for p in PARTS if p["ticker"]]
    goals = np.array([p["share"] for p in parts], float)
    goals[0] += sum(p["share"] for p in PARTS if not p["ticker"])
    goals, groups, cash = goals / 100, np.arange(len(parts)), len(parts) - 1
    prices = funds[[p["ticker"] for p in parts]]
    us = prices.iloc[:, 0]
    starts = pd.Series(range(len(prices)), index=prices.index).groupby([prices.index.year, prices.index.month]).first()
    results = []
    for first in starts:
        if prices.index[first] + pd.DateOffset(years=1) > prices.index[-1]:
            continue
        run = follow_mix(prices, goals, groups, cash, first)
        stocks = us.iloc[first:run["end"] + 1]
        results.append({"plan": run["change"], "plan_fall": run["deepest"],
                        "stocks": float(stocks.iloc[-1] / stocks.iloc[0] - 1) * 100,
                        "stocks_fall": float((stocks / stocks.cummax() - 1).min()) * 100})
    r = pd.DataFrame(results)

    def summary(name):
        x = r[name]
        return {"worst": round(float(x.min()), 1), "bad": round(float(x.quantile(0.1)), 1),
                "middle": round(float(x.median()), 1), "good": round(float(x.quantile(0.9)), 1),
                "lost": round(float((x < 0).mean()) * 100), "fall": round(float(r[name + "_fall"].min()), 1)}
    return {"starts": len(r), "from": str(prices.index[0].date()), "to": str(prices.index[-1].date()),
            "plan": summary("plan"), "stocks": summary("stocks")}


# ---------- Put it together ----------

def make_portfolio(old=None):
    """Make a new plan, or keep following the old one until its year is over."""
    fund_data = {p["ticker"]: get_prices(p["ticker"], "2007-05-30") for p in PARTS if p["ticker"]}
    funds = pd.concat({t: by_day(d) for t, d in fund_data.items()}, axis=1).dropna()
    today = funds.index[-1]

    # Changing a plan halfway would be cheating, so an old one stays until it finishes.
    if old and today < pd.Timestamp(old["made"]) + pd.DateOffset(years=1, days=7):
        plan = {k: v for k, v in old.items() if k != "progress"}
    else:
        picks, compared = pick_companies(look_up_companies())
        if len(picks) < PICKS:
            raise SystemExit("Yahoo didn't send enough company numbers to pick from. Try again later.")
        parts = []
        for p in PARTS:
            if p["ticker"]:
                holdings = [{"ticker": p["ticker"], "name": p["fund"], "share": p["share"],
                             "price": round(float(fund_data[p["ticker"]]["Close"].iloc[-1]), 2)}]
            else:
                # The JSON file can't hold "not a number", so turn those into None.
                holdings = [{k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}
                            | {"share": p["share"] / PICKS} for row in picks.to_dict("records")]
            parts.append({"key": p["key"], "name": p["name"], "share": p["share"], "why": p["why"], "holdings": holdings})
        plan = {"made": str(today.date()), "money": MONEY, "compared": compared, "parts": parts, "test": test_mix(funds)}
    plan["through"] = str(today.date())

    # How is it doing?
    everything = [(h, i) for i, p in enumerate(plan["parts"]) for h in p["holdings"]]
    start = (pd.Timestamp(plan["made"]) - pd.DateOffset(months=13)).strftime("%Y-%m-%d")
    prices = pd.concat({h["ticker"]: funds[h["ticker"]] if h["ticker"] in funds else by_day(get_prices(h["ticker"], start))
                        for h, _ in everything}, axis=1).dropna()
    goals = np.array([h["share"] for h, _ in everything]) / 100
    if "swing" not in plan:
        mix = (prices.pct_change().iloc[-YEAR:] * goals).sum(axis=1)
        plan["swing"] = round(float(mix.std() * math.sqrt(YEAR) * 100), 1)
    after = np.flatnonzero(prices.index > pd.Timestamp(plan["made"]))
    if len(after):
        first = int(after[0])
        groups = np.array([i for _, i in everything])
        cash = [p["key"] for p in plan["parts"]].index("cash")
        run = follow_mix(prices, goals, groups, int(np.flatnonzero(groups == cash)[0]), first)
        us = prices[plan["parts"][0]["holdings"][0]["ticker"]]
        plan["progress"] = {"started": str(prices.index[first].date()), "ended": str(prices.index[run["end"]].date()),
                            "change": round(run["change"], 2), "step": run["step"],
                            "stocks": round(float(us.iloc[run["end"]] / us.iloc[first] - 1) * 100, 2)}
    return plan
