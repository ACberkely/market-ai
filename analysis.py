"""
The two bigger sections of the website:
  deep_analysis  looks closely at one stock: returns, trend, risk and the business
  year_plan      a one-year, medium-risk plan for pretend money, tested on past years

market_ai.py uses this file, so you don't need to run it yourself.
"""
import math

import numpy as np
import pandas as pd

YEAR = 252                  # trading days in a year
AIM = 10                    # medium risk: the whole plan should swing about 10% a year
MOST = {"company": 60, "fund": 80}   # never put more than this % of the money in
STOP = 10                   # sell everything if the plan falls this % below its highest point
SMALLEST_TRADE = 0.02       # skip trades smaller than 2% of the money
COST = 0.0005               # each trade costs 0.05%


def number(x, digits=2):
    """A clean number, or None when Yahoo didn't give us one."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, digits) if math.isfinite(x) else None


def percent(x):
    """Yahoo writes 12% as 0.12."""
    x = number(x, 6)
    return None if x is None else round(x * 100, 1)


def by_day(prices):
    """Prices with dividends counted, labelled by plain dates so two stocks line up."""
    price = prices["Adj Close"].copy()
    price.index = pd.DatetimeIndex([pd.Timestamp(d.date()) for d in prices.index])
    return price[~price.index.duplicated(keep="last")]


def swing(price):
    """How much the price usually swings in a year, in %."""
    return float(price.pct_change().iloc[-YEAR:].std() * math.sqrt(YEAR) * 100)


# ---------- Section 1: the in-depth analysis ----------

def return_since(price, start):
    """The % gain since a date, or None if the prices don't go back that far."""
    before = price[:start]
    return None if len(before) == 0 else round(float(price.iloc[-1] / before.iloc[-1] - 1) * 100, 1)


def deep_analysis(prices, market, info):
    price = by_day(prices)
    today = price.index[-1]
    other = None if market is None else by_day(market)[:today]

    periods = [("1 month", 1), ("3 months", 3), ("6 months", 6), ("1 year", 12), ("3 years", 36), ("5 years", 60)]
    returns = []
    for name, months in periods:
        start = today - pd.DateOffset(months=months)
        own = return_since(price, start)
        if own is not None:
            returns.append({"period": name, "stock": own,
                            "market": None if other is None else return_since(other, start)})

    ends = price.groupby(price.index.year).last()
    years = [[int(y), round(float(c) * 100, 1)] for y, c in ends.pct_change().dropna().iloc[-8:].items()]

    five = price[today - pd.DateOffset(years=5):]
    below = (five / five.cummax() - 1) * 100
    change = five.pct_change() * 100
    weekly = below.resample("W").min().dropna()    # the lowest point of each week

    beta = None
    if other is not None:
        both = pd.concat([price.pct_change(), other.pct_change()], axis=1).dropna().iloc[-2 * YEAR:]
        if len(both) > 100 and both.iloc[:, 1].var() > 0:
            beta = number(both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var())

    average50, average200 = price.rolling(50).mean(), price.rolling(200).mean()
    paid = float(prices["Dividends"].iloc[-YEAR:].sum()) if "Dividends" in prices else 0
    close = float(prices["Close"].iloc[-1])
    return {
        "through": str(today.date()),
        "returns": returns, "years": years,
        "above50": round(float(price.iloc[-1] / average50.iloc[-1] - 1) * 100, 1),
        "above200": round(float(price.iloc[-1] / average200.iloc[-1] - 1) * 100, 1),
        "average200_rising": bool(average200.iloc[-1] > average200.iloc[-22]),
        "swing": round(swing(price), 1),
        "market_swing": None if other is None else round(swing(other), 1),
        "beta": beta,
        "worst_fall": round(float(below.min()), 1), "worst_fall_day": str(below.idxmin().date()),
        "below_peak": round(float(below.iloc[-1]), 1),
        "worst_day": round(float(change.min()), 1), "worst_day_date": str(change.idxmin().date()),
        "falls": [[str(min(d, today).date()), round(float(v), 1)] for d, v in weekly.items()],
        "dividend": round(paid / close * 100, 2),
        "sales_growth": percent(info.get("revenueGrowth")),
        "profit_growth": percent(info.get("earningsGrowth")),
        "margin": percent(info.get("profitMargins")),
        "debt": number(info.get("debtToEquity"), 0),
        "pe": number(info.get("trailingPE"), 1), "next_pe": number(info.get("forwardPE"), 1),
        "target": number(info.get("targetMeanPrice")), "analysts": number(info.get("numberOfAnalystOpinions"), 0),
    }


# ---------- Section 2: the one-year plan ----------

def follow_plan(price, average, first, share):
    """
    Follow the plan's rules day by day for up to a year, starting on day number `first`.
    Each choice uses the day before's price, so it can't peek at the future.
    Money that isn't in the stock earns nothing.
    """
    days, p, avg = price.index, price.to_numpy(), average.to_numpy()
    begin = days[first]
    checks = [begin + pd.DateOffset(months=m) for m in range(12)]
    finish = begin + pd.DateOffset(years=1)
    stock, cash, best, peak, deepest, stopped = 0.0, 1.0, 1.0, 1.0, 0.0, False
    step, sales, goal = 0, 0, 0.0
    for i in range(first, len(p)):
        if i > first:
            stock *= p[i] / p[i - 1]
        # The safety stop looks at last night's total and sells at today's close.
        total = stock + cash
        if stock > 0 and i > first and last <= best * (1 - STOP / 100):
            cash, stock = cash + stock * (1 - COST), 0.0
            stopped, sales, goal = True, sales + 1, 0.0
            best = stock + cash                    # the next stop counts from here
        if step < 12 and days[i] >= checks[step]:
            while step < 12 and days[i] >= checks[step]:
                step += 1
            rising = p[i - 1] > avg[i - 1]
            stopped = stopped and not rising       # after a stop, wait for a rising trend
            goal = 0.0 if stopped else share / 100 * min(step, 3) / 3 * (1 if rising else 0.5)
            total = stock + cash
            trade = goal * total - stock
            if abs(trade) >= SMALLEST_TRADE * total:
                stock, cash = stock + trade, cash - trade - abs(trade) * COST
        last = stock + cash
        best, peak = max(best, last), max(peak, last)
        deepest = min(deepest, last / peak - 1)
        if days[i] >= finish:
            break
    return {"money": stock + cash, "deepest": deepest * 100, "stops": sales, "step": step,
            "share": stock / (stock + cash) * 100, "goal": goal * 100, "stopped": stopped, "end": i}


def pick_share(price, limit):
    """A jumpier stock gets a smaller share of the money."""
    return int(min(limit, max(5, round(AIM / swing(price) * 100 / 5) * 5)))


def test_plan(price, average, limit):
    """Try the plan starting in every past month, next to buying once and holding."""
    results = []
    starts = pd.Series(range(len(price)), index=price.index).groupby([price.index.year, price.index.month]).first()
    for first in starts:
        if first <= YEAR or price.index[first] + pd.DateOffset(years=1) > price.index[-1]:
            continue
        run = follow_plan(price, average, first, pick_share(price.iloc[:first], limit))
        held = price.iloc[first:run["end"] + 1]
        results.append({"start": price.index[first], "plan": (run["money"] - 1) * 100, "plan_fall": run["deepest"],
                        "stopped": run["stops"] > 0, "hold": float(held.iloc[-1] / held.iloc[0] - 1) * 100,
                        "hold_fall": float((held / held.cummax() - 1).min()) * 100})
    if len(results) < 24:
        return None
    r = pd.DataFrame(results)

    def summary(name):
        x = r[name]
        return {"bad": round(float(x.quantile(0.1)), 1), "middle": round(float(x.median()), 1),
                "good": round(float(x.quantile(0.9)), 1), "worst": round(float(x.min()), 1),
                "lost": round(float((x < 0).mean()) * 100), "fall": round(float(r[name + "_fall"].median()), 1),
                "worst_fall": round(float(r[name + "_fall"].min()), 1)}
    return {"starts": len(r), "from": str(r["start"].iloc[0].date()), "to": str(price.index[-1].date()),
            "plan": summary("plan"), "hold": summary("hold"), "stopped": round(float(r["stopped"].mean()) * 100)}


def year_plan(prices, kind, old):
    """Make a new plan, or keep following the old one until its year is over."""
    price = by_day(prices)
    average = price.rolling(200).mean()
    today = price.index[-1]
    limit = MOST["fund" if kind in ("ETF", "MUTUALFUND", "INDEX") else "company"]

    # Changing a plan halfway would be cheating, so an old one stays until it finishes.
    if old and today < pd.Timestamp(old["made"]) + pd.DateOffset(years=1, days=7):
        plan = {k: old[k] for k in ("made", "share", "limit", "swing", "test")}
    else:
        plan = {"made": str(today.date()), "share": pick_share(price, limit), "limit": limit,
                "swing": round(swing(price), 1), "test": test_plan(price, average, limit)}
    plan.update({"aim": AIM, "stop": STOP, "through": str(today.date()),
                 "price": round(float(prices["Close"].iloc[-1]), 2),
                 "average200": round(float(prices["Close"].iloc[-200:].mean()), 2),
                 "rising": bool(price.iloc[-1] > average.iloc[-1])})

    # The plan starts on the first trading day after it was made.
    after = np.flatnonzero(price.index > pd.Timestamp(plan["made"]))
    if len(after):
        first = int(after[0])
        run = follow_plan(price, average, first, plan["share"])
        plan["progress"] = {"started": str(price.index[first].date()), "ended": str(price.index[run["end"]].date()),
                            "change": round((run["money"] - 1) * 100, 1), "share": round(run["share"], 1),
                            "goal": round(run["goal"], 1), "step": run["step"], "stopped": run["stopped"],
                            "hold": round(float(price.iloc[run["end"]] / price.iloc[first] - 1) * 100, 1)}
    return plan
