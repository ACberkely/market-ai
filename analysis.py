"""
A close look at one stock: returns, trend, risk, the business and the news.
market_ai.py uses this file, so you don't need to run it yourself.
"""
import math
import re

import pandas as pd

YEAR = 252                  # trading days in a year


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


# ---------- The numbers ----------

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
    result = {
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
        "next_report": next_report(info, today),
    }
    result["looks"] = rate(result)
    return result


def next_report(info, today):
    """The day of the next earnings report, if Yahoo knows it."""
    stamp = number(info.get("earningsTimestampStart") or info.get("earningsTimestamp"), 0)
    if stamp is None:
        return None
    date = pd.Timestamp(stamp, unit="s")
    return str(date.date()) if date > today else None


def rate(a):
    """Rate each area good, ok or bad with simple fixed cutoffs. Areas with no numbers are left out."""
    def look(good, bad):
        return "good" if good else "bad" if bad else "ok"

    looks = {}
    up, rising = a["above200"] > 0, a["average200_rising"]
    looks["trend"] = look(up and rising, not up and not rising)
    year = next((r for r in a["returns"] if r["period"] == "1 year"), None)
    if year and year["market"] is not None:
        gap = year["stock"] - year["market"]
        looks["market"] = look(gap > 3, gap < -3)
    if a["sales_growth"] is not None:
        profit = a["profit_growth"]
        looks["growth"] = look(a["sales_growth"] >= 8 and (profit is None or profit >= 0), a["sales_growth"] < 0)
    if a["margin"] is not None:
        looks["profit"] = look(a["margin"] >= 15, a["margin"] < 5)
    pe = a["next_pe"] if (a["next_pe"] or 0) > 0 else a["pe"]
    if (pe or 0) > 0:
        looks["price"] = look(pe < 18, pe > 30)
    looks["risk"] = look(a["swing"] < 20, a["swing"] > 35)
    return looks


# ---------- The news ----------

TOPICS = [      # the first match wins
    ("Legal trouble", r"lawsuit|sues|sued|probe|investigat|antitrust|court|judge|fined|regulator"),
    ("Deals", r"acqui|merger|buyout|takeover|partnership|\bdeal\b"),
    ("Analysts", r"upgrade|downgrade|price target|analyst|rating"),
    ("Earnings", r"earnings|profit|revenue|sales|quarter|guidance|results|forecast"),
    ("Products", r"launch|unveil|introduc|release|new product"),
]
GOOD_WORDS = r"\b(beats?|surges?|soars?|jumps?|gains?|rall(?:y|ies)|rises?|record|upgrade[sd]?|wins?|tops?|strong|raises?|boosts?|outperforms?|bullish|climbs?)\b"
BAD_WORDS = r"\b(miss(?:es)?|falls?|drops?|plunges?|sinks?|slumps?|slides?|cuts?|downgrade[sd]?|lawsuit|sues|probe|recalls?|weak|warns?|warning|loss(?:es)?|layoffs?|fears?|bearish|tumbles?|risks?|crash(?:es)?)\b"


COMPANY_WORDS = {"inc", "inc.", "corp", "corp.", "corporation", "company", "co", "co.", "&", "and", "plc", "ltd", "ltd.",
                 "limited", "holdings", "group", "systems", "platforms", "technologies", "the", "n.v.", "s.a.", "com"}
COMMON_WORDS = {"union", "southern", "general", "american", "united", "bank", "first", "home", "applied", "advanced", "goldman", "texas"}


def names_company(title, ticker, name):
    """Is this headline about the company? Yahoo mixes in plenty of stories about others."""
    words = [w for w in name.replace(",", "").replace(".com", "").split() if w.lower() not in COMPANY_WORDS]
    if not words:
        return True
    if len(words) > 1 and (len(words[0]) < 5 or words[0].lower() in COMMON_WORDS):
        short = " ".join(words[:2])                # Eli Lilly, Union Pacific
    elif words[0].lower() in COMMON_WORDS:
        short = words[0] + " Co"                   # Southern Co
    else:
        short = words[0]                           # Cisco, NVIDIA, Visa
    if re.search(r"\b" + re.escape(short), title, re.I):
        return True
    return re.search(r"\(" + re.escape(ticker) + r"\)" + (r"|\b" + re.escape(ticker) + r"\b" if len(ticker) > 2 else ""), title) is not None


def read_news(items, ticker, name, fund):
    """Tidy up Yahoo's headlines and guess each one's topic and tone from its words."""
    news = []
    for item in items or []:
        item = item.get("content") or item
        title = (item.get("title") or "").strip()
        link = ((item.get("clickThroughUrl") or {}).get("url") or (item.get("canonicalUrl") or {}).get("url") or "")
        if not title or not link.startswith("https://") or title in [n["title"] for n in news]:
            continue
        if re.search(r"\b(suicide|killed|kills|murder|rape|sexual|assault|shooting)", title, re.I):
            continue                               # tragic stories aren't market news
        if not fund and not names_company(title, ticker, name):
            continue
        words = title.lower()
        good, bad = len(re.findall(GOOD_WORDS, words)), len(re.findall(BAD_WORDS, words))
        news.append({"title": title[:200], "link": link, "date": (item.get("pubDate") or "")[:10],
                     "source": (item.get("provider") or {}).get("displayName") or "Yahoo Finance",
                     "topic": next((name for name, find in TOPICS if re.search(find, words)), "General"),
                     "tone": "good" if good > bad else "bad" if bad > good else "neutral"})
    return news[:10]
