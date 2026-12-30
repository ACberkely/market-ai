"""
Market AI
Pick a stock, and this program:
  1. downloads about 15 years of prices
  2. trains two AI models and tests them on days they have never seen
  3. makes a 4-layer forecast for the next trading day
  4. makes an in-depth analysis and a one-year practice plan (see analysis.py)
  5. saves everything in site/data so the website can show it

Run it with:   python market_ai.py AAPL
This is a learning project, not money advice.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import deep_analysis, year_plan

DATA_FOLDER = Path(__file__).parent / "site" / "data"
GROUPS = ["big drop", "small drop", "flat", "small rise", "big rise"]
CLUES = ["1-day move", "5-day move", "20-day move",
         "Above 50-day average", "Above 200-day average",
         "5-day bumpiness", "20-day bumpiness",
         "Day's price range", "Volume vs normal"]
FEWEST_DAYS = 1000      # about 4 years: with less, the AI can't learn or be tested fairly


# ---------- Step 1: get the prices and the facts ----------

def download_prices(ticker):
    now = pd.Timestamp.now(tz="America/New_York")
    start = (now - pd.DateOffset(years=15)).strftime("%Y-%m-%d")
    data = pd.DataFrame()
    for attempt in range(3):                       # Yahoo is sometimes busy, so try 3 times
        try:
            data = yf.Ticker(ticker).history(start=start, auto_adjust=False)
        except Exception as problem:
            print("Download problem:", problem)
        if len(data) > 0:
            break
        time.sleep(10)
    if len(data) == 0:
        sys.exit(f"No prices found for {ticker}. Check the ticker, or try again later.")
    if data.index[-1].date() == now.date() and now.hour < 17:
        data = data.iloc[:-1]                      # today isn't finished, so leave it out
    return data


def download_facts(ticker):
    """Facts about the company. If Yahoo doesn't answer, we carry on without them."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as problem:
        print("No company facts this time:", problem)
        info = {}
    facts = {
        "name": info.get("longName") or info.get("shortName") or ticker,
        "kind": info.get("quoteType"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "pe": info.get("trailingPE"),
        "currency": info.get("currency") or "USD",
    }
    return facts, info


def download_market():
    """S&P 500 prices to compare with. If Yahoo doesn't answer, we carry on without them."""
    try:
        start = (pd.Timestamp.now() - pd.DateOffset(years=6)).strftime("%Y-%m-%d")
        data = yf.Ticker("SPY").history(start=start, auto_adjust=False).dropna(subset=["Close", "Adj Close"])
        return data if len(data) > 0 else None
    except Exception as problem:
        print("No S&P 500 prices this time:", problem)
        return None


# ---------- Step 2: make the clues ----------

def add_clues(data):
    """Every clue uses only that day and earlier days, so the AI can't peek at the future."""
    data = data.copy()
    price = data["Adj Close"]                      # price with dividends counted
    data["Change"] = price.pct_change() * 100
    data["1-day move"] = data["Change"]
    data["5-day move"] = price.pct_change(5) * 100
    data["20-day move"] = price.pct_change(20) * 100
    data["Above 50-day average"] = (price / price.rolling(50).mean() - 1) * 100
    data["Above 200-day average"] = (price / price.rolling(200).mean() - 1) * 100
    data["5-day bumpiness"] = data["Change"].rolling(5).std()
    data["20-day bumpiness"] = data["Change"].rolling(20).std()
    data["Day's price range"] = (data["High"] - data["Low"]) / data["Close"] * 100
    data["Volume vs normal"] = data["Volume"] / data["Volume"].rolling(20).mean()
    return data.replace([np.inf, -np.inf], np.nan)


# ---------- Step 3: make the answers ----------

def get_group(change, flat, big):
    if change < -big:
        return "big drop"
    elif change < -flat:
        return "small drop"
    elif change <= flat:
        return "flat"
    elif change <= big:
        return "small rise"
    else:
        return "big rise"


# ---------- Step 4: train and test ----------

def new_models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "Random forest": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30,
                                                random_state=1, n_jobs=-1),
    }


def pick_model(learn, choose, answer):
    """Train both models on the oldest days and keep the one that does better on newer days."""
    scores = {}
    for name, model in new_models().items():
        model.fit(learn[CLUES], learn[answer])
        scores[name] = log_loss(choose[answer], model.predict_proba(choose[CLUES]), labels=model.classes_)
    return min(scores, key=scores.get)


def final_test(older, test, best_direction, best_bumpy):
    """Score the AI on the newest 20% of days, next to a simple guess that ignores the clues."""
    direction = new_models()[best_direction].fit(older[CLUES], older["Group"])
    bumpy = new_models()[best_bumpy].fit(older[CLUES], older["Wild"])

    wild_chance = pd.Series(bumpy.predict_proba(test[CLUES])[:, 1], index=test.index)
    piles = pd.qcut(wild_chance.rank(method="first"), 4, labels=False)

    chances = pd.DataFrame(direction.predict_proba(test[CLUES]), columns=direction.classes_, index=test.index)
    chances = chances.reindex(columns=GROUPS, fill_value=0)
    own = (chances["small rise"] + chances["big rise"] > chances["small drop"] + chances["big drop"]).astype(int)
    switch = own.diff().abs().fillna(own.iloc[0])
    ai_money = 1000 * (1 + own * test["Next change"] / 100 - switch * 0.0005).prod()
    hold_money = 1000 * (1 + test["Next change"] / 100).prod()

    return {
        "from": str(test.index[0].date()), "to": str(test.index[-1].date()), "days": len(test),
        "direction_ai": round(accuracy_score(test["Group"], direction.predict(test[CLUES])) * 100, 1),
        "direction_simple": round((test["Group"] == older["Group"].mode()[0]).mean() * 100, 1),
        "calmest_said": round(wild_chance[piles == 0].mean() * 100, 1),
        "calmest_happened": round(test["Wild"][piles == 0].mean() * 100, 1),
        "riskiest_said": round(wild_chance[piles == 3].mean() * 100, 1),
        "riskiest_happened": round(test["Wild"][piles == 3].mean() * 100, 1),
        "ai_money": round(ai_money), "hold_money": round(hold_money),
    }


# ---------- Step 5: forecast ----------

def find_reasons(model, column, latest, history):
    """Swap one clue at a time for its normal value and see how much the chance moves."""
    chance = model.predict_proba(latest[CLUES])[0][column]
    reasons = []
    for clue in CLUES:
        changed = latest[CLUES].copy()
        changed[clue] = history[clue].median()
        points = (chance - model.predict_proba(changed)[0][column]) * 100
        reasons.append({"clue": clue, "points": round(points, 1),
                        "value": round(float(latest[clue].iloc[0]), 2),
                        "normal": round(float(history[clue].median()), 2)})
    return sorted(reasons, key=lambda r: abs(r["points"]), reverse=True)[:3]


def study(prices):
    """Do steps 2 to 5 for one stock."""
    data = add_clues(prices).dropna(subset=CLUES)
    if len(data) < FEWEST_DAYS:
        sys.exit(f"Only {len(data)} usable days of prices. This AI needs at least {FEWEST_DAYS}.")
    data["Next change"] = data["Change"].shift(-1)
    latest, history = data.iloc[[-1]], data.iloc[:-1].copy()
    a, b = int(len(history) * 0.6), int(len(history) * 0.8)

    # A 1% day is big for a calm fund and tiny for a jumpy stock, so each stock gets its own cutoffs.
    typical = history["Next change"].iloc[:a].abs().median()
    flat, big = round(typical / 2, 2), round(typical * 2, 2)
    history["Group"] = [get_group(x, flat, big) for x in history["Next change"]]
    history["Wild"] = history["Next change"].abs() > big

    learn, choose, test, older = history.iloc[:a], history.iloc[a:b], history.iloc[b:], history.iloc[:b]
    best_direction = pick_model(learn, choose, "Group")
    best_bumpy = pick_model(learn, choose, "Wild")
    scores = final_test(older, test, best_direction, best_bumpy)

    # Testing is done, so now learn from every day we have.
    direction = new_models()[best_direction].fit(history[CLUES], history["Group"])
    bumpy = new_models()[best_bumpy].fit(history[CLUES], history["Wild"])
    classes = list(direction.classes_)
    chance = dict(zip(classes, direction.predict_proba(latest[CLUES])[0]))
    answer = max(chance, key=chance.get)

    forecast = {
        "prices_through": str(latest.index[0].date()),
        "direction": answer,
        "chances": {g: round(float(chance.get(g, 0)) * 100, 1) for g in GROUPS},
        "wild_chance": round(float(bumpy.predict_proba(latest[CLUES])[0][1]) * 100, 1),
        "wild_usual": round(float(history["Wild"].mean()) * 100, 1),
        "simple_guess": history["Group"].mode()[0],
        "flat": flat, "big": big,
        "why_direction": find_reasons(direction, classes.index(answer), latest, history),
        "why_bumpy": find_reasons(bumpy, 1, latest, history),
    }
    return forecast, scores


# ---------- Step 6: keep a track record ----------

def score_old_forecasts(forecasts, prices):
    """Fill in what really happened on the trading day after each old forecast."""
    change = prices["Adj Close"].pct_change() * 100
    days = [str(d.date()) for d in prices.index]
    for f in forecasts:
        if "happened" in f or f["prices_through"] not in days:
            continue
        spot = days.index(f["prices_through"]) + 1
        if spot < len(days):
            move = float(change.iloc[spot])
            f["happened"] = {"date": days[spot], "move": round(move, 2),
                             "group": get_group(move, f["flat"], f["big"]), "wild": abs(move) > f["big"]}
    return forecasts


def save(name, content):
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    (DATA_FOLDER / name).write_text(json.dumps(content, indent=1, allow_nan=False))


def main(ticker):
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.\-]{0,11}", ticker):
        sys.exit("That doesn't look like a ticker. Try something like AAPL or SPY.")
    print("Studying", ticker, "...")
    prices = download_prices(ticker).dropna(subset=["Close", "Adj Close"])
    facts, info = download_facts(ticker)
    market = None if ticker == "SPY" else download_market()
    forecast, scores = study(prices)

    file_name = ticker.replace("^", "_") + ".json"
    old_file = DATA_FOLDER / file_name
    saved = json.loads(old_file.read_text()) if old_file.exists() else {}
    forecasts = saved.get("forecasts", [])
    forecasts = score_old_forecasts(forecasts, prices)
    # Never replace a forecast that was already made. That would be cheating.
    if forecast["prices_through"] not in [f["prices_through"] for f in forecasts]:
        forecasts.append(forecast)

    year = prices["Close"].iloc[-252:]
    facts.update({
        "price": round(float(year.iloc[-1]), 2),
        "year_high": round(float(year.max()), 2), "year_low": round(float(year.min()), 2),
        "year_change": round(float(year.iloc[-1] / year.iloc[0] - 1) * 100, 1),
        "typical_move": round(float(prices["Adj Close"].pct_change().iloc[-252:].abs().median()) * 100, 2),
    })
    moves = (prices["Adj Close"].pct_change() * 100).iloc[-60:]
    save(file_name, {
        "ticker": ticker, "facts": facts, "scores": scores, "forecasts": forecasts,
        "analysis": deep_analysis(prices, market, info),
        "plan": year_plan(prices, facts["kind"], saved.get("plan")),
        "moves": [[str(d.date()), round(float(m), 2)] for d, m in moves.items()],
        "year": [[str(d.date()), round(float(p), 2)] for d, p in year.items()],
    })

    # The list of stocks for the website's menu
    list_file = DATA_FOLDER / "stocks.json"
    stocks = json.loads(list_file.read_text()) if list_file.exists() else []
    stocks = [s for s in stocks if s["ticker"] != ticker]
    save("stocks.json", [{"ticker": ticker, "name": facts["name"], "file": file_name}] + stocks)

    print("Forecast for the trading day after", forecast["prices_through"])
    print("  Direction:", forecast["direction"], forecast["chances"])
    print(f"  Chance of a wild day: {forecast['wild_chance']}% (usual: {forecast['wild_usual']}%)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "SPY")
