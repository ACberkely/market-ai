# Market AI

Pick a stock, press a button, and an AI makes a 4-layer forecast for the next trading day:

1. **Bumpiness:** the chance of a wild day
2. **Direction:** big drop, small drop, flat, small rise or big rise
3. **Confidence:** the chance of each one
4. **Reasons:** the clues that mattered most

Every stock also gets its own sections for the price, the business, the risk and the latest news headlines.

**The $20 million plan** is a one-year, medium-risk mix of the whole market, made with pretend money. It stays the same until its year is over, so the website can show how it's really doing.

The website also shows facts about the stock and keeps a track record of every forecast, including the wrong ones.

**This is a learning project, not money advice.** Direction is very hard to predict, and the AI often loses to a simple guess. Bumpiness is easier, because wild days tend to come in clusters.

## Run a forecast
1. Open the **Actions** tab.
2. Click **Run a forecast** on the left, then **Run workflow**.
3. Type one ticker, such as `AAPL`, or several, such as `AAPL TSLA NVDA`. Type `PLAN` to make or update the $20 million plan. Then press the green button.
4. Wait a few minutes, then refresh the website.

There is no schedule. It only runs when you ask.

## First-time setup
1. Put these files in a public repository.
2. Open **Settings > Pages**. Under **Source**, choose **GitHub Actions**.
3. Run a forecast. The website's address appears on the finished run.

## Files
| File | Job |
|---|---|
| `market_ai.py` | downloads prices, trains the AI, tests it and saves the forecast |
| `analysis.py` | looks closely at the price, business, risk and news |
| `portfolio.py` | makes the $20 million plan |
| `site/data/market-view.json` | the market news behind the plan, written by hand |
| `site/index.html` | the website |
| `site/data/` | saved forecasts |
| `.github/workflows/run.yml` | the agent that runs when you press the button |

## Run it on your own computer
```
pip install -r requirements.txt
python market_ai.py AAPL
python -m http.server --directory site
```
Then open http://localhost:8000

## Good to know
- A stock needs about 5 years of prices.
- "Big" and "flat" are different for each stock. A big day is more than twice its typical move.
- Prices come from Yahoo Finance through the `yfinance` library, which is meant for research and learning.
