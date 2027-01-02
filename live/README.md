# Live paper simulation and the strategy

Nothing here sends an order. `modal_paper.py` watches the live market, decides, and records what a real order would have paid.

## The strategy, exactly as it runs

**Market.** Polymarket "Bitcoin Up or Down" 5-minute markets (slug `btc-updown-5m-<start time>`). Each pays $1 a share to
Up if the 60-second average Bitcoin price at the end is at or above the one at the start, otherwise to Down.

**Model.** Three training runs of one transformer (1.2M parameters, 6 layers, width 128, 8 heads; files `runs/hist-flow-{0,1,2}.pt`
on the Modal volume; settings `pmlob.config.history()`), averaged. Inputs every 100 ms: the last 10 seconds of the 10-level
order book, Binance BTCUSDT trades, Polymarket trades, and 7 context values (time left, Bitcoin against the opening price, and so on).
Output: the chance that the Up price rises 10c or more in the next 30 seconds, and the chance it falls that much.

**Signal.** `signal = chance of a rise - chance of a fall`, between -1 and +1, computed every 0.5 seconds from 10 seconds
after the market opens until 31 seconds before it ends, while Up trades between 5c and 95c.

**Entry rule.** Positive signal means buy Up, negative means buy Down. Look at the asking price of that side and require:

| Asking price of the side to buy | Signal must be stronger than |
|---|---|
| under 70c | 0.3 |
| 70c to 85c | 0.5 |
| 85c and over | 0.7 |

- One position per market. No shorting, no selling early.
- Size: 100 shares, or fewer so that the position costs about $40 at the price seen when the signal fired
  (`BANDS`, `BARS`, `MAX_COST` at the top of `modal_paper.py`).
- The order is assumed to reach the market 0.3 seconds after the decision and to buy at the asking prices then on show, level by level.
- Taker fee as Polymarket publishes it for the market: `rate x price x (1 - price)` per share, rate 0.05 at the time of writing.

**Exit rule.** None. Hold until the market settles. (Stop losses, take profits, selling after 30 seconds and selling when the
signal fades were all tested and all did worse; see `../research/README.md`.)

## Results of the full 24-hour run (last trade 20:11 UTC, 26 December 2026)

- Current rule, trades 15 to 116: 102 trades, +$231. 72% wins at an average price paid of 68c.
  Average win $19, average loss $39. About $43 at risk per trade.
- The first 55 of those made +$280; the 47 after them lost $49 (64% wins at 67c).
- Against random favourite buying in the same real markets: random averages -$19 in the final minute and does as well as the model
  14% of the time; in the final two minutes, when most of the model's trades happen, it averages +$87 and does as well 28% of the time.
  The pass mark is 1%, so the result is **not** significant. Profit above zero on its own: p = 20%. Script: `../research/paper_null.py`.
- Full trade log, all 116 trades: `../research/results/paper-trades.json`.

## Results at the halfway look (to 10:25 UTC, 26 December 2026)

- Current rule, live since 23:21 UTC on 25 December: 55 trades, +$280. 78% wins at an average price paid of 70c.
  Average win $18, average loss $40. About $43 at risk per trade, one position at a time.
- Against buying the market's favourite at random moments in the same real markets (the chosen null): random averages +$64
  and matches the model 7% of the time. With random limited to prices like the model's (under 85c) it is 18%.
- So it does **not** yet pass the project's 1% bar. About 130 trades at the same edge would.
- Trades 1 to 14 in the log used earlier rules (sell after 30 seconds, one fixed bar of 0.5) and lost $102.
- On recorded history the same rule made about +$437 a day before 14 December 2026 and +$68 a day on 14 to 23 December.
  On 14 December the market changed (spread 1.4c to 1.0c, faster quotes) and most of the earlier edge, which was speed, went.
- Trade log for this halfway look: `paper-trades-snapshot-2026-12-26.json`. Charts: `../research/charts/paper_book_significance.png`,
  `../research/charts/paper_vs_random_favourite.png`.

## Running the paper simulation

    cd live
    modal deploy modal_paper.py        # the trader and a watchdog that restarts it
    modal deploy modal_dash.py         # the web pages: /paper (trade log), / (experiments), /history (training runs)
    python paper_ctl.py start 24       # run for 24 hours; also: stop | status | reset (clears the trade log)

Deploying `modal_paper.py` while a run is in progress replaces the code but the running trader keeps the old code until it
restarts: `python paper_ctl.py stop`, wait until `modal container list` shows it gone, then `start`. It costs about $0.22 an hour on Modal.
State lives in the Modal Dict `pmlob-paper`: `trades`, `state`, `control`, and every signal in `signals-<hour>`
(rows of time, signal, chance of a rise, chance of a fall, Up price).

## Taking it to real money: what a contributor still has to do

The paper simulation is deliberately optimistic in a few places. Close these before trusting it with money.

1. **Prove it first.** Keep the paper run going until it passes 1% against the favourite null on at least 150 trades, on days not used to choose the rule.
2. **Order placement.** Nothing here signs or sends orders. Add Polymarket CLOB order placement (API key, wallet signing) in place of
   `describe_fill` in `pmlob/live.py`. Use marketable limit orders with a price limit, so a fast move cannot fill far from the price seen.
3. **Real fills against simulated fills.** The simulation assumes all the size on show is ours 0.3 seconds later. Record, for every real order,
   the decision price, the fill price and the delay, and compare with the paper trader running beside it. The paper trades already pay a median 2.5c above the mid price at the signal.
4. **Speed.** The paper trader runs about 160 ms behind the feed and takes about 28 ms to compute a signal. History says profit falls quickly
   with delay (`../research/results/delay-test.json`), so measure the real round trip and host close to Polymarket.
5. **Bitcoin price feed.** Settlement uses Chainlink; the live Chainlink stream needs credentials, so Binance stands in here (signals agreed 0.997 or better on two test days). Get the real feed if possible.
6. **Hard risk limits.** Make the $40 cap strict at fill time (today it is sized on the price at the decision, and about half the trades cost a little more),
   add a daily loss limit and a switch that stops trading when feeds are stale or the clock falls behind (`stats.behind_ms`, `stats.late`).
7. **Fees and rules.** Read the fee rate from the market (the trader already does) and re-check Polymarket's terms and the trader's eligibility where they live.
8. **Keep it fresh.** The market changed on 14 December 2026 and may again. Retrain on recent days (`../research/modal_app.py`), keep the last days unseen,
   and re-test before each change. Watch the live win rate against the price paid; if 100 trades in a row sit below it, stop.
9. **Start small.** Same $40 positions, one at a time, and compare real results with the paper trader trade by trade.

## Paper market making

`modal_making.py` quotes both sides of the same live markets with pretend money, using the rule in `pmlob/making.py`, beside a twin
that ignores the signal. Page: `/making` on the dashboard. `modal deploy modal_making.py` starts one 24-hour run by itself (about $5 of
Modal time) and one backtest of 10 to 13 December. The settings lost money in the backtest and in the
live run of 1 January 2027 (-$758 of $1,000), and the app is now stopped: see "Market making with the signal" in
`../research/README.md`.
