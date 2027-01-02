# Research archive

Everything tried on the way to the live strategy, in the order it happened, with the result files (`results/`) and charts (`charts/`).
Run commands from this folder, for example `modal run modal_app.py::favourite`. Phone screenshots of the web pages are in `screenshots/`.
The first sections below are the original notes; the index of later studies follows them.

## The pilot (free sample, 8 to 21 August 2026)

A DeepLOB-style network (Zhang, Zohren & Roberts, 2018, arXiv 1808.03668) that predicts whether the Up price in
Polymarket's Bitcoin 5-minute markets rises, falls or stays put by a large amount (5c, 10c, 15c) over the next 10, 30 and 60 seconds.

Data: [PMData's free sample](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data)
(CC BY 4.0), 8 to 21 August 2026, 4,032 markets.

- `pmlob/config.py`: every hyperparameter. Fixed before training.
- `pmlob/book.py`, `prep.py`: rebuild the 10-level book every 100 ms, using only what had been received by then.
- `pmlob/data.py`, `model.py`, `train.py`: inputs and labels, the networks and the linear baseline, the training loop.
- `pmlob/evaluate.py`: trading simulation with fees, and the tests against random null hypotheses.
- `modal_app.py`: runs it on Modal. `modal run modal_app.py::prep.prepare`, then `modal run --detach modal_app.py::app.train`.
- `tests/`: `python -m pytest tests`, on made-up data only.

Behind a proxy, install `modal[api-proxy-support]`.

Settlement: markets before 14 August settled on a 30-second average Bitcoin price and later ones on a 60-second
average (Polymarket changelog). `prep.py` handles both.

## Result (25 December 2026)

The main model failed all three pre-set tests on 19 to 21 August: direction at 30 s p = 0.21, profit against random
traders p = 0.086, profit above zero p = 0.98 (554 trades, -$1,227 after fees). Direction at 10 s passed (p = 0.0001),
but the average edge (about 0.5c, 1.8c for the strongest 1% of signals) is below the ~3.9c round-trip cost. The test
days are now used up. Numbers: `results/results.json`, `results/describe.json`.

Later the same day: a 1.2M-parameter transformer (`transformer`) also failed all three tests (30 s direction p = 0.13,
-$1,660 over 420 trades), and adding Binance tick trades and Polymarket trades as inputs (`flow`, `pmlob/flow.py`) left
the best 30 s validation loss unchanged (0.840 to 0.841 for all three models). Logs: `results/training_log_*.txt`.

## History study (PMData, 14 Aug to 23 Dec 2026), run 2026-12-25

Train 14 Aug to 18 Nov (97 days), validate 19 Nov to 2 Dec, test 3 to 23 Dec. Settings: `pmlob.config.history()`.

- Three-run transformer with Binance and trade inputs ("flow"), `results/results-hist.json`: 30 s direction p = 0.0001 (pass),
  against random traders p = 0.0001 (pass, +$345 against -$14,914), profit above zero p = 0.42 (fail; 3,370 trades,
  0.10c a share after fees, 1.68c before). DeepLOB comparison: 276 trades, -$324, fails the two trading tests.
- Early look at one run (seed 2) on the same test days, asked for before the third run finished
  (`results/early-test.json`): same two passes, +$1,677, profit above zero p = 0.18. The test days were therefore opened twice.
- Both make money on 3 to 13 Dec and lose it on 14 to 23 Dec. `results/diagnose-early-test.json` and
  `charts/regime_change_14_dec.png`: on 14 Dec the spread fell from 1.4c to 1.0c, quote updates doubled, and the model's
  edge over a coin flip fell from about 7c to about 0.5c a share. No leak was found; feed timing is steady across the change.
- `../live/modal_dash.py` + `../live/dashboard.html`: live training dashboard. `fit(checkpoint=...)` saves after every pass.

## Live paper trading (from 2026-12-25)

`../live/modal_paper.py` (deployed app `polymarket-lob-paper`) runs the three trained transformers on live Polymarket books; no orders are sent.
`pmlob/live.py` builds the inputs event by event. Control it with `../live/paper_ctl.py`: `start [hours]`, `stop`, `status`, `reset`.
Trade log page: `/paper` on the dashboard app (see `../live/README.md` for the current rule).

- Chainlink's live price now needs Polymarket trading credentials, so Binance stands in for it. On 10 and 20 Dec recordings the
  signals correlate 0.997 and 0.999 with the real thing, with nearly the same trades.
- Polymarket's live fee rate for these markets is 0.05; the backtests above used 0.07.

## Later studies (25 and 26 December 2026), newest findings last

Test days 3 to 23 December were looked at many times, so everything below is exploratory. 24 December is prepared and has never been opened.

| Question | Answer | Files |
|---|---|---|
| Do other training settings lower validation loss? | No. 13 settings within noise; learning rate 0.001 gives 0.8852 against 0.8863 | `pmlob/tune.py`, web page `/` |
| Do a fair-price input, Binance futures trades or Ethereum markets help? | No gain from any | `modal_app.py::inputs`, `::more` |
| Would a lower threshold earn more? | Not since 14 Dec with a 30 s exit | `results/threshold-study.json` |
| Better exits: stops, take profits, shorter or longer holds? | Hold to settlement is best in every period; stops, take profits and fade exits all lose | `results/exit-study.json`, `charts/signal_price_path.png`, `charts/signal_rule_changes.png` |
| Small wins, big losses: can entries fix it? | A bar that rises with the price paid plus a $40 cap keeps the trade count and halves the worst day. **This is the live rule** | `results/entry-study.json`, `results/banded-study.json`, `charts/entry_rules_win_loss.png` |
| Is the edge speed? | Before 14 Dec yes: +$551 a day at 0.1 s delay, a loss at 1 s. Since then no edge at any delay with the old rule | `results/delay-test.json`, `charts/delay_test.png` |
| Does the model beat simply buying the favourite? | It buys the favourite on 92% of trades; it beats the favourite benchmark before 14 Dec, weakly after | `results/favourite-benchmark.json` |
| Where is the profit? | In trades against the market (side under 50c): +$804 a day before 14 Dec, suggestive only since | `results/disagree-study.json`, `charts/against_vs_with_market.png` |
| Which inputs drive those signals? | Binance before 14 Dec, order book depth since | `results/ablation.json` |
| Can a model find where the price itself is wrong? | No. It scores level with the market price (0.5487 against 0.5494) | `pmlob/lean.py`, `results/lean-validation.json`, `charts/lean_resting_orders.png` |
| Do resting orders work instead of paying the price? | No, in every case. They fill when the signal is wrong and miss when it is right | `pmlob/resting.py`, `results/rest-study.json`, `charts/resting_vs_taking.png` |
| Is the live paper book significant at the halfway look (55 trades)? | Not yet: about 7% against a random favourite buyer on real data | `charts/paper_book_significance.png`, `charts/paper_vs_random_favourite.png` |
| And over the full 24 hours (102 trades)? | No. Random does as well 14% (final minute) to 28% (final two minutes) of the time; the halfway method gives 23% | `paper_null.py`, `results/paper-null-full-run.json`, `charts/paper_vs_random_favourite_full_run.png`, `charts/paper_running_profit.png` |
| Is the profit before NEX (14 Dec) significant? | Yes at the fee charged (0.05): 11 of 11 days up, p = 0.006 after correcting for 12 looks. Not at 0.07 (0.02 corrected) | `results/exit-study.json` (`base`), `results/delay-test.json`, `charts/nex_profit_by_day.png` |
| Did the market get faster? | Yes. 0.6 s after a Bitcoin move Polymarket had made 39% of its own move before NEX and 99% after | `baselines.py`, `results/baselines.json` (`speed`), `charts/nex_reaction_speed.png` |
| Do momentum, mean reversion or regression do as well? | Following Bitcoin's last second beat the model before NEX (+$3,451 against +$987 over 10 to 13 Dec). The others lost. All lose after NEX | `baselines_data.py`, `baselines.py`, `results/baselines.json` |

The last three were added on 30 December. To rerun them: `baselines_data.py outcomes`, then `baselines_data.py day` for each day (about 160 GB of downloads in total), `baselines.py tables`, `baselines.py run` and `nex_charts.py`.

Charts explaining the model and data: `charts/labels.png`, `charts/model_inputs.png`, `charts/data_split.png`, `charts/regime_change_14_dec.png`.

## Market making with the signal (31 December 2026)

Question: can the same LOBformer signal run a market maker, and what does $1,000 make? Simulation only.

- `../pmlob/making.py`: the quoting rule, the pretend fills and every setting. It bids for Up and for Down, steps back when the
  model expects a big move, moves its prices towards the signal, and quotes a side only while most of the size in the book is on it.
- `mm_data.py`, `making.py`: every order book change and trade of 14 to 26 December from the CC0 recording, and the backtest.
- Fills are cautious: an order joins the back of the queue shown at its price, and only reported trades fill it. Orders and
  cancellations take 0.3 s. Makers pay no fee; the 20% rebate is counted at its full rate.
- `tune_making.py`: 720 combinations on 14 to 18 December, half of them with a 0.05 s delay. The best at 0.3 s made about $221 a day there.
- `test_making.py`: that choice on 19 to 23 December lost on all five days, $1,765 in total with fixed limits (chance of a true profit: p = 0.99).
  The same quotes without the signal lost $9,157. With signals shuffled between markets the average loss was $2,604, and 10% of shuffles
  did as well, so the improvement is not significant at 1%. The best choice at 0.05 s lost $2,340.
- `bankroll_making.py`: with $1,000, at most half of what is left in each market and no topping up, $3.87 was left on 23 December (plus $45 of rebates).
  Chart: `charts/market_making_1000.png`. Numbers: `results/market-making.json`.
- Before NEX, 10 to 13 December, same settings and a fixed $500 limit in each market (`../live/modal_making.py::pre_nex`, run on Modal):
  +$370 in total with the signal (p = 0.36, not significant) against -$7,461 without it. With a 0.05 s delay it made +$2,253 (p = 0.006
  before correcting for the other versions tried), but the old engine was probably too slow for that. Rebates are not included.
- Live paper run, 1 January 2027 00:20 to 2 January 00:10 UTC (`../live/modal_making.py`), $1,000 to start: -$757.82 over 277 markets, plus $21.37 of
  rebates (chance of a true profit: p = 0.98). The same quotes without the signal lost $996.53. The $239 gap is not significant (p = 0.30).
  Nine markets are missing because Modal moved the trader to another machine five times, and the two markets open at the end are not counted.
  About $8 was left from 14:35 to 20:05 UTC. One market (20:05) then bought both sides at 2c and made $96, and the recovery to $242 grew from it.
  Those fills are the simulation's own and could not be checked against Polymarket's trade records.
