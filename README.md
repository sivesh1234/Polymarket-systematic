# LOBformer: a transformer that reads Polymarket's order book

By [Sivesh Sukumar](https://github.com/sivesh1234) and [Malachi Rayner](https://github.com/malachirp)

**[Read the full paper (PDF, 18 pages)](docs/LOBformer.pdf)**

**This project asks two questions:**

1. Can a transformer infer any signal from limit order book data?
2. How good are AI models at quantitative trading research? Claude, an AI model, wrote the code and ran the studies here under the first author's direction, from 25 to 30 December 2026.
   The yardstick is the first author's own [final-year project at Oxford](#how-good-is-ai-at-this-kind-of-research), which took six months.

We tested the first on Polymarket, which runs a new market every five minutes on whether Bitcoin will end higher or lower than it started.
LOBformer is a small transformer inspired by [DeepLOB](https://arxiv.org/abs/1808.03668). It tries to spot when the price of "Up" is about to jump.

> **The answer to the first: yes. The signal was real and profitable in simulation, until Polymarket got faster.**
>
> - **Signal:** on 21 unseen days it predicted the direction of 30-second moves better than chance (p = 0.0001). When the price did move by more than 10c, it leaned the right way 59% of the time.
> - **Profit before NEX:** on 14 December 2026 Polymarket switched to [NEX](https://launchpoly.com/blog/polymarket-nex), a much faster matching engine. In the 11 test days before that, the model made **$378 a day** after fees and was **up on all 11 days** (p = 0.006, corrected for repeated looks).
> - **Profit after NEX:** gone. The same rule lost money. The edge depended on being faster than the market, and the market caught up.
> - **Simple rules:** before NEX, just following Bitcoin's last second made more than the model on the four days we could compare.
>
> No real orders were ever sent. The old engine may have been too slow to deliver these profits. This is research, not financial advice.

## How the model works

<img src="docs/model.png" alt="Four steps: 100 order book snapshots, one token each plus a context token, six transformer layers, then the chance of a fall, flat or rise" width="600">

*The heat strip and attention weights are drawn for illustration.*

- **Input.** The 10 best buy and sell prices and their sizes, plus trades on Binance and Polymarket. The context token holds seven numbers about right now, such as the time left and how far Bitcoin is from its opening price.
- **Output.** The chance that "Up" moves by more than 10c in the next 30 seconds, each way.
- **Size.** 1.2 million parameters, 6 layers, 8 attention heads. Trained on 97 days of markets (14 August to 18 November 2026).

### What changed from DeepLOB

<img src="docs/deeplob_vs_transformer.png" alt="DeepLOB uses convolutions, an inception block and an LSTM. LOBformer uses a linear embedding, positions and six transformer layers" width="600">

DeepLOB reads the book with convolutions and an LSTM. In LOBformer, attention replaces both, so any moment can be compared with any other directly.
On 21 unseen days it had a slightly lower 30-second loss than our DeepLOB-style version with the book and context but no trade data (0.881 against 0.886).

## Before and after NEX

<img src="research/charts/nex_profit_by_day.png" alt="Daily profit from 3 to 23 December: mostly gains before NEX, totalling $3,054, and mostly losses after it, totalling $2,709" width="600">

The rule was fixed before the test: when the signal passes 0.5, buy 100 shares of the side it favours, and sell 30 seconds later.
Orders arrive 0.3 seconds after the signal and pay the spread and fees. The chart uses a stricter fee than the market really charged. At the real fee:

| | Profit a day | Days up | Beats a random trader? |
|---|---|---|---|
| **Before NEX**, 3 to 13 December | **+$378** | 11 of 11 | Yes, p = 0.0001 |
| **After NEX**, 14 to 23 December | -$230 | 2 of 10 | No, p = 0.45 |

*The random-trader tests were run at the stricter fee.*

**Is it significant?** Yes, at our 1% pass mark. Eleven winning days in a row has a 1 in 2,048 chance if each day is a coin flip, and it still passes after multiplying by the 12 ways we looked at it (p = 0.006).
At the stricter fee it does not survive the same kind of correction (p = 0.007, or 0.02 corrected).

### Why the edge went: speed

<img src="research/charts/nex_reaction_speed.png" alt="After a sharp Bitcoin move, Polymarket had made 39% of its own move by 0.6 seconds before NEX, and 99% after NEX" width="600">

Bitcoin moves on Binance first, and Polymarket follows. Our order arrives about 0.6 seconds after the Bitcoin move.
Before NEX, Polymarket had made 39% of its move by then. After NEX it had made 99%, so nothing was left to earn.

- **Slower orders lost the edge even before NEX.** Profit halved when the order delay went from 0.1 to 0.3 seconds, and became a loss at 1 second.
- **This is strong evidence, not proof.** Spreads also narrowed and more shares were on offer from the same day.
- **Could it have been captured?** We don't know. In [Polymarket's own tests](https://www.tradingview.com/news/financemagnates:2f9c37a01094b:0-polymarket-cuts-order-latency-from-1-4-seconds-to-6-8ms-with-new-nex-exchange-engine/), the slowest 1% of orders on the old engine took 1.4 seconds or more.

### Against simple methods

Same simulator, delay and stricter fee. "Right way" counts moves of more than 10c.

| Method | Right way, before | Profit before NEX | Profit after NEX |
|---|---|---|---|
| **LOBformer** | **61%** | +$987 | -$2,709 |
| **Follow Bitcoin's last second** | 56% | **+$3,451** | -$9,386 |
| Linear regression | 56% | -$1,066 | -$4,509 |
| Logistic regression | 57% | -$2,685 | -$5,949 |
| Momentum in the share price | 53% | -$796 | -$652 |
| Mean reversion in the share price | 49% | -$787 | -$759 |
| Mean reversion in Bitcoin | 49% | -$1,037 | -$1,589 |

LOBformer is the best at calling direction, but following Bitcoin made over three times as much. Most of the edge was Bitcoin's head start, and you didn't need a transformer to find it.
Nothing made money after NEX.

*Before is 10 to 13 December and after is 14 to 23 December. The simple methods use a [free public recording](https://huggingface.co/datasets/Fahri-5/updown-5m-polymarket-raw) that starts midway through 10 December, so LOBformer had half a day more. Its 61% covers 3 to 13 December.*

## Live paper trading, after NEX

For 24 hours on 25 and 26 December the model traded live prices with simulated orders, under a revised rule: a higher bar for expensive shares, about $40 a trade, held until the market settles ([exact rules](live/README.md)).

| Trades | Won | Profit after fees | Random traders who did as well |
|---|---|---|---|
| 102 | 72% | +$231 | 14% to 28% |

<img src="research/charts/paper_running_profit.png" alt="Running profit of the model over 102 trades, inside the band that covers nine in ten random traders" width="600">

That is within the range of luck, since our pass mark is 1%. The random traders buy whichever side the market favours, at random moments in the same markets ([full comparison](research/charts/paper_vs_random_favourite_full_run.png)).
Simulated fills assume every share on offer is ours, and only real orders can test that.

## How good is AI at this kind of research?

The first author's final-year report at Oxford, dated 2020, asked a similar question of a different market. Side by side:

| | Oxford project | LOBformer |
|---|---|---|
| **Question** | Can an LSTM find trends in prices and trade them? | Can a transformer find a signal in order books? |
| **Data** | Daily share prices, half-hour currency prices | Order books and trades, 132 days of 5-minute markets |
| **Model** | Two-layer LSTM, then portfolio optimisation | Transformer, 1.2 million parameters |
| **Costs in the test** | Trading fees ignored | Spread, fee, depth and delay charged |
| **Main result** | +201% over 3,000 trading days, p = 0.0004 | Direction p = 0.0001; profit p = 0.006 before NEX, 0.42 over the whole test |
| **Time** | Six months | Under 6 hours to the main test, about 30 with the live run |

- **Speed is the clear difference.** The AI went from first request to a tested model in an afternoon.
- **The results can't be ranked.** The markets differ and the tests were not equally strict, so the p-values don't compare.
- **It was not the AI alone.** The first author chose the question, the larger price moves to aim for, the transformer and the random-favourite benchmark. The first author also pointed to NEX and speed as the reason the edge vanished, and asked for the simple methods.

## Explore the code

| Folder | What it is |
|---|---|
| [`live/`](live/README.md) | The paper trader, its web pages and the exact strategy |
| [`research/`](research/README.md) | Every study, result and chart, including the ideas that failed |
| `pmlob/` | Shared code: data, model, training, significance tests |
| [`docs/LOBformer.pdf`](docs/LOBformer.pdf) | The research paper; its LaTeX source is in [`docs/paper/`](docs/paper/lobformer.tex) |
| [`docs/SETUP.md`](docs/SETUP.md) | Code map and how to run it |

**Data.** Order books come from [PMData](https://pmdata.dev) (its [free sample](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) is CC BY 4.0)
and Bitcoin trades from Binance. The simple methods use a CC0 public recording. The paid archive is not included here, only charts and statistics made from it.

**Reference.** Zhang, Zohren and Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, [arXiv:1808.03668](https://arxiv.org/abs/1808.03668).
