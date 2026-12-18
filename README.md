# Rust Backtester

Runs 7 trading strategies on real daily futures data (45 markets, 2003 to April 2025) and writes a report.
Nothing needs to be installed: not Python, not Rust.

## Run it

Double-click **`run.bat`**. After about 10 seconds the report opens in your browser.

The price data is not in this repository (11 GB). The `data` folder is here, but empty: copy the `.dat` files into
it before the first run.

```
data\1440min\   daily bars,    one file per market, for example A_OHLCV_@AD_minutes_1440_1703-1557.dat
data\1min\      1-minute bars, one file per market, for example A_OHLCV_@AD_minutes_1_1703-1557.dat
```

To keep the data somewhere else, change the `data = data` line in `settings.ini` to that folder. It must contain
`1440min` and `1min` in the same way.

## What you get

Each run makes a new folder, `results\run_001`, `run_002` and so on. Nothing is overwritten. The `results` folder is
not part of the repository; it is created on the first run.

| File | Contents |
|---|---|
| `report.html` | summary, chart, results per year and per market |
| `summary.csv` | the summary table |
| `by_market.csv` | every strategy on every market, with profit in the market's currency |
| `daily_returns.csv` | daily return of each strategy and of all together |
| `trades.csv` | every trade: dates, prices, size, exit reason, profit, costs |

## Change what runs

For a lasting change, edit `settings.ini`; every setting is explained there. For one run, open a terminal in this
folder and add options (in PowerShell write `.\backtest` instead of `backtest`):

```
backtest run --strategy mon_fri                      one strategy (part of the name is enough)
backtest run --market ES,GC,TY                       only these markets
backtest run --from 2017-01-01 --to 2021-06-30       only these dates
backtest run --cost-multiplier 2                     twice the costs
backtest run --strategy mon_fri --params "z=1.5,n=15"     other parameters
backtest list                                        strategies, parameters and grids
backtest markets                                     markets, dates, costs, and which are left out
backtest help                                        all options
```

To try many parameter values of one strategy:

```
backtest sweep --strategy high_atr                              the grid written in the strategy file
backtest sweep --strategy mon_fri --grid "n=5:20:5;z=1|1.2|1.5" your own (start:end:step, or a list with |)
```

The result is `results\sweep_001`, with `sweep.csv` (every parameter set, best first) and `report.html`. Add `--open yes`
to open the report when done. A sweep over all markets takes 20 seconds to a few minutes, depending on the grid.

The report shows:

- whether the ranking holds up: the 10 best in train against the median of all sets in each test period, and a dot
  chart of train against test for every set
- the cumulative return of the best set, the 10 best, the default parameters and the average of all sets, with the test
  periods shaded (click a row of the table to add a set)
- every parameter set, sortable by any column
- each parameter on its own: the average result of each of its values in train and in each test period

The best of thousands of combinations is always partly luck, so the sweep searches on one period and checks on others.
It uses the `split` dates in `settings.ini`. It ranks the combinations on the first period only (train, up to
2016-12-31) and shows the same combinations in each later period (test1, test2), which the ranking never saw.
Below the table it compares the 10 best in train with the median of the whole grid in each test period. If the best are
no better there, the ranking found luck. Other periods for one sweep: `--split 2012-12-31,2018-12-31`.

The test figures come from one continuous run, so a trade that is open on a split date counts on both sides. For a
completely separate check, search with `--to` and test the winner with `--from`:

```
backtest sweep --strategy high_atr --to 2016-12-31
backtest run   --strategy high_atr --from 2017-01-01 --params "...the winner..."
```

## The strategies

Sharpe ratio after costs, all 45 markets, default parameters:

| File in `strategies` | Idea | 2003-2016 | 2017 to mid-2021 | mid-2021 to 2025 |
|---|---|---:|---:|---:|
| `mon_fri_zscore_ema_exit_v2_g1` | Monday/Friday: trade against a stretched price | 0.43 | 0.53 | 0.36 |
| `dow_stoch14_zscore_exit_fade_g1` | same idea, stretch measured by stochastic | 0.43 | 0.44 | 0.11 |
| `dow_rsi_extreme_opposite_z_exit_fade_g1` | same idea, stretch measured by RSI | 0.47 | 0.48 | -0.05 |
| `weekday_streak2_fade_g1` | Monday: buy after 2 falling days. Friday: sell after 2 rising days | 0.65 | 0.25 | 0.42 |
| `high_atr_regime_candle_reversal_g2` | candle reversals when volatility is high | 0.45 | 0.48 | 0.20 |
| `last_week_stoch_fade` | last week of the month: trade against extremes | 0.27 | 0.45 | -0.11 |
| `near_rolling_high_atr_trail_exit_g1` | buy near the 20-day high, trailing stop | 0.57 | 0.75 | -0.61 |
| **all together** | | **0.88** | **0.99** | **-0.14** |
| buy and hold, for comparison | | 0.47 | 0.87 | -0.30 |

Read these figures with care:

- **Costs decide everything.** With twice the costs, all seven together make nothing (Sharpe -0.02). Make sure that the
  costs in `costs.csv` are what you really pay.
- **The figures flatter the strategies.** They are the best of hundreds of tries, and all three periods had been looked
  at before they were picked. Only data after that is a fair test.
- **The last period is weak.** All together lost a little from mid-2021 on.
- **The first four are largely one bet**, not four: their daily returns are strongly related (correlation 0.3 to 0.8).
- **`near_rolling_high` mostly follows the market.** It only buys, and it did well when buy and hold did.

The Monday/Friday z-score strategy and the high-volatility reversal are the two to look at first. The weekday streak is
positive in all three periods here, but it was unstable on the other data set it was tested on.

## Add your own strategy

1. Copy one of the files in `strategies`, for example to `my_idea.py`.
2. Change the rules in `_body`, the values in `default_params` and `domain` (the sweep grid), and the stop, target and
   risk constants at the top.
3. Check it with `backtest list --strategy my_idea`, then run `backtest run --strategy my_idea`.

The program reads the Python file itself, so it understands the style of these files and not all of Python. A file it
does not fully understand is left out with a message that names the line; it never guesses. Keep helper functions such
as `atr` or `adx` exactly as they are in the existing files. Rules that read future prices (a negative `shift`) are
refused.

To retire a strategy, move its file out of the folder or name the ones you want under `run` in `settings.ini`.

## How trades are simulated

- Signals are computed at the close and traded at the next open. A new position is opened only when there is none.
- Stops and targets are percentages of the entry price. If the market opens beyond one, the trade is closed at that
  opening price.
- On days where stop and target were both hit, the 1-minute bars show which came first.
- The capital set aside for a market is twice the value of one contract, at least 100,000. It does not grow with profits.
- Position size: as many contracts as fit a loss of 1% of that capital at the stop, but at least 1 and at most 5.
- Costs from `costs.csv` are charged per contract on every entry and every exit. `@FC` and `@PA=13INC` are estimates
  (marked in the file), because they had no figure.

Good to know:

- 10 of the 55 markets are left out because their back-adjusted prices fall to zero or below, where a percentage stop
  has no meaning. `backtest markets` lists them.
- In the other markets, back-adjusted prices differ from the prices of the time, so a 3% stop is not exactly 3% of the
  real price, mostly in the early years.
- Trading starts in 2003 because only a handful of markets have data before that.
- Markets trade in different currencies. Returns are therefore measured in % of capital; never add up the profits of
  different markets in `by_market.csv`.

## Rebuild the program

Only needed if you change the Rust code in `source`: install Rust from https://rustup.rs and double-click
`source\build.bat`.

This is a copy of the engine in `backtest_engine`, without its tests, benchmarks and notebooks. Later changes there do not
arrive here by themselves.
