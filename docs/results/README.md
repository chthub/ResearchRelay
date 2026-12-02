# Results on the Virtual Embryo Challenge 2026

50 on every board is the copy-the-last-stage baseline (matched wild type on T3) and 100 is
the attainable ceiling.

Development scores of the adopted baselines rose on every task (T1 56.5 → 75.9 including
the final delivery, T2 60.1 → 67.0, T3 68.1 → 73.5). The hidden test is a different setting
from development on every board, and how much of the score carried over varied widely. All
eight scored submissions, each with the development score of the same delivery:

| Board (test vs development setting) | Run | Development | Estimate before submission | Hidden test |
|---|---|---:|---:|---:|
| T1 expression forecast (2-day instead of 1-day horizon) | 8678271 | 74.7 | ~54 | 68.1 |
| | 8711852 | 75.9 | 68.15 * | **68.2** |
| T2 embryo interpolation (same kind of interpolation) | 8608888 | 70.9 | – | **66.9** |
| | 8698023 | 73.0 | 67.8 * | 66.2 |
| T2 heart extrapolation (2-day instead of 1-day horizon, shifting composition) | 8608888 | 64.2 | – | 37.9 |
| | 8678272 | 64.2 | ~52 * | **50.2** |
| T3 knockout response (unseen gene) | 8596580 | 73.5 | ~40 † | 46.5 |
| | 8696793 | 50.9 | ~50 * | **54.2** |

Bold: the score the board keeps. Estimates are the planners' own. \* made with the board's
first official score in the task notes. † made by the planner of another run (8678273).

What we observe, on four boards with two submissions each:

- **A higher development score did not reliably mean a higher test score.** On T2 embryo the
  second delivery gained 2.1 on development and lost 0.75 on the test. On T1 it gained 1.2
  on development and 0.1 on the test, but most of that development gain came from a branch
  that is off at the two-day test horizon. The second T2 heart delivery changed only the two-day path, so its development
  score is identical.
- **The second T2 heart and T3 scores came from conservative deliveries.** Heart kept the
  spatial scale of its source and moved little composition; T3 is close to a copy of the
  wild type. They ended near the copy baseline (50), well below the leading teams on
  those boards (top five 61.6–74.7 and 76.7–80.1, leaderboard of 2026-11-20).
- **Estimates were unreliable.** Without an official score, planners were 14 points too low
  on T1 and about 6 too low on T3, and the public T1 backtests were about 8 to 19 too low. With
  one, the four estimates were off by 0.1 (T1), 1.6 (T2 embryo, wrong direction), about 2
  (T2 heart) and about 4 (T3).
- **The causes are not separated.** Distribution shift, repeated selection on the same
  development data and limits of the methods could each explain part of the gap. The T1
  interval test covers generation and scoring seeds; it does not correct for choosing among
  many experiments, and T2 and T3 have no such test.

## Files

| File | Contents |
|---|---|
| `score-progression.csv` | development scores by run and official test scores; rows marked `not adopted` did not become a baseline and are left out of the figure |
| `plot_progression.py` | draws `score-progression-{light,dark}.{png,svg}` from the CSV |
| `dashboard-*.png` | dashboard snapshots of the last T1 run |

To regenerate the chart, install Matplotlib separately in a plotting environment and run
`python docs/results/plot_progression.py` from the repository root. The harness does not need
Matplotlib to run a task.
