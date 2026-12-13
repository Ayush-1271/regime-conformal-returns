# Extra baselines (test 2016+, mean over 12 runs)

| method               |   coverage |   avg_width |   reg_mae_pp |   reg_maxdev_pp |   q5_mae_pp |   interval_score |   kupiec_rej_cells |
|:---------------------|-----------:|------------:|-------------:|----------------:|------------:|-----------------:|-------------------:|
| Regime CQR (ours)    |     0.7937 |      0.0519 |       1.0726 |          1.9606 |      1.8245 |           0.078  |                  0 |
| Regime CQR (engine)  |     0.7995 |      0.053  |       1.2554 |          2.2721 |      2.0691 |           0.0787 |                  1 |
| RWC (regime-tuned)   |     0.8065 |      0.0541 |       1.977  |          3.3773 |      2.2089 |           0.0785 |                  0 |
| Width-normalised CQR |     0.7948 |      0.0516 |       2.285  |          4.5015 |      2.5352 |           0.0779 |                  3 |
| Vol-normalised CQR   |     0.7936 |      0.0514 |       2.3332 |          4.5278 |      2.5271 |           0.0779 |                  3 |
| SWC                  |     0.7944 |      0.0521 |       2.5959 |          4.4004 |      2.7901 |           0.078  |                  4 |
| Global CQR           |     0.7967 |      0.0523 |       2.6447 |          4.2289 |      2.6669 |           0.0781 |                  3 |
| RWC (paper tuning)   |     0.8026 |      0.0545 |       2.7935 |          4.57   |      2.7789 |           0.0786 |                  3 |
| TWC                  |     0.7994 |      0.0538 |       2.8271 |          4.3665 |      2.8747 |           0.0783 |                  3 |
| ACI                  |     0.7981 |      0.0543 |       3.1932 |          4.4941 |      3.1047 |           0.0791 |                  6 |
| Raw band             |     0.7946 |      0.0515 |       3.7157 |          6.0645 |      3.8068 |           0.0781 |                  8 |

## Wins of regime CQR over each baseline (out of 12 runs)

| vs                   |   gap_wins |   quintile_wins |   iscore_wins |   runs |
|:---------------------|-----------:|----------------:|--------------:|-------:|
| Regime CQR (engine)  |          8 |               9 |            12 |     12 |
| RWC (regime-tuned)   |         10 |               9 |             7 |     12 |
| Width-normalised CQR |         11 |               9 |             3 |     12 |
| Vol-normalised CQR   |          9 |               8 |             4 |     12 |
| SWC                  |         11 |               8 |             3 |     12 |
| Global CQR           |         12 |              11 |             5 |     12 |
| RWC (paper tuning)   |         10 |               7 |             7 |     12 |
| TWC                  |         11 |               8 |             8 |     12 |
| ACI                  |          9 |               9 |            12 |     12 |
| Raw band             |         12 |              11 |             5 |     12 |

## Moving-block bootstrap (2000 reps, block 20 days; difference = baseline - ours; positive = ours better; intervals are bias-centred percentile intervals)

| market   | baseline             | ours              |   gap_diff_pp |   gap_boot_mean |   gap_lo |   gap_hi |   iscore_diff |   is_lo |   is_hi |
|:---------|:---------------------|:------------------|--------------:|----------------:|---------:|---------:|--------------:|--------:|--------:|
| IN       | Global CQR           | Regime CQR (ours) |        2.155  |          1.0307 |  -0.3936 |   3.9924 |       -0.0001 | -0.0008 |  0.0005 |
| IN       | ACI                  | Regime CQR (ours) |        2.8745 |          1.6324 |  -0.3733 |   5.1218 |        0.0009 | -0      |  0.0019 |
| IN       | Vol-normalised CQR   | Regime CQR (ours) |        1.9075 |          1.1353 |   0.045  |   3.3637 |       -0.0002 | -0.0006 |  0.0003 |
| IN       | Width-normalised CQR | Regime CQR (ours) |        1.8808 |          1.0471 |  -0.1353 |   3.4501 |       -0.0003 | -0.0008 |  0.0001 |
| IN       | RWC (regime-tuned)   | Regime CQR (ours) |        1.5833 |          0.6287 |  -1.2687 |   3.6541 |       -0      | -0.0008 |  0.0007 |
| US       | Global CQR           | Regime CQR (ours) |        0.9892 |          0.6185 |  -0.3739 |   2.0079 |        0.0003 | -0.0002 |  0.0008 |
| US       | ACI                  | Regime CQR (ours) |        1.3666 |          0.9695 |  -0.9153 |   3.3452 |        0.0012 |  0.0002 |  0.0023 |
| US       | Vol-normalised CQR   | Regime CQR (ours) |        0.6138 |          0.5743 |  -0.117  |   1.3133 |        0.0001 | -0.0005 |  0.0007 |
| US       | Width-normalised CQR | Regime CQR (ours) |        0.544  |          0.5484 |  -0.2041 |   1.2559 |        0.0001 | -0.0004 |  0.0006 |
| US       | RWC (regime-tuned)   | Regime CQR (ours) |        0.2254 |          0.132  |  -1.5219 |   1.7239 |        0.001  |  0.0003 |  0.0016 |
