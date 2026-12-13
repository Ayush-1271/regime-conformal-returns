# Cross-market transfer of regime-conditioned conformal calibration

| label              | target   | method        |   mean_abs_dev_pp |   worst_regime_dev_pp |   High_cov |   Low_cov |   kupiec_rej |   cells |   avg_width |   width_vs_own_regime |
|:-------------------|:---------|:--------------|------------------:|----------------------:|-----------:|----------:|-------------:|--------:|------------:|----------------------:|
| absolute_expanding | IN       | own_global    |           2.81022 |               4.28116 |   0.813672 |  0.796296 |            2 |      18 |   0.0599562 |              1.01596  |
| absolute_expanding | IN       | own_regime    |           1.15677 |               1.7751  |   0.797338 |  0.800265 |            0 |      18 |   0.0590142 |              1        |
| absolute_expanding | IN       | pooled_regime |           1.63931 |               3.21544 |   0.830309 |  0.802808 |            1 |      18 |   0.0621251 |              1.05271  |
| absolute_expanding | IN       | src_global    |           3.44338 |               5.25711 |   0.829099 |  0.809219 |            5 |      18 |   0.0627976 |              1.06411  |
| absolute_expanding | IN       | src_regime    |           3.12253 |               5.3939  |   0.848457 |  0.809626 |            4 |      18 |   0.0653589 |              1.10751  |
| absolute_expanding | US       | own_global    |           2.02284 |               4.03198 |   0.761369 |  0.806791 |            1 |      18 |   0.0540857 |              0.969855 |
| absolute_expanding | US       | own_regime    |           1.16862 |               2.49786 |   0.7766   |  0.803313 |            0 |      18 |   0.0557667 |              1        |
| absolute_expanding | US       | pooled_regime |           2.90033 |               4.96689 |   0.750331 |  0.79773  |            1 |      18 |   0.0530389 |              0.951086 |
| absolute_expanding | US       | src_global    |           4.65402 |               7.3555  |   0.727815 |  0.797913 |            5 |      18 |   0.0509276 |              0.913225 |
| absolute_expanding | US       | src_regime    |           5.58127 |               9.17852 |   0.70883  |  0.798188 |            7 |      18 |   0.0501732 |              0.899697 |
| absolute_fixed     | IN       | own_global    |           4.50389 |               8.11892 |   0.808271 |  0.789257 |            0 |      18 |   0.07463   |              1.01614  |
| absolute_fixed     | IN       | own_regime    |           3.42726 |               8.04511 |   0.808271 |  0.796835 |            0 |      18 |   0.0734446 |              1        |
| absolute_fixed     | IN       | pooled_regime |           2.45248 |               5.13552 |   0.837093 |  0.799988 |            0 |      18 |   0.0791271 |              1.07737  |
| absolute_fixed     | IN       | src_global    |           4.68734 |               7.95839 |   0.828321 |  0.804596 |            4 |      18 |   0.0768836 |              1.04682  |
| absolute_fixed     | IN       | src_regime    |           4.17418 |               7.14623 |   0.839599 |  0.801867 |            3 |      18 |   0.0798352 |              1.08701  |
| absolute_fixed     | US       | own_global    |           3.89984 |               7.99997 |   0.823113 |  0.803403 |            0 |      18 |   0.0693119 |              0.975746 |
| absolute_fixed     | US       | own_regime    |           2.04632 |               3.8958  |   0.816824 |  0.799305 |            0 |      18 |   0.0710347 |              1        |
| absolute_fixed     | US       | pooled_regime |           3.34603 |               6.77871 |   0.798742 |  0.794461 |            0 |      18 |   0.0698081 |              0.982732 |
| absolute_fixed     | US       | src_global    |           5.62733 |               9.7035  |   0.784591 |  0.78198  |            5 |      18 |   0.0657627 |              0.925782 |
| absolute_fixed     | US       | src_regime    |           5.84711 |              11.4286  |   0.78066  |  0.787941 |            1 |      18 |   0.0651648 |              0.917365 |
| relative           | IN       | own_global    |           3.04199 |               5.09791 |   0.803102 |  0.783813 |            1 |      18 |   0.0622917 |              1.01951  |
| relative           | IN       | own_regime    |           1.38571 |               2.10733 |   0.79813  |  0.796295 |            0 |      18 |   0.0610995 |              1        |
| relative           | IN       | pooled_regime |           2.26462 |               3.73286 |   0.831401 |  0.794235 |            2 |      18 |   0.0645361 |              1.05625  |
| relative           | IN       | src_global    |           3.8948  |               5.96861 |   0.824955 |  0.795119 |            6 |      18 |   0.0656147 |              1.0739   |
| relative           | IN       | src_regime    |           3.63117 |               5.80528 |   0.845523 |  0.799725 |            7 |      18 |   0.0678258 |              1.11009  |
| relative           | US       | own_global    |           2.12232 |               4.0145  |   0.762162 |  0.805993 |            1 |      18 |   0.052651  |              0.97476  |
| relative           | US       | own_regime    |           1.21751 |               2.47427 |   0.776895 |  0.8045   |            0 |      18 |   0.0540143 |              1        |
| relative           | US       | pooled_regime |           2.78468 |               4.59926 |   0.75744  |  0.804814 |            1 |      18 |   0.0516968 |              0.957095 |
| relative           | US       | src_global    |           4.50043 |               7.12149 |   0.729705 |  0.801176 |            5 |      18 |   0.0497104 |              0.92032  |
| relative           | US       | src_regime    |           6.07604 |               9.26855 |   0.715055 |  0.811296 |            8 |      18 |   0.0487778 |              0.903054 |