# NeuroMorph Experiment 1: results (generated from `results.json`)

Patient chb01; split train [1, 17], val [18, 20], test [21, 42] (recording numbers).

Sentinel activation thresholds were chosen and frozen on the **validation** recordings only:

- SNN-small: threshold **0.0413** (required validation event sensitivity 1.00)
- SNN-large: threshold **0.1000** (required validation event sensitivity 1.00)

## Test recordings (main table)

|                               | CNN Only   | SNN-small (32) Only   | Hybrid (SNN-small)   | SNN-large (128-128) Only   | Hybrid (SNN-large)   |
|:------------------------------|:-----------|:----------------------|:---------------------|:---------------------------|:---------------------|
| Seizures detected             | 2/2        | 2/2                   | 2/2                  | 2/2                        | 2/2                  |
| Event sensitivity             | 1.00       | 1.00                  | 1.00                 | 1.00                       | 1.00                 |
| False alarms/hour             | 2.24       | 9.67                  | 2.24                 | 10.04                      | 2.24                 |
| Detection latency (mean)      | 7.5 s      | 6.5 s                 | 7.5 s                | 6.5 s                      | 7.5 s                |
| AUROC (window level)          | 0.9907     | 0.9764                | 0.9791               | 0.9861                     | 0.9823               |
| CNN inference calls           | 33,802     | 0                     | 9,718                | 0                          | 3,699                |
| CNN computation reduction     | 0.0%       | 100.0%                | 71.3%                | 100.0%                     | 89.1%                |
| CNN MACs                      | 5.27e+11   | 0                     | 1.52e+11             | 0                          | 5.77e+10             |
| SNN synaptic ops (SOPs)       | 0          | 1.57e+09              | 1.57e+09             | 1.99e+10                   | 1.99e+10             |
| Total ops, unweighted MAC+SOP | 5.27e+11   | 1.57e+09              | 1.53e+11             | 1.99e+10                   | 7.76e+10             |

## Test recordings (extended)

|                               | CNN Only   | SNN-small (32) Only   | Hybrid (SNN-small)   | SNN-large (128-128) Only   | Hybrid (SNN-large)   |
|:------------------------------|:-----------|:----------------------|:---------------------|:---------------------------|:---------------------|
| Seizures detected             | 2/2        | 2/2                   | 2/2                  | 2/2                        | 2/2                  |
| Event sensitivity             | 1.00       | 1.00                  | 1.00                 | 1.00                       | 1.00                 |
| False alarms/hour             | 2.24       | 9.67                  | 2.24                 | 10.04                      | 2.24                 |
| Detection latency (mean)      | 7.5 s      | 6.5 s                 | 7.5 s                | 6.5 s                      | 7.5 s                |
| AUROC (window level)          | 0.9907     | 0.9764                | 0.9791               | 0.9861                     | 0.9823               |
| CNN inference calls           | 33,802     | 0                     | 9,718                | 0                          | 3,699                |
| CNN computation reduction     | 0.0%       | 100.0%                | 71.3%                | 100.0%                     | 89.1%                |
| CNN MACs                      | 5.27e+11   | 0                     | 1.52e+11             | 0                          | 5.77e+10             |
| SNN synaptic ops (SOPs)       | 0          | 1.57e+09              | 1.57e+09             | 1.99e+10                   | 1.99e+10             |
| Total ops, unweighted MAC+SOP | 5.27e+11   | 1.57e+09              | 1.53e+11             | 1.99e+10                   | 7.76e+10             |
| False alarms (count)          | 42         | 181                   | 42                   | 188                        | 42                   |
| False-positive decisions      | 388        | 1,845                 | 388                  | 1,753                      | 383                  |
| Interictal hours evaluated    | 18.72      | 18.72                 | 18.72                | 18.72                      | 18.72                |
| Window sensitivity            | 0.949      | 0.918                 | 0.949                | 0.949                      | 0.949                |
| Window specificity            | 0.9885     | 0.9453                | 0.9885               | 0.9480                     | 0.9886               |
| Window precision              | 0.193      | 0.047                 | 0.193                | 0.050                      | 0.195                |
| Window F1                     | 0.321      | 0.089                 | 0.321                | 0.096                      | 0.324                |
| Window balanced accuracy      | 0.969      | 0.932                 | 0.969                | 0.948                      | 0.969                |
| Window accuracy               | 0.9884     | 0.9452                | 0.9884               | 0.9480                     | 0.9885               |
| AUPRC (window level)          | 0.193      | 0.104                 | 0.190                | 0.139                      | 0.191                |

## Validation recordings (used for threshold selection)

|                               | CNN Only   | SNN-small (32) Only   | Hybrid (SNN-small)   | SNN-large (128-128) Only   | Hybrid (SNN-large)   |
|:------------------------------|:-----------|:----------------------|:---------------------|:---------------------------|:---------------------|
| Seizures detected             | 1/1        | 1/1                   | 1/1                  | 1/1                        | 1/1                  |
| Event sensitivity             | 1.00       | 1.00                  | 1.00                 | 1.00                       | 1.00                 |
| False alarms/hour             | 0.00       | 0.74                  | 0.00                 | 1.11                       | 0.00                 |
| Detection latency (mean)      | 6.0 s      | 6.0 s                 | 6.0 s                | 4.0 s                      | 6.0 s                |
| AUROC (window level)          | 1.0000     | 0.9939                | 0.9778               | 0.9972                     | 0.9672               |
| CNN inference calls           | 4,922      | 0                     | 149                  | 0                          | 73                   |
| CNN computation reduction     | 0.0%       | 100.0%                | 97.0%                | 100.0%                     | 98.5%                |
| CNN MACs                      | 7.68e+10   | 0                     | 2.32e+09             | 0                          | 1.14e+09             |
| SNN synaptic ops (SOPs)       | 0          | 1.53e+08              | 1.53e+08             | 2.15e+09                   | 2.15e+09             |
| Total ops, unweighted MAC+SOP | 7.68e+10   | 1.53e+08              | 2.48e+09             | 2.15e+09                   | 3.29e+09             |
| False alarms (count)          | 0          | 2                     | 0                    | 3                          | 0                    |
| False-positive decisions      | 0          | 7                     | 0                    | 8                          | 0                    |
| Interictal hours evaluated    | 2.71       | 2.71                  | 2.71                 | 2.71                       | 2.71                 |
| Window sensitivity            | 0.957      | 0.587                 | 0.935                | 0.804                      | 0.913                |
| Window specificity            | 1.0000     | 0.9986                | 1.0000               | 0.9984                     | 1.0000               |
| Window precision              | 1.000      | 0.794                 | 1.000                | 0.822                      | 1.000                |
| Window F1                     | 0.978      | 0.675                 | 0.966                | 0.813                      | 0.955                |
| Window balanced accuracy      | 0.978      | 0.793                 | 0.967                | 0.901                      | 0.957                |
| Window accuracy               | 0.9996     | 0.9947                | 0.9994               | 0.9965                     | 0.9992               |
| AUPRC (window level)          | 0.996      | 0.761                 | 0.956                | 0.885                      | 0.934                |

## Sentinel and model statistics (test streaming replay)

|           | layer sizes          |   neurons |   synapses |   parameters |   input event density (events/sample/electrode-polarity) | hidden firing rate (spikes/neuron/step)   | output firing rate non-ictal, ictal (spikes/step)   |   SOPs per second of EEG |
|:----------|:---------------------|----------:|-----------:|-------------:|---------------------------------------------------------:|:------------------------------------------|:----------------------------------------------------|-------------------------:|
| SNN-small | 36-32-2              |        34 |       1216 |         1250 |                                                   0.0734 | 0.0951                                    | 0.4436, 0.2371                                      |                    23215 |
| SNN-large | 36-128-128-2         |       258 |      21248 |        21506 |                                                   0.0734 | 0.0485, 0.0650                            | 0.3946, 0.1112                                      |                   294227 |
| CNN       | 15,597,696 MACs/call |           |            |        18786 |                                                          |                                           |                                                     |                          |

## Per-recording diagnostics (explanatory only; nothing was tuned on this)

| split   | record   |   windows |   ictal_windows |   cnn_positive_windows |   cnn_false_positive_windows |   mean_abs_sample_diff_z |   clipped_pct |   trigger_pct_small |   trigger_pct_large |
|:--------|:---------|----------:|----------------:|-----------------------:|-----------------------------:|-------------------------:|--------------:|--------------------:|--------------------:|
| val     | chb01_18 |      1797 |              46 |                     44 |                            0 |                    0.088 |         0.01  |               3.172 |               2.782 |
| val     | chb01_19 |      1797 |               0 |                      0 |                            0 |                    0.104 |         0.004 |               4.73  |               1.28  |
| val     | chb01_20 |      1328 |               0 |                      0 |                            0 |                    0.092 |         0.048 |               0.527 |               0     |
| test    | chb01_21 |      1797 |              47 |                     44 |                            0 |                    0.097 |         0.02  |               4.786 |               3.561 |
| test    | chb01_22 |      1797 |               0 |                      0 |                            0 |                    0.103 |         0.008 |               1.169 |               0.835 |
| test    | chb01_23 |      1797 |               0 |                      0 |                            0 |                    0.132 |         0.041 |              13.801 |               8.013 |
| test    | chb01_24 |      1797 |               0 |                      0 |                            0 |                    0.113 |         0.011 |               2.449 |               1.781 |
| test    | chb01_25 |      1797 |               0 |                      0 |                            0 |                    0.134 |         0.058 |              11.13  |               7.624 |
| test    | chb01_26 |      1159 |              51 |                     49 |                            0 |                    0.118 |         0.037 |              19.241 |              13.201 |
| test    | chb01_27 |       297 |               0 |                     47 |                           47 |                    0.392 |         1.087 |              23.906 |              19.529 |
| test    | chb01_29 |      1797 |               0 |                    111 |                          111 |                    0.259 |         0.436 |              25.153 |              20.479 |
| test    | chb01_30 |      1797 |               0 |                      3 |                            3 |                    0.147 |         0.018 |               8.848 |               2.894 |
| test    | chb01_31 |      1797 |               0 |                      3 |                            3 |                    0.15  |         0.07  |              16.027 |               6.9   |
| test    | chb01_32 |      1797 |               0 |                     63 |                           63 |                    0.203 |         0.202 |              58.82  |              38.119 |
| test    | chb01_33 |      1797 |               0 |                      4 |                            4 |                    0.166 |         0.013 |              48.915 |               9.349 |
| test    | chb01_34 |      1797 |               0 |                     44 |                           44 |                    0.183 |         0.083 |              84.14  |              16.75  |
| test    | chb01_36 |      1797 |               0 |                      1 |                            1 |                    0.113 |         0.007 |              25.32  |               7.346 |
| test    | chb01_37 |      1797 |               0 |                      0 |                            0 |                    0.11  |         0.013 |              10.406 |               2.56  |
| test    | chb01_38 |      1797 |               0 |                      0 |                            0 |                    0.127 |         0.005 |              51.753 |               5.787 |
| test    | chb01_39 |      1797 |               0 |                      3 |                            3 |                    0.12  |         0.007 |               6.344 |               1.28  |
| test    | chb01_40 |      1797 |               0 |                      8 |                            8 |                    0.134 |         0.019 |              14.802 |               2.727 |
| test    | chb01_41 |      1797 |               0 |                      0 |                            0 |                    0.162 |         0.003 |              69.894 |              20.479 |
| test    | chb01_42 |      1797 |               0 |                    101 |                          101 |                    0.183 |         0.286 |              70.673 |              37.618 |

Spearman correlation across test recordings between sentinel trigger rate and high-frequency content (mean absolute sample-to-sample change of the normalised EEG):

- SNN-small: rho = 0.69 (p = 0.000728, 20 recordings)
- SNN-large: rho = 0.79 (p = 3.76e-05, 20 recordings)

## Literal event-sensitivity-only threshold rule (reported for transparency, test recordings)

With one validation seizure, 'fewest CNN calls while detecting it' is satisfied by an almost silent sentinel. These are the results at those thresholds:

|                           | hybrid_small_event_only_rule   | hybrid_large_event_only_rule   |
|:--------------------------|:-------------------------------|:-------------------------------|
| seizures detected         | 2/2                            | 2/2                            |
| false alarms/hour         | 0.69                           | 0.53                           |
| mean latency              | 22.5 s                         | 23.5 s                         |
| AUROC (window)            | 0.654                          | 0.680                          |
| window sensitivity        | 0.316                          | 0.367                          |
| CNN calls                 | 261                            | 212                            |
| CNN computation reduction | 99.2%                          | 99.4%                          |

*Notes.* CNN reduction = fraction of the always-on CNN's inference calls that were skipped. That is an inference-count reduction, not a hardware duty cycle or an energy saving. MACs (CNN) and SOPs (SNN) are different operations; the unweighted sum is a convenience count only.
