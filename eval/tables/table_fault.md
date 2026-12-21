**Fault segmentation. Boundary error only exists where the true label changes inside a window (generator faults); real-source windows carry one label for the whole window.**

| test set           | case                   | model       | F1 Normal   | F1 Fault    | boundary error, median (ms)   | boundaries found within 100 ms   |
|:-------------------|:-----------------------|:------------|:------------|:------------|:------------------------------|:---------------------------------|
| test_main          | time_varying           | BiGRU       | 0.75        | 0.34        | 78                            | 0.51                             |
| test_main          | time_varying           | Transformer | 0.95 ± 0.00 | 0.78 ± 0.01 | 21 ± 1                        | 0.87 ± 0.02                      |
| test_main          | overlap                | BiGRU       | 0.80        | 0.31        | 68                            | 0.47                             |
| test_main          | overlap                | Transformer | 0.92 ± 0.00 | 0.54 ± 0.02 | 41 ± 2                        | 0.56 ± 0.02                      |
| test_main          | broadband              | BiGRU       | 0.69        | 0.33        | 78                            | 0.49                             |
| test_main          | broadband              | Transformer | 0.91 ± 0.01 | 0.64 ± 0.02 | 34 ± 3                        | 0.76 ± 0.01                      |
| test_main          | real_source            | BiGRU       | 0.35        | 0.54        | –                             | –                                |
| test_main          | real_source            | Transformer | 0.51 ± 0.05 | 0.78 ± 0.05 | –                             | –                                |
| test_main          | ALL                    | BiGRU       | 0.69        | 0.42        | 75                            | 0.49                             |
| test_main          | ALL                    | Transformer | 0.88 ± 0.01 | 0.73 ± 0.03 | 30 ± 1                        | 0.73 ± 0.00                      |
| test_unseen_freq   | time_varying           | BiGRU       | 0.71        | 0.30        | 83                            | 0.48                             |
| test_unseen_freq   | time_varying           | Transformer | 0.92 ± 0.01 | 0.69 ± 0.03 | 22 ± 1                        | 0.84 ± 0.02                      |
| test_unseen_source | real_source (fan)      | BiGRU       | 0.46        | 0.41        | –                             | –                                |
| test_unseen_source | real_source (fan)      | Transformer | 0.46 ± 0.00 | 0.16 ± 0.02 | –                             | –                                |
| test_unseen_source | real_source (mendeley) | BiGRU       | 0.37        | 0.59        | –                             | –                                |
| test_unseen_source | real_source (mendeley) | Transformer | 0.50 ± 0.01 | 0.83 ± 0.02 | –                             | –                                |
| test_unseen_source | ALL                    | BiGRU       | 0.42        | 0.51        | –                             | –                                |
| test_unseen_source | ALL                    | Transformer | 0.47 ± 0.00 | 0.60 ± 0.02 | –                             | –                                |
