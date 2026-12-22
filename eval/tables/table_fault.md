**Fault segmentation. Boundary error only exists where the true label changes inside a window (generator faults); real-source windows carry one label for the whole window.**

| test set           | case                   | model       | F1 Normal   | F1 Fault    | boundary error, median (ms)   | boundaries found within 100 ms   |
|:-------------------|:-----------------------|:------------|:------------|:------------|:------------------------------|:---------------------------------|
| test_main          | time_varying           | BiGRU       | 0.75        | 0.29        | 121                           | 0.24                             |
| test_main          | time_varying           | Transformer | 0.97 ± 0.01 | 0.87 ± 0.03 | 16 ± 2                        | 0.93 ± 0.02                      |
| test_main          | overlap                | BiGRU       | 0.80        | 0.38        | 102                           | 0.39                             |
| test_main          | overlap                | Transformer | 0.92 ± 0.01 | 0.57 ± 0.04 | 43 ± 4                        | 0.59 ± 0.05                      |
| test_main          | broadband              | BiGRU       | 0.70        | 0.36        | 116                           | 0.38                             |
| test_main          | broadband              | Transformer | 0.93 ± 0.01 | 0.71 ± 0.02 | 31 ± 6                        | 0.79 ± 0.04                      |
| test_main          | real_source            | BiGRU       | 0.34        | 0.74        | –                             | –                                |
| test_main          | real_source            | Transformer | 0.51 ± 0.04 | 0.83 ± 0.02 | –                             | –                                |
| test_main          | ALL                    | BiGRU       | 0.70        | 0.53        | 111                           | 0.34                             |
| test_main          | ALL                    | Transformer | 0.90 ± 0.01 | 0.79 ± 0.02 | 28 ± 4                        | 0.77 ± 0.03                      |
| test_unseen_freq   | time_varying           | BiGRU       | 0.76        | 0.34        | 128                           | 0.29                             |
| test_unseen_freq   | time_varying           | Transformer | 0.92 ± 0.02 | 0.71 ± 0.07 | 19 ± 3                        | 0.88 ± 0.04                      |
| test_unseen_source | real_source (fan)      | BiGRU       | 0.46        | 0.44        | –                             | –                                |
| test_unseen_source | real_source (fan)      | Transformer | 0.46 ± 0.00 | 0.16 ± 0.01 | –                             | –                                |
| test_unseen_source | real_source (mendeley) | BiGRU       | 0.37        | 0.77        | –                             | –                                |
| test_unseen_source | real_source (mendeley) | Transformer | 0.49 ± 0.03 | 0.84 ± 0.01 | –                             | –                                |
| test_unseen_source | ALL                    | BiGRU       | 0.43        | 0.63        | –                             | –                                |
| test_unseen_source | ALL                    | Transformer | 0.47 ± 0.01 | 0.61 ± 0.01 | –                             | –                                |
