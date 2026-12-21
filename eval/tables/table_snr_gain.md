**SNR gain in dB (higher is better). Mean ± std over seeds where a model has several.**

| test set           | case                   | No filter   | Notch + low-pass   | CNN AE (D2, MSE only)   | CNN AE   | BiGRU   | Transformer   |
|:-------------------|:-----------------------|:------------|:-------------------|:------------------------|:---------|:--------|:--------------|
| test_main          | time_varying           | 0.0         | 12.6               | 15.3                    | 19.7     | 20.6    | 22.3 ± 0.1    |
| test_main          | overlap                | 0.0         | 2.9                | 7.8                     | 8.1      | 12.7    | 12.2 ± 0.1    |
| test_main          | broadband              | 0.0         | 9.3                | 14.9                    | 17.7     | 20.2    | 17.5 ± 0.4    |
| test_main          | real_source            | 0.0         | 8.8                | 14.0                    | 17.0     | 18.0    | 16.0 ± 0.3    |
| test_main          | ALL                    | 0.0         | 6.4                | 11.2                    | 12.3     | 16.1    | 15.2 ± 0.1    |
| test_unseen_freq   | time_varying           | 0.0         | 13.6               | 16.3                    | 20.7     | 21.4    | 23.7 ± 0.1    |
| test_unseen_source | real_source (fan)      | 0.0         | 1.2                | 6.5                     | 6.8      | 9.6     | 10.9 ± 0.1    |
| test_unseen_source | real_source (mendeley) | 0.0         | 9.3                | 15.6                    | 18.2     | 20.5    | 16.9 ± 0.3    |
| test_unseen_source | ALL                    | 0.0         | 3.7                | 9.1                     | 9.6      | 12.4    | 13.0 ± 0.1    |
