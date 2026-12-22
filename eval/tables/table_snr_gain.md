**SNR gain in dB (higher is better). Mean ± std over seeds where a model has several.**

| test set           | case                   | No filter   | Notch + low-pass   | CNN AE (D2, MSE only)   | CNN AE   | BiGRU   | Transformer   |
|:-------------------|:-----------------------|:------------|:-------------------|:------------------------|:---------|:--------|:--------------|
| test_main          | time_varying           | 0.0         | 12.9               | 15.3                    | 16.9     | 19.7    | 22.6 ± 0.1    |
| test_main          | overlap                | 0.0         | 2.9                | 7.8                     | 8.3      | 13.0    | 12.3 ± 0.1    |
| test_main          | broadband              | 0.0         | 9.3                | 14.9                    | 16.1     | 19.7    | 17.5 ± 0.1    |
| test_main          | real_source            | 0.0         | 8.8                | 14.0                    | 15.2     | 17.6    | 15.9 ± 0.2    |
| test_main          | ALL                    | 0.0         | 6.4                | 11.2                    | 12.0     | 16.1    | 15.3 ± 0.0    |
| test_unseen_freq   | time_varying           | 0.0         | 14.1               | 16.3                    | 17.8     | 20.5    | 23.9 ± 0.1    |
| test_unseen_source | real_source (fan)      | 0.0         | 1.2                | 6.5                     | 7.0      | 9.5     | 10.8 ± 0.1    |
| test_unseen_source | real_source (mendeley) | 0.0         | 9.3                | 15.6                    | 16.6     | 20.0    | 16.9 ± 0.3    |
| test_unseen_source | ALL                    | 0.0         | 3.7                | 9.1                     | 9.6      | 12.2    | 13.0 ± 0.1    |
