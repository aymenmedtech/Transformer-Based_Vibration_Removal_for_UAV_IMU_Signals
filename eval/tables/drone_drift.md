**Drone test: median tilt error (deg) after integrating the gyro from the true starting attitude. Median over 3 vibration seeds x 5 start times (x 3 model seeds for the Transformer).**

| condition           | model                               |   tilt err 1 s (deg) |   tilt err 10 s (deg) |   tilt err 80 s (deg) |   attitude err 80 s (deg) |   gyro RMSE (rad/s) |
|:--------------------|:------------------------------------|---------------------:|----------------------:|----------------------:|--------------------------:|--------------------:|
| time_varying        | No filter (corrupted)               |                0.718 |                 6.799 |                27.336 |                    29.456 |               4.651 |
| time_varying        | Notch + low-pass                    |                0.77  |                 4.833 |                 8.93  |                    10.772 |               0.321 |
| time_varying        | CNN AE                              |                6.327 |                46.944 |                94.406 |                   138.489 |               0.533 |
| time_varying        | BiGRU                               |                9.352 |                62.056 |                96.466 |                   118.439 |               0.514 |
| time_varying        | Transformer (3 seeds)               |                6.12  |                18.208 |                84.788 |                   112.271 |               0.41  |
| time_varying        | CNN AE + mean fix (diagnostic)      |                1.556 |                 4.144 |                26.929 |                    36.75  |               0.399 |
| time_varying        | BiGRU + mean fix (diagnostic)       |                2.321 |                 4.623 |                16.303 |                    34.204 |               0.381 |
| time_varying        | Transformer + mean fix (diagnostic) |                2.209 |                 4.283 |                20.437 |                    22.776 |               0.383 |
| time_varying        | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| overlap             | No filter (corrupted)               |                1.665 |                10.39  |                29.498 |                    32.38  |               4.877 |
| overlap             | Notch + low-pass                    |                1.12  |                10.982 |                28.601 |                    34.449 |               3.037 |
| overlap             | CNN AE                              |                7.904 |                73.533 |               130.678 |                   154.49  |               2.068 |
| overlap             | BiGRU                               |                7.937 |                44.484 |                94.397 |                   124.049 |               0.982 |
| overlap             | Transformer (3 seeds)               |                9.4   |                31.565 |                96.536 |                   133.718 |               1.177 |
| overlap             | CNN AE + mean fix (diagnostic)      |                2.604 |                11.989 |                54.102 |                    71.116 |               2.02  |
| overlap             | BiGRU + mean fix (diagnostic)       |                2.774 |                 8.329 |                52.115 |                    81.99  |               0.928 |
| overlap             | Transformer + mean fix (diagnostic) |                8.256 |                15.758 |                53.311 |                    64.022 |               1.168 |
| overlap             | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| broadband           | No filter (corrupted)               |                1.595 |                 8.42  |                16.121 |                    22.594 |               4.898 |
| broadband           | Notch + low-pass                    |                1.864 |                 4.225 |                21.209 |                    26.905 |               1.286 |
| broadband           | CNN AE                              |                3.738 |                26.624 |                91.933 |                   131.14  |               0.652 |
| broadband           | BiGRU                               |                8.078 |                55.517 |               104.526 |                   128.504 |               0.451 |
| broadband           | Transformer (3 seeds)               |                6.025 |                19.384 |               119.102 |                   160.105 |               0.611 |
| broadband           | CNN AE + mean fix (diagnostic)      |                1.225 |                 3.698 |                21.909 |                    27.104 |               0.614 |
| broadband           | BiGRU + mean fix (diagnostic)       |                1.517 |                 7.502 |                19.991 |                    42.299 |               0.372 |
| broadband           | Transformer + mean fix (diagnostic) |                3.256 |                 7.789 |                25.397 |                    34.198 |               0.601 |
| broadband           | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| real_source         | No filter (corrupted)               |                1.728 |                 7.143 |                31.604 |                    32.025 |               4.788 |
| real_source         | Notch + low-pass                    |                1.641 |                 6.567 |                33.729 |                    35.911 |               1.13  |
| real_source         | CNN AE                              |                7.479 |                25.388 |                63.764 |                   117.752 |               0.725 |
| real_source         | BiGRU                               |                9.978 |                62.406 |               103.084 |                   149.141 |               0.589 |
| real_source         | Transformer (3 seeds)               |                4.275 |                21.91  |               105.055 |                   146.469 |               0.697 |
| real_source         | CNN AE + mean fix (diagnostic)      |                1.379 |                 5.743 |                18.312 |                    32.768 |               0.656 |
| real_source         | BiGRU + mean fix (diagnostic)       |                2.023 |                 8.113 |                18.047 |                    29.209 |               0.479 |
| real_source         | Transformer + mean fix (diagnostic) |                3.785 |                 6.837 |                42.733 |                    47.433 |               0.686 |
| real_source         | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| mixed               | No filter (corrupted)               |                2.443 |                 7.001 |                30.928 |                    36.905 |               4.787 |
| mixed               | Notch + low-pass                    |                2.179 |                 3.531 |                24.538 |                    36.807 |               1.517 |
| mixed               | CNN AE                              |                5.59  |                33.119 |                65.44  |                   143.648 |               1.057 |
| mixed               | BiGRU                               |                7.124 |                37.641 |                63.199 |                    98.861 |               0.618 |
| mixed               | Transformer (3 seeds)               |                5.958 |                21.204 |               122.893 |                   154.812 |               0.709 |
| mixed               | CNN AE + mean fix (diagnostic)      |                2.474 |                 8.646 |                23.474 |                    36.002 |               1.014 |
| mixed               | BiGRU + mean fix (diagnostic)       |                2.315 |                 7.887 |                42.185 |                    58.502 |               0.55  |
| mixed               | Transformer + mean fix (diagnostic) |                3.474 |                 8.24  |                18.194 |                    25.898 |               0.7   |
| mixed               | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| fan (unseen source) | No filter (corrupted)               |                9.178 |                21.867 |                55.309 |                   120.505 |               4.558 |
| fan (unseen source) | Notch + low-pass                    |                8.939 |                21.836 |                57.162 |                   102.356 |               3.747 |
| fan (unseen source) | CNN AE                              |               11.733 |                57.026 |                58.436 |                   122.41  |               2.362 |
| fan (unseen source) | BiGRU                               |               10.636 |                63.402 |                96.189 |                   123.489 |               1.595 |
| fan (unseen source) | Transformer (3 seeds)               |               12.701 |                38.218 |                83.658 |                   129.623 |               1.251 |
| fan (unseen source) | CNN AE + mean fix (diagnostic)      |                6.976 |                17.764 |                57.562 |                   101.067 |               2.32  |
| fan (unseen source) | BiGRU + mean fix (diagnostic)       |                9.443 |                20.175 |                49.195 |                    83.94  |               1.565 |
| fan (unseen source) | Transformer + mean fix (diagnostic) |               11.803 |                17.663 |                44.923 |                    86.349 |               1.24  |
| fan (unseen source) | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
