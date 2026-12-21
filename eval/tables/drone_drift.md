**Drone test: median tilt error (deg) after integrating the gyro from the true starting attitude. Median over 3 vibration seeds x 5 start times (x 3 model seeds for the Transformer).**

| condition           | model                               |   tilt err 1 s (deg) |   tilt err 10 s (deg) |   tilt err 80 s (deg) |   attitude err 80 s (deg) |   gyro RMSE (rad/s) |
|:--------------------|:------------------------------------|---------------------:|----------------------:|----------------------:|--------------------------:|--------------------:|
| time_varying        | No filter (corrupted)               |                0.964 |                10.195 |                27.064 |                    32.247 |               4.651 |
| time_varying        | Notch + low-pass                    |                0.45  |                 3.206 |                15.629 |                    22.285 |               0.361 |
| time_varying        | CNN AE                              |                7.372 |                62.016 |                80.962 |                   117.168 |               0.488 |
| time_varying        | BiGRU                               |                9.488 |                53.679 |               101.291 |                   136.352 |               0.41  |
| time_varying        | Transformer (3 seeds)               |                4.904 |                18.392 |                79.305 |                   133.277 |               0.412 |
| time_varying        | CNN AE + mean fix (diagnostic)      |                1.409 |                 5.347 |                28.206 |                    59.463 |               0.393 |
| time_varying        | BiGRU + mean fix (diagnostic)       |                2.481 |                 5.75  |                22.919 |                    57.69  |               0.299 |
| time_varying        | Transformer + mean fix (diagnostic) |                2.207 |                 4.372 |                14.42  |                    19.67  |               0.39  |
| time_varying        | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| overlap             | No filter (corrupted)               |                1.665 |                10.39  |                29.498 |                    32.38  |               4.877 |
| overlap             | Notch + low-pass                    |                1.12  |                10.982 |                28.601 |                    34.449 |               3.037 |
| overlap             | CNN AE                              |                8.512 |                62.687 |                90.188 |                   147.495 |               2.012 |
| overlap             | BiGRU                               |                7.527 |                49.974 |                83.511 |                   151.652 |               1.01  |
| overlap             | Transformer (3 seeds)               |               10.374 |                40.442 |               105.725 |                   125.128 |               1.172 |
| overlap             | CNN AE + mean fix (diagnostic)      |                2.541 |                12.358 |                21.098 |                    41.245 |               1.978 |
| overlap             | BiGRU + mean fix (diagnostic)       |                4.267 |                 9.362 |                31.737 |                    48.999 |               0.914 |
| overlap             | Transformer + mean fix (diagnostic) |                7.826 |                16.048 |                49.585 |                    62.281 |               1.163 |
| overlap             | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| broadband           | No filter (corrupted)               |                1.595 |                 8.42  |                16.121 |                    22.594 |               4.898 |
| broadband           | Notch + low-pass                    |                1.864 |                 4.225 |                21.209 |                    26.905 |               1.286 |
| broadband           | CNN AE                              |                5.621 |                61.209 |                59.477 |                   114.675 |               0.613 |
| broadband           | BiGRU                               |                7.095 |                51.16  |               128.133 |                   158.571 |               0.394 |
| broadband           | Transformer (3 seeds)               |                5.639 |                19.035 |                96.058 |                   136.633 |               0.611 |
| broadband           | CNN AE + mean fix (diagnostic)      |                1.425 |                 3.276 |                31.749 |                    54.141 |               0.571 |
| broadband           | BiGRU + mean fix (diagnostic)       |                3.037 |                 5.607 |                28.538 |                    67.49  |               0.318 |
| broadband           | Transformer + mean fix (diagnostic) |                3.344 |                 8.798 |                30.267 |                    37.431 |               0.605 |
| broadband           | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| real_source         | No filter (corrupted)               |                1.728 |                 7.143 |                31.604 |                    32.025 |               4.788 |
| real_source         | Notch + low-pass                    |                1.641 |                 6.567 |                33.729 |                    35.911 |               1.13  |
| real_source         | CNN AE                              |                9.878 |                53.689 |                73.713 |                   120.584 |               0.668 |
| real_source         | BiGRU                               |                9.53  |                61.524 |                80.945 |                   134.238 |               0.475 |
| real_source         | Transformer (3 seeds)               |                4.583 |                21.112 |                94.521 |                   142.944 |               0.696 |
| real_source         | CNN AE + mean fix (diagnostic)      |                1.777 |                 3.678 |                31.052 |                    41.229 |               0.604 |
| real_source         | BiGRU + mean fix (diagnostic)       |                3.178 |                 7.408 |                33.508 |                    53.906 |               0.4   |
| real_source         | Transformer + mean fix (diagnostic) |                3.075 |                 5.449 |                35.566 |                    37.929 |               0.687 |
| real_source         | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| mixed               | No filter (corrupted)               |                2.366 |                 7.671 |                34.128 |                    36.494 |               4.787 |
| mixed               | Notch + low-pass                    |                2.127 |                 5.408 |                21.352 |                    41.636 |               1.518 |
| mixed               | CNN AE                              |                4.807 |                59.469 |                73.063 |                   101.939 |               1.029 |
| mixed               | BiGRU                               |                7.055 |                60.2   |                89.306 |                   118.988 |               0.569 |
| mixed               | Transformer (3 seeds)               |                7.864 |                21.392 |               102.457 |                   141.32  |               0.714 |
| mixed               | CNN AE + mean fix (diagnostic)      |                1.666 |                 4.817 |                32.932 |                    45.862 |               0.985 |
| mixed               | BiGRU + mean fix (diagnostic)       |                1.673 |                 5.624 |                21.133 |                    47.857 |               0.493 |
| mixed               | Transformer + mean fix (diagnostic) |                4.084 |                 7.429 |                27.692 |                    36.484 |               0.706 |
| mixed               | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
| fan (unseen source) | No filter (corrupted)               |                9.178 |                21.867 |                55.309 |                   120.505 |               4.558 |
| fan (unseen source) | Notch + low-pass                    |                8.939 |                21.836 |                57.162 |                   102.356 |               3.747 |
| fan (unseen source) | CNN AE                              |               11.188 |                33.874 |                99.724 |                   136.55  |               2.312 |
| fan (unseen source) | BiGRU                               |               14.053 |                56.291 |                72.073 |                   119.561 |               1.585 |
| fan (unseen source) | Transformer (3 seeds)               |               13.112 |                32.627 |               120.479 |                   151.806 |               1.256 |
| fan (unseen source) | CNN AE + mean fix (diagnostic)      |                7.239 |                23.197 |                37.738 |                    69.471 |               2.285 |
| fan (unseen source) | BiGRU + mean fix (diagnostic)       |                9.326 |                12.347 |                55.513 |                    90.395 |               1.545 |
| fan (unseen source) | Transformer + mean fix (diagnostic) |               12.99  |                13.75  |                51.62  |                   101.104 |               1.246 |
| fan (unseen source) | Clean (target)                      |                0.046 |                 0.15  |                 0.276 |                     0.287 |               0     |
