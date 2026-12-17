| comparison                   | meaning                                   |   macro_f1_difference |   ci95_low |   ci95_high |   share_of_resamples_above_0 |
|:-----------------------------|:------------------------------------------|----------------------:|-----------:|------------:|-----------------------------:|
| CNN color − RF full          | deep learning vs. features, with color    |                 0.082 |      0.056 |       0.107 |                        1.000 |
| CNN grayscale − RF grayscale | deep learning vs. features, without color |                 0.079 |      0.054 |       0.102 |                        1.000 |
| CNN grayscale − RF full      | grayscale CNN vs. full RF                 |                -0.011 |     -0.037 |       0.016 |                        0.217 |
| RF full − RF grayscale       | effect of color, RF                       |                 0.090 |      0.068 |       0.111 |                        1.000 |
| CNN color − CNN grayscale    | effect of color, CNN                      |                 0.093 |      0.065 |       0.118 |                        1.000 |
| RF full − RF color only      | what non-color features add to the RF     |                 0.001 |     -0.020 |       0.021 |                        0.509 |
