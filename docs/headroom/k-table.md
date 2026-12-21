| Condition | Metric | RMA: mean [min, max] (seeds) | RMA seed 42 of the old stack | Privileged PPO: mean [min, max] (seeds) | Start PPO | Same PPO, 1500 more iterations | The same on the old stack | Specialist | Gap: specialist − RMA | Real? |
|---|---|---|---|---|---|---|---|---|---|---|
| tiles_physx | falls [%] | 0.7 [0.6, 0.9] (3) | 0.6 | 0.5 [0.4, 0.8] (3) | 0.2 | 0.2 | 0.2 | – | – | – |
| tiles_physx | speed error [m/s] | 0.111 [0.110, 0.113] (3) | 0.112 | 0.122 [0.120, 0.125] (3) | 0.166 | 0.146 | 0.147 | – | – | – |
| tiles_physx | cost of transport | 0.82 [0.80, 0.84] (3) | 0.84 | 0.90 [0.86, 0.93] (3) | 1.40 | 1.51 | 1.54 | – | – | – |
| tiles_physx | foot slip [m/m] | 0.90 [0.77, 1.05] (3) | 0.92 | 0.98 [0.83, 1.08] (3) | 1.27 | 1.36 | 1.45 | – | – | – |
| tiles_newton | falls [%] | 0.5 [0.3, 0.8] (3) | 0.6 | 0.2 [0.1, 0.2] (3) | 0.6 | 5.2 | 10.1 | – | – | – |
| tiles_newton | speed error [m/s] | 0.111 [0.111, 0.113] (3) | 0.115 | 0.124 [0.122, 0.126] (3) | 0.165 | 0.150 | 0.148 | – | – | – |
| tiles_newton | cost of transport | 0.83 [0.81, 0.85] (3) | 0.86 | 0.90 [0.86, 0.94] (3) | 1.43 | 1.56 | 1.64 | – | – | – |
| tiles_newton | foot slip [m/m] | 0.28 [0.28, 0.29] (3) | 0.30 | 0.31 [0.29, 0.32] (3) | 0.42 | 0.42 | 0.45 | – | – | – |
| friction_0.8 | falls [%] | 0.0 [0.0, 0.0] (3) | 0.0 | 0.0 [0.0, 0.0] (3) | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 | no |
| friction_0.8 | steady speed error [% of command] | 8.0 [7.1, 9.4] (3) | 7.4 | 8.9 [7.6, 10.8] (3) | 13.6 | 13.7 | 11.8 | 3.6 | -4.4 | yes, specialist better |
| friction_0.8 | cost of transport | 0.69 [0.63, 0.74] (3) | 0.70 | 0.78 [0.72, 0.83] (3) | 1.21 | 1.40 | 1.29 | 0.48 | -0.21 | yes, specialist better |
| friction_0.8 | foot slip [m/m] | 0.24 [0.22, 0.27] (3) | 0.26 | 0.34 [0.21, 0.43] (3) | 0.34 | 0.50 | 0.45 | 0.39 | +0.15 | yes, RMA better |
| friction_0.3 | falls [%] | 0.0 [0.0, 0.0] (3) | 0.0 | 0.0 [0.0, 0.0] (3) | 0.0 | – | 0.0 | 5.7 | +5.7 | yes, RMA better |
| friction_0.3 | steady speed error [% of command] | 8.5 [7.8, 9.9] (3) | 6.5 | 8.4 [7.0, 10.1] (3) | 15.2 | – | 10.2 | 20.0 | +11.5 | yes, RMA better |
| friction_0.3 | cost of transport | 0.69 [0.63, 0.74] (3) | 0.68 | 0.77 [0.70, 0.84] (3) | 1.15 | – | 1.20 | 1.39 | +0.70 | yes, RMA better |
| friction_0.3 | foot slip [m/m] | 0.70 [0.58, 0.85] (3) | 0.74 | 0.99 [0.63, 1.37] (3) | 1.83 | – | 1.74 | 4.86 | +4.16 | yes, RMA better |
| friction_0.1 | falls [%] | 6.2 [1.6, 8.9] (3) | 5.2 | 1.2 [0.0, 3.6] (3) | 1.6 | – | 8.9 | 0.0 | -6.2 | no |
| friction_0.1 | steady speed error [% of command] | 36.2 [32.5, 40.7] (3) | 45.9 | 36.4 [31.9, 41.5] (3) | 41.3 | – | 46.5 | 55.2 | +19.0 | yes, RMA better |
| friction_0.1 | cost of transport | 1.76 [1.60, 1.85] (3) | 2.05 | 1.81 [1.60, 2.14] (3) | 2.95 | – | 2.83 | 3.18 | +1.42 | yes, RMA better |
| friction_0.1 | foot slip [m/m] | 5.63 [5.15, 5.99] (3) | 6.46 | 6.49 [5.52, 7.39] (3) | 8.87 | – | 9.52 | 13.16 | +7.53 | yes, RMA better |
| newton_0.3 | falls [%] | 3.5 [2.6, 4.7] (3) | 0.0 | 1.6 [0.5, 2.6] (3) | 0.5 | – | 0.0 | 0.0 | -3.5 | yes, specialist better |
| newton_0.3 | steady speed error [% of command] | 14.3 [13.5, 15.0] (3) | 8.1 | 11.9 [10.1, 15.0] (3) | 19.9 | – | 16.7 | 6.2 | -8.0 | yes, specialist better |
| newton_0.3 | cost of transport | 0.88 [0.87, 0.89] (3) | 0.90 | 0.88 [0.85, 0.90] (3) | 1.19 | – | 1.24 | 1.09 | +0.21 | yes, RMA better |
| newton_0.3 | foot slip [m/m] | 1.00 [0.93, 1.10] (3) | 1.03 | 1.15 [0.97, 1.40] (3) | 1.74 | – | 1.58 | 3.03 | +2.02 | yes, RMA better |
| paths_snow | falls [%] | 12.5 [11.2, 13.8] (3) | 8.8 | 12.5 [8.8, 16.2] (3) | 0.0 | 0.0 | 2.5 | 6.2 [5.0, 7.5] (2) | -6.2 | yes, specialist better |
| paths_snow | paths finished [%] | 80.4 [77.5, 83.8] (3) | 88.8 | 43.8 [33.8, 51.2] (3) | 75.0 | 98.8 | 83.8 | 85.0 [83.8, 86.2] (2) | +4.6 | no |
| paths_snow | speed error [m/s] | 0.231 [0.221, 0.242] (3) | 0.198 | 0.331 [0.308, 0.375] (3) | 0.277 | 0.231 | 0.276 | 0.160 [0.156, 0.163] (2) | -0.071 | yes, specialist better |
| paths_snow | cost of transport | 1.55 [1.52, 1.59] (3) | 1.42 | 2.44 [2.13, 2.98] (3) | 2.62 | 2.22 | 2.45 | 1.13 [1.11, 1.15] (2) | -0.42 | yes, specialist better |
| tracking_snow | falls [%] | 2.4 [1.0, 3.1] (3) | 0.0 | 5.6 [4.2, 7.3] (3) | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] (2) | -2.4 | yes, specialist better |
| tracking_snow | steady speed error [% of command] | 18.6 [15.4, 20.3] (3) | 12.8 | 29.8 [27.7, 31.3] (3) | 32.4 | 20.0 | 29.2 | 6.0 [5.8, 6.2] (2) | -12.6 | yes, specialist better |
| tracking_snow | cost of transport | 1.40 [1.37, 1.46] (3) | 1.31 | 1.70 [1.63, 1.83] (3) | 2.40 | 2.11 | 2.27 | 1.00 [0.98, 1.01] (2) | -0.41 | yes, specialist better |
| tracking_snow | foot slip [m/m] | 0.76 [0.73, 0.81] (3) | 0.73 | 1.03 [0.95, 1.15] (3) | 1.52 | 1.21 | 1.37 | 0.64 [0.63, 0.65] (2) | -0.12 | yes, specialist better |
| arena_snow | falls [%] | 9.4 [6.2, 11.7] (3) | 10.2 | 12.0 [10.2, 14.8] (3) | 0.0 | 0.0 | 0.0 | 5.1 [3.9, 6.2] (2) | -4.3 | no |
| arena_snow | distance walked [m per episode] | 5.52 [4.55, 6.09] (3) | 5.90 | 4.71 [4.47, 4.98] (3) | 3.68 | 4.94 | 4.33 | 7.30 [7.27, 7.33] (2) | +1.78 | yes, specialist better |
| arena_snow | cost of transport | 1.91 [1.72, 2.02] (3) | 1.73 | 2.21 [2.11, 2.31] (3) | 3.64 | 3.11 | 3.29 | 1.30 [1.29, 1.31] (2) | -0.61 | yes, specialist better |
| paths_mud | falls [%] | 8.8 [6.2, 11.2] (3) | 8.8 | 10.8 [7.5, 16.2] (3) | 2.5 | 0.0 | 1.2 | 5.0 [3.8, 6.2] (2) | -3.8 | no |
| paths_mud | paths finished [%] | 74.6 [72.5, 78.8] (3) | 83.8 | 34.6 [28.7, 38.8] (3) | 53.8 | 75.0 | 50.0 | 90.0 [88.8, 91.2] (2) | +15.4 | yes, specialist better |
| paths_mud | speed error [m/s] | 0.300 [0.250, 0.336] (3) | 0.254 | 0.403 [0.360, 0.426] (3) | 0.358 | 0.318 | 0.330 | 0.151 [0.144, 0.158] (2) | -0.149 | yes, specialist better |
| paths_mud | cost of transport | 2.11 [1.85, 2.24] (3) | 1.82 | 3.19 [2.73, 3.78] (3) | 3.15 | 2.93 | 3.36 | 1.25 [1.25, 1.26] (2) | -0.86 | yes, specialist better |
| tracking_mud | falls [%] | 1.7 [1.0, 2.1] (3) | 2.1 | 1.4 [1.0, 2.1] (3) | 0.0 | 0.0 | 2.1 | 0.0 [0.0, 0.0] (2) | -1.7 | yes, specialist better |
| tracking_mud | steady speed error [% of command] | 33.5 [30.6, 38.2] (3) | 27.2 | 44.0 [39.7, 49.3] (3) | 58.3 | 44.8 | 50.4 | 7.3 [6.9, 7.7] (2) | -26.2 | yes, specialist better |
| tracking_mud | cost of transport | 1.83 [1.69, 1.96] (3) | 1.65 | 2.21 [2.06, 2.51] (3) | 3.43 | 3.13 | 3.15 | 1.15 [1.12, 1.17] (2) | -0.68 | yes, specialist better |
| tracking_mud | foot slip [m/m] | 0.76 [0.68, 0.84] (3) | 0.68 | 0.99 [0.92, 1.12] (3) | 1.51 | 1.34 | 1.37 | 0.48 [0.46, 0.49] (2) | -0.28 | yes, specialist better |
| arena_mud | falls [%] | 7.8 [4.7, 13.3] (3) | 7.8 | 9.6 [3.9, 14.1] (3) | 0.0 | 0.0 | 0.0 | 3.5 [0.8, 6.2] (2) | -4.3 | no |
| arena_mud | distance walked [m per episode] | 4.43 [3.51, 4.94] (3) | 4.55 | 3.44 [3.44, 3.45] (3) | 2.23 | 3.25 | 2.56 | 7.16 [7.10, 7.22] (2) | +2.74 | yes, specialist better |
| arena_mud | cost of transport | 2.54 [2.36, 2.76] (3) | 2.29 | 3.01 [2.97, 3.09] (3) | 5.45 | 4.41 | 4.64 | 1.44 [1.43, 1.46] (2) | -1.10 | yes, specialist better |
| paths_ice | falls [%] | 36.7 [22.5, 45.0] (3) | 25.0 | 13.3 [3.8, 18.8] (3) | 20.0 | – | 13.8 | 10.0 | -26.7 | yes, specialist better |
| paths_ice | paths finished [%] | 57.5 [51.2, 68.8] (3) | 42.5 | 80.4 [72.5, 95.0] (3) | 53.8 | – | 62.5 | 33.8 | -23.8 | yes, RMA better |
| paths_ice | speed error [m/s] | 0.361 [0.313, 0.434] (3) | 0.433 | 0.302 [0.277, 0.317] (3) | 0.419 | – | 0.301 | 0.384 | +0.023 | no |
| paths_ice | cost of transport | 1.69 [1.63, 1.73] (3) | 2.58 | 1.77 [1.59, 1.96] (3) | 3.21 | – | 2.89 | 2.38 | +0.69 | yes, RMA better |
| tracking_ice | falls [%] | 6.2 [2.1, 9.4] (3) | 6.2 | 2.1 [0.0, 6.2] (3) | 1.0 | – | 5.2 | 0.0 | -6.2 | no |
| tracking_ice | steady speed error [% of command] | 39.0 [37.8, 40.7] (3) | 44.5 | 38.2 [33.8, 42.6] (3) | 45.2 | – | 45.0 | 48.7 | +9.7 | yes, RMA better |
| tracking_ice | cost of transport | 1.89 [1.85, 1.92] (3) | 2.07 | 1.83 [1.66, 2.12] (3) | 2.96 | – | 2.77 | 2.46 | +0.57 | yes, RMA better |
| tracking_ice | foot slip [m/m] | 5.56 [5.43, 5.77] (3) | 5.85 | 6.17 [5.38, 6.96] (3) | 8.13 | – | 8.40 | 9.69 | +4.13 | yes, RMA better |
| arena_ice | falls [%] | 44.3 [31.2, 55.5] (3) | 38.3 | 19.0 [18.0, 20.3] (3) | 12.5 | – | 27.3 | 10.9 | -33.3 | yes, specialist better |
| arena_ice | distance walked [m per episode] | 4.44 [4.25, 4.64] (3) | 4.45 | 5.96 [5.77, 6.06] (3) | 5.62 | – | 4.82 | 4.36 | -0.09 | no |
| arena_ice | cost of transport | 2.12 [2.08, 2.17] (3) | 2.50 | 2.13 [1.98, 2.26] (3) | 3.21 | – | 3.20 | 2.56 | +0.45 | yes, RMA better |

| Condition | Metric | rma | start_ppo | spec_snow | spec_mud | spec_ice | spec_slab_0.8 | spec_slab_0.3 |
|---|---|---|---|---|---|---|---|---|
| tiles_physx | falls [%] | 0.7 | 0.2 | 9.2 | 12.6 | 1.9 | 54.9 | 14.2 |
| tiles_physx | speed error [m/s] | 0.111 | 0.166 | 0.154 | 0.159 | 0.392 | 0.172 | 0.252 |
| tiles_physx | cost of transport | 0.82 | 1.40 | 0.98 | 0.96 | 4.07 | 0.75 | 1.57 |
| tiles_physx | foot slip [m/m] | 0.90 | 1.27 | 0.74 | 0.73 | 5.96 | 1.26 | 3.64 |
| tiles_newton | falls [%] | 0.5 | 0.6 | 8.9 | 11.8 | 2.4 | 53.7 | 12.2 |
| tiles_newton | speed error [m/s] | 0.111 | 0.165 | 0.159 | 0.165 | 0.398 | 0.176 | 0.254 |
| tiles_newton | cost of transport | 0.83 | 1.43 | 1.01 | 1.00 | 3.74 | 0.77 | 1.59 |
| tiles_newton | foot slip [m/m] | 0.28 | 0.42 | 0.28 | 0.26 | 1.22 | 0.33 | 0.69 |
| paths_snow | falls [%] | 12.5 | 0.0 | 6.2 | – | – | 1.2 | – |
| paths_snow | paths finished [%] | 80.4 | 75.0 | 85.0 | – | – | 0.0 | – |
| paths_snow | speed error [m/s] | 0.231 | 0.277 | 0.160 | – | – | 0.731 | – |
| paths_snow | cost of transport | 1.55 | 2.62 | 1.13 | – | – | 352.07 | – |
| tracking_snow | falls [%] | 2.4 | 0.0 | 0.0 | – | – | 16.7 | – |
| tracking_snow | steady speed error [% of command] | 18.6 | 32.4 | 6.0 | – | – | 99.5 | – |
| tracking_snow | cost of transport | 1.40 | 2.40 | 1.00 | – | – | 15.06 | – |
| tracking_snow | foot slip [m/m] | 0.76 | 1.52 | 0.64 | – | – | 12.90 | – |
| arena_snow | falls [%] | 9.4 | 0.0 | 5.1 | – | – | 29.7 | – |
| arena_snow | distance walked [m per episode] | 5.52 | 3.68 | 7.30 | – | – | 0.20 | – |
| arena_snow | cost of transport | 1.91 | 3.64 | 1.30 | – | – | 40.64 | – |
| paths_mud | falls [%] | 8.8 | 2.5 | – | 5.0 | – | 0.0 | – |
| paths_mud | paths finished [%] | 74.6 | 53.8 | – | 90.0 | – | 0.0 | – |
| paths_mud | speed error [m/s] | 0.300 | 0.358 | – | 0.151 | – | 0.729 | – |
| paths_mud | cost of transport | 2.11 | 3.15 | – | 1.25 | – | 134.65 | – |
| tracking_mud | falls [%] | 1.7 | 0.0 | – | 0.0 | – | 19.8 | – |
| tracking_mud | steady speed error [% of command] | 33.5 | 58.3 | – | 7.3 | – | 96.9 | – |
| tracking_mud | cost of transport | 1.83 | 3.43 | – | 1.15 | – | 9.47 | – |
| tracking_mud | foot slip [m/m] | 0.76 | 1.51 | – | 0.48 | – | 5.60 | – |
| arena_mud | falls [%] | 7.8 | 0.0 | – | 3.5 | – | 32.8 | – |
| arena_mud | distance walked [m per episode] | 4.43 | 2.23 | – | 7.16 | – | 0.26 | – |
| arena_mud | cost of transport | 2.54 | 5.45 | – | 1.44 | – | 21.88 | – |
| friction_0.8 | falls [%] | 0.0 | 0.0 | – | – | – | 0.0 | 0.0 |
| friction_0.8 | steady speed error [% of command] | 8.0 | 13.6 | – | – | – | 3.6 | 20.9 |
| friction_0.8 | cost of transport | 0.69 | 1.21 | – | – | – | 0.48 | 1.56 |
| friction_0.8 | foot slip [m/m] | 0.24 | 0.34 | – | – | – | 0.39 | 2.10 |
| friction_0.3 | falls [%] | 0.0 | 0.0 | – | – | – | 25.0 | 5.7 |
| friction_0.3 | steady speed error [% of command] | 8.5 | 15.2 | – | – | – | 60.7 | 20.0 |
| friction_0.3 | cost of transport | 0.69 | 1.15 | – | – | – | 2.68 | 1.39 |
| friction_0.3 | foot slip [m/m] | 0.70 | 1.83 | – | – | – | 6.79 | 4.86 |
| friction_0.1 | falls [%] | 6.2 | 1.6 | – | – | 0.0 | 26.6 | 23.4 |
| friction_0.1 | steady speed error [% of command] | 36.2 | 41.3 | – | – | 55.2 | 92.1 | 73.5 |
| friction_0.1 | cost of transport | 1.76 | 2.95 | – | – | 3.18 | 21.69 | 9.92 |
| friction_0.1 | foot slip [m/m] | 5.63 | 8.87 | – | – | 13.16 | 53.83 | 20.63 |
