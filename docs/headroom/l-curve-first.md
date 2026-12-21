
### snow (eval seed 8101)

| metric                      | arm               | start   | 20k   | 60k   | 192k    |
|:----------------------------|:------------------|:--------|:------|:------|:--------|
| steady speed error [%]      | latent_offset     | 10.2    | 20.8  | 22.4  | 64.6    |
| steady speed error [%]      | latent_affine     | 10.2    | 44.7  | 59.2  | 93.6    |
| steady speed error [%]      | action_bias       | 10.2    | 24.0  | 81.5  | 100.2   |
| steady speed error [%]      | adaptation_module | 10.2    | 32.5  | 57.0  | 72.1    |
| steady speed error [%]      | full_actor        | 10.2    | 27.8  | 25.9  | 17.5    |
| steady speed error [%]      | search            | 10.2    | 14.7  | 13.4  | 16.0    |
| cost of transport, tracking | latent_offset     | 1.27    | 1.44  | 1.46  | 2.82    |
| cost of transport, tracking | latent_affine     | 1.27    | 1.63  | 2.03  | 3.01    |
| cost of transport, tracking | action_bias       | 1.27    | 1.42  | 2.67  | 170.45  |
| cost of transport, tracking | adaptation_module | 1.27    | 1.57  | 1.91  | 2.76    |
| cost of transport, tracking | full_actor        | 1.27    | 1.49  | 1.65  | 1.40    |
| cost of transport, tracking | search            | 1.27    | 1.33  | 1.31  | 1.32    |
| cost of transport, paths    | latent_offset     | 1.44    | 1.54  | 1.78  | 4.14    |
| cost of transport, paths    | latent_affine     | 1.44    | 1.95  | 3.06  | 6.17    |
| cost of transport, paths    | action_bias       | 1.44    | 1.74  | 3.32  | 3482.35 |
| cost of transport, paths    | adaptation_module | 1.44    | 2.22  | 2.28  | 3.40    |
| cost of transport, paths    | full_actor        | 1.44    | 1.60  | 1.64  | 1.64    |
| cost of transport, paths    | search            | 1.44    | 1.50  | 1.43  | 1.45    |
| paths finished [%]          | latent_offset     | 82.5    | 87.5  | 50.0  | 35.0    |
| paths finished [%]          | latent_affine     | 82.5    | 42.5  | 10.0  | 0.0     |
| paths finished [%]          | action_bias       | 82.5    | 67.5  | 0.0   | 0.0     |
| paths finished [%]          | adaptation_module | 82.5    | 47.5  | 22.5  | 2.5     |
| paths finished [%]          | full_actor        | 82.5    | 75.0  | 87.5  | 77.5    |
| paths finished [%]          | search            | 82.5    | 85.0  | 92.5  | 90.0    |
| falls on paths [%]          | latent_offset     | 12.5    | 5.0   | 40.0  | 47.5    |
| falls on paths [%]          | latent_affine     | 12.5    | 22.5  | 25.0  | 27.5    |
| falls on paths [%]          | action_bias       | 12.5    | 12.5  | 92.5  | 32.5    |
| falls on paths [%]          | adaptation_module | 12.5    | 12.5  | 52.5  | 82.5    |
| falls on paths [%]          | full_actor        | 12.5    | 17.5  | 10.0  | 5.0     |
| falls on paths [%]          | search            | 12.5    | 7.5   | 5.0   | 7.5     |
| rough tiles: falls [%]      | latent_offset     | 0.2     | –     | –     | 5.0     |
| rough tiles: falls [%]      | latent_affine     | 0.2     | –     | –     | 30.9    |
| rough tiles: falls [%]      | action_bias       | 0.2     | –     | –     | 75.8    |
| rough tiles: falls [%]      | adaptation_module | 0.2     | –     | –     | 14.1    |
| rough tiles: falls [%]      | full_actor        | 0.2     | –     | –     | 0.9     |
| rough tiles: falls [%]      | search            | 0.2     | –     | –     | 0.6     |

### mud (eval seed 8201)

| metric                      | arm    | start   | 20k   | 60k   | 192k   |
|:----------------------------|:-------|:--------|:------|:------|:-------|
| steady speed error [%]      | search | 25.3    | 26.3  | 27.6  | 25.9   |
| cost of transport, tracking | search | 1.61    | 1.69  | 1.67  | 1.73   |
| cost of transport, paths    | search | 1.79    | 1.78  | 1.91  | 1.91   |
| paths finished [%]          | search | 90.0    | 80.0  | 80.0  | 72.5   |
| falls on paths [%]          | search | 2.5     | 15.0  | 5.0   | 10.0   |
| rough tiles: falls [%]      | search | 0.2     | –     | –     | 1.1    |

### slab (eval seed 8101)

| metric                 | arm               | start   | 20k   | 60k   | 192k   |
|:-----------------------|:------------------|:--------|:------|:------|:-------|
| steady speed error [%] | latent_offset     | 7.3     | 8.4   | 13.4  | 9.4    |
| steady speed error [%] | latent_affine     | 7.3     | 12.7  | 12.8  | 11.6   |
| steady speed error [%] | action_bias       | 7.3     | 8.0   | 8.0   | 24.8   |
| steady speed error [%] | adaptation_module | 7.3     | 14.9  | 17.5  | 15.3   |
| steady speed error [%] | full_actor        | 7.3     | 16.1  | 14.7  | 7.1    |
| steady speed error [%] | search            | 7.3     | 6.9   | 8.2   | 7.4    |
| cost of transport      | latent_offset     | 0.70    | 0.69  | 0.80  | 0.72   |
| cost of transport      | latent_affine     | 0.70    | 0.69  | 0.80  | 0.76   |
| cost of transport      | action_bias       | 0.70    | 0.69  | 0.96  | 0.92   |
| cost of transport      | adaptation_module | 0.70    | 0.76  | 0.82  | 0.78   |
| cost of transport      | full_actor        | 0.70    | 0.90  | 0.82  | 0.75   |
| cost of transport      | search            | 0.70    | 0.70  | 0.67  | 0.69   |
| rough tiles: falls [%] | latent_offset     | 0.2     | –     | –     | 2.0    |
| rough tiles: falls [%] | latent_affine     | 0.2     | –     | –     | 9.6    |
| rough tiles: falls [%] | action_bias       | 0.2     | –     | –     | 18.4   |
| rough tiles: falls [%] | adaptation_module | 0.2     | –     | –     | 9.1    |
| rough tiles: falls [%] | full_actor        | 0.2     | –     | –     | 1.4    |
| rough tiles: falls [%] | search            | 0.2     | –     | –     | 0.2    |

### ice (eval seed 8101)

| metric                 | arm               | start   | 20k   | 60k   | 192k   |
|:-----------------------|:------------------|:--------|:------|:------|:-------|
| falls in the arena [%] | search            | 34.4    | 34.4  | 32.8  | 39.1   |
| paths finished [%]     | latent_offset     | 47.5    | 57.5  | 7.5   | 0.0    |
| paths finished [%]     | latent_affine     | 47.5    | 50.0  | 30.0  | 0.0    |
| paths finished [%]     | action_bias       | 47.5    | 27.5  | 5.0   | 0.0    |
| paths finished [%]     | adaptation_module | 47.5    | 20.0  | 10.0  | 22.5   |
| paths finished [%]     | full_actor        | 47.5    | 52.5  | 40.0  | 47.5   |
| paths finished [%]     | search            | 47.5    | 37.5  | 52.5  | 52.5   |
| steady speed error [%] | latent_offset     | 46.5    | 42.4  | 73.1  | 82.8   |
| steady speed error [%] | latent_affine     | 46.5    | 48.8  | 45.3  | 78.1   |
| steady speed error [%] | action_bias       | 46.5    | 55.8  | 71.9  | 97.8   |
| steady speed error [%] | adaptation_module | 46.5    | 56.5  | 58.0  | 48.5   |
| steady speed error [%] | full_actor        | 46.5    | 59.4  | 48.3  | 50.3   |
| steady speed error [%] | search            | 46.5    | 43.6  | 48.7  | 37.8   |
| rough tiles: falls [%] | latent_offset     | 0.2     | –     | –     | 54.5   |
| rough tiles: falls [%] | latent_affine     | 0.2     | –     | –     | 26.9   |
| rough tiles: falls [%] | action_bias       | 0.2     | –     | –     | 64.0   |
| rough tiles: falls [%] | adaptation_module | 0.2     | –     | –     | 21.0   |
| rough tiles: falls [%] | full_actor        | 0.2     | –     | –     | 1.5    |
| rough tiles: falls [%] | search            | 0.2     | –     | –     | 2.6    |
