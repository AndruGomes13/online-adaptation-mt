
### snow (eval seed 8101)

| metric                      | arm               | start   | 20k   | 60k   | 192k   |
|:----------------------------|:------------------|:--------|:------|:------|:-------|
| steady speed error [%]      | latent_offset     | 10.2    | 14.5  | 14.3  | 14.5   |
| steady speed error [%]      | latent_affine     | 10.2    | 13.5  | 10.9  | 12.6   |
| steady speed error [%]      | action_bias       | 10.2    | 14.6  | 15.7  | 16.3   |
| steady speed error [%]      | adaptation_module | 10.2    | 44.6  | 32.7  | 18.4   |
| steady speed error [%]      | full_actor        | 10.2    | 46.1  | 28.9  | 28.1   |
| steady speed error [%]      | search            | 10.2    | 14.7  | 13.4  | 16.0   |
| cost of transport, tracking | latent_offset     | 1.27    | 1.33  | 1.29  | 1.35   |
| cost of transport, tracking | latent_affine     | 1.27    | 1.32  | 1.31  | 1.32   |
| cost of transport, tracking | action_bias       | 1.27    | 1.31  | 1.32  | 1.43   |
| cost of transport, tracking | adaptation_module | 1.27    | 1.96  | 1.69  | 1.50   |
| cost of transport, tracking | full_actor        | 1.27    | 1.84  | 1.63  | 1.55   |
| cost of transport, tracking | search            | 1.27    | 1.33  | 1.31  | 1.32   |
| cost of transport, paths    | latent_offset     | 1.44    | 1.58  | 1.47  | 1.52   |
| cost of transport, paths    | latent_affine     | 1.44    | 1.54  | 1.40  | 1.46   |
| cost of transport, paths    | action_bias       | 1.44    | 1.45  | 1.43  | 1.44   |
| cost of transport, paths    | adaptation_module | 1.44    | 2.83  | 2.63  | 1.86   |
| cost of transport, paths    | full_actor        | 1.44    | 2.20  | 1.82  | 1.94   |
| cost of transport, paths    | search            | 1.44    | 1.50  | 1.43  | 1.45   |
| paths finished [%]          | latent_offset     | 82.5    | 80.0  | 85.0  | 85.0   |
| paths finished [%]          | latent_affine     | 82.5    | 95.0  | 95.0  | 90.0   |
| paths finished [%]          | action_bias       | 82.5    | 90.0  | 85.0  | 90.0   |
| paths finished [%]          | adaptation_module | 82.5    | 32.5  | 42.5  | 67.5   |
| paths finished [%]          | full_actor        | 82.5    | 65.0  | 75.0  | 65.0   |
| paths finished [%]          | search            | 82.5    | 85.0  | 92.5  | 90.0   |
| falls on paths [%]          | latent_offset     | 12.5    | 12.5  | 5.0   | 12.5   |
| falls on paths [%]          | latent_affine     | 12.5    | 0.0   | 5.0   | 7.5    |
| falls on paths [%]          | action_bias       | 12.5    | 5.0   | 15.0  | 7.5    |
| falls on paths [%]          | adaptation_module | 12.5    | 25.0  | 15.0  | 7.5    |
| falls on paths [%]          | full_actor        | 12.5    | 5.0   | 10.0  | 10.0   |
| falls on paths [%]          | search            | 12.5    | 7.5   | 5.0   | 7.5    |
| rough tiles: falls [%]      | latent_offset     | 0.2     | –     | –     | 1.0    |
| rough tiles: falls [%]      | latent_affine     | 0.2     | –     | –     | 0.9    |
| rough tiles: falls [%]      | action_bias       | 0.2     | –     | –     | 1.2    |
| rough tiles: falls [%]      | adaptation_module | 0.2     | –     | –     | 0.8    |
| rough tiles: falls [%]      | full_actor        | 0.2     | –     | –     | 0.2    |
| rough tiles: falls [%]      | search            | 0.2     | –     | –     | 0.6    |

### mud (eval seed 8201)

| metric                      | arm               | start   | 20k   | 60k   | 192k   |
|:----------------------------|:------------------|:--------|:------|:------|:-------|
| steady speed error [%]      | latent_offset     | 25.3    | 26.1  | 25.1  | 26.8   |
| steady speed error [%]      | latent_affine     | 25.3    | 28.4  | 30.1  | 31.4   |
| steady speed error [%]      | action_bias       | 25.3    | 30.3  | 29.8  | 29.9   |
| steady speed error [%]      | adaptation_module | 25.3    | 31.9  | 31.6  | 38.4   |
| steady speed error [%]      | full_actor        | 25.3    | 50.9  | 43.2  | 41.3   |
| steady speed error [%]      | search            | 25.3    | 26.3  | 27.6  | 25.9   |
| cost of transport, tracking | latent_offset     | 1.61    | 1.70  | 1.69  | 1.64   |
| cost of transport, tracking | latent_affine     | 1.61    | 1.71  | 1.73  | 1.77   |
| cost of transport, tracking | action_bias       | 1.61    | 1.78  | 1.74  | 1.83   |
| cost of transport, tracking | adaptation_module | 1.61    | 1.67  | 1.68  | 1.80   |
| cost of transport, tracking | full_actor        | 1.61    | 2.10  | 2.17  | 2.00   |
| cost of transport, tracking | search            | 1.61    | 1.69  | 1.67  | 1.73   |
| cost of transport, paths    | latent_offset     | 1.79    | 1.74  | 1.75  | 1.85   |
| cost of transport, paths    | latent_affine     | 1.79    | 1.79  | 2.04  | 1.93   |
| cost of transport, paths    | action_bias       | 1.79    | 1.77  | 1.86  | 1.90   |
| cost of transport, paths    | adaptation_module | 1.79    | 2.27  | 1.87  | 2.00   |
| cost of transport, paths    | full_actor        | 1.79    | 2.30  | 2.48  | 2.48   |
| cost of transport, paths    | search            | 1.79    | 1.78  | 1.91  | 1.91   |
| paths finished [%]          | latent_offset     | 90.0    | 90.0  | 85.0  | 80.0   |
| paths finished [%]          | latent_affine     | 90.0    | 82.5  | 62.5  | 80.0   |
| paths finished [%]          | action_bias       | 90.0    | 90.0  | 92.5  | 82.5   |
| paths finished [%]          | adaptation_module | 90.0    | 60.0  | 80.0  | 70.0   |
| paths finished [%]          | full_actor        | 90.0    | 50.0  | 32.5  | 30.0   |
| paths finished [%]          | search            | 90.0    | 80.0  | 80.0  | 72.5   |
| falls on paths [%]          | latent_offset     | 2.5     | 7.5   | 7.5   | 2.5    |
| falls on paths [%]          | latent_affine     | 2.5     | 7.5   | 17.5  | 10.0   |
| falls on paths [%]          | action_bias       | 2.5     | 0.0   | 0.0   | 15.0   |
| falls on paths [%]          | adaptation_module | 2.5     | 7.5   | 7.5   | 10.0   |
| falls on paths [%]          | full_actor        | 2.5     | 15.0  | 32.5  | 37.5   |
| falls on paths [%]          | search            | 2.5     | 15.0  | 5.0   | 10.0   |
| rough tiles: falls [%]      | latent_offset     | 0.2     | –     | –     | 0.2    |
| rough tiles: falls [%]      | latent_affine     | 0.2     | –     | –     | 1.6    |
| rough tiles: falls [%]      | action_bias       | 0.2     | –     | –     | 0.8    |
| rough tiles: falls [%]      | adaptation_module | 0.2     | –     | –     | 2.1    |
| rough tiles: falls [%]      | full_actor        | 0.2     | –     | –     | 2.1    |
| rough tiles: falls [%]      | search            | 0.2     | –     | –     | 1.1    |

### slab (eval seed 8101)

| metric                 | arm               | start   | 20k   | 60k   | 192k   |
|:-----------------------|:------------------|:--------|:------|:------|:-------|
| steady speed error [%] | latent_offset     | 7.3     | 8.0   | 8.8   | 7.1    |
| steady speed error [%] | latent_affine     | 7.3     | 7.3   | 8.9   | 7.4    |
| steady speed error [%] | action_bias       | 7.3     | 6.8   | 7.6   | 9.5    |
| steady speed error [%] | adaptation_module | 7.3     | 14.3  | 11.9  | 8.9    |
| steady speed error [%] | full_actor        | 7.3     | 18.5  | 12.1  | 9.2    |
| steady speed error [%] | search            | 7.3     | 6.9   | 8.2   | 7.4    |
| cost of transport      | latent_offset     | 0.70    | 0.70  | 0.72  | 0.68   |
| cost of transport      | latent_affine     | 0.70    | 0.70  | 0.70  | 0.70   |
| cost of transport      | action_bias       | 0.70    | 0.71  | 0.75  | 0.70   |
| cost of transport      | adaptation_module | 0.70    | 0.84  | 0.81  | 0.79   |
| cost of transport      | full_actor        | 0.70    | 0.76  | 0.70  | 0.71   |
| cost of transport      | search            | 0.70    | 0.70  | 0.67  | 0.69   |
| rough tiles: falls [%] | latent_offset     | 0.2     | –     | –     | 0.2    |
| rough tiles: falls [%] | latent_affine     | 0.2     | –     | –     | 0.4    |
| rough tiles: falls [%] | action_bias       | 0.2     | –     | –     | 4.1    |
| rough tiles: falls [%] | adaptation_module | 0.2     | –     | –     | 1.0    |
| rough tiles: falls [%] | full_actor        | 0.2     | –     | –     | 1.2    |
| rough tiles: falls [%] | search            | 0.2     | –     | –     | 0.2    |

### ice (eval seed 8101)

| metric                 | arm               | start   | 20k   | 60k   | 192k   |
|:-----------------------|:------------------|:--------|:------|:------|:-------|
| falls in the arena [%] | latent_offset     | 34.4    | 40.6  | 57.8  | 62.5   |
| falls in the arena [%] | latent_affine     | 34.4    | 32.8  | 50.0  | 62.5   |
| falls in the arena [%] | action_bias       | 34.4    | 40.6  | 35.9  | 54.7   |
| falls in the arena [%] | adaptation_module | 34.4    | 43.8  | 64.1  | 45.3   |
| falls in the arena [%] | full_actor        | 34.4    | 45.3  | 50.0  | 43.8   |
| falls in the arena [%] | search            | 34.4    | 34.4  | 32.8  | 39.1   |
| paths finished [%]     | latent_offset     | 47.5    | 40.0  | 27.5  | 32.5   |
| paths finished [%]     | latent_affine     | 47.5    | 47.5  | 52.5  | 42.5   |
| paths finished [%]     | action_bias       | 47.5    | 40.0  | 42.5  | 35.0   |
| paths finished [%]     | adaptation_module | 47.5    | 45.0  | 32.5  | 52.5   |
| paths finished [%]     | full_actor        | 47.5    | 40.0  | 22.5  | 30.0   |
| paths finished [%]     | search            | 47.5    | 37.5  | 52.5  | 52.5   |
| steady speed error [%] | latent_offset     | 46.5    | 46.8  | 51.1  | 43.9   |
| steady speed error [%] | latent_affine     | 46.5    | 50.2  | 40.8  | 46.1   |
| steady speed error [%] | action_bias       | 46.5    | 53.9  | 46.7  | 60.7   |
| steady speed error [%] | adaptation_module | 46.5    | 41.3  | 48.9  | 44.0   |
| steady speed error [%] | full_actor        | 46.5    | 50.3  | 51.5  | 48.4   |
| steady speed error [%] | search            | 46.5    | 43.6  | 48.7  | 37.8   |
| rough tiles: falls [%] | latent_offset     | 0.2     | –     | –     | 0.8    |
| rough tiles: falls [%] | latent_affine     | 0.2     | –     | –     | 1.0    |
| rough tiles: falls [%] | action_bias       | 0.2     | –     | –     | 0.6    |
| rough tiles: falls [%] | adaptation_module | 0.2     | –     | –     | 1.1    |
| rough tiles: falls [%] | full_actor        | 0.2     | –     | –     | 1.1    |
| rough tiles: falls [%] | search            | 0.2     | –     | –     | 2.6    |
