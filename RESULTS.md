# Results

Full sweep with `S = 200` uniform or near-identity parameter samples, seed 42, and exact statevector parameter-shift gradients of `θ₀`. Every recorded mean satisfies `abs(mean_grad) < 0.05`. The summed gradient-evaluation time in `elapsed_sec` is 107.4 seconds: 58.9 seconds for qubit scaling, 27.8 seconds for the depth sweep, and 20.8 seconds for mitigation.

## Qubit scaling

Global variance decays as `a * 2^(-b N)` on both depth settings.

| Depth | `a` | `b` | `R²` |
| --- | ---: | ---: | ---: |
| Shallow, `L = 4` | 0.493 | 1.014 | 0.995 |
| Deep, `L = 2N` | 0.412 | 0.985 | 0.998 |

Both exponents lie in `[0.85, 1.15]` and both coefficients of determination exceed 0.97. Shallow local variance stays between 0.143 and 0.184. Deep local variance falls from 0.0700 at `N = 4` to 0.00765 at `N = 12`.

| `N` | Global shallow | Local shallow | Global deep | Local deep |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 2.62e-2 | 1.75e-1 | 2.91e-2 | 7.00e-2 |
| 6 | 8.68e-3 | 1.76e-1 | 6.57e-3 | 4.10e-2 |
| 8 | 1.63e-3 | 1.43e-1 | 1.67e-3 | 2.54e-2 |
| 10 | 5.17e-4 | 1.84e-1 | 4.05e-4 | 1.49e-2 |
| 12 | 9.54e-5 | 1.76e-1 | 1.27e-4 | 7.65e-3 |

## Depth transition at `N = 8`

At `L = 1`, local variance is 0.521 and global variance is 3.65e-3. Local variance then decreases at every deeper setting, reaching 0.0163 at `L = 20`, while global variance remains near 1e-3 to 2e-3.

| `L` | Global | Local |
| ---: | ---: | ---: |
| 1 | 3.65e-3 | 5.21e-1 |
| 2 | 9.63e-4 | 3.37e-1 |
| 4 | 1.63e-3 | 1.43e-1 |
| 8 | 1.79e-3 | 6.99e-2 |
| 12 | 1.92e-3 | 4.61e-2 |
| 16 | 1.67e-3 | 2.54e-2 |
| 20 | 2.01e-3 | 1.63e-2 |

## Initialization mitigation

At `L = 8` on the global observable, uniform variance falls from 2.91e-2 at `N = 4` to 9.09e-5 at `N = 12`. Identity initialization, `Normal(0, 0.05²)`, stays between 1.54e-2 and 1.99e-2. It is 37.9 times the uniform variance at `N = 10` and 194 times the uniform variance at `N = 12`.

| `N` | Uniform | Identity initialization |
| ---: | ---: | ---: |
| 4 | 2.91e-2 | 1.99e-2 |
| 6 | 7.38e-3 | 1.91e-2 |
| 8 | 1.79e-3 | 1.62e-2 |
| 10 | 4.06e-4 | 1.54e-2 |
| 12 | 9.09e-5 | 1.76e-2 |

## Gradient histograms

The raw global gradients at `L = 8` span `[-0.485, 0.540]` for `N = 4`. For `N = 12`, the sample mean is -0.00131, 197 of 200 samples lie within `±0.03`, and the most extreme sample is -0.0370.

## Figures

- `figures/fig1_global_vs_local_scaling.png`
- `figures/fig2_depth_transition.png`
- `figures/fig3_mitigation_comparison.png`
- `figures/fig4_gradient_histograms.png`
