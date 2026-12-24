# What the recovery score can tell us

## The two boundary conditions

Let X and Y be the bilinear feature matrices of paired positions. The regularized matrix A in the [selector](../../recovery_two_jobs/anticipate/learnable_recovery/graph_free/selector.py) is positive definite because its ridge is strictly positive. Write K(a,b) = φ(a)ᵀ A⁻¹ φ(b). For a supported current position o and linearly independent goal g, the symmetric response is

```text
R(y) = K(y,g) − K(y,o) K(o,g) / K(o,o)
f(y) = R(y) / R(g)
```

This is the unique minimum of wᵀAw subject to φ(o)ᵀw = 0 and φ(g)ᵀw = 1, evaluated as f(y) = φ(y)ᵀw. Stationarity forces Aw into the span of φ(o) and φ(g). The origin constraint fixes the ratio of coefficients, then the goal constraint gives the normalization above. The code skips divisions when the relevant denominator is at most 10⁻¹⁴.

The endpoints enter the fit symmetrically. Reversing any lag pair leaves A unchanged. Time still matters in the forward extraction of candidate targets. The fit encodes connectivity implicitly. It cannot measure a particular actor’s probability of success. For example, placing o and g at a quarter and three quarters along a fully supported grid edge forces the linearly interpolated responses at the endpoints to be −0.5 and 1.5.

## Two checks on simpler explanations

1. [Conditioning and discount](FACTORIAL.md) uses 2,487 menus in five archives. Under the discounted fit, including the origin lost two logged goal hits in aggregate. These are subsequent actions by the donor. The [native rollouts](../../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/) are the relevant comparison for actual policy success.
2. [Episode-start lottery](timing_mixture.py) asks what happens if an agent gets periodic or random guidance on a fraction of complete episodes and otherwise acts without help. Run `python -B timing_mixture.py`. Match expected assisted steps using one probability per comparison across the full panel. The capped stall rule leads those mixtures by 4.48 and 4.75 points. The probabilities were calculated after observing exposure. A controller that shortens individual interventions could behave differently.

A decisive next comparison would retain the same menu, trigger, command duration, ridge and mass penalty while replacing the temporal-pair energy with an isotropic spatial penalty. The earlier visitation control changes both the energy and the mass term. The present results do not isolate how much information the transition pairs contribute.
