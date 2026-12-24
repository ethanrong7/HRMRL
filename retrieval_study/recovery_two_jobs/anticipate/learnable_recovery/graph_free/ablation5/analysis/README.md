# Audit and report the recovery ablations

The analysis works from locally collected CPU transcripts. It does not train a model, run the simulator, or connect to either cluster. [Locked protocol](../PROTOCOL.md) · [Historical weighting](../../report/summarize.py)

From `graph_free`, use the project Python 3.12 environment with NumPy. The historical bootstrap requires Python 3.10 or newer. Keep bytecode generation off.

```sh
python -B ablation5/analysis/test_analysis.py
python -B ablation5/analysis/analyze.py --historical-self-test
python -B ablation5/analysis/analyze.py
```

The first command tests the report and rejects altered pairing, timing and routing data using the separate smoke run. Temporary files disappear after testing. The second command checks the archived four-arm transcripts against the historical counts, exact weighted means and intervals, without writing results. The last command reads `work/gf241224-ab5-uestc` and `work/gf241224-ab5-cccl`, joined to the old `gf241224-a` stages using [historical hashes](../../matrix_a/profile.csv). Run the stages' original validation scripts when collecting. For a relocated pair of new stages, pass `--stage` once per site. Keep the historical stage locations unchanged. To inspect unfinished jobs, pass `--partial --output ablation5/analysis/partial`. Incomplete runs receive a warning and cannot overwrite the regular output.

## Checks

- [receipts.py](receipts.py) verifies manifests and identical staged Python code across sites, complete slot enrollment, reference checkpoint and trajectory digests, CPU execution, native deadlines, roster identities, controller seeds, prefix checks and summary counts. Vanilla, Full New and Graph-free must match the original final observation hashes and outcomes. Every graph-free grant must also match its original time, target, stage and duration. Endpoints and trigger histories may differ after a changed decision.
- Withholding the first check must leave runs with no step-50 trigger unchanged. The cap must reproduce the original symmetric grants up to the allowance. Measured exposure cannot exceed 40% of the native horizon in capped arms. Random opportunities use the original independently seeded schedule. The first histories must match among arms sharing a trigger. TTGS-L2 must account for both native and graph-goal commands.
- [divergence.py](divergence.py) compares common histories until the first different endpoint or first omitted second window. It stops comparing requests after divergence, since subsequent decisions use different histories. If all requests match, the final state and outcome must match too.
- A complete report requires all 1,020 batches, 204 checkpoints, 68 training runs and 27,150 starts per arm. The three rerun reference arms must reproduce all overlapping archived scope scores, 95% intervals, counts and pooled use.

## Reading the output

- `MATRIX.md` and `matrix.csv` contain all 45 dataset–algorithm combinations. `RESULTS.md` reports the paired comparisons and observed intervention costs. [analyze.py](analyze.py) reuses the original [hierarchical weights and paired resampling](../../report/summarize.py). Confidence intervals condition on the observed trained actors and task goals. They cannot establish generalization across independent actor training seeds.
- `scores.csv` contains equal-cell success by arm, interval limits and pooled paired counts. In each panel, `rescues` count paired native failures changed to successes, and `harms` count the reverse. `touched_success` counts native wins granted assistance whether they were ultimately kept or lost. `rescued_suffix_ge50` requires at least 50 unassisted steps at the end of a rescue. This excludes completion while receiving help. `macro_*` metrics use hierarchical weights. Other resource means and counts pool episodes.
- `contrasts.csv` subtracts the comparator from the named arm. Each difference in success is the difference in rescues minus the difference in harms, with both expressed per 100 starts under the matrix weights. Unadjusted 95% and 99% intervals share the same paired draws. Raw wins split into new rescues and prevented losses. Raw losses split into forgone rescues and extra losses relative to vanilla. Neither raw counts nor their difference divided by the total reproduce equal-cell estimates in general.
- `timing.csv` describes starts grouped by first trigger under Graph-free. `divergence.csv` reports starts grouped by first decision change against Graph-free. Its wins are paired outcome switches in favor of Graph-free or the alternative, respectively. The recheck labels distinguish crossing the motion threshold, progress threshold or both at the first withheld second window. These are descriptive groups. Differences can reflect later decisions.
- `by_seed.csv` gives one row per independent training run. `by_goal.csv` records raw goal-level outcomes and resource use. `profile.csv` stores both receipt hashes per batch, TTGS-L2 graph details, native fallback steps, and execution times. `costs.csv` summarizes elapsed arm times, including simulation and batching. Proposal durations for nearest-start and TTGS are absent where no separate timer exists. TTGS changes targets within a grant, so its fixed-target comparison fields are blank. `summary.json` records denominators, parameters, manifests and missing batches.
