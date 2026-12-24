# Reading the paired trace audit

The [results](TRACE_RESULTS.md) summarize the complete HumanoidMaze panel.

Use `python3 -B traces.py --smoke` to test the separate smoke receipt, or `python3 -B traces.py --preview` to validate whatever real shards are already on disk without writing results. `python3 -B traces.py` requires all 345 HumanoidMaze batches under `../../work/gf241224-ab5-{uestc,cccl}/results` and their snapshot digests. It requires NumPy for the paired bootstrap, runs locally and reads existing files only. The main full-matrix integrity audit remains separate. See the [trajectory plan](TRACE_PLAN.md).

## Comparisons

All comparisons take **a = symmetric** and **b = comparator**. Each start contributes once per contrast. A positive difference favors symmetric for progress, but is unfavorable for low head or low vertical alignment. Use the panel counts in `anchors.csv` to distinguish final outcomes from the intermediate measurements in `traces.csv`.

| Comparator | Time zero for the comparison |
|---|---|
| vanilla | First stall request. The native policy continues unassisted. |
| skip50 | Step 50, only for symmetric starts receiving an initial request then. No intervention occurs on skip50 until at least step 100. |
| recheck | First second window that recheck withholds. Both have received the identical interventions up to this time. |
| nearest, no_origin | First differing commanded target, including the case where the first difference occurs on a later request. |
| ttgs | First common request. Commands can vary within the window and the command interface also differs. |

The script verifies common sampled history through time zero, the full pre-trigger check performed by the evaluator, and equality of final hashes where no choice differs. Identical target histories may still arise from different policies. The first **decision** change need not alter the motor action immediately. At +50 the comparison isolates the next window. Later milestones include any further changes induced by the respective programs. A pair with the same choice throughout contributes to the whole-panel arithmetic and has no differing decision to anchor. TTGS and vanilla comparisons include all triggered starts even if early actions agree.

## Outputs

- `anchors.csv` contains pooled, unweighted counts by cohort. The `whole_panel` cohort includes all 6,900 starts. The `paired` cohort includes all with the comparator-specific anchor. Other cohorts overlap. `native_win` and `native_fail` condition on the observed unaided result. `lost`, `kept`, `rescued`, `both_failed_native` further condition on symmetric's outcome. `sym_only`, `alt_only`, `both_succeed` and `both_fail` compare symmetric with the indicated arm. These realized categories describe failure patterns and cannot be used as prospective triggers. Authority always denotes the entire episode.
- `traces.csv` contains pooled paired effects. The horizon must accommodate the requested lag from the shared decision. `short_horizon` counts excluded pairs. `win` counts success up to that lag. `progress` is average reduction in Euclidean distance to the original goal's 0.5-unit radius. `advance` is mean reduction in open cells remaining to the original goal cell. Both assign zero remaining distance once successful. `detour` counts pairs for which the indicated arm advanced by at least a cell while Euclidean progress was nonpositive. All cell metrics apply only to `map_pairs`. `cleared` at +50 counts starts reaching the native task goal, moving at least 1 unit, or improving distance to its center by at least 0.5. These are the motion and progress tests used in the stall check. Small rounding differences can occur near a threshold. The `more` and `less` columns count pairs with larger or smaller values for symmetric. The `diff` column is a paired mean, including the rate difference as a fraction for binary measurements.
- `low`, `lean` and `both` count at least one observed head height under 1, torso zz under 0.5, or both on the same sample, respectively. Samples start *after* the comparison anchor and run through the specified lag or task completion, whichever is earlier. Success can reduce the number of samples at risk. Inspect the `checks` means and the +50 comparison for this issue. These thresholds are descriptive posture cues rather than ground-truth falls. `head`, `zz` and `motion` at the endpoint use only `joint_active` pairs where both programs are still running. Motion measures displacement from the anchor, not accumulated travel.
- `intervals.csv` contains a separate sensitivity analysis weighted to the original equal-cell design. The estimator is the weighted sum of paired differences divided by the weighted number of eligible anchors, among pairs with map support. Thus `eligible_share` describes how much of the original weighted population enters. For each of 10,000 draws, the same sampled reset-index multiplicities apply to every actor and arm sharing the goal ID in reset stream 24122370. There are five such groups of 20 indices. These percentile intervals are conditional on the observed training weights and goals. They are exploratory and unadjusted for examining multiple measures. They cannot imply a causal mechanism from conditioning on final success.
- `trace_audit.json` records verified starts, trace sample count, public environment pins and an aggregate fingerprint of all Humanoid receipt hashes.

## Geometry checks

Public [maze definition](../../../../../../../HRP/ogbench/locomaze/maze.py) and [Humanoid observation definition](../../../../../../../HRP/ogbench/locomaze/humanoid.py) hashes match both archived source snapshots. For 69-dimensional Humanoid observations the sampled channels are XY, head z at index 23, and the vertical torso alignment zz at index 38. The audit checks the native goal's float64 fingerprint per start, the prescribed initial and goal cells, native distance differences against logged progress and XY alignment with logged triggers. All trace values are stored rounded to five decimals.

Only this offline diagnostic uses the public OGBench wall constants. The count of orthogonal free cells to the goal follows the public maze's four-neighbor computation. It is insensitive to motion within one cell, local feasibility, collision clearance and orientation. Any samples in blocked cells are counted in the audit. A measurement with an unsupported endpoint is excluded from the cell metric. No map, trial outcome, intermediate state or trajectory diagnostic was used to build the controller.
