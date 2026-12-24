# Does conditioning on the current location help select a continuation?

Across 2,487 nonempty menus, conditioning on the origin cost two recorded goal hits with discount and 19 without it. The positive interaction of 17 hits (+0.684 percentage points) reflects the smaller loss. These data give no pooled advantage to adding origin conditioning to a discounted goal score. The effects vary across the five archives.

| First goal hits | With discount | Without discount |
| --- | ---: | ---: |
| Origin and goal | 1,539 | 1,512 |
| Goal only | 1,541 | 1,531 |
| Difference | −2 | −19 |

## Reproduction

Use Python 3.11 or newer with NumPy and SciPy. The reference run used Python 3.12.13, NumPy 2.2.6 and SciPy 1.15.3. From this directory, run the following commands with the five original OGBench training archives in a directory named `data`.

```sh
python -B score_factorial.py --data-dir data > reproduced.csv
diff -u score_factorial.csv reproduced.csv
```

The input filenames are the five dataset names in [score_factorial.csv](score_factorial.csv) followed by `.npz`. The archives are external inputs. To use separate directories, pass them in search order after `--data-dir`. The first matching filename must have the expected digest. No simulator, policy checkpoints, validation splits or downloads are required.

[offline_data.py](offline_data.py) pins the SHA-256 digests of the five archives, episode permutations, [selector](../../recovery_two_jobs/anticipate/learnable_recovery/graph_free/selector.py) and [menus](../../recovery_two_jobs/anticipate/learnable_recovery/graph_free/offline/menus.csv). [score_factorial.py](score_factorial.py) verifies the original symmetric and static decisions on every nonempty menu. It also checks query identities, donor membership and all 38,338 recorded candidate appearances against the two first-hit labels recomputed from observations.

## Design

The archived protocol permuted complete episodes per archive using NumPy seed `[1963122414, archive_index]` in the order of the CSV, starting at zero. It assigned 70% to fitting, 10% to queries and 20% to donors. Each query pairs a position with one 150 actions later, at least three coordinate units away. It uses a fixed menu of up to 16 distinct donor episodes starting within 0.75 units of the origin. Candidate starts lie on a five-step grid and have 150 actions available. Each candidate moves more than 0.03 units over the first 50 actions. The script reuses the archived candidate order, including tie order. One of 2,488 queries had an empty menu.

Both symmetric fits use the same logged movements, basis, and ridge of 0.0001. Discount adds the original mass penalty of 0.0025. Static omits that penalty. For each fitted operator the comparison either subtracts the current-location component or scores the goal alone. The goal-only copy changes the scoring flag after fitting. Constructing an `endpoint` model directly would also add a directed term. All four arms rank the observed 50-step endpoints and take the first maximum.

For the chosen endpoint, scan the logged donor trajectory from handoff through the next 100 actions inclusive. Count a hit when it reaches the query goal strictly before returning within 0.75 units of the origin. Goal radii are 1 for Point and 0.5 for Ant. A path reaching neither region scores zero. In the CSV, `immediate` and `later` partition hits at handoff and afterward. `return` counts returns before the goal. `changed` counts choices altered by conditioning within each discount setting. All four arms choose the same donor on 2,018 menus.

The interaction per menu is the hit difference between origin and goal-only scoring with discount minus the corresponding difference without discount. It is nonzero on 117 menus. `interaction_hits` sums those differences. `interaction_pp` divides that sum by all nonempty menus in the row and multiplies by 100. The overall row pools menus with equal weight.

## Limits

This is a retrospective check on developmental menus. The suffix comes from the logging policy. It cannot establish which target a frozen actor could execute, how that actor would recover, or whether the mechanism improves closed-loop success. Donor episodes recur across queries, so the counts do not represent independent trials. Neither PointMaze Stitch archive contains a return-first example among its candidates, limiting what it can reveal about avoiding returns. The full 150-action donor requirement also excludes short continuations.
