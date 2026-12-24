# CPU run record

24 December 2026, China Standard Time. All paths below are relative to graph_free. Scripts operated on new stage directories. They read the older training inputs and leave the original sweep, checkpoints, policies and archives unchanged.

| Purpose | Stage | Scheduler IDs | CPU slots | Enrolled checkpoint–goal batches |
|---|---|---|---:|---:|
| Separate smoke | gf241224-ab5test-uestc | 300273 | 2 | 2 |
| Main roster | gf241224-ab5-uestc | 300275–300287 | 156 | 1,005 |
| CRL Humanoid Medium | gf241224-ab5-cccl | 39218 | 15 | 15 |

The first queue check found another project on five UESTC slots. It was left undisturbed. Both submissions rechecked free CPUs and existing jobs immediately beforehand. UESTC reported 11,443 free CPU slots in the normal queue check. CCCL reported 712 free on cccl3. The Slurm partition name gpu5090 is a site label. No GPU resource was requested, CUDA was hidden, and every native evaluator asserts the JAX CPU backend. The installed CUDA plugin can log an initialization warning on a CPU-only host. It is the verified device and the completed evaluation that decide acceptance.

[Smoke verification](records/ab5test.final) · [UESTC submission](records/gf241224-ab5-uestc.submit1) · [CCCL submission](records/gf241224-ab5-cccl.submit1) · [Protocol](PROTOCOL.md)

## Development and launch

The smoke roster was HIQL seed 3 on Point Giant Navigate and Humanoid Large Navigate, one goal each with two fresh starts from root 1963122491. The regex also requested an absent seed-3 Ant Large Stitch key without its archive suffix. Only two batches enrolled and the smoke check covers these two. No smoke observations enter reported results. An initial collection found only the Point result and correctly failed its completeness check. After the Humanoid result appeared, both passed. The full stages also collect diagnostic recheck traces. No evaluation decisions changed after smoke.

The builder invokes the existing cluster assembler, verifies the pinned sources and creates a manifest of the specialized harness including the protocol. Set `HRMRL_SOURCE` to the archived HRMRL checkout with its original case catalogs, evaluator sources and pinned manifest. The [assembler](../cluster/assemble.py) lists the required paths. The historical reference manifest is preserved for provenance. Only its `maze_goals.csv` entry is needed for this suite. Each stage checks the original data and actor assets. Each job group locks unclaimed work and limits each single-worker subprocess to one CPU. The site-specific submission wrapper took the site, group count, slots per group and first index. The [worker launcher](../cluster/run.sh) and [asset checks](../cluster/prepare.py) document the expected scheduler and filesystem layout. UESTC used 13, 12, 1 and CCCL used 1, 15, 1. The immutable launch manifests and native outputs are in the local work directory. Avoid reusing stage names for new runs.

```sh
python3 -B ablation5/build.py work/gf241224-ab5-r2-uestc uestc
python3 -B ablation5/build.py work/gf241224-ab5-r2-cccl cccl
```

The [published UESTC](records/uestc.snapshot.sha256) and [CCCL](records/cccl.snapshot.sha256) digest lists are exact copies. The accompanying scheduler extracts omit private runtime paths and incidental connection warnings. For verification with only the published tables, use [the offline checks](README.md#verify-the-published-scores).

## Verify after collection

Use the same Python 3.12 environment as the prior study with NumPy and SciPy. The analysis needs the two dated ab5 stages and the two historical gf241224-a stages. The trajectory audit additionally checks geometry against the local pinned simulator source.

```sh
python -B ablation5/test_ab5.py
python -B ablation5/ttgs/test_ttgs5.py
python -B ablation5/analysis/test_analysis.py
python -B ablation5/diagnosis/test_traces.py
python -B work/gf241224-ab5-uestc/validate.py
python -B work/gf241224-ab5-cccl/validate.py
python -B ablation5/analysis/analyze.py
python -B ablation5/diagnosis/archive.py
python -B ablation5/diagnosis/traces.py
python -B ablation5/first_window.py
python -B ablation5/checks.py
python -B ablation5/explore.py
node ablation5/test_explore.js
```

The first-window diagnostic includes shared first requests with more than 50 steps left. Native success within that first window counts as clearing the stall. Otherwise the second request records displacement and Euclidean goal progress over the first window. A movement of at least 1 or progress of at least 0.5 clears the two-part stall criterion. If the second observation is missing, the table reports bounds by counting it first as uncleared and then as cleared. Means of motion and progress include only starts with all four observations, so they may exclude fast finishes. The full paired outcome remains primary.

The [timing groups](timing_groups.csv) compare the first time each controller assists a given start. They describe entire continuations, which can differ even when the initial grant coincides. Group counts pool starts. For the first run we computed the two descriptive tables concurrently with the main report from a temporary profile built from the two published snapshots. We required exact agreement with the audited roster and all 1,020 digests before copying them over. The commands above use the audited profile directly.

The statistical report [documents the independent checks](analysis/README.md). Per-task files with reset identities and observation hashes stay under the project's ignored work directory. The small CSVs preserve manifest and receipt digests for rechecking the analyses. The [independent count check](checks.py) reconstructs exact success from per-goal counts. It also reports seed subsets, as well as extra successes relative to vanilla per 1,000 assisted steps. This last rate divides the weighted difference in success probability by the weighted mean number of assisted steps and multiplies by 1,000. It describes efficiency at the observed level of use. It cannot estimate success after changing the amount of help.
