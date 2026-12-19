# Isolating HRM placement in HIQL

[GPU results](../../results/hiql/) · [Seed 4 replication](seed4/) · [Earlier measurements](../../results/hiql.md)

The instructions below describe training seed 3. Seed 4 repeats the high and vanilla conditions. Keep the two output directories separate because run paths are keyed by map and actor. The December 19 update restores the trainer used on the cluster, including its optional GPU monitor. Its source fingerprint differs from the December 18 portable release. Use the matching revision to resume an older fit.

We train the same HIQL value learner, latent subgoal representation and actor objectives across three conditions. Each actor's internal H and L states are separate from the policy hierarchy. Both states are local to one decision. H2/L1 performs L, H, L, H with independent MLPs for each level. We reuse each level's weights across cycles and stop the gradient before the last L, H pair. The recurrent core uses a 512-dimensional state. No attention is involved.

| Index within a map | Condition | Planner | Motor | Upstream recipe |
| --- | --- | --- | --- | --- |
| 0 | Vanilla | Feedforward | Feedforward | M9A-C001 |
| 1 | HRM high | H2/L1 | Feedforward | M9B-C006 |
| 2 | HRM low | Feedforward | H2/L1 | M9B-C010 |

| Indices in [sweep.tsv](sweep.tsv) | Navigate v0 | Discount | Subgoal steps | Evaluation horizon |
| --- | --- | ---: | ---: | ---: |
| 0–2 | AntMaze Large | 0.99 | 25 | 1,000 |
| 3–5 | AntMaze Giant | 0.995 | 25 | 1,000 |
| 6–8 | HumanoidMaze Large | 0.995 | 100 | 2,000 |
| 9–11 | PointMaze Giant | 0.995 | 25 | 1,000 |

Each fit uses seed 3, batch 1,024, learning rate 0.0003, both advantage temperatures 3, a 10-dimensional latent subgoal and one million optimizer updates. We save a checkpoint every 100k and evaluate 50 paired starts per official goal on five goals at each checkpoint. Evaluation uses deterministic actions, native success conditions and reset seed base 193007. Report the 800k, 900k and 1M mean as the primary outcome and show 1M separately. The shared training seed tests the implementation on a fresh fit. Independent training seeds remain necessary for a general claim. [Previous measurements](../../results/hiql.md)

## Reproduce a run

Use Linux with Python 3.12 and a CUDA-compatible driver for training. Run from this directory after the simulator setup described in the root README. The [requirements](requirements.txt) pin the principal packages from the training environment. The [upstream fetcher](fetch_upstream.py) downloads only the 45 required files at the pinned public RLC revision and verifies their Git blob identities, together with 11 bundled OGBench files. The bundled dataset loader uses a portable fallback directory. Its release and upstream digests are both recorded in [provenance.json](provenance.json). To use a local checkout instead, add `--checkout YOUR_RLC_CHECKOUT`. Dataset downloads are optional and SHA-256 checked. The trainer reads only the training archive. Evaluation runs the native simulator.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_upstream.py --dataset antmaze-large-navigate-v0
bash run.sh smoke 0 data work
python verify.py work --index 0
```

The CPU smoke test does two full-batch updates, verifies exact checkpoint restoration and exercises short rollouts. For an extended serial comparison, run `bash run.sh serial-smoke 0 data work` followed by `bash run.sh pipeline 0 data work` in the same environment. To train the vanilla arm, select exactly one idle GPU before running the commands below. The evaluator uses CPU and expects a completed fit.

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh train 0 data work
bash run.sh eval 0 data work
python report.py work
```

Run the same commands with indices 1 and 2 for the high and low actors respectively. For the other datasets use their matching indices. Check all 120 evaluations with `python report.py work --require-complete`.
