# Study index and negative results

The main question was whether a frozen policy can use offline experience to realign on a difficult start. These experiments reused development starts and frozen checkpoints. Each comparison is interpretable against its own matched controls. The runnable components below preserve proposals and statistics. Replay-dependent handoff audits are summarized here at aggregate level.

| Pilot | Diagnostic and observed result | Included method or table |
|---|---|---|
| p01 | Initial implementation. No completed evaluation reached the study ledger. | Shared proposal logic retained in p02 |
| p02 | Per-component command mixing and an equal-strength scalar each solved 113/250, versus 67/250 Vanilla. The paired difference was 0 points [−4, 4]. Scene lost seven net successes against Vanilla under per-component mixing. | [Legacy controller](methods/legacy.py) · [Summary](results/p02-success.csv) |
| p03 | First-only scalar reached 104/250, repeated scalar 113/250, later-only 115/250 and second-only 112/250. The direction differed across layouts. | [Window selector](methods/p03_timing.py) · [Summary](results/p03-success.csv) |
| p04 | M8 and Context M8 each reached 49/50 on Cube. Scene reached 10/50 with original M8 and 19/50 with context or Vanilla. Mixed residual variants did poorly on Cube. | [M8](methods/control.py) · [Residual controls](methods/transport.py) · [Summary](results/p04-success.csv) |
| p05–p06 | p05 produced no complete scored comparison. p06 crossed admission and command rules on Scene. The four combinations reached 10, 18, 21 and 19 of 50, against 19 Vanilla. | [Crossed controller](methods/p06_crossed.py) |
| p07, p09 | Shared manipulation prefixes tested actor-specific release timing. On Cube common and personalized hindsight each reached 146/150. On Scene the counts were 66/72 and 67/72. | Aggregate description |
| p08 | First-window Visitation versus Vanilla gave 33/17 on Point, 40/41 on Ant and 14/20 on Humanoid, each out of 50. Hindsight recipient-specific release added nine successes over the best common time on 291 crossed outcomes. | [Field and scheduler](methods/maze_control.py) |
| p10 | Neighboring release times shrank the pooled hypothetical timing gain to +0.59 points [−0.43, +1.66]. | [Field and scheduler](methods/maze_control.py) |
| p11 | After 40 Cube actions, holding achieved 47/50 versus 48/50 for each returning actor. Many starts were already solved at release. | Aggregate description |
| p12 | At the 30-step Cube release, correct versus unrelated goals gave 46/45 for HIQL, 40/40 for CRL and 47/44 for SAW. Scene showed larger differences at a 40-step release. | Aggregate description |
| p13 | Only 40 of 2,250 active training comparisons supported both alternatives. Whole-panel extrapolation increased error in all 15 actor–task cells. | [Paired choice method](methods/p13_choice.py) · [Scores](results/p13-scores.csv) |
| p14 | Predicting eight-command effects from adjacent steps added 0.78% on Ant and 0.67% on Scene against the strongest simpler control. The two-percent threshold failed. | [Scores](results/p14-order.csv) |
| p15 | An apparently stalled command had motion-producing counterparts on 25/37 Cube and 19/31 Scene failures. Requiring progress that actually began in the requested direction left 1/37 and 8/31. | Aggregate description |
| p16 | Passive history explained over 97% of held cube velocity variance in both Play archives. Added action interactions gave little or negative improvement. | [Scores](results/p16-observation.csv) |
| p17 | The local matrix action correction failed against the best control on all 15 actor–task cells. | [Offline scorer](methods/p17_feedback.py) · [Scores](results/p17-scores.csv) |
| p18 | Actor-specific goal recommendations beat a swap on 14/15 comparisons. Every cell failed the locked test against the strongest alternative. | [Scores](results/p18-crossover.csv) |
| p19 | Fourteen of 19 native Scene successes temporarily lost an initial match. Seven native failures met all five conditions at different times. | [Scene outcomes](results/p19-scene.csv) |
| p20 | Return-to-goal prediction had small gains on Point and Scene. All layouts missed the locked threshold. | [Scores](results/p20-return.csv) |
| p21 | Forecast-gated detours reached 108/250, Vanilla 110/250 and unconditional edits 118/250. | [Controller](methods/p21_defer.py) · [Summary](results/p21-summary.csv) |
| p22 | Direction-specific advantage cleared the control screen only on Point. Matching horizontal magnitude left the strong Cube result reproducible with simple directions. | [Controller](methods/p22_bearing.py) · [Summary](results/p22-summary.csv) |
| p23 | Adding the unavailable part of the command failed the locked gate on all five panels. | [Controller](methods/p23_envelope.py) · [Summary](results/p23-summary.csv) |
| p24 | Adding the first recorded action worsened later-effect prediction by 0.66% versus context alone across five episode-held-out folds. | Aggregate description |
| p25 | Goal observations with the same task target could still affect behavior. The choice rule lost three net successes over 200 paired starts and passed no panel. | [Controller](methods/p25_equivalence.py) · [Summary](results/p25-summary.csv) |
| p26 | Reranking from actual command–response pairing reached 137/250, versus Direct 138/250. Some native losses left no eligible rerank. | [Controller](methods/p26_response.py) · [Summary](results/p26-summary.csv) |
| p27 | Cube alone passed the locked panel criteria. Late and Pulseback each reached 48/50 and preserved all native successes. On 33 of Late’s 35 Cube rescues the first window remained native. | [Controller](methods/p27_authority.py) · [Summary](results/p27-summary.csv) · [Contrasts](results/p27-contrasts.csv) |
| p28 | Disjoint donor pools both gave 47/50 Cube successes with Aim. Its within-goal repeatability p-value against Blind was .0254, above the locked .01 threshold. No panel passed. | [Controller](methods/p28_repeatability.py) · [Decision](P28_DECISION.md) · [Summary](results/p28-summary.csv) |

Release experiments reuse a previously executed prefix and can test behavior after handoff. Offline predictor experiments compare against recorded movements or actions. Whole-task outcome tables come from fresh rollouts under each arm from shared resets. The designs have different estimands and their counts should stay separate.
