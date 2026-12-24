"""Render tables from audited measurements. Keep descriptive analyses separate."""
from pathlib import Path
import os

FAMILY_NAMES = {'pointmaze':'PointMaze','antmaze':'AntMaze','humanoidmaze':'HumanoidMaze'}


def label(scope):
    if scope == 'all':
        return '**Overall**'
    if scope.startswith('algorithm/'):
        return scope.split('/')[1].upper()
    if scope.startswith('type/'):
        return scope.split('/')[1].capitalize()
    if scope.startswith('family/'):
        return FAMILY_NAMES[scope.split('/')[1]]
    dataset, algorithm = scope.split('/')
    family, size, task, _ = dataset.split('-')
    return f'{FAMILY_NAMES[family]} {size.title()} {task.title()} · {algorithm.upper()}'


def signed(x):
    return f"{x:+.3f}" if 0.0005 <= abs(x) < 0.005 else f"{x:+.2f}"


def interval(row):
    return f"{signed(row['delta_pp'])} [{signed(row['lo95_pp'])}, {signed(row['hi95_pp'])}]"


def format_rows(rows, headers, lines):
    lines += ['','| ' + ' | '.join(headers) + ' |','|---|'+'---:|'*(len(headers)-1)]
    for row in rows:
        assert len(row)==len(headers)
        lines.append('| '+' | '.join(str(k) for k in row)+' |')
    lines.append('')


def report(out,summary,aggregates,cells,scores,deltas,primary,secondary,names,display):
    is_full=summary['full_matrix']
    warning = ([] if is_full else ['**Incomplete run.** Only observed batches contribute. Rates may change until every batch has passed the audit.',''])
    protocol=os.path.relpath(Path(__file__).resolve().parents[1]/'PROTOCOL.md', out)
    cover=(f"{summary['starts_per_arm']:,} paired starts per arm across {summary['n_cells']} cells, "
           f"{summary['fits']} trained actors and {summary['checkpoints']} checkpoints. "
           f"{summary['shards']:,} checkpoint–goal batches. All arms use the same native tasks and deadlines.")
    header = [*warning,cover,'',
              'Success percentages give equal weight to goals within each checkpoint, checkpoints within each training seed, '
              'training seeds within each cell, then cells. The algorithms share the resets within each recorded stream.',
              '',f'[Protocol]({protocol}) · [Matrix CSV](matrix.csv) · [Paired changes](contrasts.csv) · '
              '[Counts and durations](scores.csv) · [Seed means](by_seed.csv) · [Per-goal records](by_goal.csv)','']
    full=['# Recovery success by task and policy','',*header,'[Effect sizes and costs](RESULTS.md)','',
          'The timing comparison uses a common 40% assistance ceiling. Realized use varies with the trajectory. '
          'All other columns use each controller’s full schedule. A bold number marks the largest unrounded success rate '
          'in that row among the displayed columns.']
    def matrix(scopes,arms):
        rows=[]
        for key in scopes:
            values=[scores[key,a]['macro_pct'] for a in arms]
            rows.append([label(key)]+[f'**{v:.2f}**' if v==max(values) else f'{v:.2f}' for v in values])
        format_rows(rows,['Scope']+[names[a] for a in arms],full)
    full.extend(['','## Ranking and planning','',
                 'Goal only removes the stall term from the score. Nearest start takes the future endpoint of the closest eligible trajectory. '
                 'TTGS-L2 uses the same trigger but replans at each grant and can change the whole commanded goal. '
                 'Full New is the archived graph controller with its own extension rule.'])
    matrix(aggregates+cells,('vanilla','margin','symmetric','no_origin','nearest','ttgs'))
    full.extend(['## Intervention timing and handback','',
                 'Compare Periodic and Random time against Capped stall. Compare Skip 50 and Recheck against unrestricted Graph-free. '
                 'Skip 50 omits only the step-50 decision. Recheck can withhold the second grant if motion or progress resumes.'])
    matrix(aggregates+cells,('symmetric','cap_stall','periodic','random_time','skip50','recheck'))
    (out/'MATRIX.md').write_text('\n'.join(full).rstrip()+'\n')

    page=['# Five recovery ablations on frozen navigation policies','',*header,
          '[Full task matrix](MATRIX.md) · [Resource costs](costs.csv) · [Onset groups](timing.csv) · [First changes](divergence.csv) · '
          '[Worker receipts](profile.csv) · [Coverage](summary.json)','',
          '## Paired comparisons','',
          'Each difference subtracts the right controller from the left. A positive difference favors the left. '
          'A recovered failure contributes to the rescue term. Losing a vanilla success contributes to the harm term. '
          'The success difference equals the rescue difference minus the harm difference before rounding. '
          'All three differences use the same matrix weights and percentage-point scale.']
    totals={(r['arm'],r['comparator']):r for r in summary['cell_comparisons']}
    rows=[]
    for a,b in primary+secondary:
        r=deltas['all',a,b]
        counts=totals[a,b]
        rows.append([names[a]+' − '+names[b],interval(r), signed(r['rescue_diff_pp']),signed(r['harm_diff_pp']),
                     f"{r['macro_authority_diff']:+.1f}",f"{counts['wins']}/{counts['ties']}/{counts['losses']}"])
    format_rows(rows,['Comparison','Δ pp [95%]','Δ rescues','Δ harms','Δ assisted steps','Cells +/=/−'],page)
    page += ['Rows 1–5 are the requested comparisons. The final three examine the effect of limiting total assistance, '
             'skipping the first opportunity or withholding second windows after movement or progress. The two latter schedules were motivated by earlier outcomes on these starts. '
             'Effects compare entire programs. They do not assign credit to an individual request.','',
             f"Intervals are paired percentile ranges from {summary['bootstrap_draws']:,} resamples of reset indices within goal and stream, "
             'shared across arms, checkpoints, seeds and cells using those resets. They condition on the evaluated training weights, goals and schedules. '
             'The intervals are descriptive and unadjusted for multiple comparisons.','',
             '## Where effects differ','',
             'The subgroup tables use the same direction for each comparison. Values are percentage points with paired 95% intervals.']
    for title,pairs in [('Ranking and planning',[primary[i] for i in [0,3,4]]),
                        ('Timing at matched ceilings',[primary[1],primary[2],secondary[0]]),
                        ('Additional diagnostics',secondary[1:])]:
        page += ['',f'### {title}']
        rows=[[label(family)]+[interval(deltas[family,a,b]) for a,b in pairs] for family in aggregates]
        format_rows(rows,['Scope']+[names[a]+' − '+names[b] for a,b in pairs],page)
    page += ['## Recovery, harm and exposure','',
             'Counts and exposure pool starts, so cells with more seeds or larger batches contribute more than they do to the success column. '
             'A long finish is a rescued failure followed by at least 50 consecutive unaided final steps. '
             'Assisted steps include fallback grants. Goal changes count steps on which the goal actually differed from the original.']
    for key in ['all']+[name for name in aggregates if name.startswith('family/')]:
        v=scores[key,'vanilla']
        page += ['',f"### {label(key).replace('**','')}",'',
                 f"Vanilla succeeded on {v['successes']:,} starts and failed on {v['pairs']-v['successes']:,}."]
        rows=[]
        for arm in display:
            if arm not in summary['arms']:
                continue
            r=scores[key,arm]
            rows.append([names[arm],f"{r['macro_pct']:.2f}",f"{r['rescues']:,}",f"{r['harms']:,}",
                         f"{r['touched_success']:,}",f"{r['touched_fail']:,}",f"{r['mean_authority']:.1f}",
                         f"{r['mean_goal_steps']:.1f}",f"{r['rescued_suffix_ge50']:,}"])
        format_rows(rows,['Controller','Success %','Rescued','Lost','Wins touched','Failures touched',
                          'Mean assisted','Mean goal changes','Long finishes'],page)
    page += ['## Evaluation cost','',
             f"Summed elapsed time across workers was {summary['worker_hours']:.2f} hours, "
             f"with maximum process memory of {summary['peak_process_mib']:.0f} MiB. "
             'Worker time includes evaluation, diagnostics and setup. Arm-specific durations include simulation and batching. '
             'These measurements do not estimate isolated online latency. No GPU training was performed.']
    (out/'RESULTS.md').write_text('\n'.join(page).rstrip()+'\n')
