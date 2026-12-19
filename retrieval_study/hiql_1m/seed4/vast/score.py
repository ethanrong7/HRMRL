"""Evaluate each atomically published checkpoint on CPU, without a training GPU."""
import os, subprocess, sys, time
from driver import BASE, CODE, REF, RECIPE, require, log, read, digest, verify_config, args_for
import report

def wait_for(publication):
    while not publication.is_file():
        time.sleep(5)

def main():
    require(os.environ['JAX_PLATFORMS']=='cpu' and not os.environ['CUDA_VISIBLE_DEVICES'], 'expected CPU')
    for i,(d,a,s) in enumerate(RECIPE):
        out=BASE/'runs'/d/a
        wait_for(out/'run.json')
        verify_config(out,i,False)
        for u in report.UPDATES:
            sidecar=out/'checkpoints'/f'params_{u}.pkl.sha256'
            wait_for(sidecar)
            expected,name=sidecar.read_text().split()
            require(name==f'params_{u}.pkl' and digest(sidecar.parent/name)==expected, 'checkpoint checksum mismatch')
            # The maze constructor retains one XML descriptor per simulator.
            # Bound its lifetime to one 50-environment evaluation, as on Slurm.
            subprocess.run([sys.executable, '-u', 'evaluate.py', *args_for(RECIPE[i],out),
                            '--update', str(u)], cwd=CODE, check=True)
            result=out/f'eval-{u}'
            summary=read(result/'summary.json')
            require(summary['roster_sha256']==REF['formal_rosters'][d], 'mismatched paired starts')
            require(summary['evaluation_seed']==193007 and summary['n']==250 and summary['checkpoint_sha256']==expected,'unpaired output')
            require(summary['arrays_sha256']==digest(result/'arrays.npz'), 'arrays mismatch')
            log('Scored',i+2,d,a,u,summary['success_percent'])
        wait_for(out/'completion.json')
        row=report.read_run(out,d,a)
        require(row.completed and len(row.evaluations)==10 and not row.errors, row.errors)
        log('Validated',i+2,d,a,row.late)
    require(report.report(BASE, False)==0, 'run audit failed')
    (BASE/'evaluation.ok').touch()
    log('All 60 evaluations finished')

if __name__=='__main__':
    main()
