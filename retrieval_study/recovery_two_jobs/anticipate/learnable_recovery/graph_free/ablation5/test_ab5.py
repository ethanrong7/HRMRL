"""Isolate the two scoring expressions and the decision clocks from all simulator results."""
import unittest
from pathlib import Path
import sys
import numpy as np
from types import SimpleNamespace as Box

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import selector
from controller import ScheduledPolicy
import ab5

class Mock:
    def propose(self,*args,**kwargs):
        return np.array([2.,1.]),dict()

class Mechanics(unittest.TestCase):
    def test_goal_only_unmodified_matrix(self):
        rng=np.random.default_rng(123)
        xy=rng.uniform(0,4,size=(450,2))
        ends=(np.arange(len(xy))%50==49)
        fitted=selector.Model(xy,ends,'symmetric')
        sel=Box(prepare=lambda _:fitted,models={},propose=None)
        ab5.configure(sel,1000)
        only=sel.models['no_origin']
        self.assertIs(only.factor,fitted.factor)
        self.assertEqual(fitted.variant,'symmetric')
        queries=rng.uniform(0,4,size=(18,2))
        ids,w=fitted._lookup(queries)
        phi=np.zeros((18,fitted.ncoef))
        for row in range(18):
            np.add.at(phi[row],ids[row],w[row])
        K=phi@fitted.factor.solve(phi.T.copy())
        g=K[:,1]
        s=g-K[:,0]*(K[0,1]/K[0,0])
        self.assertFalse(np.allclose(g/g[1],s/s[1]))
        for model, v in [(only,g),(fitted,s)]:
            np.testing.assert_allclose(model.score(queries[0],queries[1],queries[2:]),v[2:]/v[1],atol=1e-11)

    def events(self,arm,move=False):
        support=Box(spec=Box(stall_motion=1.,stall_progress=.5,goal_margin=.5),has_candidate=lambda p:True)
        p=ScheduledPolicy(support,Mock(),[dict(controller_seed=42)],arm,"repeat",2)
        ab5.change_schedule(p,1000)
        for t in range(1000):
            p.commands(t,np.array([[float(move and t>=100),0.]]),np.array([[10.,0.]]),np.array([True]))
        return [e['t'] for e in p.histories[0]]

    def test_clocks(self):
        self.assertEqual(self.events('periodic'),[100,150,350,400,600,650,850,900])
        self.assertEqual(self.events('cap_stall'),[50,100,200,250,350,400,500,550])
        self.assertEqual(self.events('random_time')[::2],list(ab5.times('random_time',42,1000)))
        self.assertEqual(self.events('skip50')[:3],[100,150,250])
        self.assertEqual(self.events('recheck'),self.events('symmetric'))
        self.assertEqual(self.events('recheck',True),[50]+self.events('symmetric',True)[2:])

if __name__=='__main__':
    unittest.main()
