"""Unit checks for the standalone deployment entry points."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from controller import Recovery

class Deployment(unittest.TestCase):
    def test_direct(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'raw.npz'
            # Episodes contain one eligible segment each. All start locations are distinct.
            starts=np.arange(20)/100
            x=np.array([np.linspace(i,1.+i,51) for i in starts]).ravel()
            xy=np.stack([x,np.zeros_like(x)],axis=1)
            terminals=np.zeros(len(x))
            terminals[50::51]=1
            np.savez(path,observations=xy,terminals=terminals)
            c=Recovery('antmaze-large-navigate-v0',path)
            goal=np.array([[1.5,0.,99.]],dtype=np.float32)
            obs=np.zeros((1,3),dtype=np.float32)
            ranked=c.rank(obs[0,:2],goal[0,:2])
            self.assertEqual(len(ranked),16)
            self.assertEqual(set(v['row'] for v in ranked),set(range(0,16*51,51)))
            self.assertEqual(c.rank([8.,8.],[9.,9.]),[])
            c.reset(1)
            for t in range(151):
                g,exposed,selected=c.commands(obs,goal,[True])
                self.assertEqual(exposed[0],50<=t<150)
                self.assertEqual(selected[0],exposed[0])
                np.testing.assert_array_equal(g[0,:2],ranked[0]['target'] if exposed[0] else goal[0,:2])
                self.assertEqual(g[0,2],99.)
                self.assertEqual(goal[0,0],1.5)

if __name__=='__main__':
    unittest.main()
