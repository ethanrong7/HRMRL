"""Local tests for landmark arithmetic. No simulated outcomes enter the study."""
from unittest import TestCase, main
from traces import anchor, cell, compare, maps


class Traces(TestCase):
    def test_success_before_sample_is_absorbing(self):
        start=[0.,0.,1.7,1.]
        end=[4.,0.,.7,.2]
        a=dict(native_xy=[8.,0.],steps=49,success=True,trace50=[start])
        b=dict(native_xy=[8.,0.],steps=51,success=False,trace50=[start,end])
        z=compare(a,b,0,50,{cell(start):2,cell(end):1})
        self.assertEqual(z["a_win"],1)
        self.assertEqual(z["a_progress"],7.5)
        self.assertEqual(z["a_advance"],2)
        self.assertEqual(z["a_checks"],0)
        self.assertEqual(z["b_progress"],4.)
        self.assertEqual(z["b_advance"],1)
        self.assertEqual(z["head_n"],0)
        self.assertEqual(z["b_both"],1)
        self.assertEqual(z["both_less"],1)
        self.assertEqual(z["a_cleared"],1)

    def test_early_pair_tie_and_recheck(self):
        e=dict(stage=1,t=50,origin_xy=[0.,0.],target_xy=[3.,2.])
        f=dict(stage=2,t=100,origin_xy=[1.,2.],target_xy=[4.,0.],previous_motion=1.2,goal_progress=-.4)
        a=dict(first_intervention=50,events=[e,f])
        b=dict(first_intervention=50,events=[e])
        self.assertEqual(anchor(a,b,"recheck"),(100,"first_pair"))
        self.assertEqual(anchor(a,a,"nearest"),(None,"unchanged"))
        b["events"].append(dict(f,target_xy=[3.,1.]))
        self.assertEqual(anchor(a,b,"no_origin"),(100,"later"))
        self.assertEqual(anchor(a,b,"skip50"),(50,"initial"))

    def test_public_layout(self):
        for size in ["medium","large","giant"]:
            for task in range(1,6):
                a,b,hops=maps(size,task)
                self.assertEqual(hops[b],0)
                self.assertGreater(hops[a],0)
        self.assertEqual(maps("medium",3)[2][(5,3)],6)
        self.assertEqual(maps("giant",1)[2][(1,1)],30)
        self.assertEqual(cell([.2,-.2]),(1,1))


if __name__=="__main__":
    main()
