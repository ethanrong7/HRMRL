"""Account for paired changes from the two clocks by the first divergence in timing."""
from collections import defaultdict
import csv

class Timeline:
    def __init__(self):
        self.data=defaultdict(lambda: defaultdict(float))
    def add(self,doc):
        f=doc['dataset'].split('-')[0]
        for row in doc['rows']:
            v=row['arms']['vanilla']
            a=row['arms']['cap_stall']
            for arm in ['periodic','random_time']:
                b=row['arms'][arm]
                i,j=a['first_intervention'],b['first_intervention']
                if i==j:
                    if i is None:
                        category='neither'
                        assert a['success']==b['success']==v['success']
                    else:
                        category='same_onset'
                        assert a['events'][0]['target_xy']==b['events'][0]['target_xy']
                elif j is None:
                    category='stall_only'
                    assert b['success']==v['success']
                elif i is None:
                    category='clock_only'
                    assert a['success']==v['success']
                elif i<j:
                    category='stall_earlier'
                else:
                    category='clock_earlier'
                key=(f,arm,category)
                x=self.data[key]
                x['n']+=1
                x['native_wins']+=v['success']
                x['stall_wins']+=a['success']
                x['clock_wins']+=b['success']
                x['stall_rescues']+=a['rescue']
                x['clock_rescues']+=b['rescue']
                x['stall_harms']+=a['harm']
                x['clock_harms']+=b['harm']
                x['sum_stall']+=a['recovery_steps']
                x['sum_clock']+=b['recovery_steps']
                x['stall_only_won']+=int(a['success'] and not b['success'])
                x['clock_only_won']+=int(b['success'] and not a['success'])
    def save(self,file):
        rows=[]
        for key,x in sorted(self.data.items()):
            f,arm,category=key
            assert x['stall_wins']-x['clock_wins']==x['stall_only_won']-x['clock_only_won']
            u=x.pop('sum_stall')
            v=x.pop('sum_clock')
            rows.append(dict(family=f,clock=arm,category=category,**{k:int(t) for k,t in x.items()},
                             net_stall_wins=int(x['stall_wins']-x['clock_wins']),
                             mean_steps_stall=round(u/x['n'],2),mean_steps_clock=round(v/x['n'],2)))
        with file.open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
