"""Cross two existing retrieval outputs for diagnosis. No learned change."""
import numpy as np
from .control import Control, COMMAND_BUDGET


class Controller(Control):
    # p04 cost interface. No reference actor is called in this diagnostic.
    extra_calls = extra_rows = real_rows = 0
    extra_seconds = 0.0

    def propose(self, t, obs, goals, active, native_actions, mode):
        if mode not in ('ab','ba'):
            raise ValueError(mode)
        queried = active & (self.commands < COMMAND_BUDGET)
        out = np.full(native_actions.shape, np.nan, dtype=np.float32)
        offered = np.zeros(len(active),dtype=bool)
        meta = dict(offered=offered, queried=queried)
        idx = np.flatnonzero(queried)
        if idx.size:
            live, target = obs[idx], goals[idx]
            q = dict(a=self.bank.query(live,target),
                     b=self.context.query(live,target,self.initial[idx]))
            rule,source = (q[k] for k in mode)
            take = rule['supported']
            used = idx[take]
            offered[used] = True
            out[used] = source['proposal'][take]
            self.commands[used] += 1
            self.queries[idx] += 1
            for k,res in q.items():
                for key in ('supported','proposal','rows'):
                    arr=res[key]
                    meta[k+'_'+key]=np.zeros((len(active),)+arr.shape[1:],dtype=arr.dtype)
                    meta[k+'_'+key][idx]=arr
        return None, out, meta
