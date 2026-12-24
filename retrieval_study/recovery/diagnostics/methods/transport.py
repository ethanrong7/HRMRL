"""Single interface for carrying action differences relative to a goal-conditioned reference."""
from time import perf_counter

import numpy as np
from .control import Control, COMMAND_BUDGET

STUDY = ('masked', 'residual', 'self', 'magnitude')


def proposal_menu(live, source, raw, native):
    # The axes are reference × batch × neighbors × action dimensions.
    transfer = live + np.median(raw[None] - source, axis=2)
    masked, residual, rest = transfer
    direct = np.median(raw,axis=1)
    ray = direct - native
    norm = np.linalg.norm(ray, axis=1, keepdims=True)
    length = np.linalg.norm(masked-native, axis=1, keepdims=True)
    magnitude = native + np.divide(ray,norm,where=norm>0,out=np.zeros_like(ray))*length
    return np.stack((masked, residual, rest, magnitude), axis=1)


def references(actor, x, y, z, n):
    """The first reference excludes the desired local displacement at source and query.
    Padded slots come from the same request and never take part in selection.
    """
    m = len(x)
    if not (1 <= m <= n and x.shape == y.shape and x.shape[1] == 17):
        raise ValueError('Expected one live and 16 training pairs.')
    shape = (n * 17, x.shape[-1])
    x_pad = np.pad(x, ((0,n-m),(0,0),(0,0)), mode='edge').reshape(shape)
    y_pad = np.pad(y, ((0,n-m),(0,0),(0,0)), mode='edge').reshape(shape)
    masked = y_pad.copy()
    masked[:,z] = x_pad[:,z]
    a = np.stack([actor(x_pad,g).reshape(n,17,-1)[:m] for g in (masked,y_pad,x_pad)])
    if not np.all(np.isfinite(a)):
        raise ValueError('Invalid reference command')
    return a[:,:,0], a[:,:,1:]


class Controller(Control):
    def reset(self, initial_obs, goals):
        super().reset(initial_obs, goals)
        self.extra_calls = self.extra_rows = self.real_rows = 0
        self.extra_seconds = 0.

    def propose(self,t,obs,goals,active,native_actions,mode):
        if mode not in ('m8','context',*STUDY):
            raise ValueError(mode)
        n,actdim = native_actions.shape
        queried = active & (self.commands < COMMAND_BUDGET)
        ix = np.flatnonzero(queried)
        offered = np.zeros(n,dtype=bool)
        distance = np.zeros(n)
        rows = np.full((n,16), -1, dtype=np.int32)
        future = rows.copy()
        actions = np.full_like(native_actions,np.nan)
        raw = np.zeros_like(native_actions)
        clamp = np.zeros(n,dtype=bool)
        if len(ix):
            batch,targets = obs[ix],goals[ix]
            q = (self.bank.query(batch,targets) if mode=='m8' else
                 self.context.query(batch,targets,self.initial[ix]))
            distance[ix] = q['dist'][:,-1]
            self.queries[ix]+=1
            ok = q['supported']
            sel = ix[ok]
            if len(sel):
                rows[sel], future[sel] = q['rows'][ok], q['targets'][ok]
                offered[sel] = True
                self.commands[sel] += 1
                raw[sel] = q['proposal'][ok]
                if mode not in STUDY:
                    actions[sel] = raw[sel]
                else:
                    x = np.concatenate((obs[sel,None,:],self.bank.obs[rows[sel]]),axis=1)
                    y = np.concatenate((goals[sel,None,:],self.bank.obs[future[sel]]),axis=1)
                    start = perf_counter()
                    live, source = references(self.actor, x, y, slice(19,22), n)
                    self.extra_seconds += perf_counter()-start
                    self.extra_calls += 3
                    self.extra_rows += 3*17*n
                    self.real_rows += 3*17*len(sel)
                    # Native reference uses the exact live batch command, avoiding a
                    # platform-dependent last-bit change from donor batch sizing.
                    live[1] = native_actions[sel]
                    menu = proposal_menu(live, source, q['actions'][ok], native_actions[sel])
                    selected = menu[:,STUDY.index(mode)]
                    clamp[sel] = (np.abs(selected)>1).any(axis=1)
                    actions[sel] = np.clip(selected,-1,1)
        return None,actions,dict(offered=offered,queried=queried,neighbors=rows,future=future,
                                 replay_distance=distance,raw=raw,preclip_outside=clamp,
                                 commands=self.commands.copy(),queries=self.queries.copy())
