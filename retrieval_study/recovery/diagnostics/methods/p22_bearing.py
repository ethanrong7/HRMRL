"""Direction ablations on two pinned reference controllers, with no access to task IDs or returns."""
from hashlib import sha256
import numpy as np
from .control import Control, COMMAND_BUDGET
from .maze_control import Controller as Maze

def tape(seed, observation):
    digest = sha256(np.asarray(observation, '<f4').tobytes()).digest()
    rng = np.random.default_rng([seed, int.from_bytes(digest[:8], 'little')])
    angle, rank = rng.random(2)
    return np.array([np.cos(2*np.pi*angle), np.sin(2*np.pi*angle)]), rank

def matched(source, desired, bounded):
    """Nearest feasible planar angle on a constant-radius circle in the action box."""
    r, n = np.linalg.norm(source), np.linalg.norm(desired)
    if n == 0 or r == 0:
        return source.copy()
    y = r * desired / n
    if bounded and np.abs(y).max() > 1.:
        big = int(np.abs(y).argmax())
        y[big] = np.copysign(1., y[big])
        y[1-big] = np.copysign(np.sqrt(max(0., r*r-1.)), y[1-big])
        y = np.clip(y, -1., 1.)
    if not abs(np.linalg.norm(y)-r) < 2e-6:
        raise RuntimeError('Direction control changed the command norm')
    return y

def menu(selector, position):
    ix = selector.sources[selector.menu_tree.query_ball_point(position,.75)]
    order = ix[np.lexsort((ix, np.square(selector.xy[ix]-position).sum(axis=1)))]
    starts = np.unique(selector.episode[order], return_index=True)[1]
    return order[np.sort(starts)[:16]]

class Controller:
    def __init__(self, obs_train, act_train, terminals, seed):
        self.seed = seed
        # This comparison reproduces distinct archived reference interfaces.
        self.play = act_train.shape[1] == 5
        cls = Control if self.play else Maze
        self.base = cls(obs_train, act_train, terminals, seed)
        self.stats = self.base.stats

    def reset(self, initial_obs, goals):
        self.base.reset(initial_obs, goals)
        self.target = np.full_like(goals[:,:2],np.nan)
        self.rng = [tape(self.seed, row) for row in initial_obs]
        self.n = len(goals)

    def propose(self, t, obs, goals, active, native_actions, mode):
        if mode not in ('reference','toward','random','opposite','donor'):
            raise ValueError(mode)
        n = self.n
        xy = slice(19,21) if self.play else slice(0,2)
        if self.play:
            actions = np.full_like(native_actions, np.nan)
            targets = None
            offered = np.zeros(n,bool)
            eligible = np.flatnonzero(active & (self.base.commands < COMMAND_BUDGET))
            examples = {}
            if len(eligible):
                q = self.base.context.query(obs[eligible],goals[eligible],self.base.initial[eligible])
                self.base.queries[eligible] += 1
                for j in np.flatnonzero(q['supported']):
                    i = eligible[j]
                    offered[i] = True
                    self.base.commands[i] += 1
                    actions[i] = q['proposal'][j]
                    examples[i] = q['actions'][j,:,:2]
            fields = dict(offered=offered, commands=self.base.commands.copy())
        else:
            targets, actions, fields = self.base.propose(t,obs,goals,active,native_actions,'first_isotropic')
            offered = fields['offered']
            if not np.array_equal(offered, fields['target_available']):
                raise ValueError('Missing target at archived offer')
        extra = {key:np.zeros((n,2)) for key in
                 ['origin','proposal','to_goal','example','bearing','issued']}
        rank = np.zeros(n,int)
        for i in np.flatnonzero(offered):
            origin = obs[i,xy].astype(float)
            error = goals[i,xy].astype(float) - origin
            bearing, quantile = self.rng[i]
            if self.play:
                proposal = actions[i,:2].astype(float)
                bank = examples[i].astype(float)
            else:
                proposal = targets[i,:2].astype(float) - origin
                sel = self.base.selector
                indices = menu(sel,obs[i,:2])
                if len(indices) != fields['menu_size'][i] or fields['source_row'][i] not in indices:
                    raise ValueError('Reference menu mismatch')
                bank = sel.xy[indices+50] - origin
            rank[i] = int(quantile*len(bank))
            example = bank[rank[i]]
            desired = dict(reference=proposal, toward=error, random=bearing,
                           opposite=-bearing, donor=example)[mode]
            issued = proposal if mode=='reference' else matched(proposal,desired,self.play)
            if self.play:
                actions[i,:2] = issued
            else:
                self.target[i] = targets[i,:2] if mode=='reference' else origin + issued
            for k,v in zip(extra,(origin,proposal,error,example,bearing,issued),strict=True):
                extra[k][i] = v
        if not self.play:
            use = np.isfinite(targets[:,0])
            if not np.isfinite(self.target[use]).all():
                raise ValueError('Maze intervention without anchor')
            targets[use,:2] = self.target[use]
        return targets,actions,dict(**fields,**extra,rank=rank)
