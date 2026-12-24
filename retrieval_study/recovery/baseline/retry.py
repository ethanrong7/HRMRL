"""Avoid repeating nearby replay detours after returning to a local stall."""

import numpy as np
import recovery as v1


class Retry(v1.Controller):
    def __init__(self, index, seeds):
        if index.spec.manipulation or index.spec.task_columns != (0, 1):
            raise ValueError("Retry requires the V1 XY navigation contract")
        super().__init__(index, "ranked", seeds)
        self.interventions = [[] for _ in self.events]

    def goals(self, t, obs, final_goals, active):
        proposed = super().goals(t, obs, final_goals, active)
        if t % v1.CHECK_INTERVAL != 0:
            return proposed

        for row, events in enumerate(self.events):
            if not events or events[-1]["t"] != t:
                continue
            event = events[-1]
            trigger = np.array(np.asarray(obs)[row, :2], dtype=np.float64)
            nearby = [target for origin, target in self.interventions[row]
                      if np.linalg.norm(trigger - origin) <= 1.][-3:]
            if nearby:
                # V1 has already done the replay query and scoring. Recover
                # candidate endpoints in their original order by raw row ID.
                candidate_rows = np.asarray(event["candidate_rows"], dtype=np.int64)
                indices = np.searchsorted(self.index.rows, candidate_rows)
                if (np.any(indices >= len(self.index.rows))
                        or not np.array_equal(self.index.rows[indices], candidate_rows)):
                    raise RuntimeError("V1 candidate rows are missing from the sorted replay index")
                endpoints = np.asarray(self.index.targets[indices], dtype=np.float64)
                distances = np.linalg.norm(endpoints[:, None, :] - np.asarray(nearby)[None, :, :], axis=2)
                eligible = np.all(distances >= 1., axis=1)
                # Relax the oldest local exclusion first when every candidate
                # overlaps a recent detour. Keep the historical memory intact.
                while not eligible.any():
                    distances = distances[:, 1:]
                    eligible = np.all(distances >= 1., axis=1)

                scores = np.asarray(event["candidate_scores"])
                selected = int(np.argmax(np.where(eligible, scores, -np.inf)))
                index = indices[selected]
                train_row = int(self.index.rows[index])
                self.targets[row, :2] = self.index.targets[index]
                proposed[row] = self.targets[row]
                event.update(target=self.targets[row].tolist(), train_row=train_row,
                             endpoint_row=train_row + v1.HORIZON,
                             train_episode=int(self.index.episodes[index]),
                             start_gap=float(event["candidate_gaps"][selected]),
                             score=float(scores[selected]))

            self.interventions[row].append((trigger, np.array(self.targets[row, :2], dtype=np.float64)))
        return proposed
