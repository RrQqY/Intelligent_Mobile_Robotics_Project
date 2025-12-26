"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""

import heapq
import numpy as np


class AStarPlanner:
    """
    2D A* planner on the XY plane (z is assigned after planning).

    Notes:
        In the provided environment, obstacles are vertical cylinders, so collision
        depends mainly on the (x, y) position (for z within the cylinder height).
        Planning in 2D greatly improves efficiency while still producing a valid
        3D waypoint list.
    """
    def __init__(self, env, resolution=0.25, epsilon=0.2):
        self.env = env
        self.resolution = float(resolution)
        self.epsilon = float(epsilon)

        self.max_ix = int(round(self.env.env_width / self.resolution))
        self.max_iy = int(round(self.env.env_length / self.resolution))

        # 8-connectivity in 2D
        self._neighbor_offsets = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                self._neighbor_offsets.append((dx, dy))

        # pre-compute occupancy on z = z_ref (any value within [0, env_height] works for full-height cylinders)
        z_ref = min(max(0.5, 0.5 * self.env.env_height), self.env.env_height)
        self._occ = np.zeros((self.max_ix + 1, self.max_iy + 1), dtype=bool)
        for ix in range(self.max_ix + 1):
            x = ix * self.resolution
            for iy in range(self.max_iy + 1):
                y = iy * self.resolution
                p = (x, y, z_ref)
                self._occ[ix, iy] = (self.env.is_outside(p) or self.env.is_collide(p, epsilon=self.epsilon))

    def point_to_idx(self, p):
        p = np.asarray(p, dtype=float)
        ix = int(np.rint(p[0] / self.resolution))
        iy = int(np.rint(p[1] / self.resolution))
        ix = int(np.clip(ix, 0, self.max_ix))
        iy = int(np.clip(iy, 0, self.max_iy))
        return (ix, iy)

    def idx_to_xy(self, idx):
        ix, iy = idx
        return np.array([ix * self.resolution, iy * self.resolution], dtype=float)

    def is_idx_valid(self, idx):
        ix, iy = idx
        return not self._occ[ix, iy]

    def is_edge_valid_xy(self, p0_xy, p1_xy, z_ref):
        """
        Collision check for an XY segment by sampling points along the segment.

        The sampling step is tied to grid resolution, which makes the check
        both efficient (for adjacent nodes) and reliable (for long shortcuts).
        """
        p0_xy = np.asarray(p0_xy, dtype=float)
        p1_xy = np.asarray(p1_xy, dtype=float)

        dist = float(np.linalg.norm(p1_xy - p0_xy))
        if dist < 1e-12:
            p = (float(p0_xy[0]), float(p0_xy[1]), float(z_ref))
            return (not self.env.is_outside(p)) and (not self.env.is_collide(p, epsilon=self.epsilon))

        step = max(self.resolution * 0.5, 0.05)
        n = int(np.ceil(dist / step))
        for i in range(n + 1):
            a = i / n
            p_xy = (1 - a) * p0_xy + a * p1_xy
            p = (float(p_xy[0]), float(p_xy[1]), float(z_ref))
            if self.env.is_outside(p) or self.env.is_collide(p, epsilon=self.epsilon):
                return False
        return True

    def _find_nearest_free_idx(self, idx, max_radius=8):
        ix0, iy0 = idx
        for r in range(max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    ix = ix0 + dx
                    iy = iy0 + dy
                    if ix < 0 or ix > self.max_ix:
                        continue
                    if iy < 0 or iy > self.max_iy:
                        continue
                    if self.is_idx_valid((ix, iy)):
                        return (ix, iy)
        return None

    def shortcut_smooth_xy(self, xy_path, z_ref):
        xy_path = np.asarray(xy_path, dtype=float)
        if len(xy_path) <= 2:
            return xy_path

        new_path = [xy_path[0]]
        i = 0
        while i < len(xy_path) - 1:
            j = len(xy_path) - 1
            found = False
            while j > i + 1:
                if self.is_edge_valid_xy(xy_path[i], xy_path[j], z_ref=z_ref):
                    new_path.append(xy_path[j])
                    i = j
                    found = True
                    break
                j -= 1
            if not found:
                new_path.append(xy_path[i + 1])
                i = i + 1
        return np.array(new_path, dtype=float)

    def plan(self, start, goal):
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)

        if self.env.is_outside(tuple(start)) or self.env.is_collide(tuple(start), epsilon=self.epsilon):
            raise ValueError("Start point is outside the environment or in collision.")
        if self.env.is_outside(tuple(goal)) or self.env.is_collide(tuple(goal), epsilon=self.epsilon):
            raise ValueError("Goal point is outside the environment or in collision.")

        z_ref = float(min(max(0.5, max(start[2], goal[2])), self.env.env_height))

        start_idx = self._find_nearest_free_idx(self.point_to_idx(start))
        goal_idx = self._find_nearest_free_idx(self.point_to_idx(goal))
        if start_idx is None or goal_idx is None:
            raise RuntimeError("Unable to find a collision-free discrete start/goal node.")

        def heuristic(a, b):
            da = np.array(a, dtype=float)
            db = np.array(b, dtype=float)
            return float(np.linalg.norm(da - db)) * self.resolution

        open_heap = []
        g_score = {start_idx: 0.0}
        heapq.heappush(open_heap, (heuristic(start_idx, goal_idx), start_idx))

        came_from = {}
        closed = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_idx:
                break
            closed.add(current)

            p_current = self.idx_to_xy(current)

            for dx, dy in self._neighbor_offsets:
                nxt = (current[0] + dx, current[1] + dy)
                if nxt[0] < 0 or nxt[0] > self.max_ix:
                    continue
                if nxt[1] < 0 or nxt[1] > self.max_iy:
                    continue
                if not self.is_idx_valid(nxt):
                    continue

                p_nxt = self.idx_to_xy(nxt)

                if not self.is_edge_valid_xy(p_current, p_nxt, z_ref=z_ref):
                    continue

                step_cost = float(np.linalg.norm(p_nxt - p_current))
                tentative_g = g_score[current] + step_cost

                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    f = tentative_g + heuristic(nxt, goal_idx)
                    heapq.heappush(open_heap, (f, nxt))

        if goal_idx != start_idx and goal_idx not in came_from:
            raise RuntimeError("A* failed to find a path. Try smaller resolution or different start/goal.")

        # reconstruct XY path
        idx_path = [goal_idx]
        cur = goal_idx
        while cur != start_idx:
            cur = came_from[cur]
            idx_path.append(cur)
        idx_path.reverse()
        xy_path = np.array([self.idx_to_xy(idx) for idx in idx_path], dtype=float)

        # connect exact start/goal in XY
        xy_path[0] = start[:2]
        xy_path[-1] = goal[:2]

        xy_path = self.shortcut_smooth_xy(xy_path, z_ref=z_ref)

        # assign z along the arc length to form a 3D path
        if len(xy_path) == 1:
            z_path = np.array([start[2]], dtype=float)
        else:
            d = np.linalg.norm(np.diff(xy_path, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(d)])
            if s[-1] < 1e-9:
                z_path = np.linspace(float(start[2]), float(goal[2]), len(xy_path))
            else:
                z_path = float(start[2]) + (float(goal[2]) - float(start[2])) * (s / s[-1])

        path = np.column_stack([xy_path, z_path]).astype(float)

        return path


def plan_path(env, start, goal, resolution=0.25, epsilon=0.2):
    """
    Plan a collision-free path using A*.

    Returns:
        path: N×3 numpy array
    """
    planner = AStarPlanner(env, resolution=resolution, epsilon=epsilon)
    return planner.plan(start, goal)
