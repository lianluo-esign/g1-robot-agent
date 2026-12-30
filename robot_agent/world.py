"""场景：地形、障碍物，以及由此生成的高度图和路径规划。

高度图由仿真几何体直接采样得到，相当于机器人已有一张准确的地图。
"""
from __future__ import annotations

import heapq

import mujoco
import numpy as np

from .enemy import MUZZLE, add_projectiles

BOX, CYL, SPHERE = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE)
GROUP = 2  # 场景几何体所在分组，用于与机器人区分
RED, GREEN, BLUE, YELLOW = (0.9, 0.1, 0.1, 1), (0.1, 0.7, 0.2, 1), (0.1, 0.3, 0.9, 1), (0.95, 0.75, 0.1, 1)
STONE, WALL, WOOD = (0.5, 0.48, 0.45, 1), (0.62, 0.64, 0.68, 1), (0.55, 0.4, 0.25, 1)


class Builder:
    """向 MuJoCo 模型添加场景元素。named 中的物体会告诉大模型。"""

    def __init__(self, spec):
        self.spec, self.named = spec, {}

    def geom(self, type_, pos, size, rgba, name=None, quat=(1, 0, 0, 0)):
        g = self.spec.worldbody.add_geom(type=type_, pos=pos, size=[*size, 0, 0][:3], rgba=rgba, quat=quat, group=GROUP)
        if name:
            g.name = name
            kind = {BOX: "箱体", CYL: "圆柱", SPHERE: "球"}[type_]
            self.named[name] = (kind, np.array(pos, float), float(np.hypot(*size[:2]) if type_ == BOX else size[0]))

    def box(self, x, y, hx, hy, top, rgba=STONE, name=None, yaw=0.0, base=0.0):
        self.geom(BOX, (x, y, (top + base) / 2), (hx, hy, (top - base) / 2), rgba, name,
                  (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)))

    def pillar(self, x, y, r=0.2, h=1.2, rgba=STONE, name=None, base=0.0):
        self.geom(CYL, (x, y, base + h / 2), (r, h / 2), rgba, name)

    def ball(self, x, y, r=0.2, rgba=RED, name=None, base=0.0):
        self.geom(SPHERE, (x, y, base + r), (r,), rgba, name)

    def wall(self, x0, y0, x1, y1, h=1.0):
        self.box((x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2 + 0.06, abs(y1 - y0) / 2 + 0.06, h, WALL)

    def ramp(self, x0, x1, y, hy, z0, z1, rgba=STONE):
        """沿 x 方向从高度 z0 到 z1 的斜坡，下方填实。"""
        n = np.array([-(z1 - z0), x1 - x0]) / np.hypot(x1 - x0, z1 - z0)
        length, a = np.hypot(x1 - x0, z1 - z0), np.arctan2(z1 - z0, x1 - x0)
        c = np.array([(x0 + x1) / 2, (z0 + z1) / 2]) - n * 0.1
        self.geom(BOX, (c[0], y, c[1]), (length / 2, hy, 0.1), rgba, quat=(np.cos(a / 2), 0, -np.sin(a / 2), 0))

    def stairs(self, x0, y, hy, rise, run, count, up=True, rgba=STONE):
        for i in range(count):
            top = rise * (i + 1 if up else count - i)
            self.box(x0 + run * (i + 0.5), y, run / 2, hy, top, rgba)
        return x0 + run * count

    def rough(self, x, y, half, amplitude, seed=0, cell=0.1):
        n = int(2 * half / cell) + 1
        h = np.random.default_rng(seed).random((n, n))
        edge = np.linspace(-1, 1, n)
        fade = np.clip((1 - np.maximum(np.abs(edge)[:, None], np.abs(edge)[None])) * half / 0.4, 0, 1)
        h = h * fade
        name = f"rough{x}_{y}"
        self.spec.add_hfield(name=name, size=[half, half, amplitude, 0.1], nrow=n, ncol=n,
                             userdata=(h / h.max()).ravel().tolist())
        self.spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name, pos=[x, y, 0.001],
                                     rgba=(0.42, 0.36, 0.28, 1), group=GROUP)


def _basic(b):
    b.ball(3, 1.5, name="red_ball")
    b.box(3, -1.5, 0.3, 0.3, 0.6, GREEN, "green_box")
    b.pillar(-2, 2, rgba=BLUE, name="blue_pillar")


def _forest(b):
    r, placed = np.random.default_rng(4), [np.zeros(2), np.array([5.5, 0]), np.array([-5, 4])]
    while len(placed) < 34:
        p = r.uniform(-6, 6, 2)
        if min(np.linalg.norm(p - q) for q in placed) > 1.35:
            placed.append(p)
            if r.random() < 0.6:
                b.pillar(*p, r.uniform(0.12, 0.3), r.uniform(0.6, 1.8), WOOD)
            else:
                b.box(*p, r.uniform(0.15, 0.35), r.uniform(0.15, 0.35), r.uniform(0.2, 0.9), STONE, yaw=r.uniform(0, 3))
    b.ball(5.5, 0, name="red_ball")
    b.pillar(-5, 4, rgba=BLUE, name="blue_pillar")


def _maze(b):
    for w in [(-1, -1, -1, 5), (-1, -1, 5, -1), (5, -1, 5, 5), (-1, 5, 5, 5), (0.6, -1, 0.6, 3.4), (2.2, 0.6, 2.2, 5),
              (3.7, -1, 3.7, 3.3)]:
        b.wall(*w)
    b.ball(4.35, 0.0, 0.18, name="red_ball")


def _slopes(b):
    b.ramp(1, 4, 0, 1.2, 0, 0.6)
    b.box(5, 0, 1, 1.2, 0.6)
    b.ramp(6, 9, 0, 1.2, 0.6, 0)
    b.pillar(5.2, 0.6, 0.15, 0.9, BLUE, "blue_pillar", base=0.6)
    b.ball(10.2, 0, name="red_ball")


def _rough(b):
    b.rough(3.5, 0, 2.5, 0.08)
    b.pillar(3.2, 0.2, 0.25, 1.2, BLUE, "blue_pillar")
    b.box(4.6, -0.9, 0.3, 0.3, 0.7, STONE, yaw=0.5)
    b.ball(7, 0, name="red_ball")


def _stairs(b):
    x = b.stairs(1.2, 0, 1.2, 0.1, 0.32, 5)
    b.box(x + 0.9, 0, 0.9, 1.2, 0.5)
    b.stairs(x + 1.8, 0, 1.2, 0.1, 0.32, 5, up=False)
    b.ball(x + 5.0, 0, name="red_ball")


def _course(b):
    b.box(1.6, 0.3, 0.25, 0.4, 0.5, WOOD)
    b.pillar(2.4, -0.7, 0.2, 1.3, WOOD)
    b.rough(4.6, 0, 1.5, 0.06, seed=2)
    b.pillar(4.6, 0.1, 0.22, 1.2, BLUE, "blue_pillar")
    b.ramp(6.6, 8.8, 0, 1.2, 0, 0.45)
    b.box(9.5, 0, 0.7, 1.2, 0.45)
    b.ramp(10.2, 12.4, 0, 1.2, 0.45, 0)
    b.wall(13.4, -3, 13.4, 0.5)
    b.box(14.8, 1.6, 0.35, 0.35, 0.7, GREEN, "green_box", yaw=0.4)
    b.ball(15.5, -0.8, name="red_ball")


def _arena(b):
    x, y = MUZZLE
    b.pillar(x, y, 0.45, 0.5, (0.2, 0.2, 0.24, 1), "turret")
    b.pillar(x, y, 0.22, 0.75, (0.35, 0.1, 0.1, 1), base=0.5)
    b.geom(SPHERE, (x, y, 1.25), (0.3,), (0.25, 0.25, 0.3, 1))
    b.geom(BOX, (x - 0.35, y, 1.1), (0.25, 0.07, 0.07), RED)
    b.pillar(-3, 3, rgba=BLUE, name="blue_pillar")
    b.box(-3, -3, 0.3, 0.3, 0.7, GREEN, "green_box")
    add_projectiles(b.spec)


SCENES = {
    "basic": ("平地，三个物体", _basic, (-7, 7, -7, 7)),
    "forest": ("密集的柱子和箱子", _forest, (-7, 7, -7, 7)),
    "maze": ("墙壁组成的迷宫，通道宽约 1.5 米", _maze, (-3, 7, -3, 7)),
    "slopes": ("11° 斜坡、平台和下坡", _slopes, (-2, 12, -4, 4)),
    "rough": ("起伏 8 厘米的碎石路，中间有障碍物", _rough, (-2, 9, -5, 5)),
    "stairs": ("5 级 10 厘米台阶，上去再下来", _stairs, (-2, 11, -4, 4)),
    "arena": ("竞技场：东侧有一座会开火的敌方炮塔", _arena, (-7, 9, -7, 7)),
    "course": ("综合赛道：障碍、碎石、斜坡、墙", _course, (-2, 17, -5, 5)),
}


class World:
    """场景的高度图和路径规划。"""
    RES = 0.05

    def __init__(self, name: str, spec):
        self.name = name
        self.description, build, self.bounds = SCENES[name]
        b = Builder(spec)
        build(b)
        self.objects = b.named

    def scan(self, model, data):
        """从上方向下采样整个场景的高度。"""
        x0, x1, y0, y1 = self.bounds
        self.nx, self.ny = int((x1 - x0) / self.RES), int((y1 - y0) / self.RES)
        fields = {g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD}
        rough = np.zeros((self.nx, self.ny), bool)
        groups = np.zeros(6, np.uint8)
        groups[GROUP] = 1
        hit, down = np.zeros(1, np.int32), np.array([0.0, 0, -1])
        self.h = np.zeros((self.nx, self.ny))
        for i in range(self.nx):
            for j in range(self.ny):
                p = np.array([x0 + (i + 0.5) * self.RES, y0 + (j + 0.5) * self.RES, 5.0])
                dist = mujoco.mj_ray(model, data, p, down, groups, 1, -1, hit)
                self.h[i, j] = max(0.0, 5.0 - dist) if dist >= 0 else 0.0
                rough[i, j] = hit[0] in fields and self.h[i, j] > 0.004
        self.analyse(rough)

    def height(self, x, y):
        """地面高度，x、y 可为数组。"""
        i = np.clip(((np.asarray(x) - self.bounds[0]) / self.RES).astype(int), 0, self.nx - 1)
        j = np.clip(((np.asarray(y) - self.bounds[2]) / self.RES).astype(int), 0, self.ny - 1)
        return self.h[i, j]

    # ---- 路径规划 ----
    STEP_LIMIT = 0.045        # 可跨越的台阶高度（实测 5 厘米以上容易绊倒）
    ROUGH_LIMIT = 0.12        # 碎石地面允许的局部起伏
    BODY, COMFORT = 0.36, 0.7  # 机器人半径；希望与障碍物保持的距离

    def analyse(self, rough_mask):
        """由高度图计算每格到最近不可通行边缘的距离。"""
        self.rough = rough_mask
        limit = np.where(rough_mask, self.ROUGH_LIMIT, self.STEP_LIMIT)
        blocked = np.zeros_like(rough_mask)
        for axis in (0, 1):
            jump = np.abs(np.diff(self.h, axis=axis))
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            hit = jump > np.maximum(limit[tuple(a)], limit[tuple(b)])
            blocked[tuple(a)] |= hit
            blocked[tuple(b)] |= hit
        n = int(self.COMFORT / self.RES) + 1
        self.dist = np.full(self.h.shape, self.COMFORT)
        padded = np.pad(blocked, n)
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                d = np.hypot(i, j) * self.RES
                if d < self.COMFORT:
                    near = padded[n + i:n + i + self.nx, n + j:n + j + self.ny]
                    self.dist[near & (self.dist > d)] = d

    def cell(self, p):
        return (int(np.clip((p[0] - self.bounds[0]) / self.RES, 0, self.nx - 1)),
                int(np.clip((p[1] - self.bounds[2]) / self.RES, 0, self.ny - 1)))

    def point(self, c):
        return np.array([self.bounds[0] + (c[0] + 0.5) * self.RES, self.bounds[2] + (c[1] + 0.5) * self.RES])

    def plan(self, start, goal, margin=0.0):
        """A* 寻路。返回 (密集路径点, 实际终点与目标的距离)；无路可走时返回 (None, inf)。

        目标不可站立时，改到能到达的最近位置。margin 为额外避让距离。
        """
        need = self.BODY + margin
        src = self.cell(start)
        # 起点可能紧挨障碍物：附近允许更小的间隙，好让机器人走出来
        ii, jj = np.indices(self.h.shape)
        near_start = np.hypot(ii - src[0], jj - src[1]) * self.RES < 0.7
        free = (self.dist >= need) | (near_start & (self.dist >= min(need, self.dist[src])) & (self.dist > 0.1))
        free[src] = True
        cost = 1 + 4 * np.maximum(0, self.COMFORT - self.dist) / self.COMFORT + 0.5 * self.rough
        goal = np.asarray(goal, float)
        g, came, done = {src: 0.0}, {}, set()

        def h(c):
            return np.hypot(*(self.point(c) - goal)) / self.RES
        heap, best = [(h(src), src)], (h(src), src)
        while heap:
            _, c = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            left = h(c)
            if left < best[0]:
                best = (left, c)
            if left < 0.8:
                break
            for di, dj, w in ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
                              (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
                nb = (c[0] + di, c[1] + dj)
                if not (0 <= nb[0] < self.nx and 0 <= nb[1] < self.ny) or not free[nb] or nb in done:
                    continue
                new = g[c] + w * cost[nb]
                if new < g.get(nb, np.inf):
                    g[nb], came[nb] = new, c
                    heapq.heappush(heap, (new + h(nb), nb))
        c, cells = best[1], [best[1]]
        while c in came:
            c = came[c]
            cells.append(c)
        pts = [np.asarray(start, float)] + [self.point(c) for c in cells[::-1][1:]]
        short = float(np.linalg.norm(pts[-1] - goal))
        if short < self.RES:
            pts[-1] = goal
            short = 0.0
        return self._smooth(pts), short

    def _clear(self, a, b, need):
        n = max(2, int(np.linalg.norm(b - a) / 0.03))
        line = a + (b - a) * np.linspace(0, 1, n)[:, None]
        i = np.clip(((line - [self.bounds[0], self.bounds[2]]) / self.RES).astype(int), 0, [self.nx - 1, self.ny - 1])
        return self.dist[i[:, 0], i[:, 1]].min() >= need

    def _smooth(self, pts):
        """拉直路径，再按 5 厘米间隔加密。"""
        d = np.array([self.dist[self.cell(p)] for p in pts])
        keep, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = min(len(pts) - 1, i + 80)
            while j > i + 1 and not self._clear(pts[i], pts[j], min(0.55, d[i:j + 1].min())):
                j -= 1
            keep.append(pts[j])
            i = j
        out = [keep[0]]
        for a, b in zip(keep, keep[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.05)))
            out += [a + (b - a) * k / n for k in range(1, n + 1)]
        return np.array(out)

    def demanding(self, path) -> bool:
        """路线上是否有明显的坡或碎石（需要更稳健的步态）。"""
        z = self.height(path[:, 0], path[:, 1])
        i = np.array([self.cell(p) for p in path])
        slope = np.abs(z[8:] - z[:-8]) / 0.4 if len(z) > 8 else np.zeros(1)
        return bool(self.rough[i[:, 0], i[:, 1]].any() or slope.max() > np.tan(np.radians(4)))


class Follower:
    """沿路径前进：始终朝向前方一段距离处的点。"""

    def __init__(self, path, lookahead=0.5):
        self.path, self.i, self.ahead = path, 0, int(lookahead / 0.05)

    def next(self, reach) -> np.ndarray:
        """前方 reach 米的路径点。"""
        return self.path[self.i:self.i + int(reach / 0.05)]

    def tight(self, world, reach) -> bool:
        """前方 reach 米内是否有狭窄处或急弯。"""
        seg = self.next(reach)
        if len(seg) < 12:
            return False
        d = np.diff(seg[::5], axis=0)
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        return bool(np.ptp(a) > 0.6 or min(world.dist[world.cell(p)] for p in seg[::3]) < 0.6)

    def update(self, pos) -> tuple[np.ndarray, float]:
        """返回（前视点, 剩余路程）。"""
        window = self.path[self.i:self.i + 40]
        self.i += int(np.argmin(np.linalg.norm(window - pos, axis=1)))
        target = self.path[min(self.i + self.ahead, len(self.path) - 1)]
        return target, max(float(np.linalg.norm(self.path[-1] - pos)), (len(self.path) - 1 - self.i) * 0.05)
