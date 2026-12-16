"""按相同地图和随机流比较空地协同策略。"""
import argparse
import csv
from functools import lru_cache
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from scene import build, LANES, GATE

MODES = ("silent", "hover", "patrol", "straight", "active", "oracle")
DT = .2
TARGETS = np.column_stack((LANES, np.full(3, GATE)))
MODEL = lru_cache(maxsize=3)(build)


def observe(model, data, aerial):
    """只返回传感器可判定的通道，1 通行，-1 封闭。"""
    origin = data.cam("aerial").xpos if aerial else data.body("car").xpos
    radius = origin[2]*np.tan(np.deg2rad(model.cam("aerial").fovy[0]/2))
    result = np.zeros(3, dtype=int)
    for i, target in enumerate(TARGETS):
        delta = target-origin[:2]
        if aerial:
            if np.max(abs(delta)) > radius:
                continue
        elif abs(delta[0]) > .7 or np.linalg.norm(delta) > 2.6:
            continue
        ray = np.r_[delta, -origin[2]]
        hit = np.array([-1], dtype=np.int32)
        mj.mj_ray(model, data, origin, ray/np.linalg.norm(ray),
                  np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, hit)
        if hit[0] >= 0:
            group = model.geom_group[hit[0]]
            if group in (0, 1):
                result[i] = 1 if group == 0 else -1
    return result


def sample(rng, mean, speed, sigma):
    u = rng.normal(mean, sigma, (96, 6, 2))
    return u / np.maximum(1, np.linalg.norm(u, axis=2, keepdims=True)/speed)


def scout(pos, known, rng):
    unknown = TARGETS[known == 0]
    if not len(unknown):
        # 侦察结束后保持路障与各通道入口处于画面内。
        delta = np.array([0., 8.5])-pos
        return delta/max(.55, np.linalg.norm(delta))*min(3.5, 2*np.linalg.norm(delta))
    delta = unknown.mean(axis=0)-pos
    u = sample(rng, delta/max(1, np.linalg.norm(delta))*3.8, 4, 1.45)
    paths = pos + DT*u.cumsum(axis=1)
    distances = abs(paths[:, :, None, :]-unknown).max(axis=3)
    gain = (distances < 5.2).sum(axis=(1, 2))
    cost = distances[:, -1].mean(axis=1) - 2*gain + .04*(u[:, :, 0]**2).sum(axis=1)
    return u[cost.argmin(), 0]


def drive(pos, velocity, target, rng):
    delta = target-pos
    mean = delta/max(.65, np.linalg.norm(delta))*1.9
    u = sample(rng, mean, 1.95, .48)
    paths = pos+DT*u.cumsum(axis=1)
    cost = ((paths-target)**2).sum(axis=(1, 2))
    cost += .24*((u[:, 0]-velocity)**2).sum(axis=1)
    cost += .07*(np.diff(u, axis=1)**2).sum(axis=(1, 2))
    weights = np.exp((cost.min()-cost)/.32)
    return np.average(u[:, 0], axis=0, weights=weights)


class Rover:
    def __init__(self):
        self.lane = 1
        self.phase = "approach"
        self.wrong = 0

    def waypoint(self, pos, belief):
        x, y = pos
        lane = LANES[self.lane]
        if self.phase == "approach" and y >= 3.25:
            self.phase = "choose"
        if self.phase == "return" and y <= 3.8:
            self.phase = "choose"
        if self.phase == "choose":
            score = abs(LANES-x) - 10*belief
            self.lane = int(score.argmin())
            lane = LANES[self.lane]
            if abs(x-lane) < .22:
                self.phase = "cross"
        if self.phase == "cross":
            if belief[self.lane] < 0:
                self.wrong += 1
                self.phase = "return"
            elif y >= 13:
                self.phase = "finish"
        return {"approach": (0, 3.65), "choose": (lane, 3.5),
                "cross": (lane, 13.6), "return": (lane, 3.45),
                "finish": (0, 15)}[self.phase]


def episode(seed, mode, delay=1, record=False, limit=200, spread=4):
    if mode not in MODES or delay < 0 or limit < 1 or not 0 <= spread <= 10:
        raise ValueError("Invalid mode or delay")
    env, air_rng, car_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    truth = int(env.integers(3))
    model = MODEL(truth)
    data = mj.MjData(model)
    data.qpos[3] = env.uniform(-spread, spread)
    launch_x = round(float(data.qpos[3]), 4)
    mj.mj_forward(model, data)
    rover = Rover()
    air = np.zeros(3, int)
    belief = air.copy()
    if mode == "oracle":
        belief[truth] = 1
    queue, frames = {}, []
    info = None
    entered = None
    contact = False
    planning = 0
    success = False
    for k in range(limit):
        pos = data.body("car").xpos[:2].copy()
        sky = data.body("air").xpos[:2].copy()
        seen = observe(model, data, True)
        air[seen != 0] = seen[seen != 0]
        if mode in ("active", "hover", "patrol", "straight") and seen.any():
            queue[k+delay] = seen
        if k in queue:
            msg = queue.pop(k)
            belief[msg != 0] = msg[msg != 0]
        local = observe(model, data, False)
        belief[local != 0] = local[local != 0]
        if info is None and (1 in belief or (belief < 0).sum() == 2):
            info = round(k*DT, 2)
        if entered is None and pos[1] >= 5 and abs(pos[0]-LANES[truth]) < 1.15:
            entered = round(k*DT, 2)
        if record:
            frames.append((data.qpos.copy(), belief.copy(), rover.phase, rover.wrong))
        if np.linalg.norm(pos-[0, 15]) < .38:
            success = True
            break
        if mode == "hover":
            flight = (0, 0)
        elif mode in ("patrol", "straight"):
            speed = 2 if mode == "patrol" else 4
            flight = (0, np.clip((10-sky[1])*2, -speed, speed))
        else:
            flight = scout(sky, air, air_rng)
        start = perf_counter_ns()
        target = rover.waypoint(pos, belief)
        v = drive(pos, data.qvel[:2], target, car_rng)
        planning += perf_counter_ns()-start
        angle = np.arctan2(-v[0], v[1])-data.qpos[2]
        data.ctrl[:] = [*v, np.clip(6*np.arctan2(np.sin(angle), np.cos(angle)), -5, 5), *flight]
        for _ in range(20):
            mj.mj_step(model, data)
            contact |= bool(data.ncon)
        mj.mj_forward(model, data)
    row = dict(seed=seed, mode=mode, lane=truth, launch_x=launch_x, success=int(success), contact=int(contact),
               info_s=info, entry_s=entered, arrival_s=round(data.time, 2),
               wrong=rover.wrong, calls=k if success else limit, plan_ms=round(planning/1e6, 3))
    return row, frames


def benchmark(n, delay, output, spread=4):
    if n < 1:
        raise ValueError("Expected at least one seed")
    rows = [episode(i, mode, delay, spread=spread)[0] for i in range(n) for mode in MODES]
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        print(mode, {key: round(np.mean([r[key] for r in group if r[key] is not None]).item(), 3)
                     for key in ("success", "contact", "entry_s", "arrival_s", "wrong", "calls", "plan_ms")
                     if any(r[key] is not None for r in group)})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--delay", type=int, default=1, help="Link delay in 0.2 s ticks")
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--spread", type=float, default=4)
    args = parser.parse_args()
    benchmark(args.seeds, args.delay, args.output, args.spread)
