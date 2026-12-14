"""경로 계획: 정거장(층) 별 통과 가능한 틈 → 노드 → 5차 다항식 간선 → 충돌·운동학 검사 → DP.

도로 좌표 (s 전방, d 왼쪽)에서 d(s) 를 정한다. 차체는 뒷축 기준 직사각형 (뒤 car_rear, 앞 car_front, 반폭 car_half),
장애물은 축 정렬 박스 (s0, s1, d0, d1). 간선은 (d, d', d'') → (d_end, 0, 0) 5차 다항식.
검사: 곡률 ≤ kappa_max, 방향 |atan d'| ≤ heading_max, 차체 ↔ 박스 분리 간격 ≥ margin (SAT), 차체 모서리 ↔ 도로 경계.
비용: 가운데 이탈², 곡률², 곡률 변화², 장애물 근접, 기존 경로 유지, 종단 이탈².
"""

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlanParams:
    car_front: float = 0.26
    car_rear: float = 0.08
    car_half: float = 0.11
    margin: float = 0.03             # 차체 ↔ 박스 최소 간격
    comfort: float = 0.12            # 이보다 가까우면 근접 비용
    edge_margin: float = 0.02        # 차체 ↔ 도로 경계
    half_width: float = 0.93
    lane_width: float = 0.62
    kappa_max: float = 1.6           # 1/m (최소 회전반경 0.62 m)
    heading_max: float = 0.9
    horizon: float = 2.5
    min_horizon: float = 1.6
    ds: float = 0.05
    min_edge: float = 0.15
    max_skip: int = 3
    max_stations: int = 7
    max_nodes: int = 10
    lookahead_layers: int = 3
    w_center: float = 1.0
    w_kappa: float = 0.02
    w_dkappa: float = 0.004
    w_near: float = 300.0
    w_hold: float = 1.0
    hold_dist: float = 1.0
    w_term: float = 4.0
    prefer_center: bool = True


@dataclass
class Plan:
    s: np.ndarray
    d: np.ndarray
    psi: np.ndarray
    kappa: np.ndarray
    complete: bool
    cost: float
    stations: list = field(default_factory=list)

    def at(self, s):
        """s 에서의 (d, psi, kappa) 보간. 범위 밖은 끝값."""
        return (float(np.interp(s, self.s, self.d)), float(np.interp(s, self.s, self.psi)),
                float(np.interp(s, self.s, self.kappa)))

    @property
    def s_end(self):
        return float(self.s[-1])


def quintic(d0, v0, a0, d1, T, ds):
    """(d0, v0, a0) → (d1, 0, 0), 길이 T. 반환 u, d, d', d''."""
    u = np.arange(0.0, T + 0.5 * ds, ds)
    u[-1] = T
    a3 = (20 * (d1 - d0) - 12 * v0 * T - 3 * a0 * T * T) / (2 * T ** 3)
    a4 = (30 * (d0 - d1) + 16 * v0 * T + 3 * a0 * T * T) / (2 * T ** 4)
    a5 = (12 * (d1 - d0) - 6 * v0 * T + a0 * T * T) / (2 * T ** 5)
    d = d0 + v0 * u + 0.5 * a0 * u ** 2 + a3 * u ** 3 + a4 * u ** 4 + a5 * u ** 5
    dp = v0 + a0 * u + 3 * a3 * u ** 2 + 4 * a4 * u ** 3 + 5 * a5 * u ** 4
    dpp = a0 + 6 * a3 * u + 12 * a4 * u ** 2 + 20 * a5 * u ** 3
    return u, d, dp, dpp


def body_gaps(s, d, psi, boxes, p):
    """각 샘플 (s, d, psi) 의 차체와 각 박스 사이 분리 간격 (N, M). 음수면 겹침 (SAT 최대 분리)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if not len(boxes):
        return np.full((len(s), 0), np.inf)
    c, sn = np.cos(psi)[:, None], np.sin(psi)[:, None]
    # 차체 모서리 (N,4) 도로 좌표
    lx = np.array([-p.car_rear, -p.car_rear, p.car_front, p.car_front])[None, :]
    ly = np.array([-p.car_half, p.car_half, p.car_half, -p.car_half])[None, :]
    cs = s[:, None] + c * lx - sn * ly
    cd = d[:, None] + sn * lx + c * ly
    b0, b1, e0, e1 = (boxes[:, k][None, :] for k in range(4))        # (1,M)
    cs_min, cs_max = cs.min(1)[:, None], cs.max(1)[:, None]
    cd_min, cd_max = cd.min(1)[:, None], cd.max(1)[:, None]
    gap_s = np.maximum(b0 - cs_max, cs_min - b1)
    gap_d = np.maximum(e0 - cd_max, cd_min - e1)
    # 차체 축 (u, n) 에 박스 모서리를 투영
    bs = np.stack([boxes[:, 0], boxes[:, 0], boxes[:, 1], boxes[:, 1]], 0)[None]   # (1,4,M)
    bd = np.stack([boxes[:, 2], boxes[:, 3], boxes[:, 3], boxes[:, 2]], 0)[None]
    rs, rd = bs - s[:, None, None], bd - d[:, None, None]
    proj_u = c[:, :, None] * rs + sn[:, :, None] * rd                # (N,4,M)
    proj_n = -sn[:, :, None] * rs + c[:, :, None] * rd
    gap_u = np.maximum(proj_u.min(1) - p.car_front, -p.car_rear - proj_u.max(1))
    gap_n = np.maximum(proj_n.min(1) - p.car_half, -p.car_half - proj_n.max(1))
    return np.maximum(np.maximum(gap_s, gap_d), np.maximum(gap_u, gap_n))


def body_edge_ok(d, psi, p):
    c, sn = np.cos(psi), np.sin(psi)
    ys = []
    for lx, ly in ((-p.car_rear, -p.car_half), (-p.car_rear, p.car_half), (p.car_front, p.car_half),
                   (p.car_front, -p.car_half)):
        ys.append(d + sn * lx + c * ly)
    ys = np.stack(ys, 1)
    lim = p.half_width - p.edge_margin
    return bool(np.all(ys.max(1) <= lim) and np.all(ys.min(1) >= -lim))


class Planner:
    def __init__(self, params=None):
        self.p = params or PlanParams()

    # ----- 정거장·노드 -----
    def _stations(self, car_s, boxes):
        p = self.p
        st = []
        for b0, b1, _, _ in boxes:
            for s in (b0 - p.car_front - 0.10, 0.5 * (b0 + b1), b1 + p.car_rear + 0.10):
                if car_s + p.min_edge < s < car_s + p.horizon:
                    st.append(s)
        end = car_s + p.horizon
        far = max([s for s in st] + [car_s + p.min_horizon])
        st.append(min(end, max(car_s + p.min_horizon, far + 0.5)))
        st = sorted(st)
        merged = []
        for s in st:
            if not merged or s - merged[-1] >= p.min_edge:
                merged.append(s)
        out = []
        for s in merged:                     # 너무 먼 사이에 중간 층
            if out and s - out[-1] > 0.9:
                out.append(0.5 * (s + out[-1]))
            out.append(s)
        while len(out) > p.max_stations:
            k = min(range(len(out) - 1), key=lambda i: out[i + 1] - out[i])
            out.pop(k)
        return out

    def _free_intervals(self, s, boxes):
        p = self.p
        lim = p.half_width - p.edge_margin - p.car_half
        blocks = []
        for b0, b1, d0, d1 in boxes:
            if b0 < s + p.car_front and b1 > s - p.car_rear:
                blocks.append((d0 - p.car_half - p.margin, d1 + p.car_half + p.margin))
        blocks.sort()
        free, lo = [], -lim
        for a, b in blocks:
            if a > lo:
                free.append((lo, min(a, lim)))
            lo = max(lo, b)
        if lo < lim:
            free.append((lo, lim))
        return [(a, b) for a, b in free if b - a >= 0.0 and a < lim and b > -lim]

    def _nodes(self, s, boxes, prev_d):
        p = self.p
        cands = []
        for a, b in self._free_intervals(s, boxes):
            cands += [0.5 * (a + b)]
            if b - a > 0.04:
                cands += [a + 0.5 * p.comfort if b - a > p.comfort else 0.5 * (a + b), b - 0.5 * p.comfort if b - a > p.comfort else 0.5 * (a + b)]
            cands += [x for x in (-p.lane_width, 0.0, p.lane_width) if a <= x <= b]
            if prev_d is not None and a <= prev_d <= b:
                cands.append(prev_d)
        out = []
        for x in sorted(cands):
            if not out or abs(x - out[-1]) > 0.02:
                out.append(float(x))
        if len(out) > p.max_nodes:
            keep = np.linspace(0, len(out) - 1, p.max_nodes).round().astype(int)
            out = [out[i] for i in keep]
        return out

    # ----- 간선 -----
    def _edge(self, s0, state0, d1, s1, boxes, prev_plan):
        p = self.p
        T = s1 - s0
        if T < p.min_edge:
            return None
        u, d, dp, dpp = quintic(state0[0], state0[1], state0[2], d1, T, p.ds)
        s = s0 + u
        psi = np.arctan(dp)
        kappa = dpp / (1.0 + dp ** 2) ** 1.5
        if np.abs(kappa).max() > p.kappa_max or np.abs(psi).max() > p.heading_max:
            return None
        if not body_edge_ok(d, psi, p):
            return None
        gaps = body_gaps(s, d, psi, boxes, p)
        min_gap = float(gaps.min()) if gaps.size else np.inf
        if min_gap < p.margin:
            return None
        ds = p.ds
        cost = float(np.sum(p.w_center * d ** 2) * ds + np.sum(p.w_kappa * kappa ** 2) * ds
                     + np.sum(p.w_dkappa * np.diff(kappa, prepend=kappa[0]) ** 2) / ds)
        if gaps.size:
            near = np.maximum(0.0, p.comfort - gaps.min(1))
            cost += float(np.sum(p.w_near * near ** 2) * ds)
        if prev_plan is not None:
            m = s < s0 + p.hold_dist
            if m.any():
                dprev = np.interp(s[m], prev_plan.s, prev_plan.d)
                cost += float(np.sum(p.w_hold * (d[m] - dprev) ** 2) * ds)
        return cost, s, d, psi, kappa

    # ----- 계획 -----
    def plan(self, car_s, car_d, car_psi, car_kappa, boxes, prev_plan=None):
        """boxes: [(s0, s1, d0, d1)]. 반환 Plan 또는 None (경로 없음)."""
        p = self.p
        boxes = [b for b in boxes if b[1] > car_s - p.car_rear - 0.05 and b[0] < car_s + p.horizon + p.car_front]
        stations = self._stations(car_s, boxes)
        v0 = math.tan(car_psi)
        a0 = car_kappa * (1.0 + v0 * v0) ** 1.5
        start = (car_d, v0, a0)
        layers = [[(None, start)]]           # 0 층: 시작
        base = []
        for s in stations:
            prev_d = None if prev_plan is None else float(np.interp(s, prev_plan.s, prev_plan.d))
            base.append(self._nodes(s, boxes, prev_d))
        # 앞쪽 정거장의 노드 값을 미리 이 층에서도 후보로 (좁은 틈에 들어가기 전에 일찍 옆으로 이동할 수 있게)
        for i, s in enumerate(stations):
            free = self._free_intervals(s, boxes)
            nodes = list(base[i])
            for j in range(i + 1, min(len(stations), i + 1 + p.lookahead_layers)):
                for d in base[j]:
                    if any(a <= d <= b for a, b in free) and all(abs(d - x) > 0.03 for x in nodes):
                        nodes.append(d)
            nodes.sort()
            if len(nodes) > p.max_nodes + 6:
                keep = np.linspace(0, len(nodes) - 1, p.max_nodes + 6).round().astype(int)
                nodes = [nodes[k] for k in keep]
            layers.append([(d, (d, 0.0, 0.0)) for d in nodes])
        s_list = [car_s] + stations
        # DP: best[(layer, idx)] = (cost, prev_key, edge)
        best = {(0, 0): (0.0, None, None)}
        for j in range(1, len(layers)):
            for k, (d1, _) in enumerate(layers[j]):
                cand = None
                for i in range(max(0, j - p.max_skip), j):
                    for m, (_, st) in enumerate(layers[i]):
                        if (i, m) not in best:
                            continue
                        e = self._edge(s_list[i], st, d1, s_list[j], boxes, prev_plan)
                        if e is None:
                            continue
                        c = best[(i, m)][0] + e[0]
                        if cand is None or c < cand[0]:
                            cand = (c, (i, m), e)
                if cand is not None:
                    best[(j, k)] = cand
        last = max((key[0] for key in best), default=0)
        if last == 0:
            return None
        end_keys = [key for key in best if key[0] == last]
        def total(key):
            c = best[key][0]
            if last == len(layers) - 1 and p.prefer_center:
                c += p.w_term * layers[last][key[1]][0] ** 2
            return c
        key = min(end_keys, key=total)
        edges = []
        k = key
        while best[k][1] is not None:
            edges.append(best[k][2])
            k = best[k][1]
        edges.reverse()
        s = np.concatenate([e[1][:-1] for e in edges[:-1]] + [edges[-1][1]])
        d = np.concatenate([e[2][:-1] for e in edges[:-1]] + [edges[-1][2]])
        psi = np.concatenate([e[3][:-1] for e in edges[:-1]] + [edges[-1][3]])
        kappa = np.concatenate([e[4][:-1] for e in edges[:-1]] + [edges[-1][4]])
        return Plan(s, d, psi, kappa, last == len(layers) - 1, float(total(key)), stations)

    def path_ok(self, plan, car_s, boxes):
        """저장된 경로가 지금 박스와 겹치는지 (자기 앞 구간만)."""
        p = self.p
        m = plan.s > car_s - 0.05
        if not m.any() or not len(boxes):
            return True
        gaps = body_gaps(plan.s[m], plan.d[m], plan.psi[m], boxes, p)
        return bool(gaps.min() >= 0.5 * p.margin)
