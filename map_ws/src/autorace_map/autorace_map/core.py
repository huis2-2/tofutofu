"""트랙 지도 + 위치 추정 + 보조 기능 계산 (ROS 무관).

지도는 트랙 중앙선을 '출발선부터 잰 거리 s (m)' 하나로 펼친 것:
  직선 / 왼쪽·오른쪽 원호 구간의 순서와, 흰 가로선(구간 시작선·정지선)의 s 위치.
차의 위치 s 는 앞바퀴 기준. 엔코더 거리로 앞으로 밀고, 흰 선을 넘을 때마다 지도의 가장 가까운
선 위치로 다시 맞춘다 (resync). 엔코더 배율이 틀려도 오차가 선 사이에서만 쌓인다.
두 선 사이의 '엔코더 거리 / 지도 거리' 를 기록해서 encoder_scale 을 맞출 수 있게 한다.

보조 기능은 전부 카메라 차선 제어의 '보조' — 조향은 카메라가 주인:
  lost_follow   차선을 놓쳤을 때 지도 곡률대로 조금 더 가며 다시 찾기 (거리·속도 제한)
  corner_slow   코너 전에 지도 반지름으로 미리 감속 (속도를 낮추기만)
  corner_steer  지도상 코너 진입부터 지도 곡률에 맞는 조향을 보조 (차선 경로가 유효할 때)
  corner_line   코너 아웃-인-아웃: 코너 전 바깥 → 코너 중간 안쪽 → 나갈 때 바깥 (경로 옆 이동, 제한)
  camera_check  카메라 곡률이 지도와 크게 다르면 (엉뚱한 선) 속도만 낮춤
"""

import math


class TrackMap:
    """kinds: 'straight' / 'left' / 'right', values: 직선 길이 또는 원호 반지름 (m), angles: 원호 각 (도)."""

    def __init__(self, kinds, values, angles_deg):
        self.segs = []   # (s0, s1, kappa)  kappa + = 왼쪽
        s = 0.0
        for kind, v, a in zip(kinds, values, angles_deg):
            kind = str(kind).strip().lower()
            if kind == 'straight':
                length, kappa = float(v), 0.0
            elif kind in ('left', 'right'):
                length = float(v) * math.radians(float(a))
                kappa = (1.0 if kind == 'left' else -1.0) / float(v)
            else:
                raise ValueError(f'모르는 구간 종류: {kind}')
            self.segs.append((s, s + length, kappa))
            s += length
        self.length = s

    def kappa(self, s):
        for s0, s1, k in self.segs:
            if s0 <= s < s1:
                return k
        return 0.0

    def kappa_range(self, s0, s1):
        ks = [k for a, b, k in self.segs if b > s0 and a < s1] or [0.0]
        return min(ks), max(ks)

    def corner_near(self, s, before, after):
        """s 기준 앞 before m 안에 시작하거나, 지금 지나는 중이거나, 지난 지 after m 안인 원호.
        반환: (s0, s1, kappa) 또는 None. 여럿이면 s 에 가장 가까운 것."""
        best, best_d = None, 1e9
        for s0, s1, k in self.segs:
            if k == 0.0:
                continue
            if s0 - before <= s <= s1 + after:
                d = 0.0 if s0 <= s <= s1 else min(abs(s - s0), abs(s - s1))
                if d < best_d:
                    best, best_d = (s0, s1, k), d
        return best

    def next_corner(self, s):
        """지금 지나는 중이거나 앞에 있는 첫 원호. 반환 (s0, s1, kappa) 또는 None."""
        for s0, s1, k in self.segs:
            if k != 0.0 and s1 > s:
                return s0, s1, k
        return None


class Progress:
    """엔코더 거리 → 지도 위치 s (앞바퀴). 흰 선을 넘을 때 지도 선 위치로 다시 맞춤."""

    def __init__(self, lines, names=None, start_s=0.0, encoder_scale=1.0, match_window=0.6,
                 window_growth=0.1, conf_full=2.5, conf_zero=6.0, min_measure=0.06, max_measure=1.2):
        self.lines = [float(x) for x in lines]
        self.names = list(names) if names else [f'선{i}' for i in range(len(self.lines))]
        self.start_s = start_s
        self.scale = encoder_scale if encoder_scale > 0 else 1.0
        self.match_window = match_window
        self.window_growth = window_growth
        self.conf_full = conf_full
        self.conf_zero = conf_zero
        self.min_measure = min_measure
        self.max_measure = max_measure
        self.anchor = None        # (지도 s, 엔코더 값)
        self.enc = None
        self.next_line_enc = None
        self.last_match = None    # (이름, 지도 s, 엔코더 값)
        self.samples = []         # (구간 이름, 엔코더 거리, 지도 거리, 배율)
        self.unmatched = 0

    def update_encoder(self, enc):
        self.enc = enc
        if self.anchor is None:
            self.anchor = (self.start_s, enc)

    def s(self):
        if self.anchor is None:
            return self.start_s
        return self.anchor[0] + (self.enc - self.anchor[1]) / self.scale

    def since_anchor(self):
        return 0.0 if self.anchor is None else abs(self.enc - self.anchor[1]) / self.scale

    def confidence(self):
        d = self.since_anchor()
        if d <= self.conf_full:
            return 1.0
        if d >= self.conf_zero:
            return 0.0
        return 1.0 - (d - self.conf_full) / (self.conf_zero - self.conf_full)

    def observe_line(self, line_dist):
        """line_dist: 앞바퀴 → 가장 가까운 흰 가로선 (m, 없으면 < 0). 선을 넘은 순간 지도와 맞춤.
        반환: 맞춘 결과 dict 또는 None."""
        if self.enc is None:
            return None
        result = None
        if self.next_line_enc is not None and self.enc >= self.next_line_enc:
            result = self._crossed()
            self.next_line_enc = None
        if line_dist is not None and self.min_measure <= line_dist <= self.max_measure:
            est = self.enc + line_dist * self.scale
            if self.next_line_enc is None:
                self.next_line_enc = est
            elif abs(est - self.next_line_enc) < 0.15 * self.scale:
                self.next_line_enc += 0.4 * (est - self.next_line_enc)
            elif est < self.next_line_enc:
                self.next_line_enc = est
        return result

    def _crossed(self):
        s_pred = self.s()
        window = self.match_window + self.window_growth * self.since_anchor()
        best, best_d = None, window
        for i, ls in enumerate(self.lines):
            if abs(ls - s_pred) <= best_d:
                best, best_d = i, abs(ls - s_pred)
        if best is None:
            self.unmatched += 1
            return {'matched': False, 's_pred': s_pred, 'window': window}
        name, ls = self.names[best], self.lines[best]
        out = {'matched': True, 'name': name, 'line_s': ls, 's_pred': s_pred, 'error': s_pred - ls}
        if self.last_match is not None:
            pname, ps, penc = self.last_match
            map_d = ls - ps
            if map_d > 0.3:
                enc_d = self.enc - penc
                ratio = enc_d / map_d
                self.samples.append((f'{pname}→{name}', enc_d, map_d, ratio))
                out['ratio'] = ratio
                out['enc_d'] = enc_d
                out['map_d'] = map_d
        self.last_match = (name, ls, self.enc)
        self.anchor = (ls, self.enc)
        return out

    def scale_summary(self):
        if not self.samples:
            return None
        rs = [r for *_, r in self.samples]
        mean = sum(rs) / len(rs)
        spread = (sum((r - mean) ** 2 for r in rs) / len(rs)) ** 0.5
        return mean, spread


# ----- 보조 기능 -----

def corner_speed_cap(track, s, a_lat, decel, look):
    """코너 전 미리 감속: 앞 look m 안의 코너 반지름으로 √(a_lat·R), 거리만큼 √(v²+2·decel·d) 여유."""
    nc = track.next_corner(s)
    if nc is None or a_lat <= 0:
        return math.inf
    s0, _, k = nc
    d = max(0.0, s0 - s)
    if d > look:
        return math.inf
    v_c = math.sqrt(a_lat / abs(k))
    return math.sqrt(v_c * v_c + 2.0 * max(0.0, decel) * d)


def corner_offset(track, s, max_off, entry, exit_):
    """아웃-인-아웃 경로 이동 (m, + 왼쪽). 코너 전 entry m 동안 바깥으로, 코너 안에서는
    cos(2π u) 모양 (시작·끝 바깥, 가운데 안쪽), 나간 뒤 exit_ m 동안 0 으로."""
    c = track.corner_near(s, entry, exit_)
    if c is None or max_off <= 0:
        return 0.0
    s0, s1, k = c
    out = -math.copysign(1.0, k)          # 오른쪽 커브(k<0) → 바깥 = 왼쪽(+)
    if s < s0:
        prof = 1.0 - (s0 - s) / entry if entry > 0 else 1.0
    elif s <= s1:
        u = (s - s0) / max(1e-6, s1 - s0)
        prof = math.cos(2.0 * math.pi * u)
    else:
        prof = 1.0 - (s - s1) / exit_ if exit_ > 0 else 0.0
    return out * max_off * max(-1.0, min(1.0, prof))


def lost_steer(track, s, lookahead, wheelbase):
    """차선을 놓쳤을 때 지도 곡률로 조향 (rad, + 왼쪽)."""
    return math.atan(wheelbase * track.kappa(s + lookahead))


def camera_disagrees(track, s, cam_kappa, ahead, window, tol):
    """카메라 곡률(앞쪽 ahead m)이 지도 곡률 범위(±window m) 밖으로 tol 넘게 벗어나면 True."""
    lo, hi = track.kappa_range(s + ahead - window, s + ahead + window)
    return cam_kappa < lo - tol or cam_kappa > hi + tol


# /map/hint (Float32MultiArray) 인덱스 — controller_node 가 읽는다
H_VALID, H_SPEED_CAP, H_LOST_STEER, H_LOST_SPEED, H_LOST_DIST, H_S, H_CONF, H_KAPPA = range(8)
H_CORNER_KAPPA = 8
HINT_LEN = 9
NO_CAP = 99.0
