"""카메라 픽셀 → 지면 좌표 (BEV) 변환.

차량 좌표계 (base_link): 원점 = 뒷바퀴 축 중앙 바닥, x 앞(+), y 왼쪽(+), 단위 m.

두 가지 방법:
1) 캘리브레이션 파일 (tools/calibrate_camera.py, tools/calibrate_ground.py 결과)
   K, D (렌즈 왜곡), H (왜곡 보정된 픽셀 → 지면 m) 를 그대로 사용
2) 파일이 없으면 카메라 높이·피치·화각으로 핀홀 모델을 만들어 근사 (왜곡 보정 X)

마스크 해상도는 고정이라 **모든 마스크 픽셀의 지면 좌표를 시작할 때 한 번 계산**해 두고
(lookup table) 매 프레임에는 인덱싱만 한다 → 왜곡 보정 + BEV 가 사실상 0 ms.
"""

import math

import numpy as np
import yaml


def pinhole_K(width, height, hfov_deg):
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])


def ground_to_image_homography(K, cam_x, cam_y, cam_h, pitch_deg, yaw_deg=0.0):
    """지면(z=0) 점 [X, Y, 1] → 픽셀 [u, v, 1] 호모그래피. pitch 는 아래로 숙인 각 (+)."""
    th = math.radians(pitch_deg)
    ps = math.radians(yaw_deg)
    # 카메라 축 (차량 좌표계): forward, right, down
    fwd = np.array([math.cos(th) * math.cos(ps), math.cos(th) * math.sin(ps), -math.sin(th)])
    right = np.array([math.sin(ps), -math.cos(ps), 0.0])
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    C = np.array([cam_x, cam_y, cam_h])
    t = -R @ C
    return K @ np.column_stack([R[:, 0], R[:, 1], t])


class GroundModel:
    """원본 이미지 픽셀 (u, v) → 지면 (x, y)."""

    def __init__(self, image_width=640, image_height=480, calib_file='',
                 cam_x=0.25, cam_y=0.0, cam_h=0.20, pitch_deg=25.0, hfov_deg=100.0, pitch_trim_deg=0.0):
        """pitch_trim_deg: 캘리브레이션(H) 뒤 카메라가 더 아래로 숙여진 각 (+ 아래). calib_file 이 있을 때만 적용.
        (12-10 bag 141146·142834: 직선 구간 좌우 선이 1 m 당 0.15~0.17 벌어지고 폭 0.59 m → +2.0 이면 평행·폭 0.524 m(실제 0.52))"""
        self.width = image_width
        self.height = image_height
        self.K = None
        self.D = None
        self.fisheye = False
        if calib_file:
            with open(calib_file) as f:
                c = yaml.safe_load(f)
            self.width = int(c.get('image_width', image_width))
            self.height = int(c.get('image_height', image_height))
            if 'K' in c:
                self.K = np.array(c['K'], np.float64).reshape(3, 3)
                self.D = np.array(c.get('D', [0, 0, 0, 0, 0]), np.float64).ravel()
                self.fisheye = bool(c.get('fisheye', False))
            self.H_calib = np.array(c['H'], np.float64).reshape(3, 3)  # 보정 픽셀 → 지면
            self.pitch_trim_deg = float(pitch_trim_deg)
            self.H = self.trimmed_H(pitch_trim_deg)
            if self.K is not None:
                # 첫 왜곡 보정 때 cv2 import + 초기화가 Jetson 에서 0.3~0.45 초 걸린다 → 시작할 때 미리.
                # (12-07 bag 141204: objavoid 가 장애물을 처음 본 60.21 초에 0.45 초 멈춰 회피가 늦게 켜짐)
                self.undistort(np.array([[self.width / 2.0, self.height / 2.0]]))
        else:
            K = pinhole_K(self.width, self.height, hfov_deg)
            self.H = np.linalg.inv(ground_to_image_homography(K, cam_x, cam_y, cam_h, pitch_deg))
            self.H_calib = self.H.copy()
            self.pitch_trim_deg = 0.0

    def trimmed_H(self, pitch_trim_deg):
        """캘리브레이션 H 에 pitch_trim_deg (+ = 캘리브레이션보다 더 숙임) 를 반영한 H.
        실제 카메라의 보정 픽셀 → 캘리브레이션 때 카메라의 보정 픽셀: K Rx K^-1."""
        if not pitch_trim_deg or self.K is None:
            return self.H_calib.copy()
        a = -np.radians(pitch_trim_deg)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
        return self.H_calib @ self.K @ rx @ np.linalg.inv(self.K)

    def undistort(self, uv):
        if self.K is None:
            return uv
        import cv2
        pts = uv.reshape(-1, 1, 2).astype(np.float64)
        if self.fisheye:
            out = cv2.fisheye.undistortPoints(pts, self.K, self.D[:4], P=self.K)
        else:
            out = cv2.undistortPoints(pts, self.K, self.D, P=self.K)
        return out.reshape(-1, 2)

    def image_to_ground(self, uv):
        """uv: (N, 2) 원본 픽셀 → (N, 2) 지면 [m]. 지평선 위 점은 NaN."""
        uv = self.undistort(np.asarray(uv, np.float64))
        p = np.column_stack([uv, np.ones(len(uv))]) @ self.H.T
        w = p[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            xy = p[:, :2] / w[:, None]
        # 지평선 위 픽셀은 w 부호가 바뀐다. 화면 맨 아래 가운데(확실한 지면)와 부호 비교
        ref = self.H @ np.array([*self.undistort(
            np.array([[self.width / 2.0, self.height - 1.0]]))[0], 1.0])
        xy[np.sign(w) != np.sign(ref[2])] = np.nan
        xy[~np.isfinite(xy).all(axis=1)] = np.nan
        return xy

    def ground_to_image(self, xy):
        """지면 → 왜곡 보정된 픽셀 (디버그 그림용)."""
        Hinv = np.linalg.inv(self.H)
        p = np.column_stack([np.asarray(xy, np.float64), np.ones(len(xy))]) @ Hinv.T
        return p[:, :2] / p[:, 2:3]

    def build_lut(self, mask_width, mask_height, x_min, x_max, y_max):
        """마스크 픽셀마다 지면 좌표 LUT. 범위 밖은 NaN."""
        us = (np.arange(mask_width) + 0.5) * self.width / mask_width
        vs = (np.arange(mask_height) + 0.5) * self.height / mask_height
        uu, vv = np.meshgrid(us, vs)
        xy = self.image_to_ground(np.column_stack([uu.ravel(), vv.ravel()]))
        bad = ~((xy[:, 0] >= x_min) & (xy[:, 0] <= x_max) & (np.abs(xy[:, 1]) <= y_max))
        xy[bad] = np.nan
        return xy.reshape(mask_height, mask_width, 2).astype(np.float32)


BOUNDARY_MASK_IDS = (1, 2)   # yellow_line, dashed_line (yolo_ws 마스크 값)


def straight_lane_stats(xy):
    """지면 경계 점 (N,2) → (평행 오차, 폭) 또는 None. 차 앞 0.45~1.1 m 의 좌/우 선이 둘 다 곧게 보일 때만.
    평행 오차 = 왼쪽 기울기 − 오른쪽 기울기 (+ = 멀수록 벌어짐 = 카메라가 H 보다 더 숙여짐). 폭은 x 0.75 m 에서."""
    xy = xy[np.isfinite(xy).all(axis=1)]
    xy = xy[(xy[:, 0] > 0.45) & (xy[:, 0] < 1.1) & (np.abs(xy[:, 1]) < 0.6)]
    left, right = xy[xy[:, 1] > 0.1], xy[xy[:, 1] < -0.1]
    if len(left) < 30 or len(right) < 30 or np.ptp(left[:, 0]) < 0.25 or np.ptp(right[:, 0]) < 0.25:
        return None
    pl, pr = np.polyfit(left[:, 0], left[:, 1], 1), np.polyfit(right[:, 0], right[:, 1], 1)
    if (np.std(left[:, 1] - np.polyval(pl, left[:, 0])) > 0.03 or np.std(right[:, 1] - np.polyval(pr, right[:, 0])) > 0.03
            or abs(pl[0]) > 0.25 or abs(pr[0]) > 0.25):
        return None   # 커브·잡음
    w = (np.polyval(pl, 0.75) - np.polyval(pr, 0.75)) * np.cos(np.arctan((pl[0] + pr[0]) / 2))
    if not 0.35 < w < 0.85:
        return None
    return float(pl[0] - pr[0]), float(w)


def mask_boundary_uv(mask, gm, ids=BOUNDARY_MASK_IDS, stride=2):
    """마스크(원본 비율, 값 = 클래스)의 경계선 픽셀 → 왜곡 보정된 원본 픽셀 좌표 (N,2). trim 과 무관해 한 번만 계산."""
    sub = mask[::stride, ::stride]
    vv, uu = np.nonzero(np.isin(sub, ids))
    if len(vv) == 0:
        return np.zeros((0, 2))
    uv = np.column_stack([(uu * stride + .5) * gm.width / mask.shape[1], (vv * stride + .5) * gm.height / mask.shape[0]])
    return gm.undistort(uv)


def _project(H, uvu):
    p = np.column_stack([uvu, np.ones(len(uvu))]) @ H.T
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = p[:, :2] / p[:, 2:3]
    xy[p[:, 2] <= 0] = np.nan   # 지평선 위 (H 의 w 부호: 화면 아래 = +)
    return xy


def estimate_pitch_trim(samples, gm, candidates=None, min_frames=8):
    """직선 차선 프레임들의 경계 픽셀(mask_boundary_uv 결과 목록)로 pitch_trim_deg 를 추정한다.
    프레임마다 후보 trim 별 좌/우 선 평행 오차를 구해 0 을 지나는 trim 을 선형 보간하고, 그 중앙값을 쓴다
    (후보마다 '곧은 두 선'으로 통과하는 프레임이 달라 후보별 중앙값끼리 비교하면 크게 틀어졌을 때 실패: bag 152342).
    반환: (trim 또는 None, {trim: (프레임 수, 평행 오차 중앙값, 폭 중앙값)}, 0 지난 프레임 수는 table['n']).
    12-10: 주행 사이에 카메라 각도가 바뀜 (bag 145040 +2.4°, 145241 −0.9°, 152342 +9.3°).
    출발 직후 몇 초만 쓰면 가속으로 앞이 들려 0.5° 정도 작게 나옴 → 출발~횡단보도 동안 계속 갱신."""
    if candidates is None:
        candidates = np.arange(-3.0, 14.01, 0.5)   # 12-10 bag 152342: 카메라가 캘리브레이션보다 9.3° 숙여짐
    candidates = [float(c) for c in candidates]
    sign = np.sign((gm.H_calib @ np.array([gm.width / 2.0, gm.height - 1.0, 1.0]))[2]) or 1.0
    Hs = [gm.trimmed_H(c) * sign for c in candidates]
    par = np.full((len(samples), len(candidates)), np.nan)
    wid = np.full_like(par, np.nan)
    for i, uvu in enumerate(samples):
        if not len(uvu):
            continue
        for j, H in enumerate(Hs):
            st = straight_lane_stats(_project(H, uvu))
            if st is not None:
                par[i, j], wid[i, j] = st
    table = {}
    for j, c in enumerate(candidates):
        ok = np.isfinite(par[:, j])
        if ok.any():
            table[c] = (int(ok.sum()), float(np.median(par[ok, j])), float(np.median(wid[ok, j])))
    est = []
    for i in range(len(samples)):
        js = np.nonzero(np.isfinite(par[i]))[0]
        for a, b in zip(js, js[1:]):
            if b - a == 1 and par[i, a] >= 0 >= par[i, b] and par[i, a] != par[i, b]:   # trim ↑ → 평행 오차 ↓
                t0, t1 = candidates[a], candidates[b]
                est.append(t0 + (t1 - t0) * par[i, a] / (par[i, a] - par[i, b]))
                break
    table['n'] = len(est)
    if len(est) < min_frames:
        return None, table
    return float(np.median(est)), table
