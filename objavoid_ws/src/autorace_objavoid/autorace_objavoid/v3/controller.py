"""경로 추종 PD: δ = atan(L·κ_ff) − K_y·e_y − K_ψ·e_ψ.

도로 좌표 경로(Plan)에서 기준점은 차 위치에서 가장 가까운 경로 점이다.
e_y = 경로 법선 방향 거리 (왼쪽 +), e_ψ = 차 방향 − 경로 방향. 조향 + = 왼쪽.
되먹임 합은 ±fb_max 로 제한, 조향각은 좌/우 한계, 변화율은 rate_max 로 제한한다.
"""

import math

import numpy as np

from .pose import wrap


class Controller:
    def __init__(self, wheelbase=0.26, k_y=1.3, k_psi=1.0, fb_max=0.30, delta_left=0.349, delta_right=0.447,
                 rate_max=1.2, preview=0.12):
        self.L = wheelbase
        self.k_y, self.k_psi, self.fb_max = k_y, k_psi, fb_max
        self.delta_left, self.delta_right = delta_left, delta_right
        self.rate_max, self.preview = rate_max, preview
        self.prev = 0.0
        self.info = {}

    def reset(self, steer=0.0):
        self.prev = float(steer)

    def nearest(self, plan, car_s, car_d):
        i = int(np.argmin((plan.s - car_s) ** 2 + (plan.d - car_d) ** 2))
        return i

    def steer(self, plan, car_s, car_d, car_psi, v, dt):
        i = self.nearest(plan, car_s, car_d)
        psi_ref = float(plan.psi[i])
        e_y = (car_d - float(plan.d[i])) * math.cos(psi_ref) - (car_s - float(plan.s[i])) * math.sin(psi_ref)
        e_psi = wrap(car_psi - psi_ref)
        kappa = float(np.interp(plan.s[i] + max(0.0, v) * self.preview, plan.s, plan.kappa))
        ff = math.atan(self.L * kappa)
        fb = float(np.clip(-self.k_y * e_y - self.k_psi * e_psi, -self.fb_max, self.fb_max))
        delta = float(np.clip(ff + fb, -self.delta_right, self.delta_left))
        step = self.rate_max * max(dt, 1e-3)
        delta = float(np.clip(delta, self.prev - step, self.prev + step))
        self.prev = delta
        self.info = {'e_y': e_y, 'e_psi': e_psi, 'ff': ff, 'fb': fb, 'kappa': kappa}
        return delta
