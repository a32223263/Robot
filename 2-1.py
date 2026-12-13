"""
로봇공학개론 - 문제 2-1 : Localization (360도 거리 스캔 vs 랜드마크 거리 센서 비교)
"""

import copy
import math
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 한글 폰트 설정
plt.rc('font', family='Malgun Gothic')  # 맑은 고딕
plt.rcParams["axes.unicode_minus"] = False


# ==============================================================================
# [보고서 I-1] 격자 지도와 좌표계 (1-1.py와 동일)
# ==============================================================================
class GridMap:
    def __init__(self, map_name="A", block_corridor=False):
        self.width = 18   # 가로 18칸 (i = 0 ~ 17)
        self.height = 12  # 세로 12칸 (j = 0 ~ 11)
        self.map_name = map_name

        # 0 : 자유 공간(통과 가능), 1 : 장애물(점유 공간)
        self.grid = [[0 for _ in range(self.height)] for _ in range(self.width)]

        if map_name == "A":
            for i in range(7, 11):      # i = 7 ~ 10
                for j in range(5, 8):   # j = 5 ~ 7
                    self.grid[i][j] = 1
            for i in range(12, 15):     # i = 12 ~ 14
                for j in range(7, 9):   # j = 7 ~ 8
                    self.grid[i][j] = 1

            self.starts = {"P1": (2.5, 3.5, 0.0)}
            self.goal = (16.5, 3.5, 0.0)
            self.landmarks = {
                "L1": (4.5, 2.5),
                "L2": (8.5, 4.5),
                "L3": (12.5, 2.5),
                "L4": (16.5, 5.5),
            }

        elif map_name == "B":
            for j in [0, 1, 5, 6, 7, 11]:
                self.grid[8][j] = 1
            if block_corridor:
                for j in [2, 3, 4]:
                    self.grid[8][j] = 1

            self.starts = {
                "P1": (2.5, 3.5, 0.0),
                "P2": (2.5, 8.5, 0.0),
            }
            self.goal = (16.5, 3.5, 0.0)
            self.landmarks = {
                "L1": (7.5, 2.5),
                "L2": (7.5, 10.5),
                "L3": (12.5, 4.5),
                "L4": (15.5, 9.5),
            }
        else:
            raise ValueError("map_name은 'A' 또는 'B'만 가능합니다.")

    def cell_to_world(self, i, j):
        """셀 인덱스 (i, j) -> 실제 중심 좌표 (i + 0.5, j + 0.5)"""
        return (i + 0.5, j + 0.5)

    def world_to_cell(self, x, y):
        """실제 연속 좌표 (x, y) -> 격자 인덱스 (i, j)"""
        return int(math.floor(x)), int(math.floor(y))

    def is_occupied(self, x, y):
        """지도 경계(0 <= x < 18, 0 <= y < 12) 밖이거나 장애물 셀이면 True 반환"""
        if x < 0.0 or x >= self.width or y < 0.0 or y >= self.height:
            return True
        i, j = self.world_to_cell(x, y)
        return self.grid[i][j] == 1


# ==============================================================================
# [보고서 I-2, II-1, IV-1] 차량 기구학, 랜드마크 센서 및 360도 거리 스캔 센서
# ==============================================================================
def clip(val, min_val, max_val):
    if val < min_val:
        return min_val
    elif val > max_val:
        return max_val
    return val


class Robot:
    def __init__(self, x=0.0, y=0.0, theta=0.0):
        # 차량 상태 : 뒤차축 중심 좌표 (x, y)와 방향각 theta [rad]
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

        # [보고서 I-2] 차체 제원 (기존 변수 유지)
        self.L = 1.0           # 축거 L = 1.0 m
        self.width = 0.7       # 폭 = 0.7 m
        self.front_len = 1.3   # 뒤차축 기준 앞 1.3 m
        self.rear_len = 0.3    # 뒤차축 기준 뒤 0.3 m

        # [보고서 I-2 & II-1] 기존 잡음 및 랜드마크 센서 설정
        self.speed_noise = 0.10              # 속도 잡음 sigma_v = 0.10 m/s
        self.steer_noise = math.radians(2.0) # 조향각 잡음 sigma_delta = 2 deg
        self.sense_noise = 0.40              # 랜드마크 거리 잡음 sigma_z = 0.4 m
        self.max_sense_range = 4.0           # 랜드마크 최대 감지 거리 = 4.0 m

        # [보고서 IV-1] 360도 거리 스캔 센서 설정 추가
        self.scan_noise = 0.20               # 스캔 거리 잡음 sigma_scan = 0.2 m
        self.max_scan_range = 3.0            # 스캔 최대 감지 거리 r_max = 3.0 m
        self.num_beams = 36                  # 10 deg 간격 36개 빔 (M_beam = 36)

    def set(self, new_x, new_y, new_theta):
        self.x = float(new_x)
        self.y = float(new_y)
        self.theta = float(new_theta)

    def move(self, v, delta, dt=0.1, add_noise=True):
        """Simple Bicycle Model을 이용한 0.1 s 단위 차량 자세 갱신 (1-1.py와 동일)"""
        max_steer = math.radians(35.0)

        if add_noise:
            if v == 0.0:
                v_real = 0.0
            else:
                v_real = clip(v + random.gauss(0.0, self.speed_noise), 0.0, 1.0)
            delta_real = clip(delta + random.gauss(0.0, self.steer_noise), -max_steer, max_steer)
        else:
            v_real = clip(v, 0.0, 1.0)
            delta_real = clip(delta, -max_steer, max_steer)

        x_next = self.x + (v_real * math.cos(self.theta)) * dt
        y_next = self.y + (v_real * math.sin(self.theta)) * dt
        theta_next = self.theta + (v_real * math.tan(delta_real) / self.L) * dt
        theta_next = (theta_next + math.pi) % (2.0 * math.pi) - math.pi

        return Robot(x_next, y_next, theta_next)

    def get_corners(self):
        """차체 네 꼭짓점의 실제 지도 좌표 계산 (1-1.py와 동일)"""
        local_corners = [
            (1.3, 0.35),
            (1.3, -0.35),
            (-0.3, 0.35),
            (-0.3, -0.35),
        ]
        world_corners = []
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        for dx, dy in local_corners:
            x_corner = self.x + dx * cos_t - dy * sin_t
            y_corner = self.y + dx * sin_t + dy * cos_t
            world_corners.append((x_corner, y_corner))
        return world_corners

    def check_collision(self, grid_map):
        """차체 직사각형 영역 충돌 검사 (1-1.py와 동일)"""
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        dx_list = [-0.3, 0.0, 0.3, 0.6, 0.9, 1.3]
        dy_list = [-0.35, -0.175, 0.0, 0.175, 0.35]

        for dx in dx_list:
            for dy in dy_list:
                px = self.x + dx * cos_t - dy * sin_t
                py = self.y + dx * sin_t + dy * cos_t
                if grid_map.is_occupied(px, py):
                    return True
        return False

    # --- [문제 1-1 센서] 랜드마크 거리 센서 (1-1.py와 동일) ---
    def sense(self, grid_map, add_noise=True):
        """최대 감지 반경 4.0 m 이내의 랜드마크에 대해 ID별 거리 z_m 반환"""
        Z = {}
        for lm_id, (xm, ym) in grid_map.landmarks.items():
            d_m = math.sqrt((self.x - xm) ** 2 + (self.y - ym) ** 2)
            if d_m <= self.max_sense_range:
                noise = random.gauss(0.0, self.sense_noise) if add_noise else 0.0
                z_m = max(0.0, d_m + noise)
                Z[lm_id] = z_m
        return Z

    def Gaussian(self, mu, sigma, x):
        """1차원 가우시안 확률밀도함수"""
        return math.exp(-((mu - x) ** 2) / (sigma ** 2) / 2.0) / math.sqrt(2.0 * math.pi * (sigma ** 2))

    def measurement_prob(self, Z, grid_map):
        """랜드마크 관측 집합 Z에 대한 현재 입자의 우도 계산"""
        prob = 1.0
        for lm_id, z_m in Z.items():
            xm, ym = grid_map.landmarks[lm_id]
            d_hat = math.sqrt((self.x - xm) ** 2 + (self.y - ym) ** 2)
            if d_hat <= self.max_sense_range:
                prob *= self.Gaussian(d_hat, self.sense_noise, z_m)
            else:
                prob *= 1e-12
        return prob

    # --- [문제 2-1 센서] 360도 거리 스캔 센서 (격자 레이캐스팅) ---
    def raycast(self, grid_map, step_size=0.05):
        """
        [보고서 IV-1 & IV-2] 격자 레이캐스팅(Grid Raycasting)으로 36개 빔의 예상 장애물 거리 계산
        - 각도 간격 : Delta_phi = 360 deg / 36 = 10 deg (pi / 18 rad)
        - 최대 거리 r_max = 3.0 m 이내에 점유 셀(장애물/지도 경계)이 없으면 3.0 m 반환
        """
        ranges = []
        delta_phi = (2.0 * math.pi) / self.num_beams

        for b in range(self.num_beams):
            psi_b = self.theta + b * delta_phi
            cos_b = math.cos(psi_b)
            sin_b = math.sin(psi_b)

            d_hit = self.max_scan_range
            s = step_size
            while s <= self.max_scan_range + 1e-9:
                rx = self.x + s * cos_b
                ry = self.y + s * sin_b
                if grid_map.is_occupied(rx, ry):
                    # 점유 경계 진입 직전과 직후의 중간값(s - 0.5 * step_size)으로 정밀화
                    d_hit = max(0.0, s - 0.5 * step_size)
                    break
                s += step_size

            ranges.append(d_hit)
        return ranges

    def sense_scan(self, grid_map, add_noise=True):
        """
        [보고서 IV-1. (a)] 360도 거리 스캔 관측 생성 (0.2 s 주기)
        - 검출된 빔(d_hit < 3.0 m): Gaussian 잡음(sigma_scan = 0.2 m) 적용 후 [0.0, 3.0] 제한
        - 미검출 빔(d_hit >= 3.0 m): 최대 거리(3.0 m)로 표시
        """
        raw_ranges = self.raycast(grid_map)
        Z_scan = []
        for d_hit in raw_ranges:
            if d_hit < self.max_scan_range:
                noise = random.gauss(0.0, self.scan_noise) if add_noise else 0.0
                z_b = clip(d_hit + noise, 0.0, self.max_scan_range)
            else:
                z_b = self.max_scan_range
            Z_scan.append(z_b)
        return Z_scan

    def scan_log_likelihood(self, Z_scan, grid_map):
        """
        [보고서 IV-2. (b)] 36개 빔의 예상 스캔 거리 r_hat_b와 관측 스캔 z_b 간 로그 우도 계산
        """
        expected_ranges = self.raycast(grid_map)
        inv_two_var = 1.0 / (2.0 * (self.scan_noise ** 2))
        log_prob = 0.0
        for z_b, r_hat in zip(Z_scan, expected_ranges):
            diff = z_b - r_hat
            log_prob -= (diff * diff) * inv_two_var
        return log_prob


# ==============================================================================
# [보고서 II & IV-2] Particle Filter 클래스 (랜드마크 / 360도 스캔 공용)
# ==============================================================================
class ParticleFilter:
    def __init__(self, grid_map, num_particles=400, init_mode="local", sensor_type="landmark"):
        """
        num_particles : 입자 개수 N
        init_mode : "random" 또는 "local"
        sensor_type : "landmark" (문제 1-1 센서) 또는 "scan" (문제 2-1 360도 스캔 센서)
        """
        self.grid_map = grid_map
        self.N = num_particles
        self.sensor_type = sensor_type
        self.particles = []
        self.weights = [1.0 / self.N] * self.N
        self.initialize(init_mode)

    def initialize(self, init_mode):
        """입자 초기화 (1-1.py와 동일)"""
        self.particles = []

        if init_mode == "random":
            while len(self.particles) < self.N:
                rx = random.uniform(0.0, self.grid_map.width)
                ry = random.uniform(0.0, self.grid_map.height)
                if not self.grid_map.is_occupied(rx, ry):
                    rtheta = random.uniform(-math.pi, math.pi)
                    self.particles.append(Robot(rx, ry, rtheta))

        elif init_mode == "local":
            candidates = list(self.grid_map.starts.values())
            num_per_candidate = self.N // len(candidates)
            for cx, cy, ctheta_deg in candidates:
                ctheta = math.radians(ctheta_deg)
                for _ in range(num_per_candidate):
                    px = cx + random.uniform(-0.25, 0.25)
                    py = cy + random.uniform(-0.25, 0.25)
                    ptheta = ctheta + random.uniform(math.radians(-5.0), math.radians(5.0))
                    self.particles.append(Robot(px, py, ptheta))
        else:
            raise ValueError("init_mode는 'random' 또는 'local'이어야 합니다.")

        self.weights = [1.0 / self.N] * self.N

    def predict(self, v, delta, dt=0.1):
        """예측 단계 (0.1 s 주기, 1-1.py와 동일)"""
        moved_particles = []
        for p in self.particles:
            moved_particles.append(p.move(v, delta, dt=dt, add_noise=True))
        self.particles = moved_particles

    def update(self, Z):
        """
        측정 갱신 및 Low-Variance Resampling (0.2 s 주기)
        - sensor_type == "landmark" : 1-1.py의 랜드마크 가우시안 우도 갱신
        - sensor_type == "scan"     : 2-1의 36빔 레이캐스팅 로그 우도 갱신 (Log-Sum-Exp 정규화)
        """
        if self.sensor_type == "landmark":
            if len(Z) == 0:
                return  # 관측이 없는 경우 가중치 유지

            new_weights = []
            for k in range(self.N):
                p = self.particles[k]
                if self.grid_map.is_occupied(p.x, p.y):
                    w = 1e-15
                else:
                    w = self.weights[k] * p.measurement_prob(Z, self.grid_map)
                new_weights.append(w)

            total_w = sum(new_weights)
            if total_w <= 0.0:
                self.weights = [1.0 / self.N] * self.N
                return
            self.weights = [w / total_w for w in new_weights]

        elif self.sensor_type == "scan":
            if Z is None or len(Z) == 0:
                return

            log_weights = []
            for k in range(self.N):
                p = self.particles[k]
                if self.grid_map.is_occupied(p.x, p.y):
                    lw = -1e9
                else:
                    lw = math.log(max(self.weights[k], 1e-300)) + p.scan_log_likelihood(Z, self.grid_map)
                log_weights.append(lw)

            # 로그-합-지수(Log-Sum-Exp) 트릭으로 36개 빔 곱셈 시 부동소수점 언더플로우 방지
            max_lw = max(log_weights)
            new_weights = [math.exp(max(lw - max_lw, -700.0)) for lw in log_weights]
            total_w = sum(new_weights)
            if total_w <= 0.0:
                self.weights = [1.0 / self.N] * self.N
                return
            self.weights = [w / total_w for w in new_weights]

        else:
            raise ValueError("sensor_type은 'landmark' 또는 'scan'이어야 합니다.")

        # Low-Variance Resampling (1-1.py와 동일)
        resampled = []
        index = int(random.random() * self.N)
        beta = 0.0
        mw = max(self.weights)
        for _ in range(self.N):
            beta += random.random() * 2.0 * mw
            while beta > self.weights[index]:
                beta -= self.weights[index]
                index = (index + 1) % self.N
            chosen = self.particles[index]
            resampled.append(Robot(chosen.x, chosen.y, chosen.theta))

        self.particles = resampled
        self.weights = [1.0 / self.N] * self.N

    def estimate_pose(self):
        """가중 평균 추정 자세 (x_hat, y_hat, theta_hat) 산출 (1-1.py와 동일)"""
        x_hat = sum(w * p.x for w, p in zip(self.weights, self.particles))
        y_hat = sum(w * p.y for w, p in zip(self.weights, self.particles))
        sin_sum = sum(w * math.sin(p.theta) for w, p in zip(self.weights, self.particles))
        cos_sum = sum(w * math.cos(p.theta) for w, p in zip(self.weights, self.particles))
        theta_hat = math.atan2(sin_sum, cos_sum)
        return x_hat, y_hat, theta_hat

    def get_map_b_candidate_ratio(self):
        """지도 B에서 P1(y < 6.0) vs P2(y >= 6.0) 후보군별 가중치 합계 계산 (1-1.py와 동일)"""
        p1_ratio = sum(w for w, p in zip(self.weights, self.particles) if p.y < 6.0)
        p2_ratio = sum(w for w, p in zip(self.weights, self.particles) if p.y >= 6.0)
        return p1_ratio, p2_ratio


# ==============================================================================
# [실행 및 시각화] 문제 2-1 동일 궤적·운동 입력 기반 두 센서 비교 실험
# ==============================================================================
def draw_grid_map(ax, grid_map, title):
    """격자 지도, 장애물, 랜드마크, 출발점을 그리는 보조 함수 (1-1.py와 동일)"""
    ax.set_xlim(0, grid_map.width)
    ax.set_ylim(0, grid_map.height)
    ax.set_xticks(range(0, grid_map.width + 1, 1))
    ax.set_yticks(range(0, grid_map.height + 1, 1))
    ax.grid(True, color="#CCCCCC", linewidth=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(grid_map.width):
        for j in range(grid_map.height):
            if grid_map.grid[i][j] == 1:
                ax.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor="#1E293B"))

    for lm_id, (xm, ym) in grid_map.landmarks.items():
        ax.scatter(xm, ym, c="#F59E0B", s=120, zorder=5)
        ax.text(xm, ym + 0.35, lm_id, fontsize=9, fontweight="bold", ha="center", color="#92400E")

    for s_id, (sx, sy, _) in grid_map.starts.items():
        ax.scatter(sx, sy, c="#2563EB", marker=">", s=110, zorder=6)
        ax.text(sx, sy - 0.55, s_id, fontsize=9, fontweight="bold", ha="center", color="#1D4ED8")


def angle_diff_deg(theta_est, theta_true):
    """두 각도(rad)의 최소 차이 절댓값을 degree 단위로 반환"""
    diff = (theta_est - theta_true + math.pi) % (2.0 * math.pi) - math.pi
    return abs(math.degrees(diff))


def run_paired_trial(grid_map, init_mode="random", num_particles=1000, seed=0):
    """
    [보고서 IV-2. (b)] 동일한 실제 주행 궤적, 동일한 운동 입력(v_cmd, delta_cmd),
    동일한 초기 입자 분포에서 랜드마크 센서와 360도 스캔 센서를 각각 평가
    """
    dt = 0.1
    total_steps = 150  # 15.0 s 주행 (문제 1-1 지도 A와 동일)

    # 1) 실제 차량 주행 궤적, 운동 입력, 두 센서의 관측 데이터를 먼저 생성하여 고정
    random.seed(seed)
    true_robot = Robot(2.5, 3.5, 0.0)
    true_states = []
    controls = []
    obs_landmark = {}
    obs_scan = {}

    for step in range(total_steps + 1):
        t = round(step * dt, 1)
        true_states.append((true_robot.x, true_robot.y, true_robot.theta))
        if step == total_steps:
            break

        v_cmd = 0.8
        delta_cmd = math.radians(4.0) * math.sin(0.4 * t)
        controls.append((v_cmd, delta_cmd))
        true_robot = true_robot.move(v_cmd, delta_cmd, dt=dt, add_noise=True)

        if (step + 1) % 2 == 0:
            obs_landmark[step + 1] = true_robot.sense(grid_map, add_noise=True)
            obs_scan[step + 1] = true_robot.sense_scan(grid_map, add_noise=True)

    # 2) 동일한 초기 입자 분포 생성 후 두 파티클 필터에 동일하게 복사
    random.seed(seed + 1000)
    pf_landmark = ParticleFilter(grid_map, num_particles=num_particles, init_mode=init_mode, sensor_type="landmark")
    pf_scan = ParticleFilter(grid_map, num_particles=num_particles, init_mode=init_mode, sensor_type="scan")
    pf_scan.particles = [Robot(p.x, p.y, p.theta) for p in pf_landmark.particles]
    pf_scan.weights = list(pf_landmark.weights)

    # 3) 각 센서를 독립적으로 실행하여 궤적 및 오차 시계열 기록
    results = {}
    for name, pf, obs_dict in [
        ("landmark", pf_landmark, obs_landmark),
        ("scan", pf_scan, obs_scan),
    ]:
        random.seed(seed + 2000)  # 예측 단계 잡음 시퀀스도 동일하게 부여
        est_traj = []
        pos_err_list = []
        head_err_list = []

        for step in range(total_steps + 1):
            tx, ty, ttheta = true_states[step]
            xh, yh, th = pf.estimate_pose()
            est_traj.append((xh, yh, th))
            pos_err_list.append(math.sqrt((xh - tx) ** 2 + (yh - ty) ** 2))
            head_err_list.append(angle_diff_deg(th, ttheta))

            if step == total_steps:
                break

            v_cmd, delta_cmd = controls[step]
            pf.predict(v_cmd, delta_cmd, dt=dt)
            if (step + 1) in obs_dict:
                pf.update(obs_dict[step + 1])

        pos_rmse = math.sqrt(sum(e ** 2 for e in pos_err_list) / len(pos_err_list))
        head_rmse = math.sqrt(sum(e ** 2 for e in head_err_list) / len(head_err_list))

        # 수렴 시간(t_conv): 위치 오차 <= 0.50 m 및 방향 오차 <= 15 deg를 달성한 후 끝까지 유지되는 최초 시각
        conv_time = None
        for idx in range(len(pos_err_list)):
            if all(pos_err_list[j] <= 0.50 and head_err_list[j] <= 15.0 for j in range(idx, len(pos_err_list))):
                conv_time = round(idx * dt, 1)
                break

        # 잘못된 수렴 여부 : 종료 시점(t = 15.0 s) 위치 오차 > 0.50 m 또는 방향 오차 > 15.0 deg
        false_conv = (pos_err_list[-1] > 0.50) or (head_err_list[-1] > 15.0)

        results[name] = {
            "true_states": true_states,
            "est_traj": est_traj,
            "pos_err_list": pos_err_list,
            "head_err_list": head_err_list,
            "pos_rmse": pos_rmse,
            "head_rmse": head_rmse,
            "final_pos_err": pos_err_list[-1],
            "final_head_err": head_err_list[-1],
            "conv_time": conv_time,
            "false_conv": false_conv,
        }

    return results


def experiment_2_1_compare():
    map_a = GridMap("A")
    seeds = list(range(10))  # 시드 0 ~ 9 (총 10회 반복 평가)

    for mode_label, init_mode, num_p in [
        ("실험 A: 전역 위치추정 (init_mode='random', N=1000)", "random", 1000),
        ("실험 B: 후보 주변 초기화 (init_mode='local', N=400)", "local", 400),
    ]:
        print(f"=== [문제 2-1 : {mode_label} 10회 반복 비교] ===")
        summary = {"landmark": [], "scan": []}
        sample_res = None

        for s in seeds:
            res = run_paired_trial(map_a, init_mode=init_mode, num_particles=num_p, seed=s)
            if s == 0:
                sample_res = res
            for key in ["landmark", "scan"]:
                summary[key].append(res[key])

        for key, title_kr in [("landmark", "1) 랜드마크 센서 (4.0 m, sigma=0.4 m)"),
                              ("scan", "2) 360도 거리 스캔 (3.0 m, 36빔, sigma=0.2 m)")]:
            trials = summary[key]
            avg_pos_rmse = sum(r["pos_rmse"] for r in trials) / len(trials)
            avg_head_rmse = sum(r["head_rmse"] for r in trials) / len(trials)
            avg_final_pos = sum(r["final_pos_err"] for r in trials) / len(trials)
            avg_final_head = sum(r["final_head_err"] for r in trials) / len(trials)
            conv_times = [r["conv_time"] for r in trials if r["conv_time"] is not None]
            avg_conv = f"{sum(conv_times)/len(conv_times):.2f} s" if conv_times else "미수렴"
            false_cnt = sum(1 for r in trials if r["false_conv"])

            print(f"{title_kr}")
            print(f"   - 평균 위치 RMSE     : {avg_pos_rmse:.4f} m (최종 위치 오차 평균: {avg_final_pos:.4f} m)")
            print(f"   - 평균 방향 RMSE     : {avg_head_rmse:.4f} deg (최종 방향 오차 평균: {avg_final_head:.4f} deg)")
            print(f"   - 평균 수렴 시간     : {avg_conv} (성공 시행 {len(conv_times)}/10회)")
            print(f"   - 잘못된 수렴 횟수   : {false_cnt} / 10 회\n")

        # 대표 시드(seed=0) 결과 시각화
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=200)
        t_list = [i * 0.1 for i in range(151)]

        draw_grid_map(axes[0], map_a, f"지도 A 주행 및 추정 궤적 ({init_mode}, seed=0)")
        axes[0].plot([p[0] for p in sample_res["landmark"]["true_states"]],
                     [p[1] for p in sample_res["landmark"]["true_states"]], "k-", lw=2.2, label="실제 궤적")
        axes[0].plot([p[0] for p in sample_res["landmark"]["est_traj"]],
                     [p[1] for p in sample_res["landmark"]["est_traj"]], "r--", lw=1.7, label="추정 궤적 (랜드마크)")
        axes[0].plot([p[0] for p in sample_res["scan"]["est_traj"]],
                     [p[1] for p in sample_res["scan"]["est_traj"]], "b-.", lw=1.8, label="추정 궤적 (360° 스캔)")
        axes[0].legend(loc="upper left", fontsize=8)

        axes[1].plot(t_list, sample_res["landmark"]["pos_err_list"], "r--", lw=1.7, label="랜드마크 위치 오차")
        axes[1].plot(t_list, sample_res["scan"]["pos_err_list"], "b-", lw=1.8, label="360° 스캔 위치 오차")
        axes[1].axhline(0.50, color="#64748B", linestyle=":", lw=1.2, label="수렴 기준 (0.50 m)")
        axes[1].set_title("시간에 따른 위치 추정 오차 [m]", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("시간 [s]")
        axes[1].set_ylabel("위치 오차 [m]")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8)

        axes[2].plot(t_list, sample_res["landmark"]["head_err_list"], "r--", lw=1.7, label="랜드마크 방향 오차")
        axes[2].plot(t_list, sample_res["scan"]["head_err_list"], "b-", lw=1.8, label="360° 스캔 방향 오차")
        axes[2].axhline(15.0, color="#64748B", linestyle=":", lw=1.2, label="수렴 기준 (15.0°)")
        axes[2].set_title("시간에 따른 방향 추정 오차 [deg]", fontsize=11, fontweight="bold")
        axes[2].set_xlabel("시간 [s]")
        axes[2].set_ylabel("방향 오차 [deg]")
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(f"fig_2_1_mapA_{init_mode}.png")
        plt.close()


if __name__ == "__main__":
    experiment_2_1_compare()
    print("저장 완료 : fig_2_1_mapA_random.png, fig_2_1_mapA_local.png")
