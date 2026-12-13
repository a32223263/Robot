"""
로봇공학개론 - 문제 1-1 : Localization 전용 코드
"""

import math
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 한글 폰트 설정
plt.rc('font', family='Malgun Gothic')  # 맑은 고딕
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# [보고서 I-1] 격자 지도와 좌표계 (GridMap 클래스)
# ==============================================================================
class GridMap:
    def __init__(self, map_name="A", block_corridor=False):
        """
        map_name : "A" 또는 "B"
        block_corridor : 지도 B의 가변 장애물(i=8, j=2~4) 차단 여부 (문제 1-1은 False, 이후 문제에서 True 활용)
        """
        self.width = 18   # 가로 18칸 (i = 0 ~ 17)
        self.height = 12  # 세로 12칸 (j = 0 ~ 11)
        self.map_name = map_name

        # 0 : 자유 공간(통과 가능), 1 : 장애물(점유 공간)
        self.grid = [[0 for _ in range(self.height)] for _ in range(self.width)]

        if map_name == "A":
            # [보고서 I-1 표] 지도 A 고정 장애물 셀
            for i in range(7, 11):      # i = 7 ~ 10
                for j in range(5, 8):   # j = 5 ~ 7
                    self.grid[i][j] = 1
            for i in range(12, 15):     # i = 12 ~ 14
                for j in range(7, 9):   # j = 7 ~ 8
                    self.grid[i][j] = 1

            # 출발 자세와 목표 자세 (x, y, theta_deg)
            self.starts = {"P1": (2.5, 3.5, 0.0)}
            self.goal = (16.5, 3.5, 0.0)

            # 랜드마크 좌표 (통과 가능)
            self.landmarks = {
                "L1": (4.5, 2.5),
                "L2": (8.5, 4.5),
                "L3": (12.5, 2.5),
                "L4": (16.5, 5.5),
            }

        elif map_name == "B":
            # [보고서 I-1 표] 지도 B 고정 장애물 셀 : i = 8, j in {0, 1, 5, 6, 7, 11}
            for j in [0, 1, 5, 6, 7, 11]:
                self.grid[8][j] = 1

            # 가변 장애물 셀 : i = 8, j in {2, 3, 4} (문제 1-1에서는 개방 상태)
            if block_corridor:
                for j in [2, 3, 4]:
                    self.grid[8][j] = 1

            # 출발 후보 2곳과 목표 자세
            self.starts = {
                "P1": (2.5, 3.5, 0.0),
                "P2": (2.5, 8.5, 0.0),
            }
            self.goal = (16.5, 3.5, 0.0)

            # 랜드마크 좌표
            self.landmarks = {
                "L1": (7.5, 2.5),
                "L2": (7.5, 10.5),
                "L3": (12.5, 4.5),
                "L4": (15.5, 9.5),
            }
        else:
            raise ValueError("map_name은 'A' 또는 'B'만 가능합니다.")

    def cell_to_world(self, i, j):
        """[보고서 I-1 수식] 셀 인덱스 (i, j) -> 실제 중심 좌표 (i + 0.5, j + 0.5)"""
        return (i + 0.5, j + 0.5)

    def world_to_cell(self, x, y):
        """실제 연속 좌표 (x, y) -> 격자 인덱스 (i, j)"""
        return int(math.floor(x)), int(math.floor(y))

    def is_occupied(self, x, y):
        """
        [보고서 I-1 점유 규칙]
        지도 경계(0 <= x <= 18, 0 <= y <= 12) 밖이거나 장애물 셀이면 True(점유 공간) 반환
        """
        if x < 0.0 or x >= self.width or y < 0.0 or y >= self.height:
            return True
        i, j = self.world_to_cell(x, y)
        return self.grid[i][j] == 1


# ==============================================================================
# [보고서 I-2 & II-1] 차량 기구학(Bicycle Model), 충돌 검사, 거리 센서 (Robot 클래스)
# ==============================================================================
def clip(val, min_val, max_val):
    """[보고서 I-2] 입력 한계값 적용 함수 clip(x, a, b)"""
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

        # [보고서 I-2] 차체 제원
        self.L = 1.0           # 축거 L = 1.0 m
        self.width = 0.7       # 폭 = 0.7 m
        self.front_len = 1.3   # 뒤차축 기준 앞 1.3 m
        self.rear_len = 0.3    # 뒤차축 기준 뒤 0.3 m

        # [보고서 I-2 & II-1] 잡음 표준편차 및 센서 한계 설정
        self.speed_noise = 0.10              # 속도 잡음 sigma_v = 0.10 m/s
        self.steer_noise = math.radians(2.0) # 조향각 잡음 sigma_delta = 2 deg
        self.sense_noise = 0.40              # 센서 거리 잡음 sigma_z = 0.4 m
        self.max_sense_range = 4.0           # 센서 최대 감지 거리 = 4.0 m

    def set(self, new_x, new_y, new_theta):
        self.x = float(new_x)
        self.y = float(new_y)
        self.theta = float(new_theta)

    def move(self, v, delta, dt=0.1, add_noise=True):
        """
        [보고서 I-2] Simple Bicycle Model을 이용한 0.1 s 단위 차량 자세 갱신
        - v : 전진 속도 명령 [m/s] (0 <= v <= 1.0)
        - delta : 앞바퀴 조향각 명령 [rad] (-35 deg <= delta <= 35 deg)
        """
        max_steer = math.radians(35.0)

        # 1) 독립 Gaussian 잡음 및 입력 한계(clip) 적용
        if add_noise:
            if v == 0.0:
                # 정지 명령(v = 0)에서는 속도 잡음을 적용하지 않고 v = 0 유지
                v_real = 0.0
            else:
                v_real = clip(v + random.gauss(0.0, self.speed_noise), 0.0, 1.0)
            delta_real = clip(delta + random.gauss(0.0, self.steer_noise), -max_steer, max_steer)
        else:
            v_real = clip(v, 0.0, 1.0)
            delta_real = clip(delta, -max_steer, max_steer)

        # 2) Simple Bicycle Model 자세 갱신 방정식
        x_next = self.x + (v_real * math.cos(self.theta)) * dt
        y_next = self.y + (v_real * math.sin(self.theta)) * dt
        theta_next = self.theta + (v_real * math.tan(delta_real) / self.L) * dt

        # 각도를 [-pi, pi] 범위로 정규화
        theta_next = (theta_next + math.pi) % (2.0 * math.pi) - math.pi

        next_robot = Robot(x_next, y_next, theta_next)
        return next_robot

    def get_corners(self):
        """
        [보고서 I-2] 차체 네 꼭짓점의 실제 지도 좌표 계산 (2차원 회전 변환)
        ① 앞쪽 왼쪽 (+1.3, +0.35), ② 앞쪽 오른쪽 (+1.3, -0.35)
        ③ 뒤쪽 왼쪽 (-0.3, +0.35), ④ 뒤쪽 오른쪽 (-0.3, -0.35)
        """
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
        """
        [보고서 I-2] 차체 직사각형 영역이 지도 경계를 벗어나거나 장애물 셀과 겹치는지 검사
        (차체 내부를 0.1m 간격으로 촘촘히 회전 변환하여 점유 셀 진입 여부를 직관적으로 확인)
        """
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)

        # 뒤차축 기준 x방향 [-0.3 ~ +1.3], y방향 [-0.35 ~ +0.35] 영역 검사
        dx_list = [-0.3, 0.0, 0.3, 0.6, 0.9, 1.3]
        dy_list = [-0.35, -0.175, 0.0, 0.175, 0.35]

        for dx in dx_list:
            for dy in dy_list:
                px = self.x + dx * cos_t - dy * sin_t
                py = self.y + dx * sin_t + dy * cos_t
                if grid_map.is_occupied(px, py):
                    return True  # 충돌 발생
        return False  # 안전

    def sense(self, grid_map, add_noise=True):
        """
        [보고서 II-1. (a) 센서 모델]
        최대 감지 반경 4.0 m 이내의 랜드마크에 대해 ID별 거리 z_m = d_m + nu_m 반환
        """
        Z = {}  # 예: {"L1": 2.31, "L2": 3.85}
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
        """
        [보고서 II-3. (2) 측정 갱신 단계]
        관측된 랜드마크 집합 Z에 대한 현재 입자의 우도 계산
        """
        prob = 1.0
        for lm_id, z_m in Z.items():
            xm, ym = grid_map.landmarks[lm_id]
            d_hat = math.sqrt((self.x - xm) ** 2 + (self.y - ym) ** 2)

            if d_hat <= self.max_sense_range:
                prob *= self.Gaussian(d_hat, self.sense_noise, z_m)
            else:
                # 실제 센서는 4.0 m 이내에서 감지했으나 입자는 4.0 m 밖에 있으므로 모순 -> 극소 가중치 부여
                prob *= 1e-12
        return prob


# ==============================================================================
# [보고서 II-2 ~ II-4] Particle Filter 클래스
# ==============================================================================
class ParticleFilter:
    def __init__(self, grid_map, num_particles=400, init_mode="local"):
        """
        num_particles : 입자 개수 N
        init_mode : "random" (전체 랜덤 초기화) 또는 "local" (출발 후보 주변 초기화)
        """
        self.grid_map = grid_map
        self.N = num_particles
        self.particles = []
        self.weights = [1.0 / self.N] * self.N
        self.initialize(init_mode)

    def initialize(self, init_mode):
        """[보고서 II-2. (b) 입자 초기화]"""
        self.particles = []

        if init_mode == "random":
            # (1) 전체 랜덤 초기화 : 지도 전체 자유 공간에 균일 무작위 배치
            while len(self.particles) < self.N:
                rx = random.uniform(0.0, self.grid_map.width)
                ry = random.uniform(0.0, self.grid_map.height)
                if not self.grid_map.is_occupied(rx, ry):
                    rtheta = random.uniform(-math.pi, math.pi)
                    self.particles.append(Robot(rx, ry, rtheta))

        elif init_mode == "local":
            # (2) 출발 후보 주변 초기화 : dx, dy in [-0.25, +0.25], dtheta in [-5 deg, +5 deg]
            # 지도 A는 P1에 N개, 지도 B는 P1과 P2에 각각 N/2개씩 동일 수 배정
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

        # 초기 가중치는 모두 동일하게 1 / N 부여
        self.weights = [1.0 / self.N] * self.N

    def predict(self, v, delta, dt=0.1):
        """[보고서 II-3. (1) 예측 단계 (0.1 s 주기)]"""
        moved_particles = []
        for p in self.particles:
            moved_particles.append(p.move(v, delta, dt=dt, add_noise=True))
        self.particles = moved_particles

    def update(self, Z):
        """
        [보고서 II-3. (2) 측정 갱신 및 (3) 리샘플링 (0.2 s 주기)]
        - 관측이 없는 경우(Z가 비어있음) : 기존 가중치를 유지하고 리샘플링을 수행하지 않음
        """
        if len(Z) == 0:
            return  # [보고서 II-5] 관측이 없는 경우 가중치 유지

        # 1) 각 입자의 가중치 갱신 (지도 밖이나 장애물 위 입자는 0에 가까운 가중치 부여)
        new_weights = []
        for k in range(self.N):
            p = self.particles[k]
            if self.grid_map.is_occupied(p.x, p.y):
                w = 1e-15
            else:
                w = self.weights[k] * p.measurement_prob(Z, self.grid_map)
            new_weights.append(w)

        # 2) 가중치 정규화 (합이 1이 되도록)
        total_w = sum(new_weights)
        if total_w <= 0.0:
            self.weights = [1.0 / self.N] * self.N
            return
        self.weights = [w / total_w for w in new_weights]

        # 3) Low-Variance Resampling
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
        """[보고서 II-3. (3)] 입자들의 가중 평균으로 현재 추정 자세 (x_hat, y_hat, theta_hat) 산출"""
        x_hat = sum(w * p.x for w, p in zip(self.weights, self.particles))
        y_hat = sum(w * p.y for w, p in zip(self.weights, self.particles))
        # 각도 평균 시 -180도/+180도 경계 오차 방지를 위한 벡터 가중 평균
        sin_sum = sum(w * math.sin(p.theta) for w, p in zip(self.weights, self.particles))
        cos_sum = sum(w * math.cos(p.theta) for w, p in zip(self.weights, self.particles))
        theta_hat = math.atan2(sin_sum, cos_sum)
        return x_hat, y_hat, theta_hat

    def get_map_b_candidate_ratio(self):
        """[보고서 II-4. (c)] 지도 B에서 P1(y < 6.0) vs P2(y >= 6.0) 후보군별 가중치 합계 계산"""
        p1_ratio = sum(w for w, p in zip(self.weights, self.particles) if p.y < 6.0)
        p2_ratio = sum(w for w, p in zip(self.weights, self.particles) if p.y >= 6.0)
        return p1_ratio, p2_ratio


# ==============================================================================
# [실행 및 시각화] 문제 1-1 실험 시나리오
# ==============================================================================
def draw_grid_map(ax, grid_map, title):
    """격자 지도, 장애물, 랜드마크, 출발점을 그리는 보조 함수"""
    ax.set_xlim(0, grid_map.width)
    ax.set_ylim(0, grid_map.height)
    ax.set_xticks(range(0, grid_map.width + 1, 1))
    ax.set_yticks(range(0, grid_map.height + 1, 1))
    ax.grid(True, color="#CCCCCC", linewidth=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(title, fontsize=11, fontweight="bold")

    # 장애물 셀 표시
    for i in range(grid_map.width):
        for j in range(grid_map.height):
            if grid_map.grid[i][j] == 1:
                ax.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor="#1E293B"))

    # 랜드마크 표시
    for lm_id, (xm, ym) in grid_map.landmarks.items():
        ax.scatter(xm, ym, c="#F59E0B", s=120, zorder=5)
        ax.text(xm, ym + 0.35, lm_id, fontsize=9, fontweight="bold", ha="center", color="#92400E")

    # 출발점 표시
    for s_id, (sx, sy, _) in grid_map.starts.items():
        ax.scatter(sx, sy, c="#2563EB", marker=">", s=110, zorder=6)
        ax.text(sx, sy - 0.55, s_id, fontsize=9, fontweight="bold", ha="center", color="#1D4ED8")


def experiment_1_1_map_a(seed=42):
    random.seed(seed)
    map_a = GridMap("A")
    true_robot = Robot(2.5, 3.5, 0.0)

    pf_random = ParticleFilter(map_a, num_particles=2000, init_mode="random")
    pf_local = ParticleFilter(map_a, num_particles=400, init_mode="local")

    dt = 0.1
    total_steps = 150

    true_traj = []
    est_random_traj = []
    est_local_traj = []
    err_random_list = []
    err_local_list = []
    random_snapshots = {}

    for step in range(total_steps + 1):
        t = round(step * dt, 1)

        if step in [0, 30, 80]:
            random_snapshots[t] = [(p.x, p.y) for p in pf_random.particles]

        rx, ry, _ = pf_random.estimate_pose()
        lx, ly, _ = pf_local.estimate_pose()

        true_traj.append((true_robot.x, true_robot.y))
        if step >= 2:
            est_random_traj.append((rx, ry))
        est_local_traj.append((lx, ly))

        err_random_list.append(math.sqrt((rx - true_robot.x) ** 2 + (ry - true_robot.y) ** 2))
        err_local_list.append(math.sqrt((lx - true_robot.x) ** 2 + (ly - true_robot.y) ** 2))

        if step == total_steps:
            break

        v_cmd = 0.8
        delta_cmd = math.radians(4.0) * math.sin(0.4 * t)

        true_robot = true_robot.move(v_cmd, delta_cmd, dt=dt, add_noise=True)
        pf_random.predict(v_cmd, delta_cmd, dt=dt)
        pf_local.predict(v_cmd, delta_cmd, dt=dt)

        if (step + 1) % 2 == 0:
            Z = true_robot.sense(map_a, add_noise=True)
            pf_random.update(Z)
            pf_local.update(Z)

    rmse_random = math.sqrt(sum(e ** 2 for e in err_random_list) / len(err_random_list))
    rmse_local = math.sqrt(sum(e ** 2 for e in err_local_list) / len(err_local_list))
    print("=== [실험 1 : 지도 A 초기화 방법 비교 결과] ===")
    print(f"1) 전체 랜덤 초기화 위치 RMSE : {rmse_random:.4f} m (최종 오차: {err_random_list[-1]:.4f} m)")
    print(f"2) P1 주변 초기화 위치 RMSE   : {rmse_local:.4f} m (최종 오차: {err_local_list[-1]:.4f} m)\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    draw_grid_map(axes[0], map_a, "(a) 지도 A : 파티클 분포 및 주행 궤적")

    colors = {0.0: "#94A3B8", 3.0: "#F97316", 8.0: "#8B5CF6"}
    for t_snap, pts in random_snapshots.items():
        axes[0].scatter([p[0] for p in pts], [p[1] for p in pts], s=10, alpha=0.45,
                        color=colors[t_snap], label=f"랜덤 파티클 (t={t_snap}초)")

    axes[0].plot([p[0] for p in true_traj], [p[1] for p in true_traj], "k-", lw=2.0, label="실제 궤적")
    axes[0].plot([p[0] for p in est_random_traj], [p[1] for p in est_random_traj], "r--", lw=1.6, label="추정 궤적 (전체 랜덤)")
    axes[0].plot([p[0] for p in est_local_traj], [p[1] for p in est_local_traj], "g:", lw=2.0, label="추정 궤적 (P1 주변)")
    axes[0].legend(loc="upper left", fontsize=7.5)

    t_list = [i * dt for i in range(total_steps + 1)]
    axes[1].plot(t_list, err_random_list, "r-", lw=1.8, label="전체 랜덤 초기화 오차")
    axes[1].plot(t_list, err_local_list, "g--", lw=1.8, label="P1 주변 초기화 오차")
    axes[1].set_title("(b) 시간에 따른 위치 추정 오차 비교", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("시간 [s]")
    axes[1].set_ylabel("위치 오차 [m]")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("fig_1_1_mapA.png")
    plt.close()


def experiment_1_1_map_b(seed=42):
    map_b = GridMap("B", block_corridor=False)
    dt = 0.1
    total_steps = 80

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=200)
    print("=== [실험 2 : 지도 B 전역 위치추정(P1 vs P2 판별) 결과] ===")

    for row_idx, true_start_name in enumerate(["P1", "P2"]):
        random.seed(seed + row_idx)
        sx, sy, stheta_deg = map_b.starts[true_start_name]
        true_robot = Robot(sx, sy, math.radians(stheta_deg))

        pf = ParticleFilter(map_b, num_particles=1000, init_mode="local")

        true_traj = []
        est_traj = []
        t_list = []
        p1_prob_list = []
        p2_prob_list = []
        detected_step_info = None
        particle_snapshots = {}

        for step in range(total_steps + 1):
            t = round(step * dt, 1)
            if step in [0, 34, 60]:
                particle_snapshots[t] = [(p.x, p.y) for p in pf.particles]

            x_hat, y_hat, _ = pf.estimate_pose()
            p1_r, p2_r = pf.get_map_b_candidate_ratio()

            true_traj.append((true_robot.x, true_robot.y))
            est_traj.append((x_hat, y_hat))
            t_list.append(t)
            p1_prob_list.append(p1_r * 100.0)
            p2_prob_list.append(p2_r * 100.0)

            if step == total_steps:
                break

            v_slow = 0.4
            delta_zero = 0.0
            true_robot = true_robot.move(v_slow, delta_zero, dt=dt, add_noise=True)
            pf.predict(v_slow, delta_zero, dt=dt)

            if (step + 1) % 2 == 0:
                Z = true_robot.sense(map_b, add_noise=True)
                if len(Z) > 0 and detected_step_info is None:
                    detected_step_info = (t, round(true_robot.x, 2), list(Z.keys()))
                pf.update(Z)

        final_p1, final_p2 = pf.get_map_b_candidate_ratio()
        predicted_start = "P1" if final_p1 > final_p2 else "P2"
        print(f"실제 출발 : {true_start_name} -> 최종 판별 : {predicted_start} "
              f"(P1 비율 : {final_p1*100:.1f}%, P2 비율 : {final_p2*100:.1f}%) | "
              f"최초 감지 시점 : t={detected_step_info[0]}s, x={detected_step_info[1]}m, 감지 ID={detected_step_info[2]}")

        ax_map = axes[row_idx, 0]
        draw_grid_map(ax_map, map_b, f"지도 B (실제 출발 = {true_start_name}) : 파티클 분포 및 궤적")
        snap_colors = {0.0: "#94A3B8", 3.4: "#F97316", 6.0: "#10B981"}
        for t_s, pts in particle_snapshots.items():
            ax_map.scatter([p[0] for p in pts], [p[1] for p in pts], s=12, alpha=0.55,
                           color=snap_colors[t_s], label=f"파티클 (t={t_s}초)")
        ax_map.plot([p[0] for p in true_traj], [p[1] for p in true_traj], "k-", lw=2.0, label="실제 궤적")
        ax_map.plot([p[0] for p in est_traj], [p[1] for p in est_traj], "r--", lw=1.8, label="추정 궤적")
        ax_map.legend(loc="center right", fontsize=7.5)

        ax_prob = axes[row_idx, 1]
        ax_prob.plot(t_list, p1_prob_list, "b-o", markersize=3, lw=1.8, label="후보 P1 파티클 비율 [%]")
        ax_prob.plot(t_list, p2_prob_list, "m--s", markersize=3, lw=1.8, label="후보 P2 파티클 비율 [%]")
        ax_prob.set_title(f"지도 B (실제 출발 = {true_start_name}) : 출발 후보 가중치 비율 변화", fontsize=11, fontweight="bold")
        ax_prob.set_xlabel("시간 [s]")
        ax_prob.set_ylabel("파티클 비율 [%]")
        ax_prob.set_ylim(-5, 108)
        ax_prob.grid(True, linestyle="--", alpha=0.5)
        ax_prob.legend(loc="center right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("fig_1_1_mapB.png")
    plt.close()


if __name__ == "__main__":
    experiment_1_1_map_a(seed=42)
    experiment_1_1_map_b(seed=42)
    print("\n저장 완료: fig_1_1_mapA.png, fig_1_1_mapB.png")