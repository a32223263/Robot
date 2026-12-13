"""
로봇공학개론 - 문제 1-2 : Planning & Navigation 전용 코드
"""

import heapq
import math
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 한글 폰트 설정
plt.rc('font', family='Malgun Gothic')  # 맑은 고딕
plt.rcParams["axes.unicode_minus"] = False


# ==============================================================================
# [보고서 I-1] 격자 지도와 좌표계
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
# [보고서 I-2 & II-1] 차량 기구학(Bicycle Model), 충돌/여유 검사, 거리 센서
# ==============================================================================
def clip(val, min_val, max_val):
    if val < min_val:
        return min_val
    elif val > max_val:
        return max_val
    return val


class Robot:
    def __init__(self, x=0.0, y=0.0, theta=0.0):
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

        # 차체 제원
        self.L = 1.0           # 축거 L = 1.0 m
        self.width = 0.7       # 폭 = 0.7 m
        self.front_len = 1.3   # 뒤차축 기준 앞 1.3 m
        self.rear_len = 0.3    # 뒤차축 기준 뒤 0.3 m

        # 잡음 표준편차 및 센서 한계
        self.speed_noise = 0.10              # sigma_v = 0.10 m/s
        self.steer_noise = math.radians(2.0) # sigma_delta = 2 deg
        self.sense_noise = 0.40              # sigma_z = 0.4 m
        self.max_sense_range = 4.0           # 최대 감지 거리 = 4.0 m

    def set(self, new_x, new_y, new_theta):
        self.x = float(new_x)
        self.y = float(new_y)
        self.theta = float(new_theta)

    def move(self, v, delta, dt=0.1, add_noise=True):
        """Simple Bicycle Model을 이용한 0.1 s 단위 차량 자세 갱신"""
        max_steer = math.radians(35.0)

        if add_noise:
            if v == 0.0:
                v_real = 0.0  # 정지 명령(v=0) 시 속도 잡음 미적용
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
        """차체 네 꼭짓점의 실제 지도 좌표 계산 (2차원 회전 변환)"""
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

    def _get_body_boundary_points(self):
        """차체 테두리(4개 변) 위 표본점들을 지도 좌표로 회전 변환하여 반환"""
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        pts = []
        # 앞/뒤 변 (dx = +1.3, -0.3) 및 좌/우 변 (dy = +0.35, -0.35)을 0.05m 간격으로 샘플링
        for k in range(33):  # -0.3 ~ +1.3 (길이 1.6m / 32 = 0.05m)
            dx = -0.3 + 0.05 * k
            for dy in (-0.35, 0.35):
                pts.append((self.x + dx * cos_t - dy * sin_t, self.y + dx * sin_t + dy * cos_t))
        for k in range(15):  # -0.35 ~ +0.35 (폭 0.7m / 14 = 0.05m)
            dy = -0.35 + 0.05 * k
            for dx in (-0.3, 1.3):
                pts.append((self.x + dx * cos_t - dy * sin_t, self.y + dx * sin_t + dy * cos_t))
        return pts

    def check_collision(self, grid_map):
        """차체 외곽이 지도 경계를 벗어나거나 장애물 셀과 겹치는지 검사"""
        for px, py in self._get_body_boundary_points():
            if grid_map.is_occupied(px, py):
                return True
        return False

    def get_min_clearance(self, grid_map):
        """[보고서 III-3 & III-5] 현재 차체 외곽에서 가장 가까운 장애물·벽까지의 최소 여유 거리 [m]"""
        min_dist = float("inf")
        for px, py in self._get_body_boundary_points():
            # 1) 지도 경계(x=0, x=18, y=0, y=12)까지의 여유 거리
            wall_dist = min(px - 0.0, grid_map.width - px, py - 0.0, grid_map.height - py)
            if wall_dist < min_dist:
                min_dist = wall_dist

            # 2) 모든 점유(장애물) 셀 [i, i+1] x [j, j+1]까지의 최단 거리
            for i in range(grid_map.width):
                for j in range(grid_map.height):
                    if grid_map.grid[i][j] == 1:
                        dx_cell = max(i - px, 0.0, px - (i + 1.0))
                        dy_cell = max(j - py, 0.0, py - (j + 1.0))
                        cell_dist = math.sqrt(dx_cell ** 2 + dy_cell ** 2)
                        if cell_dist < min_dist:
                            min_dist = cell_dist
        return min_dist

    def sense(self, grid_map, add_noise=True):
        """최대 감지 반경 4.0 m 이내의 랜드마크에 대해 ID별 거리 z_m 반환"""
        Z = {}
        for lm_id, (xm, ym) in grid_map.landmarks.items():
            d_m = math.sqrt((self.x - xm) ** 2 + (self.y - ym) ** 2)
            if d_m <= self.max_sense_range:
                noise = random.gauss(0.0, self.sense_noise) if add_noise else 0.0
                Z[lm_id] = max(0.0, d_m + noise)
        return Z

    def Gaussian(self, mu, sigma, x):
        return math.exp(-((mu - x) ** 2) / (sigma ** 2) / 2.0) / math.sqrt(2.0 * math.pi * (sigma ** 2))

    def measurement_prob(self, Z, grid_map):
        prob = 1.0
        for lm_id, z_m in Z.items():
            xm, ym = grid_map.landmarks[lm_id]
            d_hat = math.sqrt((self.x - xm) ** 2 + (self.y - ym) ** 2)
            if d_hat <= self.max_sense_range:
                prob *= self.Gaussian(d_hat, self.sense_noise, z_m)
            else:
                prob *= 1e-12
        return prob


# ==============================================================================
# [보고서 II] Particle Filter 클래스 (1-1.py와 동일)
# ==============================================================================
class ParticleFilter:
    def __init__(self, grid_map, num_particles=400, init_mode="local"):
        self.grid_map = grid_map
        self.N = num_particles
        self.particles = []
        self.weights = [1.0 / self.N] * self.N
        self.initialize(init_mode)

    def initialize(self, init_mode):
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
        self.particles = [p.move(v, delta, dt=dt, add_noise=True) for p in self.particles]

    def update(self, Z):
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

        # Low-Variance Resampling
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
        x_hat = sum(w * p.x for w, p in zip(self.weights, self.particles))
        y_hat = sum(w * p.y for w, p in zip(self.weights, self.particles))
        sin_sum = sum(w * math.sin(p.theta) for w, p in zip(self.weights, self.particles))
        cos_sum = sum(w * math.cos(p.theta) for w, p in zip(self.weights, self.particles))
        theta_hat = math.atan2(sin_sum, cos_sum)
        return x_hat, y_hat, theta_hat


# ==============================================================================
# [보고서 III-2 & III-3] A* 격자 경로 계획, Smoothing, 곡률 및 충돌 검증
# ==============================================================================
def astar_search(grid_map, start_cell, goal_cell):
    """
    [보고서 III-2. (a)] 4방향 격자 A* 탐색 (Manhattan 휴리스틱: h = |i - i_g| + |j - j_g|)
    """
    open_list = []
    heapq.heappush(open_list, (0, 0, start_cell))
    came_from = {start_cell: None}
    g_score = {start_cell: 0}

    # 상하좌우 4방향 이동 (비용 = 1)
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    while open_list:
        f_curr, g_curr, curr = heapq.heappop(open_list)
        if curr == goal_cell:
            cell_path = []
            node = curr
            while node is not None:
                cell_path.append(node)
                node = came_from[node]
            cell_path.reverse()
            return [grid_map.cell_to_world(i, j) for (i, j) in cell_path]

        if g_curr > g_score.get(curr, float("inf")):
            continue

        for di, dj in directions:
            ni, nj = curr[0] + di, curr[1] + dj
            if ni < 0 or ni >= grid_map.width or nj < 0 or nj >= grid_map.height:
                continue
            if grid_map.grid[ni][nj] == 1:
                continue

            new_g = g_curr + 1
            if new_g < g_score.get((ni, nj), float("inf")):
                came_from[(ni, nj)] = curr
                g_score[(ni, nj)] = new_g
                h = abs(ni - goal_cell[0]) + abs(nj - goal_cell[1])
                heapq.heappush(open_list, (new_g + h, new_g, (ni, nj)))

    return None


def smooth_path(path, weight_data=0.5, weight_smooth=0.25, tolerance=1e-5, fix_tail_count=3):
    """
    [보고서 III-3. (b)] 수업 시간 Gradient Descent 경로 평활화 알고리즘
    - fix_tail_count=3 : 접근 경유점(14.5, 3.5) ~ 목표 G(16.5, 3.5) 구간을 고정하여 최종 진입각 0도 보장
    """
    newpath = [[pt[0], pt[1]] for pt in path]
    if len(newpath) <= fix_tail_count + 1:
        return [(pt[0], pt[1]) for pt in newpath]

    change = tolerance
    while change >= tolerance:
        change = 0.0
        for i in range(1, len(path) - fix_tail_count):
            for k in range(2):
                aux = newpath[i][k]
                newpath[i][k] += weight_data * (path[i][k] - newpath[i][k])
                newpath[i][k] += weight_smooth * (newpath[i - 1][k] + newpath[i + 1][k] - 2.0 * newpath[i][k])
                change += abs(aux - newpath[i][k])

    return [(pt[0], pt[1]) for pt in newpath]


def resample_and_validate_path(path, grid_map, max_step=0.05):
    """
    [보고서 III-3. (b)] 0.10 m 이하 간격(기본 0.05 m)으로 재표본화 후 차체 외곽 충돌 및 곡률 검사
    - 곡률 제한 : |kappa| <= tan(35 deg) / 1.0 = 0.7002 m^-1
    """
    max_curvature_limit = math.tan(math.radians(35.0)) / 1.0  # 약 0.7002 m^-1

    # 1) 0.10 m 이하(0.05 m) 간격으로 경로점 재표본화
    sampled_pts = [path[0]]
    for idx in range(len(path) - 1):
        x1, y1 = path[idx]
        x2, y2 = path[idx + 1]
        seg_len = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if seg_len < 1e-9:
            continue
        num_sub = max(1, int(math.ceil(seg_len / max_step)))
        for s in range(1, num_sub + 1):
            ratio = s / num_sub
            sampled_pts.append((x1 + ratio * (x2 - x1), y1 + ratio * (y2 - y1)))

    # 2) 각 표본점에서의 접선 방향각 계산
    headings = []
    for k in range(len(sampled_pts)):
        if k < len(sampled_pts) - 1:
            dx = sampled_pts[k + 1][0] - sampled_pts[k][0]
            dy = sampled_pts[k + 1][1] - sampled_pts[k][1]
        else:
            dx = sampled_pts[k][0] - sampled_pts[k - 1][0]
            dy = sampled_pts[k][1] - sampled_pts[k - 1][1]
        headings.append(math.atan2(dy, dx))

    # 3) 차체 외곽 충돌, 최소 장애물 여유 거리, 세 점 외접원 곡률 검사
    temp_robot = Robot()
    has_collision = False
    min_clearance = float("inf")
    max_curvature = 0.0

    for k in range(len(sampled_pts)):
        temp_robot.set(sampled_pts[k][0], sampled_pts[k][1], headings[k])
        if temp_robot.check_collision(grid_map):
            has_collision = True
        clr = temp_robot.get_min_clearance(grid_map)
        if clr < min_clearance:
            min_clearance = clr

        if 0 < k < len(sampled_pts) - 1:
            x0, y0 = sampled_pts[k - 1]
            x1, y1 = sampled_pts[k]
            x2, y2 = sampled_pts[k + 1]
            a = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            b = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            c = math.sqrt((x2 - x0) ** 2 + (y2 - y0) ** 2)
            if a * b * c > 1e-12:
                area2 = abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
                kappa = (2.0 * area2) / (a * b * c)
                if kappa > max_curvature:
                    max_curvature = kappa

    is_valid = (not has_collision) and (max_curvature <= max_curvature_limit)
    return {
        "valid": is_valid,
        "sampled_pts": sampled_pts,
        "headings": headings,
        "max_curvature": max_curvature,
        "min_clearance": min_clearance,
        "has_collision": has_collision,
    }


def plan_and_validate(grid_map, start_pose, goal_pose):
    """
    [보고서 III-2 & III-3] 접근 경유점 기반 A* 탐색 및 조건 만족 시까지 Smoothing 자동 보정
    """
    start_cell = grid_map.world_to_cell(start_pose[0], start_pose[1])
    goal_cell = grid_map.world_to_cell(goal_pose[0], goal_pose[1])

    # 최종 방향각 0도를 보장하기 위한 목표 앞 접근 경유점 (목표 2칸 앞: (14, 3) -> (14.5, 3.5))
    approach_cell = (goal_cell[0] - 2, goal_cell[1])

    path_part1 = astar_search(grid_map, start_cell, approach_cell)
    path_part2 = astar_search(grid_map, approach_cell, goal_cell)
    if path_part1 is None or path_part2 is None:
        raise RuntimeError("유효한 A* 격자 경로를 찾지 못했습니다.")

    astar_path = path_part1 + path_part2[1:]

    # 곡률 또는 외곽 충돌 조건 위반 시 평활화 가중치(weight_smooth)를 단계적으로 낮추어 재검증
    for w_smooth in [0.25, 0.15, 0.05, 0.0]:
        smoothed = smooth_path(astar_path, weight_data=0.5, weight_smooth=w_smooth, fix_tail_count=3)
        val_result = resample_and_validate_path(smoothed, grid_map, max_step=0.05)
        if val_result["valid"]:
            return astar_path, smoothed, val_result

    return astar_path, smoothed, val_result


# ==============================================================================
# [보고서 III-4] PID 횡방향 오차 추종 제어기
# ==============================================================================
def compute_cross_track_error(x_hat, y_hat, theta_hat, sampled_pts, headings, closest_idx, lookahead=0.30):
    """
    [보고서 III-4. (c)] 추정 자세 (x_hat, y_hat, theta_hat) 기반 횡방향 오차(CTE) 계산
    """
    # 현재 위치에서 가장 가까운 경로 인덱스 갱신
    search_end = min(len(sampled_pts), closest_idx + 40)
    best_idx = closest_idx
    best_dist = float("inf")
    for idx in range(closest_idx, search_end):
        px, py = sampled_pts[idx]
        d = math.sqrt((x_hat - px) ** 2 + (y_hat - py) ** 2)
        if d < best_dist:
            best_dist = d
            best_idx = idx

    # 전방 주시 좌표 (Lookahead Point) 기준 횡방향 오차 산출
    lx = x_hat + lookahead * math.cos(theta_hat)
    ly = y_hat + lookahead * math.sin(theta_hat)

    la_end = min(len(sampled_pts), best_idx + 25)
    target_idx = best_idx
    best_la_dist = float("inf")
    for idx in range(best_idx, la_end):
        px, py = sampled_pts[idx]
        d = math.sqrt((lx - px) ** 2 + (ly - py) ** 2)
        if d < best_la_dist:
            best_la_dist = d
            target_idx = idx

    rx, ry = sampled_pts[target_idx]
    rtheta = headings[target_idx]

    # 경로 진행 방향 왼쪽으로 벗어나면 양수(+), 오른쪽으로 벗어나면 음수(-)
    cte = -(lx - rx) * math.sin(rtheta) + (ly - ry) * math.cos(rtheta)
    return cte, best_idx


# ==============================================================================
# [실행 및 시각화] 문제 1-2 실험 시나리오 (지도 A 주차 주행)
# ==============================================================================
def draw_grid_map(ax, grid_map, title):
    """격자 지도, 장애물, 랜드마크, 출발/목표점을 그리는 보조 함수 (1-1.py 확장)"""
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

    # 출발점 및 목표점 표시
    for s_id, (sx, sy, _) in grid_map.starts.items():
        ax.scatter(sx, sy, c="#2563EB", marker=">", s=110, zorder=6)
        ax.text(sx, sy - 0.55, s_id, fontsize=9, fontweight="bold", ha="center", color="#1D4ED8")

    gx, gy, _ = grid_map.goal
    ax.scatter(gx, gy, c="#059669", marker=">", s=130, zorder=6)
    ax.text(gx, gy - 0.55, "G", fontsize=9, fontweight="bold", ha="center", color="#047857")


def experiment_1_2_map_a(seed=42):
    random.seed(seed)
    map_a = GridMap("A")
    start_pose = map_a.starts["P1"]  # (2.5, 3.5, 0.0)
    goal_pose = map_a.goal           # (16.5, 3.5, 0.0)

    # 1) A* 경로 계획, Smoothing, 0.10m 이하 간격 곡률 및 차체 외곽 검증
    astar_path, smooth_path_pts, val_info = plan_and_validate(map_a, start_pose, goal_pose)
    sampled_pts = val_info["sampled_pts"]
    sampled_headings = val_info["headings"]

    # 2) 실제 차량 및 문제 1-1 파티클 필터 초기화
    true_robot = Robot(start_pose[0], start_pose[1], math.radians(start_pose[2]))
    pf = ParticleFilter(map_a, num_particles=400, init_mode="local")

    # 3) PID 조향 제어 파라미터 및 시뮬레이션 루프 (dt = 0.1 s, 최대 90.0 s)
    kp, kd, ki = 1.5, 0.40, 0.01
    max_steer = math.radians(35.0)
    dt = 0.1
    max_steps = 900

    cte_prev = 0.0
    cte_integral = 0.0
    closest_idx = 0

    true_traj = []
    est_traj = []
    collision_flag = False
    driven_min_clearance = float("inf")
    arrival_time = None

    for step in range(max_steps + 1):
        t = round(step * dt, 1)

        # 현재 파티클 필터 추정 자세 산출
        x_hat, y_hat, theta_hat = pf.estimate_pose()
        true_traj.append((true_robot.x, true_robot.y, true_robot.theta))
        est_traj.append((x_hat, y_hat, theta_hat))

        # 실제 차량 기준 충돌 및 최소 장애물 여유 기록
        if true_robot.check_collision(map_a):
            collision_flag = True
        curr_clr = true_robot.get_min_clearance(map_a)
        if curr_clr < driven_min_clearance:
            driven_min_clearance = curr_clr

        # 목표 G(16.5, 3.5, 0 deg) 도달 판정 (추정 자세 기준 제어 정지)
        dist_to_goal = math.sqrt((goal_pose[0] - x_hat) ** 2 + (goal_pose[1] - y_hat) ** 2)
        heading_err_est = (theta_hat - math.radians(goal_pose[2]) + math.pi) % (2.0 * math.pi) - math.pi

        if dist_to_goal <= 0.08 and abs(heading_err_est) <= math.radians(3.0):
            # 정지 명령 (v = 0 -> 속도 잡음 미적용)
            v_cmd = 0.0
            delta_cmd = 0.0
            arrival_time = t
            break

        # 횡방향 오차(CTE) 계산 및 PID 조향각 산출
        cte, closest_idx = compute_cross_track_error(
            x_hat, y_hat, theta_hat, sampled_pts, sampled_headings, closest_idx, lookahead=0.30
        )
        d_cte = (cte - cte_prev) / dt
        cte_integral = clip(cte_integral + cte * dt, -1.5, 1.5)
        cte_prev = cte

        delta_cmd = clip(-kp * cte - kd * d_cte - ki * cte_integral, -max_steer, max_steer)

        # 목표 근처 감속 프로파일 (1.5 m 이내에서 선형 감속)
        if dist_to_goal < 1.5:
            v_cmd = clip(0.55 * dist_to_goal, 0.15, 0.80)
        else:
            v_cmd = 0.80

        # 차량 이동 (0.1 s) 및 파티클 필터 예측
        true_robot = true_robot.move(v_cmd, delta_cmd, dt=dt, add_noise=True)
        pf.predict(v_cmd, delta_cmd, dt=dt)

        # 센서 관측 및 파티클 필터 갱신 (0.2 s 주기)
        if (step + 1) % 2 == 0:
            Z = true_robot.sense(map_a, add_noise=True)
            pf.update(Z)

    # 최종 목표 오차 계산 (실제 자세 기준)
    final_pos_err = math.sqrt((true_robot.x - goal_pose[0]) ** 2 + (true_robot.y - goal_pose[1]) ** 2)
    final_head_err_rad = (true_robot.theta - math.radians(goal_pose[2]) + math.pi) % (2.0 * math.pi) - math.pi
    final_head_err_deg = abs(math.degrees(final_head_err_rad))

    print("=== [문제 1-2 : 지도 A 경로 계획 및 PID 주차 주행 결과] ===")
    print(f"1) 계획 경로 최대 곡률       : {val_info['max_curvature']:.4f} m^-1 (허용 한계: 0.7002 m^-1)")
    print(f"2) 계획 경로 최소 장애물 여유: {val_info['min_clearance']:.4f} m")
    print(f"3) 실제 주행 최소 장애물 여유: {driven_min_clearance:.4f} m (충돌 여부: {collision_flag})")
    print(f"4) 주차 완료 시간            : {arrival_time} s (제한: 90.0 s 이내)")
    print(f"5) 최종 목표 위치 오차       : {final_pos_err:.4f} m (허용 기준: 0.25 m 이하)")
    print(f"6) 최종 목표 방향 오차       : {final_head_err_deg:.4f} deg (허용 기준: 10.0 deg 이하)")

    # 시각화 (A* 경로, 평활 경로, 실제 주행 궤적 및 차체 외곽)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    draw_grid_map(ax, map_a, "지도 A : A* 경로, 평활 경로 및 PID 실제 주행 궤적")

    ax.plot([p[0] for p in astar_path], [p[1] for p in astar_path], "b--", lw=2.0, label="A* 격자 경로")
    ax.plot([p[0] for p in smooth_path_pts], [p[1] for p in smooth_path_pts], "g-", lw=2.2, label="평활(Smoothed) 경로")
    ax.plot([p[0] for p in est_traj], [p[1] for p in est_traj], "c:", lw=1.6, label="PF 추정 궤적")
    ax.plot([p[0] for p in true_traj], [p[1] for p in true_traj], "r-", lw=1.8, label="실제 주행 궤적")

    # 일정 간격으로 회전된 차체 외곽 사각형 표시
    temp_r = Robot()
    for idx in range(0, len(true_traj), 15):
        vx, vy, vth = true_traj[idx]
        temp_r.set(vx, vy, vth)
        corners = temp_r.get_corners()
        # 꼭짓점 연결 순서: 앞좌 -> 앞우 -> 뒤우 -> 뒤좌
        ordered_corners = [corners[0], corners[1], corners[3], corners[2]]
        ax.add_patch(patches.Polygon(ordered_corners, closed=True, facecolor="#F97316", edgecolor="#C2410C", alpha=0.25))

    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("fig_1_2_mapA.png")
    plt.close()


if __name__ == "__main__":
    experiment_1_2_map_a(seed=42)
    print("\n저장 완료 : fig_1_2_mapA.png")
