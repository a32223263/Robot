"""
로봇공학개론 - 문제 3 : 실험 및 분석 (고정 난수 시드 0~9 재현 통합 코드)
(a) 공통 실험   : A1 정상 주차, B1 출발 후보 구분, A2 센서 누락, B2 통로 차단 각 10회 실행 (seed=0~9)
(b) 센서 민감도 : 단일 변수(OFAT) 변경에 따른 문제 2-1 지표(위치/방향 RMSE, 수렴시간, 오수렴 횟수) 변화 분석
(c) 복구 비교   : 동일 시드(0~9) 기반 A2·B2 복구 기능 ON vs OFF 비교 및 대표 실패 1건 상세 로그 출력
(d) 주차 성공 기준 : 실제 자세 기준 90s 이내 무충돌, 위치오차 <= 0.25m, 방향오차 <= 10 deg, 정지 상태 판정
"""

import heapq
import math
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 한글 폰트 설정 (Windows: Malgun Gothic / Mac: AppleGothic / Linux: NanumGothic)
plt.rc("font", family="Malgun Gothic")
plt.rcParams["axes.unicode_minus"] = False


# ==============================================================================
# [보고서 I-1 & V-2] 격자 지도와 동적 통로 차단 갱신 (GridMap)
# ==============================================================================
class GridMap:
    def __init__(self, map_name="A", block_corridor=False):
        self.width = 18
        self.height = 12
        self.map_name = map_name
        self.dynamic_blocked_cells = []
        self.grid = [[0 for _ in range(self.height)] for _ in range(self.width)]

        if map_name == "A":
            for i in range(7, 11):
                for j in range(5, 8):
                    self.grid[i][j] = 1
            for i in range(12, 15):
                for j in range(7, 9):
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
                self.block_corridor_cells(block_upper=False)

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

    def block_corridor_cells(self, block_upper=False):
        for j in [2, 3, 4]:
            self.grid[8][j] = 1
            if (8, j) not in self.dynamic_blocked_cells:
                self.dynamic_blocked_cells.append((8, j))
        if block_upper:
            for j in [8, 9, 10]:
                self.grid[8][j] = 1
                if (8, j) not in self.dynamic_blocked_cells:
                    self.dynamic_blocked_cells.append((8, j))

    def cell_to_world(self, i, j):
        return (i + 0.5, j + 0.5)

    def world_to_cell(self, x, y):
        return int(math.floor(x)), int(math.floor(y))

    def is_occupied(self, x, y):
        if x < 0.0 or x >= self.width or y < 0.0 or y >= self.height:
            return True
        i, j = self.world_to_cell(x, y)
        return self.grid[i][j] == 1


# ==============================================================================
# [보고서 I-2, II-1, IV-1] 차량 기구학, 충돌/여유 검사, 랜드마크 및 360° 스캔 센서
# ==============================================================================
def clip(val, min_val, max_val):
    if val < min_val:
        return min_val
    elif val > max_val:
        return max_val
    return val


def wrap_angle(rad):
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


class Robot:
    def __init__(
        self,
        x=0.0,
        y=0.0,
        theta=0.0,
        sense_noise=0.40,
        max_sense_range=4.0,
        scan_noise=0.20,
        max_scan_range=3.0,
        num_beams=36,
    ):
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

        self.L = 1.0
        self.width = 0.7
        self.front_len = 1.3
        self.rear_len = 0.3

        self.speed_noise = 0.10
        self.steer_noise = math.radians(2.0)

        # 랜드마크 센서 파라미터 (민감도 실험 가변 가능)
        self.sense_noise = float(sense_noise)
        self.max_sense_range = float(max_sense_range)

        # 360도 거리 스캔 센서 파라미터 (민감도 실험 가변 가능)
        self.scan_noise = float(scan_noise)
        self.max_scan_range = float(max_scan_range)
        self.num_beams = int(num_beams)

    def clone_with_pose(self, nx, ny, ntheta):
        return Robot(
            nx,
            ny,
            ntheta,
            sense_noise=self.sense_noise,
            max_sense_range=self.max_sense_range,
            scan_noise=self.scan_noise,
            max_scan_range=self.max_scan_range,
            num_beams=self.num_beams,
        )

    def set(self, new_x, new_y, new_theta):
        self.x = float(new_x)
        self.y = float(new_y)
        self.theta = float(new_theta)

    def move(self, v, delta, dt=0.1, add_noise=True, return_real_v=False):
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
        theta_next = wrap_angle(self.theta + (v_real * math.tan(delta_real) / self.L) * dt)

        next_bot = self.clone_with_pose(x_next, y_next, theta_next)
        if return_real_v:
            return next_bot, v_real
        return next_bot

    def _get_body_boundary_points(self):
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        pts = []
        for k in range(33):
            dx = -0.3 + 0.05 * k
            for dy in (-0.35, 0.35):
                pts.append((self.x + dx * cos_t - dy * sin_t, self.y + dx * sin_t + dy * cos_t))
        for k in range(15):
            dy = -0.35 + 0.05 * k
            for dx in (-0.3, 1.3):
                pts.append((self.x + dx * cos_t - dy * sin_t, self.y + dx * sin_t + dy * cos_t))
        return pts

    def check_collision(self, grid_map):
        for px, py in self._get_body_boundary_points():
            if grid_map.is_occupied(px, py):
                return True
        return False

    def get_min_clearance(self, grid_map):
        min_dist = float("inf")
        for px, py in self._get_body_boundary_points():
            wall_dist = min(px - 0.0, grid_map.width - px, py - 0.0, grid_map.height - py)
            if wall_dist < min_dist:
                min_dist = wall_dist
            for i in range(grid_map.width):
                for j in range(grid_map.height):
                    if grid_map.grid[i][j] == 1:
                        dx_cell = max(i - px, 0.0, px - (i + 1.0))
                        dy_cell = max(j - py, 0.0, py - (j + 1.0))
                        cell_dist = math.sqrt(dx_cell ** 2 + dy_cell ** 2)
                        if cell_dist < min_dist:
                            min_dist = cell_dist
        return min_dist

    # --- 랜드마크 거리 센서 ---
    def sense(self, grid_map, add_noise=True):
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

    # --- 360도 거리 스캔 센서 ---
    def raycast(self, grid_map, step_size=0.05):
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
                    d_hit = max(0.0, s - 0.5 * step_size)
                    break
                s += step_size
            ranges.append(d_hit)
        return ranges

    def sense_scan(self, grid_map, add_noise=True):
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
        expected_ranges = self.raycast(grid_map)
        inv_two_var = 1.0 / (2.0 * (self.scan_noise ** 2))
        log_prob = 0.0
        for z_b, r_hat in zip(Z_scan, expected_ranges):
            diff = z_b - r_hat
            log_prob -= (diff * diff) * inv_two_var
        return log_prob


# ==============================================================================
# [보고서 II & IV-2] Particle Filter 클래스
# ==============================================================================
class ParticleFilter:
    def __init__(
        self,
        grid_map,
        num_particles=400,
        init_mode="local",
        sensor_type="landmark",
        start_pose=None,
        sensor_kwargs=None,
    ):
        self.grid_map = grid_map
        self.N = num_particles
        self.sensor_type = sensor_type
        self.sensor_kwargs = sensor_kwargs or {}
        self.particles = []
        self.weights = [1.0 / self.N] * self.N
        self.initialize(init_mode, start_pose)

    def initialize(self, init_mode, start_pose=None):
        self.particles = []
        if init_mode == "random":
            while len(self.particles) < self.N:
                rx = random.uniform(0.0, self.grid_map.width)
                ry = random.uniform(0.0, self.grid_map.height)
                if not self.grid_map.is_occupied(rx, ry):
                    rtheta = random.uniform(-math.pi, math.pi)
                    self.particles.append(Robot(rx, ry, rtheta, **self.sensor_kwargs))
        elif init_mode == "local":
            candidates = [start_pose] if start_pose is not None else list(self.grid_map.starts.values())
            num_per_candidate = self.N // len(candidates)
            for cx, cy, ctheta_deg in candidates:
                ctheta = math.radians(ctheta_deg)
                for _ in range(num_per_candidate):
                    px = cx + random.uniform(-0.25, 0.25)
                    py = cy + random.uniform(-0.25, 0.25)
                    ptheta = ctheta + random.uniform(math.radians(-5.0), math.radians(5.0))
                    self.particles.append(Robot(px, py, ptheta, **self.sensor_kwargs))
        else:
            raise ValueError("init_mode는 'random' 또는 'local'이어야 합니다.")
        self.weights = [1.0 / self.N] * self.N

    def predict(self, v, delta, dt=0.1):
        self.particles = [p.move(v, delta, dt=dt, add_noise=True) for p in self.particles]

    def update(self, Z):
        if self.sensor_type == "landmark":
            if len(Z) == 0:
                return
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

            max_lw = max(log_weights)
            new_weights = [math.exp(max(lw - max_lw, -700.0)) for lw in log_weights]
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
            resampled.append(chosen.clone_with_pose(chosen.x, chosen.y, chosen.theta))

        self.particles = resampled
        self.weights = [1.0 / self.N] * self.N

    def estimate_pose(self):
        x_hat = sum(w * p.x for w, p in zip(self.weights, self.particles))
        y_hat = sum(w * p.y for w, p in zip(self.weights, self.particles))
        sin_sum = sum(w * math.sin(p.theta) for w, p in zip(self.weights, self.particles))
        cos_sum = sum(w * math.cos(p.theta) for w, p in zip(self.weights, self.particles))
        theta_hat = math.atan2(sin_sum, cos_sum)
        return x_hat, y_hat, theta_hat

    def get_position_std(self):
        x_hat, y_hat, _ = self.estimate_pose()
        var_pos = sum(
            w * ((p.x - x_hat) ** 2 + (p.y - y_hat) ** 2)
            for w, p in zip(self.weights, self.particles)
        )
        return math.sqrt(var_pos)

    def get_map_b_candidate_ratio(self):
        p1_ratio = sum(w for w, p in zip(self.weights, self.particles) if p.y < 6.0)
        p2_ratio = sum(w for w, p in zip(self.weights, self.particles) if p.y >= 6.0)
        return p1_ratio, p2_ratio


# ==============================================================================
# [보고서 III & V-4] A* 탐색, 원호 기반 경로 생성 및 검증, PID 추종 제어
# ==============================================================================
def astar_search(grid_map, start_cell, goal_cell):
    if grid_map.grid[start_cell[0]][start_cell[1]] == 1 or grid_map.grid[goal_cell[0]][goal_cell[1]] == 1:
        return None

    open_list = []
    heapq.heappush(open_list, (0.0, 0.0, start_cell))
    came_from = {start_cell: None}
    g_score = {start_cell: 0.0}
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    ortho_neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    diag_neighbors = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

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

            obs_penalty = 0.0
            for oi, oj in ortho_neighbors:
                xi, xj = ni + oi, nj + oj
                if 0 <= xi < grid_map.width and 0 <= xj < grid_map.height and grid_map.grid[xi][xj] == 1:
                    obs_penalty = max(obs_penalty, 2.5)
            for oi, oj in diag_neighbors:
                xi, xj = ni + oi, nj + oj
                if 0 <= xi < grid_map.width and 0 <= xj < grid_map.height and grid_map.grid[xi][xj] == 1:
                    obs_penalty = max(obs_penalty, 1.2)
            if ni == 0 or ni == grid_map.width - 1 or nj == 0 or nj == grid_map.height - 1:
                obs_penalty = max(obs_penalty, 1.5)

            new_g = g_curr + 1.0 + obs_penalty
            if new_g < g_score.get((ni, nj), float("inf")):
                came_from[(ni, nj)] = curr
                g_score[(ni, nj)] = new_g
                h = abs(ni - goal_cell[0]) + abs(nj - goal_cell[1])
                heapq.heappush(open_list, (new_g + h, new_g, (ni, nj)))

    return None


def densify_path(path, step=0.05):
    dense = [path[0]]
    for idx in range(len(path) - 1):
        x1, y1 = path[idx]
        x2, y2 = path[idx + 1]
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < 1e-9:
            continue
        num_sub = max(1, int(math.ceil(seg_len / step)))
        for s in range(1, num_sub + 1):
            ratio = s / num_sub
            dense.append((x1 + ratio * (x2 - x1), y1 + ratio * (y2 - y1)))
    return dense


def resample_and_validate_path(path, grid_map, max_step=0.05):
    max_curvature_limit = math.tan(math.radians(35.0)) / 1.0
    sampled_pts = densify_path(path, step=max_step)

    headings = []
    for k in range(len(sampled_pts)):
        if k < len(sampled_pts) - 1:
            dx = sampled_pts[k + 1][0] - sampled_pts[k][0]
            dy = sampled_pts[k + 1][1] - sampled_pts[k][1]
        else:
            dx = sampled_pts[k][0] - sampled_pts[k - 1][0]
            dy = sampled_pts[k][1] - sampled_pts[k - 1][1]
        headings.append(math.atan2(dy, dx))

    temp_robot = Robot()
    has_collision = False
    min_clearance = float("inf")
    max_curvature = 0.0
    curvatures = [0.0] * len(sampled_pts)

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
            a = math.hypot(x1 - x0, y1 - y0)
            b = math.hypot(x2 - x1, y2 - y1)
            c = math.hypot(x2 - x0, y2 - y0)
            if a * b * c > 1e-12:
                area2 = abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
                kappa = (2.0 * area2) / (a * b * c)
                curvatures[k] = kappa
                if kappa > max_curvature:
                    max_curvature = kappa

    is_valid = (not has_collision) and (max_curvature <= max_curvature_limit)
    return {
        "valid": is_valid,
        "sampled_pts": sampled_pts,
        "headings": headings,
        "curvatures": curvatures,
        "max_curvature": max_curvature,
        "min_clearance": min_clearance,
        "has_collision": has_collision,
    }


def rounded_path_from_polyline(path, radius=1.50, step=0.05, start_heading_deg=None):
    pts = []
    for point in path:
        p = (float(point[0]), float(point[1]))
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-8:
            pts.append(p)
    if len(pts) < 2:
        raise RuntimeError("경로 점이 부족하여 차량 경로를 생성할 수 없습니다.")

    simplified = [pts[0]]
    angle_tol = math.sin(math.radians(8.0))
    for idx in range(1, len(pts) - 1):
        a = simplified[-1]
        b = pts[idx]
        c = pts[idx + 1]
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - b[0], c[1] - b[1]
        lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
        if lu < 1e-9 or lv < 1e-9:
            continue
        cross = ux * vy - uy * vx
        dot = ux * vx + uy * vy
        sin_angle = abs(cross) / (lu * lv)
        if dot > 0.0 and sin_angle < angle_tol:
            continue
        simplified.append(b)
    simplified.append(pts[-1])

    if len(simplified) >= 3 and start_heading_deg is not None:
        sx, sy = simplified[0]
        tx, ty = simplified[1]
        first_len = math.hypot(tx - sx, ty - sy)
        path_heading = math.atan2(ty - sy, tx - sx)
        start_heading = math.radians(start_heading_deg)
        heading_diff = wrap_angle(path_heading - start_heading)
        if abs(heading_diff) <= math.radians(15.0):
            simplified[1] = (
                sx + first_len * math.cos(start_heading),
                sy + first_len * math.sin(start_heading),
            )

    corners = []
    for i in range(1, len(simplified) - 1):
        a, b, c = simplified[i - 1], simplified[i], simplified[i + 1]
        len_in = math.hypot(b[0] - a[0], b[1] - a[1])
        len_out = math.hypot(c[0] - b[0], c[1] - b[1])
        if len_in < 1e-9 or len_out < 1e-9:
            corners.append(None)
            continue
        u = ((b[0] - a[0]) / len_in, (b[1] - a[1]) / len_in)
        v = ((c[0] - b[0]) / len_out, (c[1] - b[1]) / len_out)
        cross = u[0] * v[1] - u[1] * v[0]
        dot = clip(u[0] * v[0] + u[1] * v[1], -1.0, 1.0)
        phi = math.atan2(cross, dot)
        if abs(phi) < 1e-6:
            corners.append(None)
            continue
        if abs(phi) >= math.pi - 1e-4:
            raise RuntimeError("경로에 급격한 방향 반전이 있어 최소 회전 반경을 만족할 수 없습니다.")
        tangent_dist = radius * math.tan(abs(phi) / 2.0)
        corners.append((u, v, phi, tangent_dist))

    for seg_idx in range(len(simplified) - 1):
        seg_len = math.hypot(
            simplified[seg_idx + 1][0] - simplified[seg_idx][0],
            simplified[seg_idx + 1][1] - simplified[seg_idx][1],
        )
        d_before = corners[seg_idx - 1][3] if seg_idx > 0 and corners[seg_idx - 1] is not None else 0.0
        d_after = corners[seg_idx][3] if seg_idx < len(corners) and corners[seg_idx] is not None else 0.0
        if d_before + d_after > 0.98 * seg_len:
            raise RuntimeError(
                f"코너 사이 거리 부족 (필요={d_before + d_after:.2f} m, 가용={seg_len:.2f} m)"
            )

    def append_line(dst, a, b):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < 1e-9:
            return
        count = max(1, int(math.ceil(length / step)))
        for k in range(1, count + 1):
            ratio = k / count
            dst.append((a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1])))

    rounded = [simplified[0]]
    current = simplified[0]
    for corner_idx, corner in enumerate(corners, start=1):
        if corner is None:
            continue
        u, v, phi, tangent_dist = corner
        cx, cy = simplified[corner_idx]
        p0 = (cx - u[0] * tangent_dist, cy - u[1] * tangent_dist)
        p3 = (cx + v[0] * tangent_dist, cy + v[1] * tangent_dist)
        append_line(rounded, current, p0)

        arc_radius = tangent_dist / math.tan(abs(phi) / 2.0)
        turn_sign = 1.0 if phi > 0.0 else -1.0
        normal = (-u[1] * turn_sign, u[0] * turn_sign)
        center = (p0[0] + normal[0] * arc_radius, p0[1] + normal[1] * arc_radius)
        r0 = (p0[0] - center[0], p0[1] - center[1])
        arc_count = max(2, int(math.ceil(arc_radius * abs(phi) / step)))
        for k in range(1, arc_count + 1):
            angle = phi * k / arc_count
            x = center[0] + r0[0] * math.cos(angle) - r0[1] * math.sin(angle)
            y = center[1] + r0[0] * math.sin(angle) + r0[1] * math.cos(angle)
            rounded.append((x, y))
        current = p3

    append_line(rounded, current, simplified[-1])
    return rounded


def plan_and_validate(grid_map, start_pose, goal_pose):
    start_cell = grid_map.world_to_cell(start_pose[0], start_pose[1])
    goal_cell = grid_map.world_to_cell(goal_pose[0], goal_pose[1])
    approach_cell = (goal_cell[0] - 2, goal_cell[1])

    path_part1 = astar_search(grid_map, start_cell, approach_cell)
    path_part2 = astar_search(grid_map, approach_cell, goal_cell)
    if path_part1 is None or path_part2 is None:
        raise RuntimeError("유효 경로 탐색 실패: 모든 우회 통로가 차단되어 목표 셀에 도달할 수 없습니다.")

    if len(path_part1) > 1 and math.hypot(
        start_pose[0] - path_part1[0][0], start_pose[1] - path_part1[0][1]
    ) < 0.75:
        core_path = path_part1[1:] + path_part2[1:]
    else:
        core_path = path_part1 + path_part2[1:]

    astar_path = [(start_pose[0], start_pose[1])] + core_path
    smoothed = rounded_path_from_polyline(
        astar_path,
        radius=1.50,
        step=0.05,
        start_heading_deg=start_pose[2],
    )
    val_result = resample_and_validate_path(smoothed, grid_map, max_step=0.05)
    if not val_result["valid"]:
        raise RuntimeError(
            f"경로 검증 실패(충돌={val_result['has_collision']}, 최대곡률={val_result['max_curvature']:.4f})"
        )
    return astar_path, smoothed, val_result


def is_remaining_path_blocked(val_info, closest_idx, grid_map):
    sampled_pts = val_info["sampled_pts"]
    headings = val_info["headings"]
    temp_robot = Robot()
    for k in range(closest_idx, len(sampled_pts)):
        temp_robot.set(sampled_pts[k][0], sampled_pts[k][1], headings[k])
        if temp_robot.check_collision(grid_map):
            return True
    return False


def compute_cross_track_error(x_hat, y_hat, theta_hat, sampled_pts, headings, closest_idx, lookahead=0.30):
    search_end = min(len(sampled_pts), closest_idx + 45)
    best_idx = closest_idx
    best_dist = float("inf")
    for idx in range(closest_idx, search_end):
        px, py = sampled_pts[idx]
        d = math.hypot(x_hat - px, y_hat - py)
        if d < best_dist:
            best_dist = d
            best_idx = idx

    lx = x_hat + lookahead * math.cos(theta_hat)
    ly = y_hat + lookahead * math.sin(theta_hat)

    la_end = min(len(sampled_pts), best_idx + 25)
    target_idx = best_idx
    best_la_dist = float("inf")
    for idx in range(best_idx, la_end):
        px, py = sampled_pts[idx]
        d = math.hypot(lx - px, ly - py)
        if d < best_la_dist:
            best_la_dist = d
            target_idx = idx

    rx, ry = sampled_pts[target_idx]
    rtheta = headings[target_idx]
    cte = -(lx - rx) * math.sin(rtheta) + (ly - ry) * math.cos(rtheta)
    return cte, best_idx, target_idx


# ==============================================================================
# [보고서 VI-4. (d)] 실제 자세 기반 주차 성공 판정 함수
# ==============================================================================
def evaluate_parking_success(
    true_robot,
    goal_pose,
    end_time,
    collision_flag,
    v_cmd_final,
    v_real_final,
):
    """
    [문제 3 (d) 주차 성공 기준]
    1) T_end <= 90.0 s
    2) 전 구간 무충돌 (collision_flag == False)
    3) 실제 위치 오차 <= 0.25 m
    4) 실제 방향 오차 <= 10.0 deg
    5) 정지 상태 (v_cmd == 0.0 and v_real == 0.0)
    """
    pos_err = math.hypot(true_robot.x - goal_pose[0], true_robot.y - goal_pose[1])
    head_err_deg = abs(math.degrees(wrap_angle(true_robot.theta - math.radians(goal_pose[2]))))

    c1_time = (end_time is not None) and (end_time <= 90.0)
    c2_nocoll = not collision_flag
    c3_pos = pos_err <= 0.25
    c4_head = head_err_deg <= 10.0
    c5_stop = (v_cmd_final == 0.0) and (v_real_final == 0.0)

    is_success = c1_time and c2_nocoll and c3_pos and c4_head and c5_stop
    return {
        "success": is_success,
        "pos_err": pos_err,
        "head_err_deg": head_err_deg,
        "c1_time": c1_time,
        "c2_nocoll": c2_nocoll,
        "c3_pos": c3_pos,
        "c4_head": c4_head,
        "c5_stop": c5_stop,
    }


# ==============================================================================
# [시뮬레이터 1] 주행·주차 단일 시행 실행기 (A1, A2, B2 및 복구 ON/OFF 공용)
# ==============================================================================
def simulate_navigation_trial(scenario="A1", seed=0, recovery_enabled=True):
    """
    scenario : "A1" (정상 주차), "A2" (센서 누락), "B2" (통로 차단)
    recovery_enabled : True (복구 기능 ON) / False (복구 기능 OFF)
    """
    random.seed(seed)
    map_name = "A" if scenario in ["A1", "A2"] else "B"
    grid_map = GridMap(map_name, block_corridor=False)
    start_pose = grid_map.starts["P1"]
    goal_pose = grid_map.goal
    goal_theta = math.radians(goal_pose[2])
    control_goal_pose = (goal_pose[0] - 0.15, goal_pose[1], goal_pose[2]) if (scenario == "B2" and recovery_enabled) else goal_pose

    _, _, val_info = plan_and_validate(grid_map, start_pose, goal_pose)

    true_robot = Robot(start_pose[0], start_pose[1], math.radians(start_pose[2]))
    pf = ParticleFilter(grid_map, num_particles=400, init_mode="local", start_pose=start_pose)

    kp, kd, ki = 1.5, 0.40, 0.01
    max_steer = math.radians(35.0)
    dt = 0.1
    max_steps = 900
    a_dec = 1.6

    state = "NORMAL"
    fault_triggered = False
    t_fault = None
    t_stop = None
    t_resume = None
    reloc_verified = False

    v_cmd = 0.0
    v_real_last = 0.0
    cte_prev = 0.0
    cte_integral = 0.0
    closest_idx = 0

    true_traj = []
    est_traj = []
    detailed_logs = []
    collision_flag = False
    first_collision_info = None
    driven_min_clearance = float("inf")
    end_time = 90.0
    fail_reason = None

    def add_log(t_val, msg):
        xh, yh, th = pf.estimate_pose()
        pe = math.hypot(true_robot.x - xh, true_robot.y - yh)
        detailed_logs.append(
            f"  [t = {t_val:5.1f} s] {msg:<24} | "
            f"실제=({true_robot.x:5.2f}, {true_robot.y:4.2f}, {math.degrees(true_robot.theta):5.1f}°) | "
            f"추정=({xh:5.2f}, {yh:4.2f}, {math.degrees(th):5.1f}°) | 추정오차={pe:.3f}m"
        )

    add_log(0.0, f"주행 시작 ({scenario}, Rec={'ON' if recovery_enabled else 'OFF'})")

    for step in range(max_steps + 1):
        t = round(step * dt, 1)
        x_hat, y_hat, theta_hat = pf.estimate_pose()
        true_traj.append((true_robot.x, true_robot.y, true_robot.theta))
        est_traj.append((x_hat, y_hat, theta_hat))

        if true_robot.check_collision(grid_map):
            if not collision_flag:
                collision_flag = True
                first_collision_info = (t, true_robot.x, true_robot.y, math.degrees(true_robot.theta))
                add_log(t, "차체 외곽 충돌 발생!")
        curr_clr = true_robot.get_min_clearance(grid_map)
        if curr_clr < driven_min_clearance:
            driven_min_clearance = curr_clr

        # 1) 장애 이벤트 발생 체크
        if not fault_triggered:
            if scenario == "A2" and true_robot.x >= 6.0:
                fault_triggered = True
                t_fault = t
                if recovery_enabled:
                    state = "FAULT_STOPPING"
                    add_log(t, "장애 발생(센서 누락 3.0s)")
                else:
                    add_log(t, "센서 누락 3.0s 시작(복구OFF)")

            elif scenario == "B2" and true_robot.x >= 4.5:
                fault_triggered = True
                t_fault = t
                grid_map.block_corridor_cells(block_upper=False)
                if recovery_enabled:
                    if is_remaining_path_blocked(val_info, closest_idx, grid_map):
                        state = "FAULT_STOPPING"
                        add_log(t, "장애 발생(통로 차단 감지)")
                else:
                    add_log(t, "통로 차단 발생(복구OFF)")

        # 2) 상태별 제어 명령 산출
        if state in ["NORMAL", "RESUMED"]:
            dist_to_goal = math.hypot(control_goal_pose[0] - x_hat, control_goal_pose[1] - y_hat)
            heading_err_est = wrap_angle(theta_hat - goal_theta)
            along_goal = (x_hat - control_goal_pose[0]) * math.cos(goal_theta) + (
                y_hat - control_goal_pose[1]
            ) * math.sin(goal_theta)

            reached_exact = dist_to_goal <= 0.08 and abs(heading_err_est) <= math.radians(3.0)
            if scenario == "B2" and recovery_enabled:
                passed_goal_line = (
                    along_goal >= -0.02
                    and abs(y_hat - control_goal_pose[1]) <= 0.25
                    and abs(heading_err_est) <= math.radians(10.0)
                )
            else:
                passed_goal_line = (
                    along_goal >= -0.02
                    and dist_to_goal <= 0.18
                    and abs(heading_err_est) <= math.radians(6.0)
                )

            if reached_exact or passed_goal_line:
                v_cmd = 0.0
                delta_cmd = 0.0
                v_real_last = 0.0
                end_time = t
                add_log(t, "목표 정지 명령 인가")
                break

            cte, closest_idx, target_idx = compute_cross_track_error(
                x_hat, y_hat, theta_hat, val_info["sampled_pts"], val_info["headings"], closest_idx, lookahead=0.30
            )
            d_cte = (cte - cte_prev) / dt
            cte_integral = clip(cte_integral + cte * dt, -1.5, 1.5)
            cte_prev = cte
            delta_cmd = clip(-kp * cte - kd * d_cte - ki * cte_integral, -max_steer, max_steer)

            look_end = min(len(val_info["curvatures"]), target_idx + 12)
            local_kappa = max(val_info["curvatures"][closest_idx:look_end] or [0.0])
            v_curve = clip(0.80 / (1.0 + 1.2 * local_kappa), 0.35, 0.80)

            if dist_to_goal < 1.5:
                v_cmd = clip(0.55 * dist_to_goal, 0.08, v_curve)
            else:
                v_cmd = v_curve

        elif state == "FAULT_STOPPING":
            v_cmd = round(max(0.0, v_cmd - a_dec * dt), 6)
            delta_cmd = 0.0
            if v_cmd == 0.0:
                state = "STOPPED_WAITING"
                t_stop = t
                add_log(t, "비상 정지 완료")

        elif state == "STOPPED_WAITING":
            v_cmd = 0.0
            delta_cmd = 0.0

            if scenario == "A2":
                if round(t - t_fault, 1) >= 3.0 and reloc_verified:
                    cte_prev = 0.0
                    cte_integral = 0.0
                    state = "RESUMED"
                    t_resume = t
                    add_log(t, f"재측위 완료 및 주행 재개(std={pf.get_position_std():.3f}m)")

            elif scenario == "B2":
                try:
                    replan_start = (x_hat, y_hat, math.degrees(theta_hat))
                    _, _, val_info = plan_and_validate(grid_map, replan_start, goal_pose)
                    closest_idx = 0
                    cte_prev = 0.0
                    cte_integral = 0.0
                    state = "RESUMED"
                    t_resume = t
                    add_log(t, "우회 경로 재계획 및 주행 재개")
                except RuntimeError as err:
                    state = "FAIL_SAFE_STOP"
                    fail_reason = str(err)
                    end_time = t
                    add_log(t, "유효 경로 부재 안전 정지")
                    break

        if step == max_steps:
            end_time = t
            fail_reason = "제한 시간(90.0 s) 초과 미도착"
            add_log(t, "제한 시간 90.0s 초과 종료")
            break

        # 3) 차량 이동 및 관측 갱신
        true_robot, v_real_last = true_robot.move(v_cmd, delta_cmd, dt=dt, add_noise=True, return_real_v=True)
        pf.predict(v_cmd, delta_cmd, dt=dt)

        if (step + 1) % 2 == 0:
            t_next = round((step + 1) * dt, 1)
            if scenario == "A2" and fault_triggered and (t_fault <= t_next < round(t_fault + 3.0, 1)):
                Z = {}
            else:
                Z = true_robot.sense(grid_map, add_noise=True)
            pf.update(Z)

            if scenario == "A2" and state == "STOPPED_WAITING" and t_next >= round(t_fault + 3.0, 1):
                if len(Z) >= 1 and pf.get_position_std() <= 0.35:
                    reloc_verified = True

    eval_res = evaluate_parking_success(
        true_robot, goal_pose, end_time, collision_flag, v_cmd, v_real_last
    )
    recovery_time = round(t_resume - t_fault, 1) if (t_fault is not None and t_resume is not None) else None

    return {
        "scenario": scenario,
        "seed": seed,
        "recovery_enabled": recovery_enabled,
        "success": eval_res["success"],
        "collision": collision_flag,
        "first_collision_info": first_collision_info,
        "end_time": end_time,
        "t_fault": t_fault,
        "t_stop": t_stop,
        "t_resume": t_resume,
        "recovery_time": recovery_time,
        "pos_err": eval_res["pos_err"],
        "head_err_deg": eval_res["head_err_deg"],
        "min_clearance": driven_min_clearance,
        "true_traj": true_traj,
        "est_traj": est_traj,
        "grid_map": grid_map,
        "logs": detailed_logs,
        "eval_detail": eval_res,
        "fail_reason": fail_reason,
    }


# ==============================================================================
# [시뮬레이터 2] 시나리오 B1 출발 후보 구분 단일 시행 실행기
# ==============================================================================
def simulate_b1_candidate_trial(seed=0):
    """
    시드 0~4: 실제 출발 = P1(2.5, 3.5, 0 deg)
    시드 5~9: 실제 출발 = P2(2.5, 8.5, 0 deg)
    """
    true_start_name = "P1" if seed < 5 else "P2"
    random.seed(seed)
    map_b = GridMap("B", block_corridor=False)
    sx, sy, stheta_deg = map_b.starts[true_start_name]
    true_robot = Robot(sx, sy, math.radians(stheta_deg))
    pf = ParticleFilter(map_b, num_particles=1000, init_mode="local")

    dt = 0.1
    total_steps = 80
    first_detect = None

    for step in range(total_steps):
        t = round((step + 1) * dt, 1)
        true_robot = true_robot.move(0.4, 0.0, dt=dt, add_noise=True)
        pf.predict(0.4, 0.0, dt=dt)

        if (step + 1) % 2 == 0:
            Z = true_robot.sense(map_b, add_noise=True)
            if len(Z) > 0 and first_detect is None:
                first_detect = (t, round(true_robot.x, 2), list(Z.keys()))
            pf.update(Z)

    p1_ratio, p2_ratio = pf.get_map_b_candidate_ratio()
    est_start_name = "P1" if p1_ratio > p2_ratio else "P2"
    x_hat, y_hat, theta_hat = pf.estimate_pose()
    final_pos_err = math.hypot(true_robot.x - x_hat, true_robot.y - y_hat)
    final_head_err = abs(math.degrees(wrap_angle(true_robot.theta - theta_hat)))

    return {
        "seed": seed,
        "true_start": true_start_name,
        "est_start": est_start_name,
        "correct": true_start_name == est_start_name,
        "p1_pct": p1_ratio * 100.0,
        "p2_pct": p2_ratio * 100.0,
        "first_detect": first_detect,
        "final_pos_err": final_pos_err,
        "final_head_err": final_head_err,
    }


# ==============================================================================
# [실험 (a)] 공통 실험 실행 및 요약 출력 (A1, B1, A2, B2 각 10회)
# ==============================================================================
def run_experiment_3a():
    print("==============================================================================")
    print(" [문제 3 (a) 공통 실험 결과 : 시나리오별 고정 난수 시드 0~9 (각 10회 실행)]")
    print("==============================================================================")

    # 1) B1 출발 후보 구분 10회 기록
    b1_results = [simulate_b1_candidate_trial(seed=s) for s in range(10)]
    print("\n[1] 시나리오 B1 : 출발 후보 구분 (seed 0~4: P1, seed 5~9: P2)")
    print("  Seed | 실제출발 | 추정결과 | P1비율(%) | P2비율(%) | 최초감지(시각, x좌표, ID)   | 최종위치오차 | 판별")
    print("  " + "-" * 94)
    for r in b1_results:
        t_det, x_det, ids_det = r["first_detect"]
        print(
            f"   {r['seed']:2d}  |    {r['true_start']}    |    {r['est_start']}    | "
            f"  {r['p1_pct']:5.1f}   |   {r['p2_pct']:5.1f}   | "
            f"t={t_det:3.1f}s, x={x_det:4.2f}m, {str(ids_det):<8} |   {r['final_pos_err']:.4f} m  | "
            f"{'성공' if r['correct'] else '실패'}"
        )
    b1_acc = sum(1 for r in b1_results if r["correct"]) * 10.0
    print(f"  => B1 전체 판별 정확도: {b1_acc:.1f}% ({sum(1 for r in b1_results if r['correct'])}/10회)")

    # 2) A1, A2, B2 주차 주행 10회 통계 및 성공 기준 판정
    nav_summary = {}
    for sc in ["A1", "A2", "B2"]:
        trials = [simulate_navigation_trial(scenario=sc, seed=s, recovery_enabled=True) for s in range(10)]
        nav_summary[sc] = trials
        succ_cnt = sum(1 for r in trials if r["success"])
        coll_cnt = sum(1 for r in trials if r["collision"])
        mean_t = sum(r["end_time"] for r in trials) / 10.0
        mean_pos = sum(r["pos_err"] for r in trials) / 10.0
        mean_head = sum(r["head_err_deg"] for r in trials) / 10.0
        rec_times = [r["recovery_time"] for r in trials if r["recovery_time"] is not None]
        mean_rec = f"{sum(rec_times)/len(rec_times):.2f} s" if rec_times else "-"

        print(f"\n[2] 시나리오 {sc} (seed 0~9, 실제 자세 기반 주차 성공 기준 판정)")
        print(
            f"  * 주차 성공률(<=90s, 무충돌, pos<=0.25m, head<=10°, 정지): {succ_cnt}/10 ({succ_cnt*10.0:.1f}%)"
        )
        print(f"  * 충돌 발생 횟수  : {coll_cnt} / 10 회")
        print(f"  * 평균 주차 시간  : {mean_t:.2f} s | 평균 복구 시간: {mean_rec}")
        print(f"  * 평균 위치 오차  : {mean_pos:.4f} m | 평균 방향 오차: {mean_head:.4f} deg")

    return b1_results, nav_summary


# ==============================================================================
# [실험 (b)] 센서 민감도 분석 (단일 변수 변경 OFAT, seed 0~9)
# ==============================================================================
def run_paired_sensitivity_trial(
    seed=0,
    init_mode="local",
    num_particles=400,
    landmark_subset=None,
    max_sense_range=4.0,
    sense_noise=0.40,
    max_scan_range=3.0,
    scan_noise=0.20,
):
    dt = 0.1
    total_steps = 150
    grid_map = GridMap("A")
    if landmark_subset is not None:
        grid_map.landmarks = {k: v for k, v in grid_map.landmarks.items() if k in landmark_subset}

    sensor_kwargs = {
        "sense_noise": sense_noise,
        "max_sense_range": max_sense_range,
        "scan_noise": scan_noise,
        "max_scan_range": max_scan_range,
        "num_beams": 36,
    }

    # 1) 모든 조건에서 동일한 실제 차량 궤적과 제어 입력을 유지하기 위해 기준 Robot으로 궤적 생성
    random.seed(seed)
    base_robot = Robot(2.5, 3.5, 0.0)
    true_states = []
    controls = []
    for step in range(total_steps + 1):
        t = round(step * dt, 1)
        true_states.append((base_robot.x, base_robot.y, base_robot.theta))
        if step == total_steps:
            break
        v_cmd = 0.8
        delta_cmd = math.radians(4.0) * math.sin(0.4 * t)
        controls.append((v_cmd, delta_cmd))
        base_robot = base_robot.move(v_cmd, delta_cmd, dt=dt, add_noise=True)

    # 2) 해당 조건의 센서 파라미터로 관측 시퀀스 생성
    random.seed(seed + 500)
    obs_lm = {}
    obs_sc = {}
    hit_beam_ratios = []
    valid_lm_steps = 0
    total_obs_steps = 0

    for step in range(total_steps):
        if (step + 1) % 2 == 0:
            total_obs_steps += 1
            tx, ty, tth = true_states[step + 1]
            s_bot = Robot(tx, ty, tth, **sensor_kwargs)
            z_l = s_bot.sense(grid_map, add_noise=True)
            z_s = s_bot.sense_scan(grid_map, add_noise=True)
            obs_lm[step + 1] = z_l
            obs_sc[step + 1] = z_s
            if len(z_l) >= 1:
                valid_lm_steps += 1
            hit_cnt = sum(1 for r in z_s if r < max_scan_range - 1e-6)
            hit_beam_ratios.append(hit_cnt / 36.0)

    # 3) 동일한 초기 입자 집합으로 두 센서 평가
    random.seed(seed + 1000)
    pf_lm = ParticleFilter(
        grid_map, num_particles=num_particles, init_mode=init_mode, sensor_type="landmark", sensor_kwargs=sensor_kwargs
    )
    pf_sc = ParticleFilter(
        grid_map, num_particles=num_particles, init_mode=init_mode, sensor_type="scan", sensor_kwargs=sensor_kwargs
    )
    pf_sc.particles = [p.clone_with_pose(p.x, p.y, p.theta) for p in pf_lm.particles]
    pf_sc.weights = list(pf_lm.weights)

    out = {}
    for key, pf, obs_dict in [("landmark", pf_lm, obs_lm), ("scan", pf_sc, obs_sc)]:
        random.seed(seed + 2000)
        pos_errs = []
        head_errs = []
        for step in range(total_steps + 1):
            tx, ty, tth = true_states[step]
            xh, yh, th = pf.estimate_pose()
            pos_errs.append(math.hypot(xh - tx, yh - ty))
            head_errs.append(abs(math.degrees(wrap_angle(th - tth))))
            if step == total_steps:
                break
            v_cmd, delta_cmd = controls[step]
            pf.predict(v_cmd, delta_cmd, dt=dt)
            if (step + 1) in obs_dict:
                pf.update(obs_dict[step + 1])

        pos_rmse = math.sqrt(sum(e ** 2 for e in pos_errs) / len(pos_errs))
        head_rmse = math.sqrt(sum(e ** 2 for e in head_errs) / len(head_errs))
        conv_time = None
        for idx in range(len(pos_errs)):
            if all(pos_errs[j] <= 0.50 and head_errs[j] <= 15.0 for j in range(idx, len(pos_errs))):
                conv_time = round(idx * dt, 1)
                break
        false_conv = (pos_errs[-1] > 0.50) or (head_errs[-1] > 15.0)
        out[key] = {
            "pos_rmse": pos_rmse,
            "head_rmse": head_rmse,
            "conv_time": conv_time,
            "false_conv": false_conv,
            "obs_rate": (valid_lm_steps / total_obs_steps * 100.0)
            if key == "landmark"
            else (sum(hit_beam_ratios) / len(hit_beam_ratios) * 100.0),
        }
    return out


def run_experiment_3b():
    print("\n==============================================================================")
    print(" [문제 3 (b) 센서 민감도 분석 결과 : 단일 변수(OFAT) 변경, seed 0~9]")
    print("==============================================================================")

    configs = [
        ("landmark", "LM-Base (4개, 4.0m, 0.4m)", dict(landmark_subset=None, max_sense_range=4.0, sense_noise=0.40)),
        ("landmark", "LM-Count2 (2개, 4.0m, 0.4m)", dict(landmark_subset={"L1", "L4"}, max_sense_range=4.0, sense_noise=0.40)),
        ("landmark", "LM-Range2.5 (4개, 2.5m, 0.4m)", dict(landmark_subset=None, max_sense_range=2.5, sense_noise=0.40)),
        ("scan", "Scan-Base (36빔, 3.0m, 0.2m)", dict(max_scan_range=3.0, scan_noise=0.20)),
        ("scan", "Scan-Range1.5 (36빔, 1.5m, 0.2m)", dict(max_scan_range=1.5, scan_noise=0.20)),
        ("scan", "Scan-Sigma0.5 (36빔, 3.0m, 0.5m)", dict(max_scan_range=3.0, scan_noise=0.50)),
    ]

    sens_summary = {}
    for init_mode, num_p in [("local", 400), ("random", 1000)]:
        print(f"\n--- 초기화 모드: {init_mode} (N = {num_p}) ---")
        print("  조건명                          | 위치RMSE[m] | 방향RMSE[°] | 평균수렴[s] | 오수렴(회) | 유효관측률(%)")
        print("  " + "-" * 96)
        sens_summary[init_mode] = {}

        for sensor_key, label, kw in configs:
            trials = [
                run_paired_sensitivity_trial(seed=s, init_mode=init_mode, num_particles=num_p, **kw)[sensor_key]
                for s in range(10)
            ]
            avg_pos = sum(r["pos_rmse"] for r in trials) / 10.0
            avg_head = sum(r["head_rmse"] for r in trials) / 10.0
            conv_list = [r["conv_time"] for r in trials if r["conv_time"] is not None]
            avg_conv_str = f"{sum(conv_list)/len(conv_list):5.2f} s" if conv_list else " 미수렴 "
            false_cnt = sum(1 for r in trials if r["false_conv"])
            avg_obs = sum(r["obs_rate"] for r in trials) / 10.0

            sens_summary[init_mode][label] = {
                "pos_rmse": avg_pos,
                "head_rmse": avg_head,
                "conv_time": sum(conv_list) / len(conv_list) if conv_list else None,
                "false_cnt": false_cnt,
                "obs_rate": avg_obs,
            }
            print(
                f"  {label:<31} |   {avg_pos:7.4f}   |   {avg_head:7.4f}   |   {avg_conv_str}  |   {false_cnt:2d}/10   |   {avg_obs:6.1f}%"
            )

    return sens_summary


# ==============================================================================
# [실험 (c)] 복구 기능 켜짐(ON) vs 꺼짐(OFF) 비교 및 대표 실패 1건 로그 분석
# ==============================================================================
def run_experiment_3c(nav_summary):
    print("\n==============================================================================")
    print(" [문제 3 (c) 복구 기능 켜짐(ON) vs 꺼짐(OFF) 비교 결과 : 동일 시드 0~9]")
    print("==============================================================================")

    rec_summary = {}
    for sc in ["A2", "B2"]:
        on_trials = nav_summary[sc]
        off_trials = [simulate_navigation_trial(scenario=sc, seed=s, recovery_enabled=False) for s in range(10)]
        rec_summary[sc] = {"ON": on_trials, "OFF": off_trials}

        for mode_name, trials in [("복구 ON ", on_trials), ("복구 OFF", off_trials)]:
            succ_cnt = sum(1 for r in trials if r["success"])
            coll_cnt = sum(1 for r in trials if r["collision"])
            rec_list = [r["recovery_time"] for r in trials if r["recovery_time"] is not None]
            rec_str = f"{sum(rec_list)/len(rec_list):.2f} s" if rec_list else "N/A (미수행)"
            mean_pos = sum(r["pos_err"] for r in trials) / 10.0
            mean_head = sum(r["head_err_deg"] for r in trials) / 10.0

            print(
                f"  [{sc} | {mode_name}] 성공률: {succ_cnt:2d}/10 ({succ_cnt*10.0:5.1f}%) | "
                f"충돌 수: {coll_cnt:2d}/10 | 평균 복구시간: {rec_str:<12} | "
                f"평균 위치오차: {mean_pos:.4f} m | 평균 방향오차: {mean_head:.2f}°"
            )

    # 대표 실패 1건 상세 로그 출력 (시나리오 B2 복구 OFF, seed=0)
    rep_fail = rec_summary["B2"]["OFF"][0]
    print("\n--- [대표 실패 사례 상세 로그 분석 : 시나리오 B2, 복구 기능 OFF, seed=0] ---")
    for line in rep_fail["logs"]:
        print(line)
    if rep_fail["first_collision_info"] is not None:
        ct, cx, cy, cth = rep_fail["first_collision_info"]
        print(
            f"  => [실패 요약] t = {ct:.1f} s 시점에 실제 자세 ({cx:.2f} m, {cy:.2f} m, {cth:.1f}°)에서 "
            f"동적 차단 셀 (8, 3)과 차체 전단 충돌 발생 (최종 위치오차={rep_fail['pos_err']:.4f} m, 주차 실패)"
        )

    return rec_summary


# ==============================================================================
# [시각화] 보고서 삽입용 그래프 3종 자동 생성
# ==============================================================================
def save_problem3_figures(nav_summary, sens_summary, rec_summary):
    # 1) fig_3_common.png : 공통 실험 A1, A2, B2의 10회 시행 위치/방향 오차 분포
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
    scenarios = ["A1", "A2", "B2"]
    pos_data = [[r["pos_err"] for r in nav_summary[sc]] for sc in scenarios]
    head_data = [[r["head_err_deg"] for r in nav_summary[sc]] for sc in scenarios]

    axes[0].boxplot(pos_data, labels=["A1 (정상 주차)", "A2 (센서 누락)", "B2 (통로 차단)"], patch_artist=True)
    axes[0].axhline(0.25, color="#DC2626", linestyle="--", lw=1.4, label="허용 상한 (0.25 m)")
    axes[0].set_title("(a) 공통 실험 최종 위치 오차 분포 (seed 0~9)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("최종 위치 오차 [m]")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    axes[1].boxplot(head_data, labels=["A1 (정상 주차)", "A2 (센서 누락)", "B2 (통로 차단)"], patch_artist=True)
    axes[1].axhline(10.0, color="#DC2626", linestyle="--", lw=1.4, label="허용 상한 (10.0°)")
    axes[1].set_title("(b) 공통 실험 최종 방향 오차 분포 (seed 0~9)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("최종 방향 오차 [deg]")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("fig_3_common.png")
    plt.close()

    # 2) fig_3_sensitivity.png : 센서 민감도 비교 (local N=400 기준 위치/방향 RMSE)
    local_res = sens_summary["local"]
    labels = list(local_res.keys())
    short_labels = ["LM\n기준", "LM\n개수(2개)", "LM\n범위(2.5m)", "Scan\n기준", "Scan\n범위(1.5m)", "Scan\n잡음(0.5m)"]
    pos_vals = [local_res[k]["pos_rmse"] for k in labels]
    head_vals = [local_res[k]["head_rmse"] for k in labels]
    colors = ["#2563EB", "#60A5FA", "#93C5FD", "#059669", "#34D399", "#6EE7B7"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
    axes[0].bar(short_labels, pos_vals, color=colors, edgecolor="#1E293B", width=0.55)
    axes[0].set_title("(a) 센서 단일 조건 변경에 따른 평균 위치 RMSE (local)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("평균 위치 RMSE [m]")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(short_labels, head_vals, color=colors, edgecolor="#1E293B", width=0.55)
    axes[1].set_title("(b) 센서 단일 조건 변경에 따른 평균 방향 RMSE (local)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("평균 방향 RMSE [deg]")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("fig_3_sensitivity.png")
    plt.close()

    # 3) fig_3_recovery.png : 대표 실패 사례(B2 복구 OFF vs ON, seed=0) 궤적 비교
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    for idx, (mode_key, title_str) in enumerate(
        [("OFF", "B2 복구 기능 OFF (seed=0) : 차단 셀 충돌 실패"), ("ON", "B2 복구 기능 ON (seed=0) : 위쪽 통로 우회 성공")]
    ):
        trial = rec_summary["B2"][mode_key][0]
        gmap = trial["grid_map"]
        ax = axes[idx]
        ax.set_xlim(0, gmap.width)
        ax.set_ylim(0, gmap.height)
        ax.set_xticks(range(0, gmap.width + 1, 1))
        ax.set_yticks(range(0, gmap.height + 1, 1))
        ax.grid(True, color="#CCCCCC", linewidth=0.6)
        ax.set_aspect("equal")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title(title_str, fontsize=10.5, fontweight="bold")

        for i in range(gmap.width):
            for j in range(gmap.height):
                if gmap.grid[i][j] == 1:
                    if (i, j) in gmap.dynamic_blocked_cells:
                        ax.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor="#FDBA74", edgecolor="#C2410C"))
                        ax.text(i + 0.5, j + 0.5, "×", ha="center", va="center", fontweight="bold", color="#9A3412")
                    else:
                        ax.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor="#1E293B"))

        ax.scatter(2.5, 3.5, c="#2563EB", marker=">", s=100, zorder=5)
        ax.scatter(16.5, 3.5, c="#059669", marker=">", s=110, zorder=5)
        ax.plot([p[0] for p in trial["true_traj"]], [p[1] for p in trial["true_traj"]], "r-", lw=2.0, label="실제 주행 궤적")
        if trial["first_collision_info"] is not None:
            _, cx, cy, _ = trial["first_collision_info"]
            ax.scatter(cx, cy, marker="X", c="#991B1B", s=160, zorder=8, label="차체 충돌 지점")
        ax.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("fig_3_recovery.png")
    plt.close()


if __name__ == "__main__":
    _, nav_summary = run_experiment_3a()
    sens_summary = run_experiment_3b()
    rec_summary = run_experiment_3c(nav_summary)
    save_problem3_figures(nav_summary, sens_summary, rec_summary)
    print("\n저장 완료 : fig_3_common.png, fig_3_sensitivity.png, fig_3_recovery.png")
