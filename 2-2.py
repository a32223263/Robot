"""
로봇공학개론 - 문제 2-2 : Fault-Tolerant Planning & Navigation
(a) 시나리오 A2 : 지도 A에서 x >= 6.0 m 도달 시 3.0 s 센서 누락 -> 감속·정지 -> 관측 복귀 후 재측위 확인 및 목표 G 주차
(b) 시나리오 B2 : 지도 B에서 x >= 4.5 m 도달 시 아래 통로 차단 점유 갱신 -> 정지 -> 위쪽 통로 우회 재계획 및 목표 G 주차
(c) 결과 제시    : 장애 발생, 정지, 재측위/재계획, 주행 재개 시점 로그 및 지도 표시 + 유효 경로 부재 시 실패 기록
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
# [보고서 I-1 & V-2] 격자 지도와 동적 통로 차단 갱신 (GridMap 클래스)
# ==============================================================================
class GridMap:
    def __init__(self, map_name="A", block_corridor=False):
        self.width = 18   # 가로 18칸 (i = 0 ~ 17)
        self.height = 12  # 세로 12칸 (j = 0 ~ 11)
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
        """[문제 2-2 (b)] 지도 B의 아래 통로(i=8, j=2~4)를 점유(1)로 동적 갱신"""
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

        self.L = 1.0           # 축거 L = 1.0 m
        self.width = 0.7       # 폭 = 0.7 m
        self.front_len = 1.3   # 뒤차축 기준 앞 1.3 m
        self.rear_len = 0.3    # 뒤차축 기준 뒤 0.3 m

        self.speed_noise = 0.10              # sigma_v = 0.10 m/s
        self.steer_noise = math.radians(2.0) # sigma_delta = 2 deg
        self.sense_noise = 0.40              # sigma_z = 0.4 m
        self.max_sense_range = 4.0           # 최대 감지 거리 = 4.0 m

    def set(self, new_x, new_y, new_theta):
        self.x = float(new_x)
        self.y = float(new_y)
        self.theta = float(new_theta)

    def move(self, v, delta, dt=0.1, add_noise=True):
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
        local_corners = [(1.3, 0.35), (1.3, -0.35), (-0.3, 0.35), (-0.3, -0.35)]
        world_corners = []
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        for dx, dy in local_corners:
            world_corners.append((self.x + dx * cos_t - dy * sin_t, self.y + dx * sin_t + dy * cos_t))
        return world_corners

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


# ==============================================================================
# [보고서 II & V-3] Particle Filter 클래스
# ==============================================================================
class ParticleFilter:
    def __init__(self, grid_map, num_particles=400, init_mode="local", start_pose=None):
        self.grid_map = grid_map
        self.N = num_particles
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
                    self.particles.append(Robot(rx, ry, rtheta))
        elif init_mode == "local":
            candidates = [start_pose] if start_pose is not None else list(self.grid_map.starts.values())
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

    def get_position_std(self):
        x_hat, y_hat, _ = self.estimate_pose()
        var_pos = sum(
            w * ((p.x - x_hat) ** 2 + (p.y - y_hat) ** 2)
            for w, p in zip(self.weights, self.particles)
        )
        return math.sqrt(var_pos)


# ==============================================================================
# [보고서 III-2, III-3 & V-4] A* 탐색, 경로 조밀화, Smoothing, 곡률·외곽 검증
# ==============================================================================
def astar_search(grid_map, start_cell, goal_cell):
    """4방향 격자 A* 탐색 (Manhattan 휴리스틱 + 8방향 장애물 이격 비용으로 통로 중앙 주행 유도)"""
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

            # 장애물 인접 1칸(상하좌우 +2.5, 대각선 +1.2) 및 외벽 인접(+1.5) 이격 비용 부여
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


def densify_path(path, step=0.10):
    """선분 구간을 step 간격으로 조밀화"""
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


def smooth_path(path, weight_data=0.5, weight_smooth=0.25, tolerance=1e-6, fix_head_count=1, fix_tail_count=3, max_iter=4000):
    """Gradient Descent 경로 평활화 (출발 접선 구간 및 종단 접근 구간 고정)"""
    newpath = [[pt[0], pt[1]] for pt in path]
    if len(newpath) <= fix_head_count + fix_tail_count:
        return [(pt[0], pt[1]) for pt in newpath]

    for _ in range(max_iter):
        change = 0.0
        for i in range(fix_head_count, len(path) - fix_tail_count):
            for k in range(2):
                aux = newpath[i][k]
                newpath[i][k] += weight_data * (path[i][k] - newpath[i][k])
                newpath[i][k] += weight_smooth * (newpath[i - 1][k] + newpath[i + 1][k] - 2.0 * newpath[i][k])
                change += abs(aux - newpath[i][k])
        if change < tolerance:
            break

    return [(pt[0], pt[1]) for pt in newpath]


def resample_and_validate_path(path, grid_map, max_step=0.05):
    """0.05 m 간격 재표본화 후 차체 외곽 충돌 및 곡률 제약(|kappa| <= 0.7002 m^-1) 검사"""
    max_curvature_limit = math.tan(math.radians(35.0)) / 1.0  # 0.7002 m^-1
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
    """A* 격자 경로의 모서리를 일정 반경 원호로 연결한 차량용 경로를 생성한다.

    radius=1.50 m이면 최대 곡률은 약 0.667 m^-1로,
    차량 한계 tan(35 deg)/1.0 m = 0.7002 m^-1보다 작다.
    곡률을 만족하지 못할 정도로 코너 사이 간격이 짧으면 반경을 몰래 줄이지 않고 실패 처리한다.
    """
    # 중복 점 제거
    pts = []
    for point in path:
        p = (float(point[0]), float(point[1]))
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-8:
            pts.append(p)
    if len(pts) < 2:
        raise RuntimeError("경로 점이 부족하여 차량 경로를 생성할 수 없습니다.")

    # 거의 같은 방향으로 이어지는 A* 격자 점을 합쳐 불필요한 짧은 선분을 없앤다.
    simplified = [pts[0]]
    angle_tol = math.sin(math.radians(8.0))
    for idx in range(1, len(pts) - 1):
        a = simplified[-1]
        b = pts[idx]
        c = pts[idx + 1]
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - b[0], c[1] - b[1]
        lu = math.hypot(ux, uy)
        lv = math.hypot(vx, vy)
        if lu < 1e-9 or lv < 1e-9:
            continue
        cross = ux * vy - uy * vx
        dot = ux * vx + uy * vy
        sin_angle = abs(cross) / (lu * lv)
        if dot > 0.0 and sin_angle < angle_tol:
            continue
        simplified.append(b)
    simplified.append(pts[-1])

    # 시작 자세의 접선과 첫 경로 구간을 일치시킨다.
    # PF 추정 오차가 작을 때만 적용하여 경로 형상이 크게 바뀌는 것을 방지한다.
    if len(simplified) >= 3 and start_heading_deg is not None:
        sx, sy = simplified[0]
        tx, ty = simplified[1]
        first_len = math.hypot(tx - sx, ty - sy)
        path_heading = math.atan2(ty - sy, tx - sx)
        start_heading = math.radians(start_heading_deg)
        heading_diff = (path_heading - start_heading + math.pi) % (2.0 * math.pi) - math.pi
        if abs(heading_diff) <= math.radians(15.0):
            simplified[1] = (
                sx + first_len * math.cos(start_heading),
                sy + first_len * math.sin(start_heading),
            )

    # 각 코너의 접선 길이 d = R*tan(|phi|/2)를 계산한다.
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
            raise RuntimeError("경로에 급격한 방향 반전이 있어 차량의 최소 회전 반경을 만족할 수 없습니다.")
        tangent_dist = radius * math.tan(abs(phi) / 2.0)
        corners.append((u, v, phi, tangent_dist))

    # 인접 코너의 원호가 겹치지 않는지 확인한다.
    # 반경을 줄이면 곡률 한계를 위반하므로, 간격이 부족하면 경로 자체를 거부한다.
    for seg_idx in range(len(simplified) - 1):
        seg_len = math.hypot(
            simplified[seg_idx + 1][0] - simplified[seg_idx][0],
            simplified[seg_idx + 1][1] - simplified[seg_idx][1],
        )
        d_before = corners[seg_idx - 1][3] if seg_idx > 0 and corners[seg_idx - 1] is not None else 0.0
        d_after = corners[seg_idx][3] if seg_idx < len(corners) and corners[seg_idx] is not None else 0.0
        if d_before + d_after > 0.98 * seg_len:
            raise RuntimeError(
                f"코너 사이 거리가 최소 회전 반경에 부족합니다. "
                f"(필요 길이={d_before + d_after:.2f} m, 가용 길이={seg_len:.2f} m)"
            )

    def append_line(dst, a, b):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < 1e-9:
            return
        count = max(1, int(math.ceil(length / step)))
        for k in range(1, count + 1):
            ratio = k / count
            dst.append((a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1])))

    # 직선 구간과 정확한 원호를 연결하여 경로를 생성한다.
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
    """A* 격자 경로를 최소 회전 반경 1.50 m의 원호 경로로 변환하고 검증한다."""
    start_cell = grid_map.world_to_cell(start_pose[0], start_pose[1])
    goal_cell = grid_map.world_to_cell(goal_pose[0], goal_pose[1])
    approach_cell = (goal_cell[0] - 2, goal_cell[1])

    path_part1 = astar_search(grid_map, start_cell, approach_cell)
    path_part2 = astar_search(grid_map, approach_cell, goal_cell)
    if path_part1 is None or path_part2 is None:
        raise RuntimeError("유효 경로 탐색 실패: 모든 우회 통로가 차단되어 목표 셀에 도달할 수 없습니다.")

    # 시작점과 겹치는 첫 격자 셀은 제거하고, 실제 시작 자세에서 경로를 이어 붙인다.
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
            f"경로 검증 실패: 원호 경로도 제약 위반(충돌={val_result['has_collision']}, "
            f"최대 곡률={val_result['max_curvature']:.4f} m^-1 > 0.7002 m^-1)"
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


# ==============================================================================
# [보고서 III-4 & V-4] 전방 주시 횡방향 오차(CTE) 계산 및 PID 추종 제어
# ==============================================================================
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
# [실행 및 시각화] 문제 2-2 통합 시뮬레이션 및 로그/지도 출력
# ==============================================================================
def draw_grid_map(ax, grid_map, title):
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
                if (i, j) in grid_map.dynamic_blocked_cells:
                    ax.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor="#FDBA74", edgecolor="#C2410C", lw=1.2))
                    ax.text(i + 0.5, j + 0.5, "×", fontsize=12, fontweight="bold", ha="center", va="center", color="#9A3412")
                else:
                    ax.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor="#1E293B"))

    for lm_id, (xm, ym) in grid_map.landmarks.items():
        ax.scatter(xm, ym, c="#F59E0B", s=110, zorder=5)
        ax.text(xm, ym + 0.35, lm_id, fontsize=9, fontweight="bold", ha="center", color="#92400E")

    for s_id, (sx, sy, _) in grid_map.starts.items():
        ax.scatter(sx, sy, c="#2563EB", marker=">", s=110, zorder=6)
        ax.text(sx, sy - 0.55, s_id, fontsize=9, fontweight="bold", ha="center", color="#1D4ED8")

    gx, gy, _ = grid_map.goal
    ax.scatter(gx, gy, c="#059669", marker=">", s=130, zorder=6)
    ax.text(gx, gy - 0.55, "G", fontsize=9, fontweight="bold", ha="center", color="#047857")


def run_scenario_2_2(scenario="A2", seed=42, save_fig=True):
    random.seed(seed)
    map_name = "A" if scenario == "A2" else "B"
    grid_map = GridMap(map_name, block_corridor=False)
    start_pose = grid_map.starts["P1"]  # (2.5, 3.5, 0.0)
    goal_pose = grid_map.goal           # (16.5, 3.5, 0.0)
    goal_theta = math.radians(goal_pose[2])
    # B2는 마지막 구간에서 랜드마크 관측이 끊기므로, 허용 위치오차 안에서 0.15 m 앞쪽 정지점을 사용한다.
    control_goal_pose = (goal_pose[0] - 0.15, goal_pose[1], goal_pose[2]) if scenario == "B2" else goal_pose

    init_astar, init_smooth, val_info = plan_and_validate(grid_map, start_pose, goal_pose)
    current_smooth = init_smooth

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
    reloc_verified = False

    v_cmd = 0.0
    cte_prev = 0.0
    cte_integral = 0.0
    closest_idx = 0

    true_traj = []
    est_traj = []
    event_logs = []
    collision_flag = False
    driven_min_clearance = float("inf")
    arrival_time = None
    fail_reason = None

    def record_event(ev_key, label, time_s, extra=""):
        xh, yh, th = pf.estimate_pose()
        entry = {
            "key": ev_key,
            "label": label,
            "t": time_s,
            "true_pose": (true_robot.x, true_robot.y, math.degrees(true_robot.theta)),
            "est_pose": (xh, yh, math.degrees(th)),
            "extra": extra,
        }
        event_logs.append(entry)
        print(f"  [t = {time_s:5.1f} s] {label:<18} | "
              f"실제=({true_robot.x:5.2f}, {true_robot.y:4.2f}, {math.degrees(true_robot.theta):5.1f}°) | "
              f"추정=({xh:5.2f}, {yh:4.2f}, {math.degrees(th):5.1f}°) {extra}")

    print(f"=== [문제 2-2 : 시나리오 {scenario} 실행 로그 (seed={seed})] ===")

    for step in range(max_steps + 1):
        t = round(step * dt, 1)
        x_hat, y_hat, theta_hat = pf.estimate_pose()
        true_traj.append((true_robot.x, true_robot.y, true_robot.theta))
        est_traj.append((x_hat, y_hat, theta_hat))

        if true_robot.check_collision(grid_map):
            collision_flag = True
        curr_clr = true_robot.get_min_clearance(grid_map)
        if curr_clr < driven_min_clearance:
            driven_min_clearance = curr_clr

        # ----------------------------------------------------------------------
        # (1) 장애 트리거 감지 (최초 1회)
        # ----------------------------------------------------------------------
        if not fault_triggered:
            if scenario == "A2" and true_robot.x >= 6.0:
                fault_triggered = True
                t_fault = t
                state = "FAULT_STOPPING"
                record_event("FAULT", "장애 발생(센서 누락)", t, "| 3.0 s간 랜드마크 관측 차단 시작")

            elif scenario in ["B2", "B2_FAIL"] and true_robot.x >= 4.5:
                fault_triggered = True
                t_fault = t
                grid_map.block_corridor_cells(block_upper=(scenario == "B2_FAIL"))
                if is_remaining_path_blocked(val_info, closest_idx, grid_map):
                    state = "FAULT_STOPPING"
                    record_event("FAULT", "장애 발생(통로 차단)", t, f"| 점유 갱신 셀={grid_map.dynamic_blocked_cells}")

        # ----------------------------------------------------------------------
        # (2) FSM 상태별 제어 및 복구 동작
        # ----------------------------------------------------------------------
        if state in ["NORMAL", "RESUMED"]:
            dist_to_goal = math.hypot(control_goal_pose[0] - x_hat, control_goal_pose[1] - y_hat)
            heading_err_est = (theta_hat - goal_theta + math.pi) % (2.0 * math.pi) - math.pi
            along_goal = (x_hat - control_goal_pose[0]) * math.cos(goal_theta) + (y_hat - control_goal_pose[1]) * math.sin(goal_theta)

            # 정밀 정차 조건 또는 목표 기준선(x=16.5 m) 통과 안전 정지 조건 충족 시 주차 완료
            reached_exact = (dist_to_goal <= 0.08 and abs(heading_err_est) <= math.radians(3.0))
            if scenario == "B2":
                # B2의 마지막 구간은 랜드마크 관측이 부족하므로, 추정 위치가 목표선에 도달하고
                # 횡방향 오차가 허용 범위 안이면 경계에 닿기 전에 정지한다.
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
                arrival_time = t
                record_event("GOAL", "목표 주차 완료", t)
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
                record_event("STOP", "정지 완료", t, "| v_cmd = 0.0 m/s")

        elif state == "STOPPED_WAITING":
            v_cmd = 0.0
            delta_cmd = 0.0

            if scenario == "A2":
                if round(t - t_fault, 1) >= 3.0 and reloc_verified:
                    pos_std = pf.get_position_std()
                    record_event("RELOC", "재측위 확인 완료", t, f"| 입자 위치 표준편차 sigma_pos = {pos_std:.3f} m")
                    cte_prev = 0.0
                    cte_integral = 0.0
                    state = "RESUMED"
                    record_event("RESUME", "주행 재개", t)

            elif scenario in ["B2", "B2_FAIL"]:
                try:
                    replan_start = (x_hat, y_hat, math.degrees(theta_hat))
                    _, current_smooth, val_info = plan_and_validate(grid_map, replan_start, goal_pose)
                    closest_idx = 0
                    cte_prev = 0.0
                    cte_integral = 0.0
                    record_event(
                        "REPLAN",
                        "우회 경로 재계획",
                        t,
                        f"| 최대곡률={val_info['max_curvature']:.4f} m^-1, 최소여유={val_info['min_clearance']:.3f} m",
                    )
                    state = "RESUMED"
                    record_event("RESUME", "주행 재개", t)
                except RuntimeError as err:
                    state = "FAIL_SAFE_STOP"
                    fail_reason = str(err)
                    record_event("FAIL_SAFE", "안전 정지(경로 실패)", t, f"| 사유: {fail_reason}")
                    break

        # ----------------------------------------------------------------------
        # (3) 차량 이동(0.1 s) 및 센서 관측 갱신(0.2 s)
        # ----------------------------------------------------------------------
        true_robot = true_robot.move(v_cmd, delta_cmd, dt=dt, add_noise=True)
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

    final_pos_err = math.sqrt((true_robot.x - goal_pose[0]) ** 2 + (true_robot.y - goal_pose[1]) ** 2)
    final_head_err_rad = (true_robot.theta - goal_theta + math.pi) % (2.0 * math.pi) - math.pi
    final_head_err_deg = abs(math.degrees(final_head_err_rad))

    print(f"--- [시나리오 {scenario} 최종 요약] ---")
    print(f"  * 최종 상태         : {state} (충돌 여부: {collision_flag}, 최소 여유: {driven_min_clearance:.4f} m)")
    if fail_reason is None:
        print(f"  * 주차 완료 시간    : {arrival_time} s (제한: 90.0 s 이내)")
        print(f"  * 최종 목표 위치오차: {final_pos_err:.4f} m (기준 <= 0.25 m)")
        print(f"  * 최종 목표 방향오차: {final_head_err_deg:.4f} deg (기준 <= 10.0 deg)\n")
    else:
        print(f"  * 정지 자세(실제)   : ({true_robot.x:.2f} m, {true_robot.y:.2f} m, {math.degrees(true_robot.theta):.2f}°)")
        print(f"  * 실패 원인 기록    : {fail_reason}\n")

    # --------------------------------------------------------------------------
    # (4) 지도 위 경로 및 핵심 이벤트 시점 마커 시각화
    # --------------------------------------------------------------------------
    if save_fig:
        title_map = {
            "A2": "문제 2-2 (a) 지도 A : 3.0 s 센서 누락·정지·재측위·주행 재개 결과",
            "B2": "문제 2-2 (b) 지도 B : 아래 통로 차단·정지·위쪽 통로 재계획 결과",
            "B2_FAIL": "문제 2-2 (c) 지도 B : 유효 경로 부재 시 안전 정지 및 실패 기록",
        }
        fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=200)
        draw_grid_map(ax, grid_map, title_map[scenario])

        ax.plot([p[0] for p in init_smooth], [p[1] for p in init_smooth], "b--", lw=1.8, label="초기 계획 경로")
        if scenario == "B2" and fail_reason is None:
            ax.plot([p[0] for p in current_smooth], [p[1] for p in current_smooth], "g-", lw=2.2, label="재계획 우회 경로")

        ax.plot([p[0] for p in est_traj], [p[1] for p in est_traj], "c:", lw=1.6, label="PF 추정 궤적")
        ax.plot([p[0] for p in true_traj], [p[1] for p in true_traj], "r-", lw=1.9, label="실제 주행 궤적")

        marker_styles = {
            "FAULT":     ("v", "#EA580C", "장애 발생", (-0.85, 0.95)),
            "STOP":      ("s", "#DC2626", "정지 완료", (-0.75, -1.05)),
            "RELOC":     ("D", "#7C3AED", "재측위 완료", (1.10, 1.05)),
            "REPLAN":    ("D", "#7C3AED", "경로 재계획", (1.15, 1.05)),
            "RESUME":    ("^", "#0891B2", "주행 재개", (1.15, -1.05)),
            "FAIL_SAFE": ("X", "#991B1B", "경로 실패 정지", (1.35, 0.95)),
        }

        for ev in event_logs:
            key = ev["key"]
            if key not in marker_styles:
                continue
            mk, col, short_lbl, (dx_txt, dy_txt) = marker_styles[key]
            ex, ey, _ = ev["true_pose"]
            ax.scatter(ex, ey, marker=mk, c=col, s=115, edgecolors="white", linewidths=0.8, zorder=8,
                       label=f"{short_lbl} (t={ev['t']}s)")
            ax.annotate(
                f"{short_lbl}\n(t={ev['t']}s)",
                xy=(ex, ey),
                xytext=(ex + dx_txt, ey + dy_txt),
                fontsize=8,
                fontweight="bold",
                color=col,
                ha="center",
                arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
                zorder=9,
            )

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=8)

        plt.tight_layout()
        plt.savefig(f"fig_2_2_{scenario}.png")
        plt.close()


if __name__ == "__main__":
    run_scenario_2_2(scenario="A2", seed=42, save_fig=True)
    run_scenario_2_2(scenario="B2", seed=42, save_fig=True)
    run_scenario_2_2(scenario="B2_FAIL", seed=42, save_fig=True)
    print("저장 완료 : fig_2_2_A2.png, fig_2_2_B2.png, fig_2_2_B2_FAIL.png")
