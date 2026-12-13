# -*- coding: utf-8 -*-
"""로봇공학개론 문제 4 - GraphSLAM


수행 단계:
    1) 지도 A / Bicycle Model 기반 폐루프 주행 및 센서 로그 생성
    2) 오도메트리 적분으로 초기 자세 추정, 거리 관측 다변측량으로 랜드마크 초기화
    3) Gauss-Newton 최적화 (루프 폐쇄 전 / 후)
    4) 실제 궤적 및 랜드마크 기준 오차 보고
    5) 보고서용 PNG 2종 저장

주의:
    - 실제 랜드마크 좌표는 로그 생성 및 오차 평가에만 사용한다.
    - GraphSLAM 초기화/최적화에는 미지 랜드마크 참값을 사용하지 않는다.
    - 오도메트리 및 루프 폐쇄의 표준편차는 과제에서 별도 지정되지 않아
      명시적인 시뮬레이션 가정으로 설정했다(아래 NOISE 설정 참조).
"""

import math
import random
import heapq
import os

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# -----------------------------------------------------------------------------
# Matplotlib 한글 폰트: Windows(Malgun Gothic) 우선, 기타 환경은 사용 가능한
# 한글 폰트를 순서대로 선택한다. 유니코드 아래첨자 문자는 쓰지 않는다.
# -----------------------------------------------------------------------------
try:
    from matplotlib import font_manager
    _font_names = {f.name for f in font_manager.fontManager.ttflist}
    for _candidate in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if _candidate in _font_names:
            matplotlib.rcParams["font.family"] = _candidate
            break
except Exception:
    pass
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.facecolor"] = "white"
matplotlib.rcParams["savefig.facecolor"] = "white"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# 0. 과제 및 시뮬레이션 설정
# =============================================================================
SEED = 42
DT = 0.1                         # 차량 제어 주기 [s]
SENSOR_PERIOD = 0.2              # 거리 센서 주기 [s] (보고서 기준)
NODE_STRIDE = int(round(SENSOR_PERIOD / DT))

# 보고서에 명시된 Bicycle Model / 거리 센서 파라미터
WHEEL_BASE = 1.0                 # 축거 [m]
VEHICLE_WIDTH = 0.7              # 차체 폭 [m]
FRONT_OVERHANG = 1.3             # 뒤차축 기준 전방 길이 [m]
REAR_OVERHANG = 0.3              # 뒤차축 기준 후방 길이 [m]
SIGMA_V = 0.10                   # 속도 잡음 표준편차 [m/s]
SIGMA_STEER = math.radians(2.0)  # 조향각 잡음 표준편차 [rad]
MAX_STEER = math.radians(35.0)
SIGMA_RANGE = 0.40               # 거리 관측 잡음 표준편차 [m]
MAX_RANGE = 4.0                  # 거리 센서 최대 감지 거리 [m]

# 과제에 오도메트리/재방문 상대자세 측정의 공분산이 별도로 주어지지 않아
# 재현 가능한 실험을 위해 둔 가정값이다. 로그 생성과 최적화에서 동일하게 사용.
SIGMA_ODOM_XY = 0.025            # 그래프 노드 간 오도메트리 상대 이동 표준편차 [m]
SIGMA_ODOM_THETA = math.radians(0.35)
SIGMA_LOOP_XY = 0.10             # scan-matching 재방문 상대이동 표준편차 [m]
SIGMA_LOOP_THETA = math.radians(2.0)

# 지도 A: 장애물 셀은 [7,11)x[5,8), [12,15)x[7,9)
MAP_W, MAP_H = 18, 12
START_POSE = (2.5, 3.5, 0.0)
KNOWN_LANDMARKS = {"L1": (4.5, 2.5)}
TRUE_LANDMARKS = {
    "L1": (4.5, 2.5),
    "L2": (8.5, 4.5),
    "L3": (12.5, 2.5),
    "L4": (16.5, 5.5),
}
UNKNOWN_IDS = ("L2", "L3", "L4")


# =============================================================================
# 1. 기초 함수 / 지도 / 차량 모델
# =============================================================================
def clip(value, lower, upper):
    return max(lower, min(upper, value))


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pose_between(pose_i, pose_j):
    """SE(2) 상대변환 T_i^-1 T_j = (dx_local, dy_local, dtheta)."""
    xi, yi, thi = pose_i
    xj, yj, thj = pose_j
    dx, dy = xj - xi, yj - yi
    c, s = math.cos(thi), math.sin(thi)
    return (
        c * dx + s * dy,
        -s * dx + c * dy,
        wrap_angle(thj - thi),
    )


def compose_pose(pose_i, relative):
    """전역 자세 pose_i에 로컬 상대변환을 합성한다."""
    xi, yi, thi = pose_i
    dx, dy, dth = relative
    c, s = math.cos(thi), math.sin(thi)
    return (
        xi + c * dx - s * dy,
        yi + s * dx + c * dy,
        wrap_angle(thi + dth),
    )


class GridMap:
    def __init__(self):
        self.width = MAP_W
        self.height = MAP_H
        self.grid = [[0 for _ in range(self.height)] for _ in range(self.width)]
        for i in range(7, 11):
            for j in range(5, 8):
                self.grid[i][j] = 1
        for i in range(12, 15):
            for j in range(7, 9):
                self.grid[i][j] = 1
        self.landmarks = dict(TRUE_LANDMARKS)

    def is_occupied_cell(self, i, j):
        if i < 0 or i >= self.width or j < 0 or j >= self.height:
            return True
        return self.grid[i][j] == 1


class Robot:
    """뒤차축 중심 좌표를 상태로 쓰는 Simple Bicycle Model."""
    def __init__(self, x, y, theta):
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

    def pose(self):
        return (self.x, self.y, self.theta)

    def move(self, v_cmd, delta_cmd, rng, add_noise=True):
        if add_noise:
            v_real = 0.0 if v_cmd == 0.0 else clip(
                v_cmd + rng.gauss(0.0, SIGMA_V), 0.0, 1.0
            )
            delta_real = clip(
                delta_cmd + rng.gauss(0.0, SIGMA_STEER), -MAX_STEER, MAX_STEER
            )
        else:
            v_real = clip(v_cmd, 0.0, 1.0)
            delta_real = clip(delta_cmd, -MAX_STEER, MAX_STEER)

        # 보고서의 전진 오일러 적분식
        nx = self.x + v_real * math.cos(self.theta) * DT
        ny = self.y + v_real * math.sin(self.theta) * DT
        nth = wrap_angle(self.theta + (v_real * math.tan(delta_real) / WHEEL_BASE) * DT)
        return Robot(nx, ny, nth)

    def sense(self, grid_map, rng):
        """뒤차축 중심에서 각 ID 랜드마크까지의 거리 관측."""
        measurements = {}
        for landmark_id, (lx, ly) in grid_map.landmarks.items():
            distance = math.hypot(self.x - lx, self.y - ly)
            if distance <= MAX_RANGE:
                z = distance + rng.gauss(0.0, SIGMA_RANGE)
                measurements[landmark_id] = max(0.0, z)
        return measurements

    def footprint_corners(self):
        """차체 네 꼭짓점. 뒤차축 기준 전방 1.3m, 후방 0.3m."""
        c, s = math.cos(self.theta), math.sin(self.theta)
        local = (
            (FRONT_OVERHANG,  VEHICLE_WIDTH / 2.0),
            (FRONT_OVERHANG, -VEHICLE_WIDTH / 2.0),
            (-REAR_OVERHANG, -VEHICLE_WIDTH / 2.0),
            (-REAR_OVERHANG,  VEHICLE_WIDTH / 2.0),
        )
        return [
            (self.x + dx * c - dy * s, self.y + dx * s + dy * c)
            for dx, dy in local
        ]

    def check_collision(self, grid_map):
        """차체 사각형과 각 점유 셀 사각형의 SAT 교차 검사.

        기존 코드의 경계 표본점 검사와 달리, 셀 내부가 차체에 완전히 포함되는
        경우도 탐지한다. 지도 경계 바깥으로 차체가 나가도 충돌로 판정한다.
        """
        corners = self.footprint_corners()
        eps = 1e-10
        for px, py in corners:
            if px < -eps or px > grid_map.width + eps or py < -eps or py > grid_map.height + eps:
                return True

        min_x = max(0, int(math.floor(min(p[0] for p in corners))))
        max_x = min(grid_map.width - 1, int(math.floor(max(p[0] for p in corners))))
        min_y = max(0, int(math.floor(min(p[1] for p in corners))))
        max_y = min(grid_map.height - 1, int(math.floor(max(p[1] for p in corners))))

        # SAT 축: 월드 x/y, 차량 종/횡축
        c, s = math.cos(self.theta), math.sin(self.theta)
        axes = ((1.0, 0.0), (0.0, 1.0), (c, s), (-s, c))
        for i in range(min_x, max_x + 1):
            for j in range(min_y, max_y + 1):
                if not grid_map.is_occupied_cell(i, j):
                    continue
                cell_center = (i + 0.5, j + 0.5)
                separated = False
                for ax, ay in axes:
                    # 차량 중심은 뒤차축에서 0.5m 전방
                    rcx = self.x + 0.5 * c
                    rcy = self.y + 0.5 * s
                    distance = abs((cell_center[0] - rcx) * ax + (cell_center[1] - rcy) * ay)
                    robot_radius = 0.8 * abs(ax * c + ay * s) + (VEHICLE_WIDTH / 2.0) * abs(-ax * s + ay * c)
                    cell_radius = 0.5 * (abs(ax) + abs(ay))
                    if distance >= robot_radius + cell_radius - eps:
                        separated = True
                        break
                if not separated:
                    return True
        return False


# =============================================================================
# 2. 관측 기하가 확보되는 폐루프 경로 생성
# =============================================================================
def build_rounded_path(waypoints, radius=1.65, step=0.04):
    """직선과 원호 필렛으로 구성된 주행 경로."""
    if len(waypoints) < 3:
        raise ValueError("waypoints는 최소 3개가 필요합니다.")

    corners = []
    for k in range(1, len(waypoints) - 1):
        a, b, c = waypoints[k - 1], waypoints[k], waypoints[k + 1]
        vin = (b[0] - a[0], b[1] - a[1])
        vout = (c[0] - b[0], c[1] - b[1])
        lin, lout = math.hypot(*vin), math.hypot(*vout)
        if lin < 1e-9 or lout < 1e-9:
            raise ValueError("연속 waypoint는 서로 달라야 합니다.")
        u = (vin[0] / lin, vin[1] / lin)
        v = (vout[0] / lout, vout[1] / lout)
        cross = u[0] * v[1] - u[1] * v[0]
        dot = clip(u[0] * v[0] + u[1] * v[1], -1.0, 1.0)
        phi = math.atan2(cross, dot)
        td = radius * math.tan(abs(phi) / 2.0)
        if td * 2.0 > min(lin, lout) - 1e-8:
            raise ValueError("반경이 waypoint 간격보다 큽니다. radius를 줄이세요.")
        corners.append((u, v, phi, td))

    points = [tuple(waypoints[0])]

    def append_line(dst, p0, p1):
        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n = max(1, int(math.ceil(length / step)))
        for q in range(1, n + 1):
            t = q / n
            dst.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))

    current = tuple(waypoints[0])
    for index, (u, v, phi, td) in enumerate(corners, start=1):
        bx, by = waypoints[index]
        p_in = (bx - u[0] * td, by - u[1] * td)
        p_out = (bx + v[0] * td, by + v[1] * td)
        append_line(points, current, p_in)

        sign = 1.0 if phi > 0 else -1.0
        normal = (-u[1] * sign, u[0] * sign)
        center = (p_in[0] + normal[0] * radius, p_in[1] + normal[1] * radius)
        r0 = (p_in[0] - center[0], p_in[1] - center[1])
        arc_n = max(3, int(math.ceil(radius * abs(phi) / step)))
        for q in range(1, arc_n + 1):
            a = phi * q / arc_n
            points.append((
                center[0] + r0[0] * math.cos(a) - r0[1] * math.sin(a),
                center[1] + r0[0] * math.sin(a) + r0[1] * math.cos(a),
            ))
        current = p_out

    append_line(points, current, tuple(waypoints[-1]))

    headings = []
    for k in range(len(points)):
        if k == 0:
            dx, dy = points[1][0] - points[0][0], points[1][1] - points[0][1]
        elif k == len(points) - 1:
            dx, dy = points[-1][0] - points[-2][0], points[-1][1] - points[-2][1]
        else:
            dx = points[k + 1][0] - points[k - 1][0]
            dy = points[k + 1][1] - points[k - 1][1]
        headings.append(math.atan2(dy, dx))
    return points, headings


def nearest_forward_index(robot, path, previous_index, search_ahead=100):
    lo = max(0, previous_index - 3)
    hi = min(len(path), previous_index + search_ahead + 1)
    best_i, best_d2 = previous_index, float("inf")
    for i in range(lo, hi):
        dx, dy = robot.x - path[i][0], robot.y - path[i][1]
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_i, best_d2 = i, d2
    return max(previous_index, best_i)


def lookahead_index(path, start_index, lookahead_distance):
    distance = 0.0
    i = start_index
    while i < len(path) - 1 and distance < lookahead_distance:
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        distance += math.hypot(dx, dy)
        i += 1
    return i


def make_odometry_measurement(true_i, true_j, rng):
    """GT 상대변환에 센서 잡음을 더해 오도메트리 측정치를 모사."""
    dx, dy, dth = pose_between(true_i, true_j)
    return (
        dx + rng.gauss(0.0, SIGMA_ODOM_XY),
        dy + rng.gauss(0.0, SIGMA_ODOM_XY),
        wrap_angle(dth + rng.gauss(0.0, SIGMA_ODOM_THETA)),
    )


def make_loop_measurement(true_i, true_j, rng):
    """재방문 scan matching 상대자세 측정(독립 오차)."""
    dx, dy, dth = pose_between(true_i, true_j)
    return (
        dx + rng.gauss(0.0, SIGMA_LOOP_XY),
        dy + rng.gauss(0.0, SIGMA_LOOP_XY),
        wrap_angle(dth + rng.gauss(0.0, SIGMA_LOOP_THETA)),
    )


def generate_closed_loop_log(grid_map, seed=SEED):
    """충돌 검사와 센서 관측을 포함한 폐루프 주행 로그를 생성한다.

    경로는 L2/L3 관측 위치를 서로 다른 방향에서 확보하도록 설계했다.
    특히 x=11.5m 수직 통로를 통과하면서 L2/L3 거리 관측의 관측점 배치를
    비공선(non-collinear)으로 만들어 거리 삼각측량의 반사 모호성을 줄인다.
    """
    rng = random.Random(seed)
    waypoints = [
        (2.5, 3.5),
        (11.5, 3.5),
        (11.5, 10.7),
        (16.0, 10.7),
        (16.0, 3.5),
        (2.5, 3.5),
    ]
    path, _ = build_rounded_path(waypoints, radius=1.65, step=0.04)
    robot = Robot(*START_POSE)

    true_nodes = [robot.pose()]
    odom_edges = []
    range_edges = []
    collision_steps = []
    closest_index = 0
    max_steps = 2400
    lookahead = 0.95
    final_pose_reached = False

    # 시작 시점 센서 데이터
    for lid, z in robot.sense(grid_map, rng).items():
        range_edges.append((0, lid, z))

    for step in range(1, max_steps + 1):
        closest_index = nearest_forward_index(robot, path, closest_index)
        target_index = lookahead_index(path, closest_index, lookahead)
        tx, ty = path[target_index]
        alpha = wrap_angle(math.atan2(ty - robot.y, tx - robot.x) - robot.theta)
        delta_cmd = math.atan2(2.0 * WHEEL_BASE * math.sin(alpha), lookahead)
        delta_cmd = clip(delta_cmd, -MAX_STEER, MAX_STEER)

        remaining = 0.0
        for q in range(closest_index, len(path) - 1):
            remaining += math.hypot(path[q + 1][0] - path[q][0], path[q + 1][1] - path[q][1])
        if remaining > 2.0:
            v_cmd = 0.48 if abs(delta_cmd) < math.radians(22.0) else 0.40
        else:
            v_cmd = clip(0.12 + 0.18 * remaining / 2.0, 0.12, 0.30)

        robot = robot.move(v_cmd, delta_cmd, rng, add_noise=True)
        if robot.check_collision(grid_map):
            collision_steps.append(step)

        # 그래프 노드와 거리 센서의 주기를 0.2초로 동기화
        if step % NODE_STRIDE == 0:
            current_index = len(true_nodes)
            true_nodes.append(robot.pose())
            previous_true_pose = true_nodes[-2]
            odom_edges.append((current_index - 1, current_index,
                               *make_odometry_measurement(previous_true_pose, true_nodes[-1], rng)))
            for lid, z in robot.sense(grid_map, rng).items():
                range_edges.append((current_index, lid, z))

            distance_to_start = math.hypot(robot.x - START_POSE[0], robot.y - START_POSE[1])
            near_end_of_path = closest_index >= int(0.995 * (len(path) - 1))
            if near_end_of_path and distance_to_start <= 0.16:
                final_pose_reached = True
                break

    if not final_pose_reached:
        raise RuntimeError(
            "폐루프 종료 조건에 도달하지 못했습니다. 경로 추종 파라미터를 확인하세요."
        )

    # 마지막 재방문 시점 한 곳에서만 loop edge를 추가한다.
    # 연속 프레임의 동일 장소 관측을 독립 제약으로 중복 계수하지 않는다.
    final_index = len(true_nodes) - 1
    loop_edges = [(0, final_index, *make_loop_measurement(true_nodes[0], true_nodes[-1], rng))]

    # 오도메트리 적분으로 얻은 초기 자세(참값 접근 금지)
    odom_nodes = [tuple(START_POSE)]
    for i, j, dx, dy, dth in odom_edges:
        odom_nodes.append(compose_pose(odom_nodes[-1], (dx, dy, dth)))

    return {
        "true_nodes": true_nodes,
        "odom_nodes": odom_nodes,
        "odom_edges": odom_edges,
        "range_edges": range_edges,
        "loop_edges": loop_edges,
        "collision_steps": collision_steps,
        "collision_count": len(collision_steps),
        "dt_node": SENSOR_PERIOD,
        "path": path,
        "max_steps": max_steps,
    }


# =============================================================================
# 3. 미지 랜드마크 초기화: 거리 기반 coarse grid search + GN 정제
# =============================================================================
def initialize_unknown_landmarks(odom_nodes, range_edges, unknown_ids):
    """미지 랜드마크 참값 없이 odometry+range만으로 초기화.

    거리 관측 비용을 지도 안의 0.25m grid에서 평가한 뒤 최저 비용 후보로
    시작하고, 2D Gauss-Newton으로 연속 좌표를 정제한다.
    """
    initialized = {}
    for lid in unknown_ids:
        observations = [(odom_nodes[t][0], odom_nodes[t][1], z)
                       for (t, obs_id, z) in range_edges if obs_id == lid]
        if len(observations) < 3:
            raise RuntimeError("{}: 랜드마크 초기화에 필요한 관측 수가 부족합니다.".format(lid))

        candidates = []
        for ix in range(1, MAP_W * 4):
            x = ix * 0.25
            for iy in range(1, MAP_H * 4):
                y = iy * 0.25
                # 맵 안의 장애물 셀 중심/내부를 후보에서 제외
                ci, cj = int(math.floor(x)), int(math.floor(y))
                if ci < MAP_W and cj < MAP_H and grid_map_static_occupied(ci, cj):
                    continue
                cost = 0.0
                for px, py, z in observations:
                    residual = (math.hypot(x - px, y - py) - z) / SIGMA_RANGE
                    cost += residual * residual
                candidates.append((cost, x, y))

        best_cost, mx, my = heapq.nsmallest(1, candidates)[0]

        # 2D GN 정제: r_i = ||m-p_i|| - z_i
        for _ in range(30):
            h00 = h01 = h11 = g0 = g1 = 0.0
            for px, py, z in observations:
                dx, dy = mx - px, my - py
                distance = max(math.hypot(dx, dy), 1e-9)
                residual = distance - z
                jx, jy = dx / distance, dy / distance
                weight = 1.0 / (SIGMA_RANGE * SIGMA_RANGE)
                h00 += weight * jx * jx
                h01 += weight * jx * jy
                h11 += weight * jy * jy
                g0 += weight * jx * residual
                g1 += weight * jy * residual
            det = h00 * h11 - h01 * h01
            if det < 1e-12:
                break
            dmx = -(h11 * g0 - h01 * g1) / det
            dmy = -(-h01 * g0 + h00 * g1) / det
            scale = 1.0
            old_cost = sum((math.hypot(mx - px, my - py) - z) ** 2 for px, py, z in observations)
            accepted = False
            for _line in range(8):
                nx, ny = mx + scale * dmx, my + scale * dmy
                new_cost = sum((math.hypot(nx - px, ny - py) - z) ** 2 for px, py, z in observations)
                if new_cost <= old_cost:
                    mx, my = nx, ny
                    accepted = True
                    break
                scale *= 0.5
            if not accepted or math.hypot(scale * dmx, scale * dmy) < 1e-5:
                break

        initialized[lid] = (mx, my)
    return initialized


def grid_map_static_occupied(i, j):
    return (7 <= i <= 10 and 5 <= j <= 7) or (12 <= i <= 14 and 7 <= j <= 8)


# =============================================================================
# 4. 희소 정규방정식 / Cholesky 선형해법
# =============================================================================
def sparse_add(H, row, col, value):
    """대칭행렬의 하삼각 성분만 저장한다."""
    if abs(value) < 1e-18:
        return
    if row < col:
        row, col = col, row
    H[row][col] = H[row].get(col, 0.0) + value


def accumulate_factor(H, g, residuals, sigmas, jacobian_rows):
    """희소 J^T W J, J^T W r 누적 (하삼각만 저장)."""
    for r, residual in enumerate(residuals):
        inv_sigma = 1.0 / sigmas[r]
        weighted_residual = residual * inv_sigma
        terms = [(idx, deriv * inv_sigma) for idx, deriv in jacobian_rows[r]
                 if abs(deriv) > 1e-18]
        for ia, ja in terms:
            g[ia] += ja * weighted_residual
        for ia, ja in terms:
            for ib, jb in terms:
                if ia >= ib:
                    sparse_add(H, ia, ib, ja * jb)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sparse_cholesky_solve(lower, rhs):
    """사전순서 하삼각 희소 Cholesky 분해로 SPD 시스템을 직접 풀이.

    정규방정식은 pose-chain + landmark 관측 구조이므로 pose 변수를 먼저
    제거하면 fill-in이 제한적이다. 피벗이 필요한 비정부호 행렬은 오류 처리한다.
    """
    n = len(rhs)
    if n == 0:
        return []

    A = [row.copy() for row in lower]
    column_rows = [set() for _ in range(n)]
    for i, row in enumerate(A):
        for j, value in row.items():
            if j < i and abs(value) > 1e-18:
                column_rows[j].add(i)

    # L의 k번째 열: {i: L[i,k]}, 그리고 대각 L[k,k]
    L_columns = [None] * n
    L_diagonal = [0.0] * n

    for k in range(n):
        pivot = A[k].get(k, 0.0)
        if pivot <= 1e-14:
            raise ArithmeticError(
                "희소 Cholesky 분해 실패(비양의 피벗 {}). 관측 기하/가중치를 확인하세요.".format(pivot)
            )
        diag = math.sqrt(pivot)
        L_diagonal[k] = diag

        neighbors = [i for i in column_rows[k]
                     if i > k and abs(A[i].get(k, 0.0)) > 1e-18]
        neighbors.sort()
        coeff = {i: A[i][k] / diag for i in neighbors}
        L_columns[k] = coeff

        # Schur complement: A <- A - L[:,k] L[:,k]^T
        for pos, i in enumerate(neighbors):
            li = coeff[i]
            row_i = A[i]
            for j in neighbors[:pos + 1]:
                old = row_i.get(j, 0.0)
                new_value = old - li * coeff[j]
                row_i[j] = new_value
                if j < i and abs(old) <= 1e-18 and abs(new_value) > 1e-18:
                    column_rows[j].add(i)

    # Forward solve L y = b
    y = rhs[:]
    for k in range(n):
        y[k] /= L_diagonal[k]
        value = y[k]
        for i, lik in L_columns[k].items():
            y[i] -= lik * value

    # Backward solve L^T x = y
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        value = y[k]
        for i, lik in L_columns[k].items():
            value -= lik * x[i]
        x[k] = value / L_diagonal[k]
    return x



# =============================================================================
# 5. GraphSLAM Gauss-Newton
# =============================================================================
class GraphSLAM2D:
    def __init__(self, known_landmarks, unknown_ids):
        self.known_landmarks = dict(known_landmarks)
        self.unknown_ids = tuple(unknown_ids)
        self.lm_index = {lid: k for k, lid in enumerate(self.unknown_ids)}

    @staticmethod
    def _edge_error_and_jacobians(pose_i, pose_j, measurement):
        xi, yi, thi = pose_i
        xj, yj, thj = pose_j
        zdx, zdy, zdth = measurement
        dx, dy = xj - xi, yj - yi
        c, s = math.cos(thi), math.sin(thi)
        residual = (
            c * dx + s * dy - zdx,
            -s * dx + c * dy - zdy,
            wrap_angle(thj - thi - zdth),
        )
        Ji = (
            (-c, -s, -s * dx + c * dy),
            ( s, -c, -c * dx - s * dy),
            (0.0, 0.0, -1.0),
        )
        Jj = (
            (c, s, 0.0),
            (-s, c, 0.0),
            (0.0, 0.0, 1.0),
        )
        return residual, Ji, Jj

    def _variable_index(self, pose_index, component, num_poses):
        # pose 0은 변수에 포함하지 않는다. 따라서 첫 자세는 수학적으로 정확히 고정된다.
        if pose_index == 0:
            return None
        return 3 * (pose_index - 1) + component

    def _landmark_base(self, landmark_id, num_poses):
        return 3 * (num_poses - 1) + 2 * self.lm_index[landmark_id]

    def _build_normal_equations(self, poses, landmarks, log_data, include_loop):
        nposes = len(poses)
        dim = 3 * (nposes - 1) + 2 * len(self.unknown_ids)
        H = [dict() for _ in range(dim)]
        g = [0.0] * dim
        cost = 0.0

        # (1) Odometry relative-pose factors
        for i, j, zdx, zdy, zdth in log_data["odom_edges"]:
            residual, Ji, Jj = self._edge_error_and_jacobians(
                poses[i], poses[j], (zdx, zdy, zdth)
            )
            rows = []
            for r in range(3):
                terms = []
                for comp in range(3):
                    vi = self._variable_index(i, comp, nposes)
                    vj = self._variable_index(j, comp, nposes)
                    if vi is not None:
                        terms.append((vi, Ji[r][comp]))
                    if vj is not None:
                        terms.append((vj, Jj[r][comp]))
                rows.append(terms)
            sigmas = (SIGMA_ODOM_XY, SIGMA_ODOM_XY, SIGMA_ODOM_THETA)
            accumulate_factor(H, g, residual, sigmas, rows)
            cost += sum((residual[k] / sigmas[k]) ** 2 for k in range(3))

        # (2) Landmark range factors: ||p_t - m_l|| - z
        for t, lid, z in log_data["range_edges"]:
            px, py, _ = poses[t]
            if lid in self.known_landmarks:
                mx, my = self.known_landmarks[lid]
                lm_base = None
            elif lid in self.lm_index:
                mx, my = landmarks[lid]
                lm_base = self._landmark_base(lid, nposes)
            else:
                continue

            dx, dy = px - mx, py - my
            distance = max(math.hypot(dx, dy), 1e-9)
            jx, jy = dx / distance, dy / distance
            residual = distance - z
            row = []
            vx = self._variable_index(t, 0, nposes)
            vy = self._variable_index(t, 1, nposes)
            if vx is not None:
                row.append((vx, jx))
            if vy is not None:
                row.append((vy, jy))
            if lm_base is not None:
                row.append((lm_base, -jx))
                row.append((lm_base + 1, -jy))
            accumulate_factor(H, g, (residual,), (SIGMA_RANGE,), (row,))
            cost += (residual / SIGMA_RANGE) ** 2

        # (3) Single independent loop-closure factor
        if include_loop:
            for i, j, zdx, zdy, zdth in log_data["loop_edges"]:
                residual, Ji, Jj = self._edge_error_and_jacobians(
                    poses[i], poses[j], (zdx, zdy, zdth)
                )
                rows = []
                for r in range(3):
                    terms = []
                    for comp in range(3):
                        vi = self._variable_index(i, comp, nposes)
                        vj = self._variable_index(j, comp, nposes)
                        if vi is not None:
                            terms.append((vi, Ji[r][comp]))
                        if vj is not None:
                            terms.append((vj, Jj[r][comp]))
                    rows.append(terms)
                sigmas = (SIGMA_LOOP_XY, SIGMA_LOOP_XY, SIGMA_LOOP_THETA)
                accumulate_factor(H, g, residual, sigmas, rows)
                cost += sum((residual[k] / sigmas[k]) ** 2 for k in range(3))

        return H, g, cost

    def _cost(self, poses, landmarks, log_data, include_loop):
        total = 0.0
        for i, j, zdx, zdy, zdth in log_data["odom_edges"]:
            r, _, _ = self._edge_error_and_jacobians(poses[i], poses[j], (zdx, zdy, zdth))
            total += (r[0] / SIGMA_ODOM_XY) ** 2
            total += (r[1] / SIGMA_ODOM_XY) ** 2
            total += (r[2] / SIGMA_ODOM_THETA) ** 2
        for t, lid, z in log_data["range_edges"]:
            px, py, _ = poses[t]
            if lid in self.known_landmarks:
                mx, my = self.known_landmarks[lid]
            else:
                mx, my = landmarks[lid]
            r = math.hypot(px - mx, py - my) - z
            total += (r / SIGMA_RANGE) ** 2
        if include_loop:
            for i, j, zdx, zdy, zdth in log_data["loop_edges"]:
                r, _, _ = self._edge_error_and_jacobians(poses[i], poses[j], (zdx, zdy, zdth))
                total += (r[0] / SIGMA_LOOP_XY) ** 2
                total += (r[1] / SIGMA_LOOP_XY) ** 2
                total += (r[2] / SIGMA_LOOP_THETA) ** 2
        return total

    def optimize(self, log_data, include_loop=False, max_iterations=25):
        poses = [list(p) for p in log_data["odom_nodes"]]
        initial_landmarks = initialize_unknown_landmarks(
            log_data["odom_nodes"], log_data["range_edges"], self.unknown_ids
        )
        landmarks = {lid: tuple(initial_landmarks[lid]) for lid in self.unknown_ids}

        damping = 1e-5
        current_cost = self._cost(poses, landmarks, log_data, include_loop)
        accepted_iterations = 0

        for iteration in range(max_iterations):
            H, g, _ = self._build_normal_equations(poses, landmarks, log_data, include_loop)
            # 작은 LM 감쇠를 더한 damped Gauss-Newton. 구조적 gauge는 pose0 제거로 해소.
            Hd = [row.copy() for row in H]
            for k in range(len(Hd)):
                d = max(Hd[k].get(k, 0.0), 1.0)
                sparse_add(Hd, k, k, damping * d)
            delta = sparse_cholesky_solve(Hd, [-v for v in g])

            delta_norm = math.sqrt(dot(delta, delta))
            if delta_norm < 1e-7:
                break

            accepted = False
            scale = 1.0
            for _line_search in range(9):
                trial_poses = [p[:] for p in poses]
                trial_landmarks = dict(landmarks)
                for pose_index in range(1, len(poses)):
                    base = 3 * (pose_index - 1)
                    trial_poses[pose_index][0] += scale * delta[base]
                    trial_poses[pose_index][1] += scale * delta[base + 1]
                    trial_poses[pose_index][2] = wrap_angle(
                        trial_poses[pose_index][2] + scale * delta[base + 2]
                    )
                lm_start = 3 * (len(poses) - 1)
                for li, lid in enumerate(self.unknown_ids):
                    base = lm_start + 2 * li
                    old = trial_landmarks[lid]
                    trial_landmarks[lid] = (
                        old[0] + scale * delta[base],
                        old[1] + scale * delta[base + 1],
                    )

                trial_cost = self._cost(trial_poses, trial_landmarks, log_data, include_loop)
                if trial_cost < current_cost - 1e-10:
                    poses = trial_poses
                    landmarks = trial_landmarks
                    current_cost = trial_cost
                    damping = max(damping * 0.35, 1e-9)
                    accepted = True
                    accepted_iterations += 1
                    break
                scale *= 0.5

            if not accepted:
                damping *= 10.0
                if damping > 1e5:
                    break
            elif scale * delta_norm < 1e-6:
                break

        return {
            "poses": [tuple(p) for p in poses],
            "init_landmarks": initial_landmarks,
            "est_landmarks": landmarks,
            "cost": current_cost,
            "accepted_iterations": accepted_iterations,
            "linear_solver": "sparse Cholesky",
        }


# =============================================================================
# 6. 평가 / 관측 기하
# =============================================================================
def trajectory_metrics(estimated, truth):
    if len(estimated) != len(truth):
        raise ValueError("추정 궤적과 참 궤적의 노드 수가 다릅니다.")
    position_errors = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(estimated, truth)]
    heading_errors = [abs(math.degrees(wrap_angle(a[2] - b[2]))) for a, b in zip(estimated, truth)]
    return {
        "position_errors": position_errors,
        "heading_errors": heading_errors,
        "position_rmse": math.sqrt(sum(v * v for v in position_errors) / len(position_errors)),
        "position_max": max(position_errors),
        "position_final": position_errors[-1],
        "heading_rmse": math.sqrt(sum(v * v for v in heading_errors) / len(heading_errors)),
    }


def landmark_observation_geometry(log_data, landmark_id):
    """거리 제약의 2D 정보행렬 고유값(폐형식)을 통해 관측 기하 확인."""
    h00 = h01 = h11 = 0.0
    count = 0
    for t, lid, _z in log_data["range_edges"]:
        if lid != landmark_id:
            continue
        px, py, _ = log_data["true_nodes"][t]
        mx, my = TRUE_LANDMARKS[landmark_id]
        dx, dy = px - mx, py - my
        d = max(math.hypot(dx, dy), 1e-9)
        ux, uy = dx / d, dy / d
        h00 += ux * ux
        h01 += ux * uy
        h11 += uy * uy
        count += 1
    trace = h00 + h11
    disc = math.sqrt(max((h00 - h11) ** 2 + 4.0 * h01 * h01, 0.0))
    eig_max = 0.5 * (trace + disc)
    eig_min = 0.5 * (trace - disc)
    condition = eig_max / max(eig_min, 1e-12)
    return count, eig_min, eig_max, condition


# =============================================================================
# 7. 시각화
# =============================================================================
def draw_map(ax, grid_map, title):
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(0, MAP_H)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(0, MAP_W + 1, 1))
    ax.set_yticks(range(0, MAP_H + 1, 1))
    ax.grid(True, color="#CBD5E1", linewidth=0.55, zorder=0)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    for i in range(MAP_W):
        for j in range(MAP_H):
            if grid_map.grid[i][j]:
                ax.add_patch(patches.Rectangle((i, j), 1, 1, facecolor="#1E293B", edgecolor="white", lw=0.4, zorder=1))
    ax.scatter(START_POSE[0], START_POSE[1], marker="D", s=65, color="#2563EB", edgecolor="white", zorder=8, label="P1 시작 자세")


def save_main_figure(grid_map, log_data, result_before, result_after):
    true_poses = log_data["true_nodes"]
    odom_poses = log_data["odom_nodes"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5), dpi=240)

    ax = axes[0]
    draw_map(ax, grid_map, "(a) 지도 A: 실제 궤적과 GraphSLAM 추정")
    ax.plot([p[0] for p in true_poses], [p[1] for p in true_poses], color="black", lw=2.1, label="실제 궤적")
    ax.plot([p[0] for p in odom_poses], [p[1] for p in odom_poses], color="#94A3B8", ls="--", lw=1.1, label="오도메트리 적분")
    ax.plot([p[0] for p in result_before["poses"]], [p[1] for p in result_before["poses"]], color="#EA580C", ls="-.", lw=1.3, label="GraphSLAM (루프 전)")
    ax.plot([p[0] for p in result_after["poses"]], [p[1] for p in result_after["poses"]], color="#059669", lw=1.7, label="GraphSLAM (루프 후)")

    lx, ly = KNOWN_LANDMARKS["L1"]
    ax.scatter(lx, ly, marker="o", s=95, color="#F59E0B", edgecolor="black", zorder=8, label="기지 랜드마크 L1")
    for lid in UNKNOWN_IDS:
        tx, ty = TRUE_LANDMARKS[lid]
        bx, by = result_before["est_landmarks"][lid]
        axx, ayy = result_after["est_landmarks"][lid]
        ax.scatter(tx, ty, marker="*", s=155, color="#FACC15", edgecolor="black", zorder=9,
                   label="미지 랜드마크 실제 위치" if lid == UNKNOWN_IDS[0] else None)
        ax.scatter(bx, by, marker="x", s=65, color="#EA580C", linewidths=1.8, zorder=10,
                   label="랜드마크 추정 (루프 전)" if lid == UNKNOWN_IDS[0] else None)
        ax.scatter(axx, ayy, marker="^", s=65, color="#059669", edgecolor="white", zorder=11,
                   label="랜드마크 추정 (루프 후)" if lid == UNKNOWN_IDS[0] else None)
        ax.text(tx + 0.18, ty + 0.18, lid, fontsize=8, weight="bold")

    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95, ncol=2)

    ax2 = axes[1]
    draw_map(ax2, grid_map, "(b) 출발점 재방문 및 루프 폐쇄")
    ax2.set_xlim(0.8, 5.8)
    ax2.set_ylim(1.5, 6.5)
    ax2.plot([p[0] for p in true_poses], [p[1] for p in true_poses], color="black", lw=2.2, label="실제 궤적")
    ax2.plot([p[0] for p in odom_poses], [p[1] for p in odom_poses], color="#94A3B8", ls="--", lw=1.4, label="오도메트리")
    ax2.plot([p[0] for p in result_before["poses"]], [p[1] for p in result_before["poses"]], color="#EA580C", ls="-.", lw=1.6, label="루프 전")
    ax2.plot([p[0] for p in result_after["poses"]], [p[1] for p in result_after["poses"]], color="#059669", lw=1.8, label="루프 후")
    start = true_poses[0]
    end_idx = len(true_poses) - 1
    for name, poses, color, marker in (
        ("오도메트리 종점", odom_poses, "#64748B", "s"),
        ("루프 전 종점", result_before["poses"], "#EA580C", "D"),
        ("루프 후 종점", result_after["poses"], "#059669", "o"),
    ):
        ep = poses[-1]
        ax2.scatter(ep[0], ep[1], s=65, color=color, marker=marker, zorder=12,
                    label="{} ({:.2f}m)".format(name, math.hypot(ep[0] - start[0], ep[1] - start[1])))
    ax2.scatter(start[0], start[1], marker="*", s=170, color="#2563EB", edgecolor="white", zorder=13, label="고정 시작점 P1")
    for _, j, *_ in log_data["loop_edges"]:
        ep = result_after["poses"][j]
        ax2.plot([start[0], ep[0]], [start[1], ep[1]], color="#7C3AED", ls=":", lw=1.8, label="루프 폐쇄 제약")
    handles, labels = ax2.get_legend_handles_labels()
    unique = {}
    for h, lab in zip(handles, labels):
        unique.setdefault(lab, h)
    ax2.legend(unique.values(), unique.keys(), loc="upper left", fontsize=7.0, framealpha=0.95)

    fig.suptitle("문제 4 GraphSLAM: 궤적 및 미지 랜드마크 동시 추정", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_4_graphslam_main.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_error_figure(log_data, metrics_odom, metrics_before, metrics_after, lm_errors_before, lm_errors_after):
    times = [k * log_data["dt_node"] for k in range(len(metrics_odom["position_errors"]))]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=240)

    ax = axes[0]
    ax.plot(times, metrics_odom["position_errors"], color="#94A3B8", ls="--", lw=1.4,
            label="오도메트리 (RMSE={:.3f}m)".format(metrics_odom["position_rmse"]))
    ax.plot(times, metrics_before["position_errors"], color="#EA580C", ls="-.", lw=1.5,
            label="GraphSLAM 루프 전 (RMSE={:.3f}m)".format(metrics_before["position_rmse"]))
    ax.plot(times, metrics_after["position_errors"], color="#059669", lw=1.7,
            label="GraphSLAM 루프 후 (RMSE={:.3f}m)".format(metrics_after["position_rmse"]))
    ax.set_title("(a) 시간에 따른 차량 위치 오차")
    ax.set_xlabel("주행 시간 [s]")
    ax.set_ylabel("위치 오차 [m]")
    ax.grid(True, ls="--", alpha=0.45)
    ax.legend(fontsize=8)

    ax = axes[1]
    x = [0, 1, 2]
    width = 0.34
    before_values = [lm_errors_before[lid] for lid in UNKNOWN_IDS]
    after_values = [lm_errors_after[lid] for lid in UNKNOWN_IDS]
    ax.bar([v - width / 2 for v in x], before_values, width=width, color="#FDBA74", edgecolor="#C2410C",
           label="루프 폐쇄 전")
    ax.bar([v + width / 2 for v in x], after_values, width=width, color="#6EE7B7", edgecolor="#047857",
           label="루프 폐쇄 후")
    ax.set_xticks(x)
    ax.set_xticklabels(list(UNKNOWN_IDS))
    ax.set_title("(b) 미지 랜드마크별 위치 오차")
    ax.set_ylabel("위치 오차 [m]")
    ax.grid(True, axis="y", ls="--", alpha=0.45)
    ax.legend(fontsize=8)

    fig.suptitle("GraphSLAM 정량 오차 분석", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_4_error_analysis.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 8. 메인 실행 및 결과 리포트
# =============================================================================
def run_problem_4(seed=SEED):
    grid_map = GridMap()
    log_data = generate_closed_loop_log(grid_map, seed)

    if log_data["collision_count"]:
        raise RuntimeError(
            "차체 충돌 {}회 감지 (첫 충돌 step={}). 경로/제어 조건을 조정해야 합니다.".format(
                log_data["collision_count"], log_data["collision_steps"][0]
            )
        )

    slam = GraphSLAM2D(KNOWN_LANDMARKS, UNKNOWN_IDS)
    before = slam.optimize(log_data, include_loop=False)
    after = slam.optimize(log_data, include_loop=True)

    true_poses = log_data["true_nodes"]
    metrics_odom = trajectory_metrics(log_data["odom_nodes"], true_poses)
    metrics_before = trajectory_metrics(before["poses"], true_poses)
    metrics_after = trajectory_metrics(after["poses"], true_poses)

    lm_errors_before = {}
    lm_errors_after = {}
    lm_rmse_before = []
    lm_rmse_after = []
    for lid in UNKNOWN_IDS:
        tx, ty = TRUE_LANDMARKS[lid]
        bx, by = before["est_landmarks"][lid]
        ax, ay = after["est_landmarks"][lid]
        eb = math.hypot(bx - tx, by - ty)
        ea = math.hypot(ax - tx, ay - ty)
        lm_errors_before[lid] = eb
        lm_errors_after[lid] = ea
        lm_rmse_before.append(eb)
        lm_rmse_after.append(ea)

    rmse_lm_before = math.sqrt(sum(e * e for e in lm_rmse_before) / len(lm_rmse_before))
    rmse_lm_after = math.sqrt(sum(e * e for e in lm_rmse_after) / len(lm_rmse_after))

    print("=" * 100)
    print("문제 4 : GraphSLAM 실행 결과 (seed={}, 자세 노드 {}개)".format(seed, len(true_poses)))
    print("=" * 100)
    print("[실험 및 제약 구성]")
    print("폐루프 주행 완료             : {}".format(True))
    print("차체 충돌 여부               : {} (충돌 횟수: {})".format(bool(log_data["collision_count"]), log_data["collision_count"]))
    print("오도메트리 엣지              : {}개".format(len(log_data["odom_edges"])))
    print("거리 관측 엣지               : {}개".format(len(log_data["range_edges"])))
    print("루프 폐쇄 엣지               : {}개 (독립 재방문 측정 1회)".format(len(log_data["loop_edges"])))
    print("거리 센서 주기               : {:.1f}s, 그래프 노드 간격: {:.1f}s".format(SENSOR_PERIOD, log_data["dt_node"]))
    print("첫 자세 고정                 : P1 = ({:.2f}, {:.2f}, {:.1f} deg)".format(
        START_POSE[0], START_POSE[1], math.degrees(START_POSE[2])))
    print("오도메트리 가정               : sigma_xy={:.3f}m, sigma_theta={:.2f}deg".format(
        SIGMA_ODOM_XY, math.degrees(SIGMA_ODOM_THETA)))
    print("루프 폐쇄 측정 가정            : sigma_xy={:.3f}m, sigma_theta={:.2f}deg".format(
        SIGMA_LOOP_XY, math.degrees(SIGMA_LOOP_THETA)))

    print("\n[1] 실제 자세 기준 차량 궤적 오차")
    print("{:<26s} {:>13s} {:>14s} {:>14s} {:>14s}".format(
        "구분", "위치 RMSE[m]", "최대 오차[m]", "종료점 오차[m]", "방향 RMSE[deg]"))
    for label, m in (
        ("오도메트리 단독", metrics_odom),
        ("GraphSLAM (루프 전)", metrics_before),
        ("GraphSLAM (루프 후)", metrics_after),
    ):
        print("{:<26s} {:>13.4f} {:>14.4f} {:>14.4f} {:>14.4f}".format(
            label, m["position_rmse"], m["position_max"], m["position_final"], m["heading_rmse"]))

    print("\n[2] 미지 랜드마크 추정 결과")
    print("{:<5s} {:>20s} {:>27s} {:>27s}".format(
        "ID", "실제 좌표", "루프 전 추정 (오차)", "루프 후 추정 (오차)"))
    for lid in UNKNOWN_IDS:
        tx, ty = TRUE_LANDMARKS[lid]
        bx, by = before["est_landmarks"][lid]
        ax, ay = after["est_landmarks"][lid]
        print("{:<5s} ({:6.2f}, {:6.2f})   ({:6.2f}, {:6.2f}) ({:5.3f}m)   ({:6.2f}, {:6.2f}) ({:5.3f}m)".format(
            lid, tx, ty, bx, by, lm_errors_before[lid], ax, ay, lm_errors_after[lid]))
    print("미지 랜드마크 위치 RMSE       : 루프 전 {:.4f}m / 루프 후 {:.4f}m".format(
        rmse_lm_before, rmse_lm_after))

    print("\n[3] 랜드마크 관측 기하 진단 (참값은 진단 표시에만 사용)")
    print("{:<5s} {:>8s} {:>14s} {:>14s} {:>12s}".format(
        "ID", "관측수", "정보행렬 lambda_min", "lambda_max", "조건수"))
    for lid in UNKNOWN_IDS:
        count, emin, emax, cond = landmark_observation_geometry(log_data, lid)
        print("{:<5s} {:>8d} {:>14.3f} {:>14.3f} {:>12.2f}".format(lid, count, emin, emax, cond))

    print("\n[4] 최적화 진단 (루프 전·후는 제약 집합이 달라 cost의 직접 비교는 불가)")
    print("루프 전: accepted GN steps={}, cost(no loop factor)={:.3f}, 선형해법={}".format(
        before["accepted_iterations"], before["cost"],
        before["linear_solver"]))
    print("루프 후: accepted GN steps={}, cost(with loop factor)={:.3f}, 선형해법={}".format(
        after["accepted_iterations"], after["cost"],
        after["linear_solver"]))

    save_main_figure(grid_map, log_data, before, after)
    save_error_figure(log_data, metrics_odom, metrics_before, metrics_after,
                      lm_errors_before, lm_errors_after)
    print("\n저장 완료 : fig_4_graphslam_main.png, fig_4_error_analysis.png")

    return {
        "log": log_data,
        "before": before,
        "after": after,
        "metrics_odom": metrics_odom,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "landmark_errors_before": lm_errors_before,
        "landmark_errors_after": lm_errors_after,
    }


if __name__ == "__main__":
    run_problem_4(SEED)
