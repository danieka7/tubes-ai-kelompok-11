"""Tank vs Drone Simulasi Ukraina -- modul pathfinding.

BAGIAN 3 -- ALGORITMA PENCARIAN: UCS & A* DALAM SATU FUNGSI
BAGIAN 4 -- FOG OF WAR: LINE OF SIGHT & POLA PENCARIAN
"""
import heapq
import itertools
import math
import time

from environment.world import blocks_sight, COLS, DRONE_TERRAIN_COST, is_blocked_for_drone, ROWS


# =============================================================================
# BAGIAN 3 -- ALGORITMA PENCARIAN: UCS & A* DALAM SATU FUNGSI
# =============================================================================
# Urutan atas, kanan, kiri, bawah -- menentukan arah penyebaran gelombang
# saat beberapa node punya f yang sama.
_NEIGHBOR_DIRS = ((-1, 0), (0, 1), (0, -1), (1, 0))


def neighbors(node, grid):
    """Tetangga yang bisa dilalui drone + biaya langkahnya. Terrain yang tidak ada di
    DRONE_TERRAIN_COST (artileri) = terhalang, sama dengan is_blocked_for_drone()."""
    result = []
    r, c = node
    cost_of = DRONE_TERRAIN_COST.get
    for dr, dc in _NEIGHBOR_DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            cost = cost_of(grid[nr][nc])
            if cost is not None:
                result.append(((nr, nc), cost))
    return result


def h_manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def h_euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def h_chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def h_zero(a, b):
    return 0


HEURISTICS = {
    "manhattan": h_manhattan,
    "euclidean": h_euclidean,
    "chebyshev": h_chebyshev,
    "zero": h_zero,
}


class SearchResult:
    __slots__ = ("path", "cost", "expanded_count", "expanded_order", "time_ms", "found")

    def __init__(self, path, cost, expanded_count, expanded_order, time_ms, found):
        self.path = path
        self.cost = cost
        self.expanded_count = expanded_count
        self.expanded_order = expanded_order
        self.time_ms = time_ms
        self.found = found


def search(grid, start, goal, algorithm, heuristic_name):
    """UCS (h=0) atau A* (f = g + h). Frontier = min-heap berurut f; seri f dipecah
    FIFO (counter penyisipan), sama dengan urutan list lama -> urutan ekspansi identik.
    Waktu O(n log n) untuk n node ter-ekspansi (dulu O(n^2) karena scan linear)."""
    t0 = time.perf_counter()
    h_func = h_zero if algorithm == "ucs" else HEURISTICS[heuristic_name]

    tie = itertools.count()
    frontier = [(h_func(start, goal), next(tie), 0, start)]    # (f, urutan, g, pos)
    came_from = {}
    g_score = {start: 0}
    closed = set()
    expanded_order = []  # [(pos, g), ...] urutan ekspansi, untuk animasi gelombang

    while frontier:
        _, _, cur_g, cur_pos = heapq.heappop(frontier)

        if cur_pos in closed:
            continue
        closed.add(cur_pos)
        expanded_order.append((cur_pos, cur_g))

        if cur_pos == goal:
            path = [cur_pos]
            walker = cur_pos
            while walker in came_from:
                walker = came_from[walker]
                path.append(walker)
            path.reverse()
            return SearchResult(
                path, g_score[cur_pos], len(expanded_order), expanded_order,
                (time.perf_counter() - t0) * 1000.0, True,
            )

        for nb_pos, step_cost in neighbors(cur_pos, grid):
            if nb_pos in closed:
                continue
            tentative_g = cur_g + step_cost
            if nb_pos not in g_score or tentative_g < g_score[nb_pos]:
                g_score[nb_pos] = tentative_g
                came_from[nb_pos] = cur_pos
                heapq.heappush(frontier, (tentative_g + h_func(nb_pos, goal), next(tie), tentative_g, nb_pos))

    return SearchResult([], math.inf, len(expanded_order), expanded_order, (time.perf_counter() - t0) * 1000.0, False)


# =============================================================================
# BAGIAN 4 -- FOG OF WAR: LINE OF SIGHT & POLA PENCARIAN
# =============================================================================
def bresenham_line(r0, c0, r1, c1):
    points = []
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        points.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return points


def has_line_of_sight(grid, a, b):
    line = bresenham_line(a[0], a[1], b[0], b[1])
    for (r, c) in line[1:-1]:
        if blocks_sight(grid[r][c]):
            return False
    return True


def can_detect_tank(grid, drone_pos, tank_pos, vision_radius):
    dist = math.hypot(drone_pos[0] - tank_pos[0], drone_pos[1] - tank_pos[1])
    if dist > vision_radius:
        return False
    return has_line_of_sight(grid, drone_pos, tank_pos)


def generate_search_pattern(grid):
    waypoints = []
    for r in range(ROWS):
        cols = range(COLS) if r % 2 == 0 else range(COLS - 1, -1, -1)
        for c in cols:
            if not is_blocked_for_drone(grid[r][c]):
                waypoints.append((r, c))
    return waypoints


def find_nearest_search_index(pattern, pos):
    best_idx, best_dist = 0, math.inf
    for i, wp in enumerate(pattern):
        d = abs(wp[0] - pos[0]) + abs(wp[1] - pos[1])
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx


