"""Tank vs Drone Simulasi Ukraina -- modul world.

BAGIAN 1 -- KONSTANTA DUNIA & JENIS MEDAN
BAGIAN 2 -- UTILITAS ACAK & PEMBANGKIT MEDAN PERANG
"""
import heapq
import random
import time
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache


# =============================================================================
# BAGIAN 1 -- KONSTANTA DUNIA & JENIS MEDAN
# =============================================================================
ROWS = 16
COLS = 22



DIRT = 0
TREE = 1
ROCK = 2
RIVER = 3
BRIDGE = 4
ARTILLERY = 5
CAMP = 6
RUIN = 7

DRONE_TERRAIN_COST = {
    DIRT: 1,
    BRIDGE: 1,
    ROCK: 2,
    RUIN: 2,
    RIVER: 2,
    TREE: 4,
    CAMP: 6,
}


def is_blocked(t):
    """Aturan TANK (jalan darat)."""
    return t in (TREE, ROCK, RIVER, ARTILLERY, CAMP, RUIN)


def is_blocked_for_drone(t):
    """Aturan DRONE (terbang) -- hanya artileri anti-udara yang menghalangi."""
    return t == ARTILLERY


SIGHT_BLOCKERS = {TREE, ROCK, CAMP, RUIN}


def blocks_sight(t):
    return t in SIGHT_BLOCKERS


# =============================================================================
# BAGIAN 2 -- UTILITAS ACAK & PEMBANGKIT MEDAN PERANG
# =============================================================================
def rand_int(lo, hi):
    return random.randint(lo, hi)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def generate_river_path():
    cells = []
    visited = set()
    r = 0
    c = clamp(COLS // 2 + rand_int(-2, 2), 2, COLS - 3)
    cells.append((r, c))
    visited.add((r, c))

    dir_pool = [(1, 0), (1, -1), (1, 1), (0, -1), (0, 1)]

    guard = ROWS * COLS * 3
    while r < ROWS - 1 and guard > 0:
        guard -= 1
        dr, dc = dir_pool[rand_int(0, len(dir_pool) - 1)]
        nr = clamp(r + dr, 0, ROWS - 1)
        nc = clamp(c + dc, 2, COLS - 3)
        k = (nr, nc)
        if k not in visited:
            visited.add(k)
            cells.append(k)
        r, c = nr, nc

    while r < ROWS - 1:
        r += 1
        k = (r, c)
        if k not in visited:
            visited.add(k)
            cells.append(k)
    return cells


def pick_bridge_cells(river_cells, count):
    by_row = {}
    for (r, c) in river_cells:
        if r <= 0 or r >= ROWS - 1:
            continue
        by_row.setdefault(r, []).append((r, c))

    rows_pool = list(by_row.keys())
    bridges = []
    while len(bridges) < count and rows_pool:
        idx = rand_int(0, len(rows_pool) - 1)
        row = rows_pool.pop(idx)
        bridges.extend(by_row[row])
    return bridges


def build_bridge_exclusion_zone(bridge_cells):
    zone = set()
    for (br, bc) in bridge_cells:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = br + dr, bc + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    zone.add((nr, nc))
    return zone


_BFS_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_TANK_BLOCKED = frozenset((TREE, ROCK, RIVER, ARTILLERY, CAMP, RUIN))   # sama dengan is_blocked()


def reachable_path(grid, start, goal):
    """BFS jalur darat tank start -> goal. Return daftar sel (start..goal) atau None.
    Waktu O(ROWS * COLS); antrean deque supaya setiap pop O(1)."""
    if start == goal:
        return [start]
    parent = {start: None}
    queue = deque((start,))
    blocked = _TANK_BLOCKED
    while queue:
        cur = queue.popleft()
        r, c = cur
        for dr, dc in _BFS_DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < ROWS and 0 <= nc < COLS):
                continue
            nxt = (nr, nc)
            if nxt in parent or grid[nr][nc] in blocked:
                continue
            parent[nxt] = cur
            if nxt == goal:
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            queue.append(nxt)
    return None


def is_reachable(grid, start, goal):
    return reachable_path(grid, start, goal) is not None


# -----------------------------------------------------------------------------
# CSP pembangkit peta: backtracking + forward checking + MRV, degree, LCV
#   Variabel   : tiap objek (camp, ruin, artileri, pohon, batu)
#   Domain     : anchor (baris, kolom) pojok kiri-atas footprint objek
#   Constraint : unary (sel DIRT, di luar bridge_zone, bukan start/goal),
#                blok 2x2 (footprint menutup 4 sel sekaligus -> keempatnya sama),
#                tidak tumpang tindih (forward checking),
#                kardinalitas (jumlah variabel per jenis tetap),
#                global (tank harus bisa mencapai goal, dicek tiap penempatan)
# -----------------------------------------------------------------------------
TREE_RATIO = 0.08
ROCK_RATIO = 0.06
ARTILLERY_COUNT = 5
CAMP_COUNT = 2
RUIN_COUNT = 2
BRIDGE_COUNT = 2
SINGLE_SIZE = 1
BLOCK_SIZE = 2
MAX_MAP_ATTEMPTS = 25        # batas pembangkitan ulang sungai
MAX_SEARCH_NODES = 20000     # batas penempatan per percobaan agar tidak berputar tanpa akhir
LCV_JITTER = 0.6             # derau skor LCV supaya blok tidak selalu terdorong ke pojok peta
MAP_DEBUG_LINE_H = 16

TERRAIN_LABELS = {
    TREE: "Pohon",
    ROCK: "Batu",
    ARTILLERY: "Artileri",
    CAMP: "Camp",
    RUIN: "Ruin",
}


class MapGenerationError(RuntimeError):
    """Peta yang valid tidak berhasil dibangkitkan dalam batas percobaan."""


@dataclass(frozen=True)
class MapVariable:
    name: str
    terrain: int
    size: int


@dataclass
class MapGenStats:
    """Angka proses CSP untuk panel debug (diakumulasi dari semua percobaan)."""
    attempts: int = 0
    base_unreachable: int = 0
    variable_count: int = 0
    single_domain_size: int = 0
    block_domain_size: int = 0
    nodes_visited: int = 0
    max_depth: int = 0
    backtracks: int = 0
    values_pruned: int = 0
    wipeouts: int = 0
    reachability_checks: int = 0
    reachability_prunes: int = 0
    min_domain_at_select: int = ROWS * COLS
    elapsed_ms: float = 0.0
    placed: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)


@lru_cache(maxsize=None)
def footprint(size, row, col):
    """Sel yang ditutup objek berukuran size x size dengan anchor (row, col)."""
    return tuple((row + dr, col + dc) for dr in range(size) for dc in range(size))


@lru_cache(maxsize=None)
def overlap_offsets(other_size, size):
    """Selisih (dr, dc) anchor objek other_size yang footprint-nya beririsan dengan
    objek ukuran size berjangkar di (0, 0), urut baris-demi-baris.
    Waktu/memori: O((size + other_size - 1)^2), dihitung sekali per pasangan ukuran."""
    span = range(1 - other_size, size)
    return tuple((dr, dc) for dr in span for dc in span)


def build_map_variables():
    """Satu variabel per objek. Blok dipasang lebih dulu oleh MRV karena domainnya lebih kecil."""
    total_cells = ROWS * COLS
    specs = (
        ("camp", CAMP, BLOCK_SIZE, CAMP_COUNT),
        ("ruin", RUIN, BLOCK_SIZE, RUIN_COUNT),
        ("artileri", ARTILLERY, SINGLE_SIZE, ARTILLERY_COUNT),
        ("pohon", TREE, SINGLE_SIZE, int(total_cells * TREE_RATIO)),
        ("batu", ROCK, SINGLE_SIZE, int(total_cells * ROCK_RATIO)),
    )
    return [
        MapVariable(f"{label}_{index}", terrain, size)
        for label, terrain, size, count in specs
        for index in range(count)
    ]


def build_initial_domain(grid, size, forbidden):
    """Constraint unary: seluruh footprint harus DIRT dan di luar sel terlarang.
    Waktu: O(ROWS * COLS * size^2). Memori: O(ROWS * COLS)."""
    domain = set()
    for row in range(ROWS - size + 1):
        for col in range(COLS - size + 1):
            cells = footprint(size, row, col)
            if all(grid[r][c] == DIRT and (r, c) not in forbidden for r, c in cells):
                domain.add((row, col))
    return domain


def build_base_grid(start_pos, goal_pos):
    """Sungai + jembatan, start/goal dipaksa DIRT (constraint unary)."""
    grid = [[DIRT] * COLS for _ in range(ROWS)]
    river_cells = generate_river_path()
    for r, c in river_cells:
        grid[r][c] = RIVER
    bridge_cells = pick_bridge_cells(river_cells, BRIDGE_COUNT)
    for r, c in bridge_cells:
        grid[r][c] = BRIDGE
    for r, c in (start_pos, goal_pos):
        grid[r][c] = DIRT
    return grid, build_bridge_exclusion_zone(bridge_cells)


class MapCspSolver:
    """Backtracking dengan forward checking, MRV, degree, LCV, dan pemangkasan keterjangkauan.
    Waktu terburuk eksponensial, dibatasi MAX_SEARCH_NODES; memori O(variabel * domain)."""

    def __init__(self, grid, variables, domains_by_size, start, goal, stats):
        self.grid = grid
        self.variables = variables
        self.start = start
        self.goal = goal
        self.stats = stats
        self.domains = {v.name: set(domains_by_size[v.size]) for v in variables}
        self.assignment = {}
        # Jalur start->goal yang masih valid pada grid sekarang. Penghalang hanya
        # bertambah menuruni pohon pencarian, jadi selama footprint baru tidak memotong
        # jalur ini, goal pasti masih terjangkau tanpa BFS ulang.
        path = reachable_path(grid, start, goal)
        self._path_cells = frozenset(path) if path else None

    def solve(self):
        """True bila semua variabel terpasang tanpa melanggar constraint."""
        return self._backtrack()

    def _backtrack(self):
        if len(self.assignment) == len(self.variables):
            return True
        unassigned = self._unassigned()
        var = self._select_variable(unassigned)
        for anchor in self._order_values(var, unassigned):
            removed = self._assign(var, anchor)
            if removed is None:
                continue
            if self._backtrack():
                return True
            self._unassign(var, anchor, removed)
        self.stats.backtracks += 1
        return False

    def _unassigned(self):
        return [v for v in self.variables if v.name not in self.assignment]

    def _select_variable(self, unassigned):
        """MRV (domain terkecil); seri dipecah dengan degree terbesar.
        Degree var = jumlah nilai variabel lain yang bentrok dengan SATU nilai var
        = sum_o jumlah_o * (size + o - 1)^2 - (2*size - 1)^2 (dikurangi dirinya sendiri);
        cukup dihitung per ukuran, bukan per pasangan variabel."""
        by_size = {}
        for v in unassigned:
            by_size[v.size] = by_size.get(v.size, 0) + 1
        degree = {
            size: sum(n * (size + o - 1) ** 2 for o, n in by_size.items()) - (2 * size - 1) ** 2
            for size in by_size
        }
        domains = self.domains
        chosen = min(unassigned, key=lambda v: (len(domains[v.name]), -degree[v.size]))
        smallest = len(domains[chosen.name])
        self.stats.min_domain_at_select = min(self.stats.min_domain_at_select, smallest)
        return chosen

    def _group_domains(self, var, unassigned):
        """ukuran -> (domain wakil, jumlah variabel lain yang belum terpasang)."""
        groups = {}
        for other in unassigned:
            if other.name == var.name:
                continue
            domain, count = groups.get(other.size, (self.domains[other.name], 0))
            groups[other.size] = (domain, count + 1)
        return groups

    def _order_values(self, var, unassigned):
        """LCV (generator): nilai yang paling sedikit membuang domain lain dicoba lebih dulu.
        Skor = (jumlah nilai domain lain yang hilang) x jitter acak kecil. Variabel
        sejenis berbagi domain identik, jadi tiap ukuran dihitung sekali lalu dikali jumlahnya."""
        size = var.size
        plan = [(domain, count, overlap_offsets(other_size, size))
                for other_size, (domain, count) in self._group_domains(var, unassigned).items()]
        draw = random.random
        low = 1 - LCV_JITTER
        width = (1 + LCV_JITTER) - low          # random.uniform(a, b) = a + (b - a) * random()
        scored = []
        for anchor in self.domains[var.name]:
            row, col = anchor
            eliminated = 0
            for domain, count, offsets in plan:
                hits = 0
                for dr, dc in offsets:
                    if (row + dr, col + dc) in domain:
                        hits += 1
                eliminated += hits * count
            scored.append((eliminated * (low + width * draw()), anchor))
        # urutan terurut penuh jarang dibutuhkan (nilai pertama hampir selalu berhasil):
        # heap mengeluarkan kandidat berikutnya hanya bila diminta. Urutannya sama dengan
        # sort karena (skor, anchor) punya urutan total.
        heapq.heapify(scored)
        while scored:
            yield heapq.heappop(scored)[1]

    def _assign(self, var, anchor):
        """Pasang nilai. Mengembalikan catatan nilai terpangkas, atau None bila ditolak
        (batas node, domain kosong, atau tank tak bisa mencapai goal) setelah dibatalkan."""
        if self.stats.nodes_visited >= MAX_SEARCH_NODES:
            return None
        self.stats.nodes_visited += 1
        self._paint(var, anchor, var.terrain)
        self.assignment[var.name] = anchor
        self.stats.max_depth = max(self.stats.max_depth, len(self.assignment))
        removed, consistent = self._forward_check(var, anchor)
        if consistent and self._goal_still_reachable(footprint(var.size, *anchor)):
            return removed
        self._unassign(var, anchor, removed)
        return None

    def _unassign(self, var, anchor, removed):
        for name, anchors in removed.items():
            self.domains[name].update(anchors)
        del self.assignment[var.name]
        self._paint(var, anchor, DIRT)

    def _paint(self, var, anchor, terrain):
        for r, c in footprint(var.size, *anchor):
            self.grid[r][c] = terrain

    def _forward_check(self, var, anchor):
        """Constraint tidak-tumpang-tindih: buang nilai variabel lain yang beririsan.
        Mengembalikan (catatan untuk undo, apakah tidak ada domain yang kosong)."""
        removed = {}
        for other in self.variables:
            if other.name in self.assignment:
                continue
            domain = self.domains[other.name]
            row, col = anchor
            hits = [a for a in ((row + dr, col + dc) for dr, dc in overlap_offsets(other.size, var.size))
                    if a in domain]
            domain.difference_update(hits)
            removed[other.name] = hits
            self.stats.values_pruned += len(hits)
            if not domain:
                self.stats.wipeouts += 1
                return removed, False
        return removed, True

    def _goal_still_reachable(self, painted):
        """Constraint global. Menambah penghalang tidak pernah memulihkan jalur, jadi
        cabang yang sudah terputus aman dipangkas. `painted` = footprint yang baru dipasang:
        bila tidak memotong jalur tersimpan, jalur itu masih valid (tanpa BFS).
        Waktu: O(1) bila jalur selamat, O(ROWS * COLS) bila harus dicari ulang."""
        self.stats.reachability_checks += 1
        cached = self._path_cells
        if cached is not None and cached.isdisjoint(painted):
            return True
        path = reachable_path(self.grid, self.start, self.goal)
        if path is not None:
            self._path_cells = frozenset(path)
            return True
        self.stats.reachability_prunes += 1
        return False


def try_generate_grid(start_pos, goal_pos, stats):
    """Satu percobaan: sungai baru lalu CSP. Mengembalikan grid, atau None bila gagal."""
    grid, bridge_zone = build_base_grid(start_pos, goal_pos)
    if not is_reachable(grid, start_pos, goal_pos):
        stats.base_unreachable += 1
        return None

    forbidden = bridge_zone | {start_pos, goal_pos}
    domains_by_size = {
        size: build_initial_domain(grid, size, forbidden)
        for size in (SINGLE_SIZE, BLOCK_SIZE)
    }
    variables = build_map_variables()
    stats.variable_count = len(variables)
    stats.single_domain_size = len(domains_by_size[SINGLE_SIZE])
    stats.block_domain_size = len(domains_by_size[BLOCK_SIZE])
    stats.targets = {}
    for var in variables:
        stats.targets[var.terrain] = stats.targets.get(var.terrain, 0) + 1

    solver = MapCspSolver(grid, variables, domains_by_size, start_pos, goal_pos, stats)
    if not solver.solve():
        return None
    stats.placed = {}
    for var in variables:
        stats.placed[var.terrain] = stats.placed.get(var.terrain, 0) + 1
    return grid


def validate_position(name, pos):
    if not (0 <= pos[0] < ROWS and 0 <= pos[1] < COLS):
        raise ValueError(f"{name} {pos} berada di luar peta {ROWS}x{COLS}")


def generate_map(start_pos, goal_pos):
    """Bangkitkan peta lewat CSP. Mengembalikan (grid, MapGenStats).
    Raises MapGenerationError bila MAX_MAP_ATTEMPTS percobaan semuanya gagal."""
    validate_position("start_pos", start_pos)
    validate_position("goal_pos", goal_pos)
    stats = MapGenStats()
    started = time.perf_counter()
    grid = None
    while grid is None and stats.attempts < MAX_MAP_ATTEMPTS:
        stats.attempts += 1
        grid = try_generate_grid(start_pos, goal_pos, stats)
    stats.elapsed_ms = (time.perf_counter() - started) * 1000.0
    if grid is None:
        raise MapGenerationError(
            f"Peta valid tidak ditemukan setelah {MAX_MAP_ATTEMPTS} percobaan."
        )
    return grid, stats


def format_map_debug_lines(stats):
    """Baris teks panel debug CSP pembangkit peta."""
    placed = " | ".join(
        f"{TERRAIN_LABELS[t]} {stats.placed.get(t, 0)}/{n}" for t, n in stats.targets.items()
    )
    return [
        f"[Debug CSP Peta]  waktu: {stats.elapsed_ms:.1f} ms",
        f"Percobaan peta    : {stats.attempts}/{MAX_MAP_ATTEMPTS}  (sungai tak terjangkau: {stats.base_unreachable})",
        f"Variabel          : {stats.variable_count}  | domain sel: {stats.single_domain_size}  | domain blok 2x2: {stats.block_domain_size}",
        f"Node dikunjungi   : {stats.nodes_visited}  (batas {MAX_SEARCH_NODES})  | kedalaman maks: {stats.max_depth}",
        f"Backtrack         : {stats.backtracks}",
        f"Forward checking  : nilai dipangkas {stats.values_pruned}  | domain kosong: {stats.wipeouts}",
        f"Reachability      : dicek {stats.reachability_checks}  | cabang dipangkas: {stats.reachability_prunes}",
        f"MRV               : domain terkecil saat pemilihan: {stats.min_domain_at_select}",
        f"Terpasang         : {placed}",
    ]


def pick_random_start_positions():
    margin = 1
    min_distance = (ROWS + COLS) // 3

    drone_pos = tank_pos = None
    attempts = 0
    while True:
        drone_pos = (rand_int(margin, ROWS - 1 - margin), rand_int(margin, COLS - 1 - margin))
        tank_pos = (rand_int(margin, ROWS - 1 - margin), rand_int(margin, COLS - 1 - margin))
        attempts += 1
        dist = abs(drone_pos[0] - tank_pos[0]) + abs(drone_pos[1] - tank_pos[1])
        if attempts >= 60 or dist >= min_distance:
            break

    if drone_pos == tank_pos:
        tank_pos = (clamp(tank_pos[0] + 1, margin, ROWS - 1 - margin), tank_pos[1])

    return drone_pos, tank_pos


