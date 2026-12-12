"""Tank vs Drone Simulasi Ukraina 

Dibuat otomatis dengan menggabungkan modul-modul proyek (world, pathfinding, ui,
battle, balance, npc_local_search, kb, planner, command, mdp, battle_ui, game,
main) sesuai urutan dependensi. Isi dan nomor BAGIAN sama dengan versi modul.

Basis pengetahuan tetap dibaca dari kb_rules.txt di folder yang sama; bila file
itu tidak ada, aturan bawaan (DEFAULT_RULES) yang dipakai.
Skema aksi planner logistik dibaca dari drone_domain.txt; bila file itu tidak ada
atau salah sintaks, DEFAULT_LOGISTICS_SCHEMAS yang dipakai.

Jalankan:  python tank_vs_drone_satu_file.py [--tune [n] | --mdp-report]
"""
import math
import random
import sys
import time
from functools import lru_cache

import pygame

import ui
from world import (
    ARTILLERY, BRIDGE, CAMP, COLS, DRONE_TERRAIN_COST, format_map_debug_lines, generate_map,
    is_blocked, MAP_DEBUG_LINE_H, pick_random_start_positions, RIVER, ROCK, ROWS, RUIN, TREE,
)
from pathfinding import (
    can_detect_tank, find_nearest_search_index, generate_search_pattern, neighbors, search,
    SearchResult,
)
from ui import (
    apply_layout, AUTO_CHASE_TICK_MS, BOARD_X, BOARD_Y, Button, COLORS, draw_arrow,
    draw_kb_overlay, INTRO_MOVE_TICK_MS, LEGEND_BLOCK_H, LEGEND_ITEMS, lerp_color, MDP_HEAT_HIGH,
    MDP_HEAT_LOW, MIN_SCREEN_H, MIN_SCREEN_W, PANEL_Y, SCAN_PATH_PAUSE_MS, SCAN_REVEAL_PER_TICK,
    SCAN_TICK_MS, wrap_text,
)
from battle import BATTLE_TRIGGER_DISTANCE
from balance import run_tuning_cli, TUNE_FLAG
from kb import (
    advisor_ask, ADVISOR_QUESTION, cell_name, COMMAND_RADAR_RADIUS, KbTrace, NPC_KB, npc_share_ask,
)
from mdp import (
    BeliefPolicy, MDP_ACTIONS, MDP_DEFAULT_GAMMA, MDP_GAMMAS, MDP_WEATHER, MDPCache,
    REPORT_ACCURACY, run_mdp_report, WEATHER_PRIOR, WeatherBelief,
)
from battle_ui import BattleController


# #############################################################################
# MODUL game.py
# #############################################################################
POLICY_CACHE_SIZE = 8           # kebijakan MEU (goal x belief) yang disimpan

# =============================================================================
# BAGIAN 16 -- DRONE PATROLI KEDUA (Drone B)
# =============================================================================
STATE_SHORT = {
    "searching": "MENYISIR", "chasing": "MENGEJAR", "investigating": "MENYELIDIKI",
    "scanning": "MEMINDAI", "moving": "MENUJU POSISI AWAL", "waiting": "SIAGA",
}
SECOND_DRONE_MIN_GAP = 8


class PatrolDrone:
    """Drone patroli tambahan. Drone A (di Game) punya sekuens pemindaian awal;
    Drone B langsung menyisir dengan pola terbalik supaya sektornya berbeda."""

    def __init__(self, name, pos, pattern):
        self.name = name
        self.pos = pos
        self.pattern = pattern
        self.index = find_nearest_search_index(pattern, pos) if pattern else 0
        self.state = "searching"
        self.last_known_pos = None
        self.lkp_from_kb = False     # True bila posisi terakhir berasal dari KB NPC (kontak dibagikan)
        self.path = []


def reachable_drone_cells(grid, start):
    seen, stack = {start}, [start]
    while stack:
        node = stack.pop()
        for nxt, _ in neighbors(node, grid):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def pick_second_drone_pos(grid, tank, drone):
    """Posisi Drone B: terjangkau dari Drone A, jauh dari tank dan dari Drone A."""
    cells = reachable_drone_cells(grid, drone)
    far_tank = (ROWS + COLS) // 3
    candidates = [c for c in cells
                  if abs(c[0] - tank[0]) + abs(c[1] - tank[1]) >= far_tank
                  and abs(c[0] - drone[0]) + abs(c[1] - drone[1]) >= SECOND_DRONE_MIN_GAP]
    if not candidates:
        candidates = sorted(cells, key=lambda c: -(abs(c[0] - tank[0]) + abs(c[1] - tank[1])
                                                  + abs(c[0] - drone[0]) + abs(c[1] - drone[1])))[:10]
    return random.choice(candidates)


# =============================================================================
# BAGIAN 17 -- KELAS GAME UTAMA (mode eksplorasi)
# =============================================================================
class Game:
    def __init__(self, screen):
        self.screen = screen
        self.font_small = pygame.font.SysFont("consolas,couriernew,monospace", 12)
        self.font_ui = pygame.font.SysFont("segoeui,arial,sans-serif", 13)
        self.font_ui_bold = pygame.font.SysFont("segoeui,arial,sans-serif", 13, bold=True)
        self.font_title = pygame.font.SysFont("segoeui,arial,sans-serif", 20, bold=True)
        self.font_cost = pygame.font.SysFont("arial", 10, bold=True)
        self.font_legend = pygame.font.SysFont("segoeui,arial,sans-serif", 11)
        self.fonts = {
            "small": self.font_small,
            "ui": self.font_ui,
            "ui_bold": self.font_ui_bold,
            "title": self.font_title,
            # font panel inferensi KB (penasihat tank, NPC, komando) -- dibuat lebih besar agar terbaca
            "overlay": pygame.font.SysFont("consolas,couriernew,monospace", 16),
            "overlay_bold": pygame.font.SysFont("segoeui,arial,sans-serif", 17, bold=True),
        }

        self.algo = "astar"          # 'ucs' | 'astar'
        self.heuristic = "manhattan"  # 'manhattan' | 'euclidean' | 'chebyshev'
        self.vision_radius = 4
        self.auto_chase = False

        self.mode = "explore"        # 'explore' | 'battle'
        self.battle_controller = None

        self.stats_lines = ["Belum ada pencarian dijalankan."]
        self.status_text = "Drone melakukan pemindaian awal untuk menemukan posisi awal tank..."
        self.status_caught = False

        self.experiment_lines = []
        self.experiment_note = ""

        self.initial_drone_pos, self.initial_tank_pos = pick_random_start_positions()
        self.tank = self.initial_tank_pos
        self.drone = self.initial_drone_pos
        self.tank_dir = (0, -1)
        self.show_map_debug = False
        self.map_version = 0             # naik tiap peta baru (kunci cache, ganti hash grid per frame)
        self._mdp_cache = MDPCache()
        self._policy_cache = {}
        self._new_map()
        self.last_path = []
        self.game_over = False

        self.drone_state = "searching"
        self.search_pattern = generate_search_pattern(self.grid)
        self.search_index = 0
        self.visited_cells = set()
        self.last_known_pos = None
        self.lkp_from_kb = False

        # cache gambar: medan statis + layer transparan yang dipakai ulang
        self._terrain_sig = None
        self._terrain_cache = None
        self._layers = {}

        # MDP: kebijakan drone dari value iteration + MEU di atas belief cuaca (materi 09).
        # true_weather & belief dibuat di _new_map(): cuaca nyata tersembunyi dari drone.
        self.mdp_gamma = MDP_DEFAULT_GAMMA
        self.mdp_view = "panah"          # panah | angka | mati
        self.mdp_iter = None             # iterasi yang ditampilkan; None = iterasi akhir
        self.mdp_cell = None
        self.mdp_trace = None
        self.mdp_losses = 0
        self._mdp_layer = None           # (solusi, kunci, surface) -> render ulang hanya bila berubah
        self._mdp_last = None
        self._mdp_cached_hit = False
        self._result_from_mdp = False

        # Drone B, pusat komando (penasihat tank) & overlay inferensi
        self.drone_b = None
        self.initial_second_pos = None
        self.command_mode = False
        self.command_query = "Safe"
        self.advisor_trace = None
        self.advisor_cell = None
        self.advisor_verdict = None
        self.advisor_query = "Safe"
        self.npc_trace = None
        self.overlay_kind = None        # None | "advisor" | "npc"
        self.overlay_scroll = 0
        self._overlay_close = None
        self._overlay_max_scroll = 0
        self._share_note = ""
        self.setup_second_drone(new_position=True)

        self.intro_phase = None
        self.intro_tank_pos = None
        self.scan_expanded_order = []
        self.scan_revealed_count = 0
        self.scan_max_g = 0
        self.scan_next_tick = None
        self.scan_pause_deadline = None
        self.intro_path = []
        self.intro_path_index = 0
        self.intro_move_next_tick = None

        self.auto_next_tick = None

        self._build_ui()
        self.start_intro_sequence()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        x = ui.PANEL_X + 16
        w = ui.PANEL_W - 32
        y = PANEL_Y + 40

        algo_w = w // 3 - 4
        self.btn_algo_ucs = Button((x, y, algo_w, 28), "UCS", lambda: self.set_algo("ucs"))
        self.btn_algo_astar = Button((x + algo_w + 6, y, algo_w, 28), "A*", lambda: self.set_algo("astar"))
        self.btn_algo_mdp = Button((x + 2 * (algo_w + 6), y, algo_w, 28), "MDP", lambda: self.set_algo("mdp"))
        y += 40

        heur_w = w // 3 - 4
        self.btn_heur_manhattan = Button((x, y, heur_w, 26), "Manhattan", lambda: self.set_heuristic("manhattan"))
        self.btn_heur_euclidean = Button((x + heur_w + 6, y, heur_w, 26), "Euclidean", lambda: self.set_heuristic("euclidean"))
        self.btn_heur_chebyshev = Button((x + 2 * (heur_w + 6), y, heur_w, 26), "Chebyshev", lambda: self.set_heuristic("chebyshev"))
        # mode MDP: baris yang sama dipakai untuk memilih discount gamma
        self.btn_gammas = [Button((x + i * (heur_w + 6), y, heur_w, 26), f"gamma {gm:g}",
                                  (lambda gg=gm: self.set_mdp_gamma(gg)))
                           for i, gm in enumerate(MDP_GAMMAS)]
        y += 38

        vis_w = w // 5 - 4
        self.vision_options = [2, 3, 4, 6, 8]
        self.btn_visions = []
        for i, v in enumerate(self.vision_options):
            btn = Button((x + i * (vis_w + 5), y, vis_w, 26), str(v), (lambda vv=v: self.set_vision(vv)))
            self.btn_visions.append(btn)
        y += 38

        # kontrol MDP (hanya muncul & aktif saat algoritma = MDP; tata letak dibangun ulang di set_algo)
        third_w = (w - 12) // 3
        self.btn_weather = Button((x, y, third_w, 26), "", self.toggle_weather)
        self.btn_report = Button((x + third_w + 6, y, third_w, 26), "Lapor cuaca", self.request_weather_report)
        self.btn_mdp_view = Button((x + 2 * (third_w + 6), y, third_w, 26), "", self.cycle_mdp_view)
        self.btn_iter_prev = Button((x, y + 32, 34, 26), "<", lambda: self.step_mdp_iter(-1))
        self.btn_iter_label = Button((x + 38, y + 32, w - 134, 26), "", lambda: None)
        self.btn_iter_next = Button((x + w - 92, y + 32, 34, 26), ">", lambda: self.step_mdp_iter(1))
        self.btn_iter_final = Button((x + w - 54, y + 32, 54, 26), "Akhir", self.mdp_iter_final)
        self.mdp_controls = [self.btn_weather, self.btn_report, self.btn_mdp_view, self.btn_iter_prev,
                             self.btn_iter_label, self.btn_iter_next, self.btn_iter_final]
        if self.algo == "mdp":
            y += 68

        self.btn_auto_chase = Button((x, y - 2, w, 24), "", self.toggle_auto_chase)
        y += 34

        y += 60  # ruang untuk status drone (digambar manual)

        self.btn_random_map = Button((x, y, w // 2 - 4, 32), "Acak Medan", self.on_random_map, primary=True)
        self.btn_reset_pos = Button((x + w // 2 + 4, y, w // 2 - 4, 32), "Reset Posisi", self.on_reset_pos)
        y += 40

        self.btn_map_debug = Button((x, y, w, 28), "", self.toggle_map_debug)
        y += 38

        # ---- Pusat Komando (penasihat tank) ----
        self.cmd_hdr_y = y
        y += 18
        self.btn_command = Button((x, y, w, 26), "", self.toggle_command_mode)
        y += 30
        third = (w - 12) // 3
        self.btn_q_safe = Button((x, y, third, 24), "Aman?", lambda: self.set_command_query("Safe"))
        self.btn_q_visible = Button((x + third + 6, y, third, 24), "Terlihat?", lambda: self.set_command_query("Visible"))
        self.btn_npc = Button((x + 2 * (third + 6), y, third, 24), "NPC (KB)", self.show_npc_overlay)
        y += 32

        self.stats_panel_y = y
        y += 100

        self.btn_experiment = Button((x, y, w, 28), "Jalankan Eksperimen", self.on_experiment)
        self.experiment_y = y + 36

        self.panel_x = x
        self.panel_w = w

    def on_resize(self, win_w, win_h):
        """Dipanggil setiap jendela berubah ukuran. Menghitung ulang tata
        letak, lalu membangun ulang tombol supaya posisinya mengikuti."""
        apply_layout(win_w, win_h)

        # Surface layar sudah diganti oleh pygame saat jendela di-resize,
        # jadi ambil referensi terbaru.
        self.screen = pygame.display.get_surface()

        # Tombol panel eksplorasi dibuat dari PANEL_X / PANEL_W, jadi
        # harus dibangun ulang. State game (auto_chase, algoritma, dll.)
        # disimpan di atribut Game, bukan di tombol, sehingga tidak hilang.
        self._build_ui()

        # Kalau sedang di mode Battle, tombolnya juga disusun ulang.
        if self.battle_controller is not None:
            self.battle_controller._build_buttons()

    def set_algo(self, algo):
        self.algo = algo
        self.mdp_iter = None
        if algo != "mdp" and self.overlay_kind == "mdp":
            self.overlay_kind = None
        self._build_ui()        # tata letak panel berbeda di mode MDP
        if algo == "mdp":
            self.status_text = ("Mode MDP: drone mengejar/menyelidiki dengan kebijakan MEU di atas belief cuaca "
                                "(Bayes); patroli tetap A*. Klik sel di peta untuk melihat EU, Bayes & Bellman.")

    # ------------------------------------------------------------------
    # MDP + BAYES + MEU: kebijakan, percept, tampilan & inspeksi
    # ------------------------------------------------------------------
    def _new_map(self):
        """Peta baru: naikkan versi peta, kosongkan cache, undi cuaca nyata, reset belief."""
        self.grid, self.map_stats = generate_map(self.drone, self.tank)
        self.map_version += 1
        self._mdp_cache.clear()
        self._policy_cache.clear()
        self.true_weather = random.choices(list(WEATHER_PRIOR), weights=list(WEATHER_PRIOR.values()))[0]
        self.belief = WeatherBelief()

    def mdp_solution(self, goal, note=None):
        """(BeliefPolicy, apakah dari cache).

        Satu solusi value iteration per cuaca (cache LRU, kunci = goal, gamma,
        slip, versi peta), digabung dengan belief saat ini menjadi kebijakan MEU."""
        key = (goal, self.mdp_gamma, self.map_version, self.belief.key())
        policy = self._policy_cache.pop(key, None)
        cached = policy is not None
        if policy is None:
            misses = self._mdp_cache.misses
            sols = {w: self._mdp_cache.get(self.grid, self.map_version, goal, self.mdp_gamma, slip)
                    for w, slip in MDP_WEATHER.items()}
            cached = self._mdp_cache.misses == misses
            policy = BeliefPolicy(sols, self.belief.p)
        if note is not None:
            policy.goal_note = note
        elif not policy.goal_note:
            policy.goal_note = f"posisi tank {cell_name(goal)} (+10, terminal)"
        self._policy_cache[key] = policy
        while len(self._policy_cache) > POLICY_CACHE_SIZE:
            self._policy_cache.pop(next(iter(self._policy_cache)))
        return policy, cached

    def _mdp_k(self, sol):
        return sol.iterations if self.mdp_iter is None else min(self.mdp_iter, sol.iterations)

    def _refresh_mdp_trace(self):
        if self.algo == "mdp" and self.mdp_cell is not None:
            sol, _ = self.mdp_solution(self.tank)
            self.mdp_trace = sol.bellman_trace(self.mdp_cell, self._mdp_k(sol), self.belief)

    def set_mdp_gamma(self, gamma):
        self.mdp_gamma = gamma
        self.mdp_iter = None
        self._refresh_mdp_trace()

    def toggle_weather(self):
        """Ganti cuaca NYATA (dunia). Drone tidak diberi tahu; ia harus menyimpulkannya dari bukti."""
        self.true_weather = "Badai" if self.true_weather == "Normal" else "Normal"
        self._refresh_mdp_trace()
        self.status_text = (f"Cuaca nyata kini {self.true_weather} (slip {MDP_WEATHER[self.true_weather] * 100:g}%). "
                            f"Drone belum tahu: belief P(Badai)={self.belief.p['Badai']:.2f} berubah lewat bukti.")

    def request_weather_report(self):
        """Percept laporan cuaca: benar dengan peluang REPORT_ACCURACY, lalu update Bayes."""
        others = [w for w in MDP_WEATHER if w != self.true_weather]
        reported = self.true_weather if random.random() < REPORT_ACCURACY else random.choice(others)
        before = self.belief.p["Badai"]
        self.belief.observe_report(reported)
        self.mdp_iter = None
        if self.mdp_cell is None:
            self.mdp_cell = self.drone
        self._refresh_mdp_trace()
        self.overlay_kind, self.overlay_scroll = "mdp", 0
        self.status_text = (f"Laporan cuaca (akurasi {REPORT_ACCURACY * 100:g}%): {reported}. "
                            f"Bayes: P(Badai) {before:.2f} -> {self.belief.p['Badai']:.2f}.")

    def cycle_mdp_view(self):
        order = ("panah", "angka", "mati")
        self.mdp_view = order[(order.index(self.mdp_view) + 1) % len(order)]

    def step_mdp_iter(self, delta):
        sol, _ = self.mdp_solution(self.tank)
        new_k = max(0, min(sol.iterations, self._mdp_k(sol) + delta))
        self.mdp_iter = None if new_k == sol.iterations else new_k
        self._refresh_mdp_trace()

    def mdp_iter_final(self):
        self.mdp_iter = None
        self._refresh_mdp_trace()

    def inspect_mdp_cell(self, cell):
        self.mdp_cell = cell
        self._refresh_mdp_trace()
        self.overlay_kind, self.overlay_scroll = "mdp", 0

    def _goal_step(self, pos, goal, note=None):
        """Langkah menuju goal: RENCANA (UCS/A*) atau KEBIJAKAN MEU (MDP).

        Mode MDP: aksi = argmax_a sum_w P(w|e) Q_w(s,a); hasilnya diundi dari
        P(s'|s,a, cuaca NYATA) sehingga bisa meleset. Meleset / tidaknya adalah
        percept yang meng-update belief lewat Bayes.
        Path hasil = [pos, langkah nyata, rute pi dari sana] (path[1] dipakai sebagai gerakan)."""
        if self.algo != "mdp":
            return search(self.grid, pos, goal, self.algo, self.heuristic)
        t0 = time.perf_counter()
        sol, cached = self.mdp_solution(goal, note)
        self._result_from_mdp, self._mdp_last, self._mdp_cached_hit = True, sol, cached
        i = pos[0] * COLS + pos[1]
        if pos == goal:
            return SearchResult([pos], 0.0, sol.iterations, [], 0.0, True)
        if sol.kind[i] != "free":
            return SearchResult([], math.inf, sol.iterations, [], 0.0, False)
        value = sol.value(i)
        nxt, slipped, slip_obs = sol.sample_step(pos, self.true_weather)
        if slip_obs is not None:
            self.belief.observe_move(slipped, slip_obs)
        if sol.kind[nxt[0] * COLS + nxt[1]] == "hazard":
            path = [pos, nxt]
        else:
            path = [pos] + sol.rollout(nxt)
        return SearchResult(path, value, sol.iterations, [], (time.perf_counter() - t0) * 1000.0, True)

    def _goal_note(self, who, sees):
        """Asal goal MDP: kamera drone sendiri, atau kontak dari KB NPC (ASK Investigate)."""
        if sees:
            return f"posisi tank (terlihat kamera Drone {who}), +10 terminal"
        from_kb = self.lkp_from_kb if who == "A" else self.drone_b.lkp_from_kb
        src = ("kontak dibagikan rekan: KB NPC membuktikan Investigate(Drone" + who + ")") if from_kb             else "kontak terakhir kamera sendiri"
        return f"posisi terakhir tank ({src}), +10 terminal"

    def _hazard_hit_a(self):
        """Drone A meleset ke artileri anti-udara (terminal -20): jatuh & respawn."""
        if self.grid[self.drone[0]][self.drone[1]] != ARTILLERY:
            return False
        self.mdp_losses += 1
        self.drone = self.initial_drone_pos
        self.drone_state = "searching"
        self.last_known_pos = None
        self.last_path = []
        self.search_index = find_nearest_search_index(self.search_pattern, self.drone)
        self.status_text = "Drone A meleset ke artileri anti-udara dan jatuh (reward -20)! Respawn di posisi awal."
        self.status_caught = False
        return True

    def _hazard_hit_b(self):
        b = self.drone_b
        if self.grid[b.pos[0]][b.pos[1]] != ARTILLERY:
            return
        self.mdp_losses += 1
        b.pos, b.state, b.last_known_pos, b.path = self.initial_second_pos, "searching", None, []
        b.index = find_nearest_search_index(b.pattern, b.pos)
        self._share_note = "Drone B meleset ke artileri dan jatuh (reward -20)!"

    def set_heuristic(self, h):
        if self.algo == "astar":
            self.heuristic = h

    def set_vision(self, v):
        self.vision_radius = v

    def toggle_auto_chase(self):
        self.auto_chase = not self.auto_chase
        self.auto_next_tick = pygame.time.get_ticks() + AUTO_CHASE_TICK_MS if self.auto_chase else None

    def on_random_map(self):
        picked_drone, picked_tank = pick_random_start_positions()
        self.initial_drone_pos, self.initial_tank_pos = picked_drone, picked_tank
        self.tank = self.initial_tank_pos
        self.drone = self.initial_drone_pos
        self.tank_dir = (0, -1)
        self._new_map()
        self.last_path = []
        self.game_over = False
        self.setup_second_drone(new_position=True)
        self.reset_drone_knowledge()
        self.start_intro_sequence()

    def toggle_map_debug(self):
        self.show_map_debug = not self.show_map_debug

    def on_reset_pos(self):
        self.tank = self.initial_tank_pos
        self.drone = self.initial_drone_pos
        self.tank_dir = (0, -1)
        self.last_path = []
        self.game_over = False
        self.setup_second_drone(new_position=False)
        self.reset_drone_knowledge()
        self.start_intro_sequence()

    def on_experiment(self):
        combos = [
            ("UCS", "ucs", "zero"),
            ("A* + Manhattan", "astar", "manhattan"),
            ("A* + Euclidean", "astar", "euclidean"),
            ("A* + Chebyshev", "astar", "chebyshev"),
        ]
        results = []
        for label, algo, heur in combos:
            r = search(self.grid, self.drone, self.tank, algo, heur)
            results.append((label, r))

        min_expanded = min(r.expanded_count for _, r in results)
        self.experiment_lines = []
        for label, r in results:
            best = r.expanded_count == min_expanded
            cost_txt = str(r.cost) if r.found else "-"
            self.experiment_lines.append((label, r.expanded_count, cost_txt, f"{r.time_ms:.2f}", best))

        best_label = next(label for label, r in results if r.expanded_count == min_expanded)
        self.experiment_note = (
            f'Pada posisi ini, "{best_label}" mengekspansi node paling sedikit ({min_expanded}). '
            "Karena gerakan hanya 4 arah, heuristik Manhattan biasanya menang karena nilainya paling "
            "mendekati biaya asli tanpa pernah melebihi (tetap admissible), sehingga A* memangkas "
            "lebih banyak cabang pencarian dibanding UCS, Euclidean, atau Chebyshev. "
            "Catatan: eksperimen ini membandingkan jalur KEJAR drone->tank secara langsung (seolah "
            "tank sudah terdeteksi), bukan pola sisir yang dipakai selagi posisi tank belum diketahui."
        )

    # ------------------------------------------------------------------
    # MODE BATTLE
    # ------------------------------------------------------------------
    def check_battle_trigger(self):
        """Cek jarak tank<->drone setiap giliran; kalau <= ambang, masuk battle mode."""
        if self.mode != "explore" or self.game_over or self.intro_phase:
            return False
        dist = min(abs(p[0] - self.tank[0]) + abs(p[1] - self.tank[1])
                   for p in (self.drone, self.drone_b.pos))
        if dist <= BATTLE_TRIGGER_DISTANCE:
            self.start_battle()
            return True
        return False

    def start_battle(self):
        self.mode = "battle"
        self.auto_chase = False
        self.auto_next_tick = None
        self.intro_phase = None
        self.last_path = []
        self.battle_controller = BattleController(self)
        self.status_text = "Drone cukup dekat -- battle dimulai!"
        self.status_caught = False

    def end_battle(self):
        """Battle selesai (menang/kalah) -> balik ke mode eksplorasi dengan
        posisi tank/drone direset agak menjauh supaya tidak langsung battle lagi."""
        self.mode = "explore"
        self.battle_controller = None
        self.initial_drone_pos, self.initial_tank_pos = pick_random_start_positions()
        self.tank = self.initial_tank_pos
        self.drone = self.initial_drone_pos
        self.tank_dir = (0, -1)
        self._new_map()
        self.last_path = []
        self.game_over = False
        self.setup_second_drone(new_position=True)
        self.reset_drone_knowledge()
        self.start_intro_sequence()

    # ------------------------------------------------------------------
    # SEKUENS PEMINDAIAN AWAL
    # ------------------------------------------------------------------
    def reset_drone_knowledge(self):
        self.drone_state = "searching"
        self.search_pattern = generate_search_pattern(self.grid)
        self.search_index = 0
        self.visited_cells = set()
        self.last_known_pos = None

    def start_intro_sequence(self):
        self.scan_next_tick = None
        self.scan_pause_deadline = None
        self.intro_move_next_tick = None
        self.auto_next_tick = pygame.time.get_ticks() + AUTO_CHASE_TICK_MS if self.auto_chase else None

        self.intro_tank_pos = self.tank
        self.last_path = []
        self.last_known_pos = None

        scan_result = search(self.grid, self.drone, self.intro_tank_pos, self.algo, self.heuristic)
        self.scan_expanded_order = scan_result.expanded_order
        self.scan_revealed_count = 0
        self.scan_max_g = max((g for _, g in self.scan_expanded_order), default=0)
        self.intro_phase = "scanning"
        self.drone_state = "scanning"

        algo_label = "UCS" if self.algo == "ucs" else f"A* ({self.heuristic})"
        self.status_text = f"Pemindaian awal dimulai: drone mencari posisi awal tank ke seluruh medan ({algo_label})..."
        self.status_caught = False
        self.render_stats(scan_result)

        if not self.scan_expanded_order:
            self.finish_scan_stage(scan_result)
        else:
            self.scan_next_tick = pygame.time.get_ticks() + SCAN_TICK_MS
        self._pending_scan_result = scan_result

    def finish_scan_stage(self, scan_result):
        self.scan_expanded_order = []
        self.scan_revealed_count = 0
        self.last_path = scan_result.path if scan_result.found else []
        self.status_text = "Posisi awal tank ditemukan. Drone menghitung jalur menuju sana..."
        self.scan_pause_deadline = pygame.time.get_ticks() + SCAN_PATH_PAUSE_MS

    def start_intro_move(self):
        move_result = search(self.grid, self.drone, self.intro_tank_pos, self.algo, self.heuristic)
        self.render_stats(move_result)
        self.intro_path = move_result.path
        self.intro_path_index = 0
        self.intro_phase = "moving"
        self.drone_state = "moving"
        self.last_path = self.intro_path

        if move_result.found:
            self.status_text = (
                "Drone bergerak menuju posisi awal tank hasil pemindaian, mencari jalur alternatif "
                "kalau ada halangan (mengabaikan pergerakan tank saat ini)..."
            )
        else:
            self.status_text = "Drone tidak menemukan jalur menuju posisi awal tank (terkurung terrain) -- pemindaian awal dibatalkan."

        if not move_result.found or len(self.intro_path) <= 1:
            self.finish_intro_sequence()
        else:
            self.intro_move_next_tick = pygame.time.get_ticks() + INTRO_MOVE_TICK_MS

    def step_intro_move(self):
        self.intro_path_index += 1
        if self.intro_path_index >= len(self.intro_path):
            self.intro_move_next_tick = None
            self.finish_intro_sequence()
            return
        self.drone = self.intro_path[self.intro_path_index]
        self.visited_cells.add(self.drone)
        self.intro_move_next_tick = pygame.time.get_ticks() + INTRO_MOVE_TICK_MS

    def finish_intro_sequence(self):
        self.intro_phase = None
        self.last_path = []

        if not self.game_over and self.check_battle_trigger():
            return

        self.last_known_pos = None
        self.search_index = find_nearest_search_index(self.search_pattern, self.drone)
        self.drone_state = "searching"
        self.status_text = "Tank sudah berpindah dari posisi awal. Radar jarak pendek drone kini aktif dan ia mulai menyisir dari sini..."
        self.status_caught = False

    # ------------------------------------------------------------------
    # GILIRAN TANK -> DRONE
    # ------------------------------------------------------------------
    def try_move_tank(self, dr, dc):
        if self.game_over or self.intro_phase == "scanning" or self.mode == "battle":
            return
        nr, nc = self.tank[0] + dr, self.tank[1] + dc
        if not (0 <= nr < ROWS and 0 <= nc < COLS):
            return
        if is_blocked(self.grid[nr][nc]):
            return
        self.tank = (nr, nc)
        self.tank_dir = (dr, dc)

        if self.intro_phase == "moving":
            self.check_battle_trigger()
            return  # drone mengabaikan pergerakan tank selama fase ini

        self.drone_turn()

    def continue_search_pattern(self):
        if not self.search_pattern:
            return SearchResult([], math.inf, 0, [], 0.0, False)

        attempts = 0
        while attempts < len(self.search_pattern):
            target = self.search_pattern[self.search_index]
            if self.drone == target:
                self.visited_cells.add(self.drone)
                self.search_index = (self.search_index + 1) % len(self.search_pattern)
                attempts += 1
                continue

            result = search(self.grid, self.drone, target, self.algo, self.heuristic)
            if result.found:
                return result

            self.search_index = (self.search_index + 1) % len(self.search_pattern)
            attempts += 1

        return SearchResult([], math.inf, 0, [], 0.0, False)

    def drone_turn(self):
        """Satu tick: koordinasi lewat KB -> Drone A bergerak -> Drone B bergerak."""
        if self.game_over or self.intro_phase or self.mode != "explore":
            return
        if self.check_battle_trigger():
            return
        self.coordinate_drones()
        self._drone_a_turn()
        if self.mode != "explore":
            return
        self.drone_b_turn()
        if self.check_battle_trigger():
            return
        if self._share_note:
            self.status_text = f"{self._share_note} {self.status_text}"

    def _drone_a_turn(self):
        if self.game_over or self.intro_phase or self.mode != "explore":
            return

        if self.check_battle_trigger():
            return

        detected = can_detect_tank(self.grid, self.drone, self.tank, self.vision_radius)
        self._result_from_mdp = False

        if detected:
            self.drone_state = "chasing"
            self.last_known_pos = self.tank
            self.lkp_from_kb = False
            result = self._goal_step(self.drone, self.tank, self._goal_note("A", True))
        elif self.last_known_pos and self.drone != self.last_known_pos:
            self.drone_state = "investigating"
            result = self._goal_step(self.drone, self.last_known_pos, self._goal_note("A", False))
            if not result.found:
                self.last_known_pos = None
                self.drone_state = "searching"
                result = self.continue_search_pattern()
        else:
            if self.last_known_pos:
                self.last_known_pos = None
                self.search_index = find_nearest_search_index(self.search_pattern, self.drone)
            self.drone_state = "searching"
            result = self.continue_search_pattern()

        self.last_path = result.path
        self.render_stats(result)

        if not result.found:
            if detected:
                self.status_text = "Drone tidak menemukan jalur menuju tank saat ini."
            elif self.drone_state == "investigating":
                self.status_text = "Drone tidak menemukan jalur menuju posisi terakhir tank."
            else:
                self.status_text = "Drone tidak menemukan jalur menuju titik sisiran berikutnya."
            return

        if len(result.path) > 1:
            self.drone = result.path[1]
        if self._hazard_hit_a():
            return
        self.visited_cells.add(self.drone)

        if self.check_battle_trigger():
            return
        elif detected:
            self.status_text = "Tank terdeteksi! Drone mengejar dan terus menghitung ulang jalurnya..."
            self.status_caught = False
        elif self.drone_state == "investigating":
            self.status_text = "Kontak terputus. Drone mengingat posisi terakhir tank dan menuju ke sana..."
            self.status_caught = False
        else:
            self.status_text = "Tidak ada tanda-tanda di posisi terakhir. Drone melanjutkan pola pencarian..."
            self.status_caught = False

    # ------------------------------------------------------------------
    # DRONE B & INTERAKSI NPC <-> NPC (KB)
    # ------------------------------------------------------------------
    def setup_second_drone(self, new_position):
        if new_position or self.initial_second_pos is None:
            self.initial_second_pos = pick_second_drone_pos(self.grid, self.tank, self.drone)
        pattern = list(reversed(generate_search_pattern(self.grid)))
        self.drone_b = PatrolDrone("DroneB", self.initial_second_pos, pattern)
        self.advisor_trace = self.advisor_cell = self.advisor_verdict = None
        self.mdp_cell = self.mdp_trace = None
        self.mdp_losses = 0
        self.npc_trace = None
        self.overlay_kind = None
        self._share_note = ""

    def coordinate_drones(self):
        """Drone yang melihat tank memberi tahu rekannya. Keputusannya diambil KB
        (aturan S1-S3), bukan if-else: TELL fakta persepsi, ASK Investigate(rekan)."""
        self._share_note = ""
        b = self.drone_b
        a_sees = can_detect_tank(self.grid, self.drone, self.tank, self.vision_radius)
        b_sees = can_detect_tank(self.grid, b.pos, self.tank, self.vision_radius)
        pairs = []
        if a_sees and not b_sees:
            pairs.append(("DroneA", "DroneB", b_sees))
        if b_sees and not a_sees:
            pairs.append(("DroneB", "DroneA", a_sees))
        for spotter, receiver, receiver_chasing in pairs:
            answer, trace = npc_share_ask(spotter, receiver, receiver_chasing)
            self.npc_trace = trace
            if answer.verdict != "YA":
                continue
            trace.add("good", f"Aksi: {receiver} menyelidiki posisi tank {self.tank} (kontak dibagikan).")
            if receiver == "DroneB":
                b.last_known_pos, b.lkp_from_kb = self.tank, True
            else:
                self.last_known_pos, self.lkp_from_kb = self.tank, True
            self._share_note = f"[KB] {spotter} membagikan kontak ke {receiver}."

    def _b_search_step(self, b):
        attempts = 0
        while attempts < len(b.pattern):
            target = b.pattern[b.index]
            if b.pos == target:
                b.index = (b.index + 1) % len(b.pattern)
                attempts += 1
                continue
            result = search(self.grid, b.pos, target, self.algo, self.heuristic)
            if result.found:
                return result
            b.index = (b.index + 1) % len(b.pattern)
            attempts += 1
        return SearchResult([], math.inf, 0, [], 0.0, False)

    def drone_b_turn(self):
        b = self.drone_b
        sees = can_detect_tank(self.grid, b.pos, self.tank, self.vision_radius)
        if sees:
            b.state = "chasing"
            b.last_known_pos = self.tank
            b.lkp_from_kb = False
            result = self._goal_step(b.pos, self.tank, self._goal_note("B", True))
        elif b.last_known_pos and b.pos != b.last_known_pos:
            b.state = "investigating"
            result = self._goal_step(b.pos, b.last_known_pos, self._goal_note("B", False))
            if not result.found:
                b.last_known_pos = None
                b.state = "searching"
                result = self._b_search_step(b)
        else:
            if b.last_known_pos:
                b.last_known_pos = None
                b.index = find_nearest_search_index(b.pattern, b.pos)
            b.state = "searching"
            result = self._b_search_step(b)
        b.path = result.path
        if result.found and len(result.path) > 1:
            b.pos = result.path[1]
            self._hazard_hit_b()

    # ------------------------------------------------------------------
    # PUSAT KOMANDO (penasihat tank) & OVERLAY
    # ------------------------------------------------------------------
    def toggle_command_mode(self):
        self.command_mode = not self.command_mode
        if self.command_mode:
            self.status_text = (f"Radio aktif: klik sel di peta untuk tanya "
                                f"'{ADVISOR_QUESTION[self.command_query]}?'.")

    def set_command_query(self, query):
        self.command_query = query
        self.command_mode = True

    def show_npc_overlay(self):
        self.overlay_kind = "npc"
        self.overlay_scroll = 0

    def close_overlay(self):
        self.overlay_kind = None

    def ask_command(self, cell):
        positions = {"DroneA": self.drone, "DroneB": self.drone_b.pos}
        answer, trace = advisor_ask(self.grid, positions, self.vision_radius, self.tank, cell, self.command_query)
        self.advisor_trace, self.advisor_cell, self.advisor_verdict = trace, cell, answer.verdict
        self.advisor_query = self.command_query
        self.overlay_kind, self.overlay_scroll = "advisor", 0
        self.status_text = (f"Komando: {cell_name(cell)} {ADVISOR_QUESTION[self.command_query]}? "
                            f"-> {answer.verdict}")

    def overlay_rect(self):
        h = int(ui.BOARD_H * 0.55)
        # overlay menjauh dari baris yang sedang dibahas (sel yang ditanya / tank)
        if self.overlay_kind == "advisor" and self.advisor_cell:
            focus_row = self.advisor_cell[0]
        elif self.overlay_kind == "mdp" and self.mdp_cell:
            focus_row = self.mdp_cell[0]
        else:
            focus_row = self.tank[0]
        at_top = focus_row >= ROWS // 2
        y = BOARD_Y + 4 if at_top else BOARD_Y + ui.BOARD_H - h - 4
        return pygame.Rect(BOARD_X + 4, y, ui.BOARD_W - 8, h)

    def current_overlay_trace(self):
        if self.overlay_kind == "advisor":
            return self.advisor_trace
        if self.overlay_kind == "mdp":
            return self.mdp_trace
        if self.overlay_kind == "npc":
            if self.npc_trace is not None:
                return self.npc_trace
            empty = KbTrace("INTERAKSI NPC -- belum ada inferensi")
            empty.add("dim", "Inferensi muncul saat salah satu drone melihat tank dan rekannya belum.")
            empty.add_kb(NPC_KB)
            empty.add("dim", "Langkah berikutnya saat ada kontak: TELL Spotted/Ally/Chasing -> ASK Investigate(rekan) "
                             "-> bukti resolusi -> aksi.")
            return empty
        return None

    def handle_wheel(self, pos, dy):
        if self.mode == "battle":
            self.battle_controller.handle_wheel(pos, dy)
        elif self.overlay_kind and self.overlay_rect().collidepoint(pos):
            self.overlay_scroll = max(0, min(self._overlay_max_scroll, self.overlay_scroll - dy * 3))

    def render_stats(self, result):
        if self._result_from_mdp and self._mdp_last is not None:
            sol = self._mdp_last
            self.stats_lines = [
                "Algoritma       : MDP + MEU (Bayes)",
                f"P(Badai|e)/slip : {self.belief.p['Badai']:.2f} / {sol.slip * 100:.1f}% harapan",
                f"gamma / nyata   : {sol.gamma:g} / {self.true_weather} (tersembunyi)",
                f"V(drone) / jatuh: {result.cost:+.2f} / {self.mdp_losses}",
                f"Waktu komputasi : {result.time_ms:.3f} ms{' (cache)' if self._mdp_cached_hit else ''}",
            ]
            return
        algo_label = ("UCS" if self.algo == "ucs" else
                      f"A* ({self.heuristic})" if self.algo == "astar" else "A* (patroli)")
        cost_txt = str(result.cost) if result.found else "-"
        self.stats_lines = [
            f"Algoritma       : {algo_label}",
            f"Jalur ditemukan : {'ya' if result.found else 'tidak'}",
            f"Biaya jalur     : {cost_txt}",
            f"Node diekspansi : {result.expanded_count}",
            f"Waktu komputasi : {result.time_ms:.3f} ms",
        ]

    # ------------------------------------------------------------------
    # UPDATE PER FRAME (mengganti setInterval/setTimeout JS)
    # ------------------------------------------------------------------
    def update(self, now_ms):
        if self.mode == "battle":
            self.battle_controller.update(now_ms)
            return

        if self.intro_phase == "scanning" and self.scan_next_tick is not None and now_ms >= self.scan_next_tick:
            self.scan_revealed_count = min(len(self.scan_expanded_order), self.scan_revealed_count + SCAN_REVEAL_PER_TICK)
            if self.scan_revealed_count >= len(self.scan_expanded_order):
                self.scan_next_tick = None
                self.finish_scan_stage(self._pending_scan_result)
            else:
                self.scan_next_tick = now_ms + SCAN_TICK_MS

        if self.scan_pause_deadline is not None and now_ms >= self.scan_pause_deadline:
            self.scan_pause_deadline = None
            self.start_intro_move()

        if self.intro_phase == "moving" and self.intro_move_next_tick is not None and now_ms >= self.intro_move_next_tick:
            self.step_intro_move()

        if self.auto_chase and not self.intro_phase and self.auto_next_tick is not None and now_ms >= self.auto_next_tick:
            self.drone_turn()
            self.auto_next_tick = now_ms + AUTO_CHASE_TICK_MS

    # ------------------------------------------------------------------
    # EVENT
    # ------------------------------------------------------------------
    def handle_keydown(self, key):
        if self.mode == "battle":
            # Mode battle sepenuhnya berbasis tombol klik (lihat handle_click) --
            # tidak ada lagi kontrol keyboard/toggle di mode ini.
            return

        mapping = {
            pygame.K_UP: (-1, 0), pygame.K_w: (-1, 0),
            pygame.K_DOWN: (1, 0), pygame.K_s: (1, 0),
            pygame.K_LEFT: (0, -1), pygame.K_a: (0, -1),
            pygame.K_RIGHT: (0, 1), pygame.K_d: (0, 1),
        }
        if key in mapping:
            dr, dc = mapping[key]
            self.try_move_tank(dr, dc)

    def handle_click(self, pos):
        if self.mode == "battle":
            self.battle_controller.handle_click(pos)
            return
        if self.overlay_kind:
            if self.overlay_rect().collidepoint(pos):
                if self._overlay_close is not None and self._overlay_close.collidepoint(pos):
                    self.close_overlay()
                return
        if self.command_mode:
            col, row = (pos[0] - BOARD_X) // ui.CELL, (pos[1] - BOARD_Y) // ui.CELL
            if BOARD_X <= pos[0] < BOARD_X + ui.BOARD_W and BOARD_Y <= pos[1] < BOARD_Y + ui.BOARD_H \
                    and 0 <= row < ROWS and 0 <= col < COLS:
                self.ask_command((row, col))
                return
        if self.algo == "mdp" and BOARD_X <= pos[0] < BOARD_X + ui.BOARD_W and BOARD_Y <= pos[1] < BOARD_Y + ui.BOARD_H:
            col, row = (pos[0] - BOARD_X) // ui.CELL, (pos[1] - BOARD_Y) // ui.CELL
            if 0 <= row < ROWS and 0 <= col < COLS:
                self.inspect_mdp_cell((row, col))
                return
        algo_controls = ([*self.btn_gammas, *self.mdp_controls] if self.algo == "mdp"
                         else [self.btn_heur_manhattan, self.btn_heur_euclidean, self.btn_heur_chebyshev])
        buttons = [
            self.btn_command, self.btn_q_safe, self.btn_q_visible, self.btn_npc,
            self.btn_algo_ucs, self.btn_algo_astar, self.btn_algo_mdp,
            *algo_controls,
            *self.btn_visions,
            self.btn_auto_chase,
            self.btn_random_map, self.btn_reset_pos,
            self.btn_map_debug,
            self.btn_experiment,
        ]
        for btn in buttons:
            if btn.handle_click(pos):
                return

    # ------------------------------------------------------------------
    # RENDER
    # ------------------------------------------------------------------
    def draw(self):
        screen = self.screen
        screen.fill(COLORS["bg_deep"])

        title = self.font_title.render("Tank vs Drone Simulasi Ukraina", True, COLORS["text_cream"])
        screen.blit(title, (BOARD_X, 18))

        if self.mode == "battle":
            self.battle_controller.draw(screen, self.fonts)
        else:
            self.draw_board()
            if self.show_map_debug:
                self.draw_map_debug()
            elif self.algo == "mdp":
                self.draw_mdp_legend()
            else:
                self.draw_legend()
            self.draw_status()
            self.draw_panel()
            trace = self.current_overlay_trace()
            if trace is not None:
                self._overlay_close, self._overlay_max_scroll = draw_kb_overlay(
                    screen, self.fonts, trace, self.overlay_rect(), self.overlay_scroll)
                self.overlay_scroll = max(0, min(self.overlay_scroll, self._overlay_max_scroll))

        pygame.display.flip()

    def draw_board(self):
        screen = self.screen
        board_rect = pygame.Rect(BOARD_X, BOARD_Y, ui.BOARD_W, ui.BOARD_H)

        # Medan hanya berubah saat peta berganti / jendela di-resize: gambar sekali,
        # lalu cukup di-blit (352 sel x ikon + label biaya = ~60% waktu satu frame).
        signature = (ui.CELL, self.map_version)
        if signature != self._terrain_sig:
            pygame.draw.rect(screen, COLORS["dirt"], board_rect)
            for r in range(ROWS):
                for c in range(COLS):
                    self.draw_cell(self.grid[r][c], r, c)
            self._terrain_cache = screen.subsurface(board_rect).copy()
            self._terrain_sig = signature
        else:
            screen.blit(self._terrain_cache, board_rect.topleft)

        # jejak area tersisir
        if self.visited_cells:
            trail_surf = self._layer("trail")
            for (r, c) in self.visited_cells:
                pygame.draw.rect(
                    trail_surf, (*COLORS["search_trail"], 56),
                    (c * ui.CELL + 6, r * ui.CELL + 6, ui.CELL - 12, ui.CELL - 12),
                )
            screen.blit(trail_surf, (BOARD_X, BOARD_Y))

        self._draw_mdp_layer()

        # gelombang ekspansi UCS/A* saat pemindaian awal
        if self.drone_state == "scanning" and self.scan_expanded_order and self.scan_revealed_count > 0:
            max_g = self.scan_max_g if self.scan_max_g > 0 else 1
            wave_surf = self._layer("wave")
            for i in range(self.scan_revealed_count):
                (r, c), g = self.scan_expanded_order[i]
                t = max(0.0, min(1.0, g / max_g))
                color = lerp_color(COLORS["scan_wave_near"], COLORS["scan_wave_far"], t)
                pygame.draw.rect(wave_surf, (*color, 128), (c * ui.CELL + 3, r * ui.CELL + 3, ui.CELL - 6, ui.CELL - 6))
            screen.blit(wave_surf, (BOARD_X, BOARD_Y))

            frontier_start = max(0, self.scan_revealed_count - SCAN_REVEAL_PER_TICK)
            for i in range(frontier_start, self.scan_revealed_count):
                (r, c), g = self.scan_expanded_order[i]
                pygame.draw.rect(
                    screen, COLORS["scan_frontier"],
                    (BOARD_X + c * ui.CELL + 2, BOARD_Y + r * ui.CELL + 2, ui.CELL - 4, ui.CELL - 4),
                    width=2,
                )

        # lingkaran radius pandang
        if self.drone_state in ("searching", "investigating"):
            vis_surf = self._layer("vision")
            dcx = self.drone[1] * ui.CELL + ui.CELL // 2
            dcy = self.drone[0] * ui.CELL + ui.CELL // 2
            pygame.draw.circle(vis_surf, (*COLORS["vision_ring"], 90), (dcx, dcy), self.vision_radius * ui.CELL, width=2)
            screen.blit(vis_surf, (BOARD_X, BOARD_Y))

        # penanda posisi terakhir tank diketahui
        if self.last_known_pos:
            r, c = self.last_known_pos
            cx = BOARD_X + c * ui.CELL + ui.CELL // 2
            cy = BOARD_Y + r * ui.CELL + ui.CELL // 2
            self._draw_dashed_circle(screen, (cx, cy), int(ui.CELL * 0.4), COLORS["lkp_marker"])

        # jalur aktif
        path_color_key = "search_active"
        if self.drone_state in ("chasing", "moving"):
            path_color_key = "path"
        elif self.drone_state == "investigating":
            path_color_key = "investigate_path"
        if self.last_path:
            path_surf = self._layer("path")
            for (r, c) in self.last_path:
                pygame.draw.rect(path_surf, (*COLORS[path_color_key], 153), (c * ui.CELL + 6, r * ui.CELL + 6, ui.CELL - 12, ui.CELL - 12))
            screen.blit(path_surf, (BOARD_X, BOARD_Y))

        self._draw_drone_b_layers()
        self._draw_command_layers()
        self.draw_tank()
        self.draw_drone()
        self.draw_drone_b()

        pygame.draw.rect(screen, COLORS["panel_border"], board_rect, width=1, border_radius=10)

    def _layer(self, name):
        """Layer transparan seukuran papan yang dipakai ulang antar-frame (hanya dikosongkan),
        bukan dialokasikan ulang ~1,2 MB per layer per frame."""
        layer = self._layers.get(name)
        if layer is None or layer.get_size() != (ui.BOARD_W, ui.BOARD_H):
            layer = self._layers[name] = pygame.Surface((ui.BOARD_W, ui.BOARD_H), pygame.SRCALPHA)
        else:
            layer.fill((0, 0, 0, 0))
        return layer

    @staticmethod
    @lru_cache(maxsize=64)
    def _dash_offsets(radius, dash_len, gap_len):
        """Offset ujung tiap dash relatif pusat; hanya bergantung pada radius, jadi
        sin/cos dihitung sekali per lingkaran, bukan tiap frame."""
        circumference = 2 * math.pi * radius
        n = max(8, int(circumference / (dash_len + gap_len)))
        segments = []
        for i in range(n):
            a0 = (i / n) * 2 * math.pi
            a1 = a0 + (dash_len / (dash_len + gap_len)) * (2 * math.pi / n)
            segments.append(((radius * math.cos(a0), radius * math.sin(a0)),
                             (radius * math.cos(a1), radius * math.sin(a1))))
        return tuple(segments)

    def _draw_dashed_circle(self, screen, center, radius, color, dash_len=4, gap_len=3, width=2):
        cx, cy = center
        for (x0, y0), (x1, y1) in self._dash_offsets(radius, dash_len, gap_len):
            pygame.draw.line(screen, color, (cx + x0, cy + y0), (cx + x1, cy + y1), width)

    def draw_cell(self, terrain, r, c):
        screen = self.screen
        x = BOARD_X + c * ui.CELL
        y = BOARD_Y + r * ui.CELL
        checker = (r + c) % 2 == 0
        base = COLORS["dirt"] if checker else COLORS["dirt_alt"]
        pygame.draw.rect(screen, base, (x, y, ui.CELL, ui.CELL))

        if terrain == TREE:
            pygame.draw.rect(screen, COLORS["tree_trunk"], (x + ui.CELL // 2 - 2, y + int(ui.CELL * 0.55), 4, int(ui.CELL * 0.4)))
            pygame.draw.circle(screen, COLORS["tree_canopy"], (x + ui.CELL // 2, y + int(ui.CELL * 0.42)), int(ui.CELL * 0.36))
        elif terrain == ROCK:
            pygame.draw.ellipse(screen, COLORS["rock"], (x + int(ui.CELL * 0.12), y + int(ui.CELL * 0.27), int(ui.CELL * 0.76), int(ui.CELL * 0.56)))
            pygame.draw.ellipse(screen, COLORS["rock_dark"], (x + int(ui.CELL * 0.44), y + int(ui.CELL * 0.48), int(ui.CELL * 0.32), int(ui.CELL * 0.24)))
        elif terrain == RIVER:
            pygame.draw.rect(screen, COLORS["river"] if checker else COLORS["river_alt"], (x, y, ui.CELL, ui.CELL))
        elif terrain == BRIDGE:
            pygame.draw.rect(screen, COLORS["bridge"], (x, y, ui.CELL, ui.CELL))
            self.draw_bridge_ties(x, y, r, c)
        elif terrain == ARTILLERY:
            pygame.draw.circle(screen, COLORS["artillery_body"], (x + int(ui.CELL * 0.5), y + int(ui.CELL * 0.6)), int(ui.CELL * 0.24))
            pygame.draw.line(screen, COLORS["artillery_barrel"], (x + int(ui.CELL * 0.5), y + int(ui.CELL * 0.55)), (x + int(ui.CELL * 0.9), y + int(ui.CELL * 0.2)), 4)
        elif terrain == CAMP:
            pygame.draw.rect(screen, COLORS["camp_tent_dark"], (x + 2, y + int(ui.CELL * 0.55), ui.CELL - 4, int(ui.CELL * 0.4)))
            pygame.draw.polygon(screen, COLORS["camp_tent"], [
                (x + 2, y + int(ui.CELL * 0.58)),
                (x + ui.CELL // 2, y + int(ui.CELL * 0.1)),
                (x + ui.CELL - 2, y + int(ui.CELL * 0.58)),
            ])
        elif terrain == RUIN:
            pygame.draw.rect(screen, COLORS["ruin_wall"], (x + 3, y + int(ui.CELL * 0.3), ui.CELL - 6, int(ui.CELL * 0.65)))
            pygame.draw.lines(screen, COLORS["ruin_crack"], False, [
                (x + int(ui.CELL * 0.3), y + int(ui.CELL * 0.3)),
                (x + int(ui.CELL * 0.45), y + int(ui.CELL * 0.6)),
                (x + int(ui.CELL * 0.35), y + int(ui.CELL * 0.95)),
            ], 1)
            pygame.draw.line(screen, COLORS["ruin_crack"], (x + 3, y + int(ui.CELL * 0.3)), (x + int(ui.CELL * 0.6), y + int(ui.CELL * 0.08)), 1)

        self.draw_cost_label(terrain, x, y)

    def draw_bridge_ties(self, x, y, r, c):
        axis = self.get_river_axis(r, c)
        col = (0, 0, 0)
        surf = pygame.Surface((ui.CELL, ui.CELL), pygame.SRCALPHA)
        if axis == "vertical":
            for i in range(1, 4):
                pygame.draw.line(surf, (*col, 76), (i * ui.CELL / 4, 0), (i * ui.CELL / 4, ui.CELL), 1)
        elif axis == "horizontal":
            for i in range(1, 4):
                pygame.draw.line(surf, (*col, 76), (0, i * ui.CELL / 4), (ui.CELL, i * ui.CELL / 4), 1)
        else:
            sign = 1 if axis == "diag-main" else -1
            for i in (-1, 0, 1):
                off = i * ui.CELL * 0.6
                if sign == 1:
                    p0 = (-ui.CELL + off, -ui.CELL)
                    p1 = (2 * ui.CELL + off, 2 * ui.CELL)
                else:
                    p0 = (2 * ui.CELL + off, -ui.CELL)
                    p1 = (-ui.CELL + off, 2 * ui.CELL)
                pygame.draw.line(surf, (*col, 76), p0, p1, 1)
        self.screen.blit(surf, (x, y))

    def is_riverish(self, t):
        return t in (RIVER, BRIDGE)

    def get_river_axis(self, r, c):
        grid = self.grid
        north = r > 0 and self.is_riverish(grid[r - 1][c])
        south = r < ROWS - 1 and self.is_riverish(grid[r + 1][c])
        west = c > 0 and self.is_riverish(grid[r][c - 1])
        east = c < COLS - 1 and self.is_riverish(grid[r][c + 1])
        nw = r > 0 and c > 0 and self.is_riverish(grid[r - 1][c - 1])
        se = r < ROWS - 1 and c < COLS - 1 and self.is_riverish(grid[r + 1][c + 1])
        ne = r > 0 and c < COLS - 1 and self.is_riverish(grid[r - 1][c + 1])
        sw = r < ROWS - 1 and c > 0 and self.is_riverish(grid[r + 1][c - 1])
        if north or south:
            return "vertical"
        if west or east:
            return "horizontal"
        if nw or se:
            return "diag-main"
        if ne or sw:
            return "diag-anti"
        return "horizontal"

    def draw_cost_label(self, terrain, x, y):
        blocked = terrain == ARTILLERY
        cost = DRONE_TERRAIN_COST.get(terrain)
        if not blocked and cost == 1:
            return
        label = "X" if blocked else str(cost)
        color = COLORS["cost_label_blocked"] if blocked else COLORS["cost_label"]
        txt = self.font_cost.render(label, True, color)
        rect = txt.get_rect()
        rect.bottomright = (x + ui.CELL - 3, y + ui.CELL - 3)
        outline = self.font_cost.render(label, True, (0, 0, 0))
        for ox, oy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            self.screen.blit(outline, (rect.x + ox, rect.y + oy))
        self.screen.blit(txt, rect)

    def draw_tank(self):
        screen = self.screen
        r, c = self.tank
        cx = BOARD_X + c * ui.CELL + ui.CELL // 2
        cy = BOARD_Y + r * ui.CELL + ui.CELL // 2
        dr, dc = self.tank_dir

        body_w, body_h = int(ui.CELL * 0.64), int(ui.CELL * 0.48)
        pygame.draw.rect(screen, COLORS["tank"], (cx - body_w // 2, cy - body_h // 2, body_w, body_h))
        track_h = int(ui.CELL * 0.1)
        track_w = int(ui.CELL * 0.68)
        pygame.draw.rect(screen, COLORS["tank_dark"], (cx - track_w // 2, cy - int(ui.CELL * 0.3), track_w, track_h))
        pygame.draw.rect(screen, COLORS["tank_dark"], (cx - track_w // 2, cy + int(ui.CELL * 0.2), track_w, track_h))
        pygame.draw.circle(screen, COLORS["tank_dark"], (cx, cy), int(ui.CELL * 0.18))
        barrel_len = ui.CELL * 0.36
        pygame.draw.line(screen, COLORS["tank_dark"], (cx, cy), (cx + dc * barrel_len, cy + dr * barrel_len), 4)

    def draw_drone(self):
        self._draw_drone_icon(self.drone, COLORS["drone"], COLORS["drone_dark"], "A")

    def draw_drone_b(self):
        self._draw_drone_icon(self.drone_b.pos, COLORS["drone_b"], COLORS["drone_b_dark"], "B")

    def _draw_drone_icon(self, pos, body, dark, label):
        screen = self.screen
        r, c = pos
        cx = BOARD_X + c * ui.CELL + ui.CELL // 2
        cy = BOARD_Y + r * ui.CELL + ui.CELL // 2
        radius = ui.CELL * 0.32

        for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            arm_x, arm_y = cx + ox * radius, cy + oy * radius
            pygame.draw.line(screen, dark, (cx, cy), (arm_x, arm_y), 2)
            pygame.draw.circle(screen, dark, (arm_x, arm_y), int(ui.CELL * 0.09))
        pygame.draw.circle(screen, body, (cx, cy), int(ui.CELL * 0.14))
        tag = self.font_cost.render(label, True, COLORS["text_cream"])
        screen.blit(tag, (cx - tag.get_width() // 2, cy - int(radius) - 12))

    def _draw_drone_b_layers(self):
        """Cincin pandang, jalur, dan penanda posisi terakhir milik Drone B."""
        b = self.drone_b
        ring = b.state in ("searching", "investigating") and not self.intro_phase
        if ring or b.path:
            layer = self._layer("drone_b")
            if ring:
                pygame.draw.circle(layer, (*COLORS["drone_b"], 90),
                                   (b.pos[1] * ui.CELL + ui.CELL // 2, b.pos[0] * ui.CELL + ui.CELL // 2),
                                   self.vision_radius * ui.CELL, width=2)
            for (r, c) in b.path:
                pygame.draw.rect(layer, (*COLORS["drone_b"], 110), (c * ui.CELL + 10, r * ui.CELL + 10, ui.CELL - 20, ui.CELL - 20))
            self.screen.blit(layer, (BOARD_X, BOARD_Y))
        if b.last_known_pos:
            r, c = b.last_known_pos
            self._draw_dashed_circle(self.screen, (BOARD_X + c * ui.CELL + ui.CELL // 2, BOARD_Y + r * ui.CELL + ui.CELL // 2),
                                     int(ui.CELL * 0.32), COLORS["drone_b"])

    def _draw_command_layers(self):
        """Jangkauan radar komando (saat radio aktif) + sel yang terakhir ditanyakan."""
        if self.command_mode:
            tr, tc = self.tank
            self.screen.set_clip(pygame.Rect(BOARD_X, BOARD_Y, ui.BOARD_W, ui.BOARD_H))   # lingkaran tidak keluar papan
            self._draw_dashed_circle(self.screen, (BOARD_X + tc * ui.CELL + ui.CELL // 2, BOARD_Y + tr * ui.CELL + ui.CELL // 2),
                                     COMMAND_RADAR_RADIUS * ui.CELL, (120, 200, 160))
            self.screen.set_clip(None)
        if self.advisor_cell is not None and (self.command_mode or self.overlay_kind == "advisor"):
            r, c = self.advisor_cell
            good, bad = (150, 220, 120), COLORS["danger"]
            if self.advisor_query == "Visible":      # terlihat drone = merah, tidak terlihat = hijau
                good, bad = bad, good
            color = {"YA": good, "TIDAK": bad}.get(self.advisor_verdict, (240, 170, 80))
            pygame.draw.rect(self.screen, color, (BOARD_X + c * ui.CELL + 1, BOARD_Y + r * ui.CELL + 1, ui.CELL - 2, ui.CELL - 2),
                             width=3, border_radius=3)

    def draw_legend(self):
        screen = self.screen
        note = self.font_legend.render(
            'Angka di pojok tiap tile = biaya tempuh DRONE (biaya 1/tanah tidak ditulis); "X" = terhalang total.',
            True, COLORS["text_cream"],
        )
        screen.blit(note, (BOARD_X, ui.LEGEND_Y))

        col_w = (ui.BOARD_W // 2)
        line_h = 16
        start_y = ui.LEGEND_Y + 20
        for i, (color_key, label) in enumerate(LEGEND_ITEMS):
            col = i // 9
            row = i % 9
            lx = BOARD_X + col * col_w
            ly = start_y + row * line_h
            pygame.draw.rect(screen, COLORS[color_key], (lx, ly + 2, 12, 12), border_radius=3)
            txt = self.font_legend.render(label, True, COLORS["text_dim"])
            screen.blit(txt, (lx + 18, ly))

    def draw_map_debug(self):
        screen = self.screen
        box = pygame.Rect(BOARD_X, ui.LEGEND_Y, ui.BOARD_W, LEGEND_BLOCK_H - 10)
        pygame.draw.rect(screen, (20, 29, 17), box, border_radius=7)
        pygame.draw.rect(screen, COLORS["panel_border"], box, width=1, border_radius=7)
        for i, line in enumerate(format_map_debug_lines(self.map_stats)):
            color = COLORS["accent_hover"] if i == 0 else COLORS["text_cream"]
            text = self.font_small.render(line, True, color)
            screen.blit(text, (BOARD_X + 10, ui.LEGEND_Y + 8 + i * MAP_DEBUG_LINE_H))

    def _render_mdp_layer(self, sol, k):
        """Heatmap V_k(s) + panah pi_k(s) (atau angka V_k) untuk seluruh papan."""
        surf = pygame.Surface((ui.BOARD_W, ui.BOARD_H), pygame.SRCALPHA)
        V = sol.value_array(k)
        policy = sol.policy(k)
        values = [V[i] for i in sol.free_ids]
        low, high = min(values), max(values)
        span = (high - low) or 1.0
        for i in range(sol.n):
            r, c = divmod(i, COLS)
            cell = (c * ui.CELL, r * ui.CELL, ui.CELL, ui.CELL)
            kind = sol.kind[i]
            if kind == "free":
                t = (V[i] - low) / span
                color = tuple(int(MDP_HEAT_LOW[j] + (MDP_HEAT_HIGH[j] - MDP_HEAT_LOW[j]) * t) for j in range(3))
                pygame.draw.rect(surf, (*color, 105), cell)
            elif kind == "hazard":
                pygame.draw.rect(surf, (200, 40, 40, 150), cell)
            else:
                pygame.draw.rect(surf, COLORS["accent_hover"], cell, width=3)
        if self.mdp_view == "angka":
            for i in sol.free_ids:
                r, c = divmod(i, COLS)
                label = self.font_cost.render(f"{V[i]:.1f}", True, COLORS["text_cream"])
                shade = self.font_cost.render(f"{V[i]:.1f}", True, (20, 28, 18))
                pos = (c * ui.CELL + (ui.CELL - label.get_width()) // 2, r * ui.CELL + (ui.CELL - label.get_height()) // 2)
                surf.blit(shade, (pos[0] + 1, pos[1] + 1))
                surf.blit(label, pos)
        else:
            for i in sol.free_ids:
                r, c = divmod(i, COLS)
                dr, dc = MDP_ACTIONS[policy[i]][1]
                draw_arrow(surf, (236, 240, 214), (c * ui.CELL + ui.CELL // 2, r * ui.CELL + ui.CELL // 2), (dc, dr), ui.CELL * 0.30)
        return surf

    def _draw_mdp_layer(self):
        if self.algo != "mdp" or self.mdp_view == "mati" or self.intro_phase:
            return
        sol, _ = self.mdp_solution(self.tank)
        k = self._mdp_k(sol)
        key = (k, self.mdp_view, ui.CELL, ui.BOARD_W, ui.BOARD_H)
        cached = self._mdp_layer
        if cached is None or cached[0] is not sol or cached[1] != key:
            cached = self._mdp_layer = (sol, key, self._render_mdp_layer(sol, k))
        self.screen.blit(cached[2], (BOARD_X, BOARD_Y))

    def draw_mdp_legend(self):
        screen = self.screen
        box = pygame.Rect(BOARD_X, ui.LEGEND_Y, ui.BOARD_W, LEGEND_BLOCK_H - 10)
        pygame.draw.rect(screen, (20, 29, 17), box, border_radius=7)
        pygame.draw.rect(screen, COLORS["panel_border"], box, width=1, border_radius=7)
        sol, cached = self.mdp_solution(self.tank)
        k = self._mdp_k(sol)
        x, y = BOARD_X + 10, ui.LEGEND_Y + 8
        screen.blit(self.font_ui_bold.render("MDP -- kebijakan drone dari Value Iteration (menuju posisi tank)", True,
                                             COLORS["accent_hover"]), (x, y))
        y += 24
        # skala warna V(s)
        for px in range(160):
            t = px / 159
            color = tuple(int(MDP_HEAT_LOW[j] + (MDP_HEAT_HIGH[j] - MDP_HEAT_LOW[j]) * t) for j in range(3))
            pygame.draw.line(screen, color, (x + px, y), (x + px, y + 11))
        screen.blit(self.font_legend.render("V(s) rendah (jauh / berisiko)  ->  tinggi (dekat goal)", True,
                                            COLORS["text_dim"]), (x + 170, y - 1))
        y += 20
        arrow_surf = pygame.Surface((24, 16), pygame.SRCALPHA)
        draw_arrow(arrow_surf, (236, 240, 214), (12, 8), (1, 0), 9)
        screen.blit(arrow_surf, (x, y - 2))
        screen.blit(self.font_legend.render("pi(s): aksi terbaik di sel itu", True, COLORS["text_dim"]), (x + 30, y))
        pygame.draw.rect(screen, COLORS["accent_hover"], (x + 230, y, 12, 12), width=2)
        screen.blit(self.font_legend.render("goal = posisi tank (+10, terminal)", True, COLORS["text_dim"]), (x + 248, y))
        pygame.draw.rect(screen, (200, 40, 40), (x + 462, y, 12, 12))
        screen.blit(self.font_legend.render("artileri (-20, drone jatuh)", True, COLORS["text_dim"]), (x + 480, y))
        y += 24
        info = (f"gamma={sol.gamma:g} | P(Badai|e)={self.belief.p['Badai']:.2f} -> slip harapan {sol.slip * 100:.1f}% "
                f"| iterasi {k}/{sol.iterations} "
                f"| {len(sol.free_ids)} state | hitung {sol.time_ms:.1f} ms")
        screen.blit(self.font_small.render(info, True, COLORS["text_cream"]), (x, y))
        y += 20
        for line in wrap_text("Klik sel di peta: lihat perhitungan Bellman Q(s,a). Mengejar / menyelidiki memakai kebijakan "
                              "(bisa meleset sesuai slip); patroli tetap A*. Panah/angka mengikuti iterasi yang dipilih (< >).",
                              self.font_legend, ui.BOARD_W - 20):
            screen.blit(self.font_legend.render(line, True, COLORS["text_dim"]), (x, y))
            y += 15

    def draw_status(self):
        screen = self.screen
        rect = pygame.Rect(BOARD_X, ui.STATUS_Y, ui.BOARD_W, 34)
        color = COLORS["danger"] if self.status_caught else COLORS["panel_border"]
        pygame.draw.rect(screen, (20, 29, 17), rect, border_radius=7)
        pygame.draw.rect(screen, color, rect, width=1, border_radius=7)
        text_color = COLORS["danger"] if self.status_caught else COLORS["text_dim"]
        lines = wrap_text(self.status_text, self.font_ui, ui.BOARD_W - 20)
        for i, line in enumerate(lines[:2]):
            txt = self.font_ui.render(line, True, text_color)
            screen.blit(txt, (BOARD_X + 10, ui.STATUS_Y + 6 + i * 15))

    def draw_panel(self):
        screen = self.screen
        panel_rect = pygame.Rect(ui.PANEL_X, PANEL_Y, ui.PANEL_W, ui.SCREEN_H - PANEL_Y - 20)
        pygame.draw.rect(screen, COLORS["panel"], panel_rect, border_radius=12)
        pygame.draw.rect(screen, COLORS["panel_border"], panel_rect, width=1, border_radius=12)

        x = self.panel_x
        header = self.font_ui_bold.render("Kontrol Algoritma Drone", True, COLORS["text_dim"])
        screen.blit(header, (x, PANEL_Y + 16))

        # highlight tombol algoritma & heuristik & vision aktif
        self.btn_algo_ucs.primary = self.algo == "ucs"
        self.btn_algo_astar.primary = self.algo == "astar"
        self.btn_algo_mdp.primary = self.algo == "mdp"
        self.btn_algo_ucs.draw(screen, self.font_ui)
        self.btn_algo_astar.draw(screen, self.font_ui)
        self.btn_algo_mdp.draw(screen, self.font_ui)

        if self.algo == "mdp":
            for btn, gm in zip(self.btn_gammas, MDP_GAMMAS):
                btn.primary = gm == self.mdp_gamma
                btn.draw(screen, self.font_small)
        else:
            for btn, key in (
                (self.btn_heur_manhattan, "manhattan"),
                (self.btn_heur_euclidean, "euclidean"),
                (self.btn_heur_chebyshev, "chebyshev"),
            ):
                btn.enabled = self.algo == "astar"
                btn.primary = self.algo == "astar" and self.heuristic == key
                btn.draw(screen, self.font_ui)

        for btn, v in zip(self.btn_visions, self.vision_options):
            btn.primary = v == self.vision_radius
            btn.draw(screen, self.font_ui)

        if self.algo == "mdp":
            sol, _ = self.mdp_solution(self.tank)
            self.btn_weather.label = f"Nyata: {self.true_weather}"
            self.btn_weather.primary = self.true_weather == "Badai"
            self.btn_mdp_view.label = {"panah": "Tampil: Panah", "angka": "Tampil: Angka V", "mati": "Tampil: Mati"}[self.mdp_view]
            self.btn_mdp_view.primary = self.mdp_view != "mati"
            self.btn_iter_label.label = f"Iterasi {self._mdp_k(sol)} / {sol.iterations}"
            self.btn_iter_label.primary = self.mdp_iter is not None
            for btn in self.mdp_controls:
                btn.draw(screen, self.font_small)

        self.btn_auto_chase.label = ("[x] " if self.auto_chase else "[ ] ") + "Drone bergerak otomatis tiap 450ms"
        self.btn_auto_chase.primary = False
        self.btn_auto_chase.draw(screen, self.font_ui)

        state_y = self.btn_auto_chase.rect.bottom + 10
        lbl = self.font_ui.render("Status drone saat ini", True, COLORS["text_cream"])
        screen.blit(lbl, (x, state_y))
        state_box = pygame.Rect(x, state_y + 18, self.panel_w, 36)
        pygame.draw.rect(screen, (20, 29, 17), state_box, border_radius=6)
        pygame.draw.rect(screen, COLORS["panel_border"], state_box, width=1, border_radius=6)
        for i, line in enumerate((f"A: {STATE_SHORT.get(self.drone_state, self.drone_state.upper())}",
                                  f"B: {STATE_SHORT.get(self.drone_b.state, self.drone_b.state.upper())}")):
            t = self.font_small.render(line, True, COLORS["text_cream"])
            screen.blit(t, (x + 8, state_y + 22 + i * 14))

        self.btn_random_map.draw(screen, self.font_ui)
        self.btn_reset_pos.draw(screen, self.font_ui)

        self.btn_map_debug.label = "Debug Peta (CSP): " + ("ON" if self.show_map_debug else "OFF")
        self.btn_map_debug.primary = self.show_map_debug
        self.btn_map_debug.draw(screen, self.font_ui)

        cmd_hdr = self.font_ui_bold.render("Penasihat Tank (KB)", True, COLORS["text_dim"])
        screen.blit(cmd_hdr, (x, self.cmd_hdr_y))
        self.btn_command.label = f"Tanya Komando (klik peta): {'ON' if self.command_mode else 'OFF'}"
        self.btn_command.primary = self.command_mode
        self.btn_command.draw(screen, self.font_small)
        self.btn_q_safe.primary = self.command_query == "Safe"
        self.btn_q_visible.primary = self.command_query == "Visible"
        self.btn_npc.primary = self.overlay_kind == "npc"
        for btn in (self.btn_q_safe, self.btn_q_visible, self.btn_npc):
            btn.draw(screen, self.font_small)

        stats_hdr = self.font_ui_bold.render("Statistik Pencarian Terakhir", True, COLORS["text_dim"])
        screen.blit(stats_hdr, (x, self.stats_panel_y))
        stats_box = pygame.Rect(x, self.stats_panel_y + 18, self.panel_w, 78)
        pygame.draw.rect(screen, (20, 29, 17), stats_box, border_radius=6)
        pygame.draw.rect(screen, COLORS["panel_border"], stats_box, width=1, border_radius=6)
        for i, line in enumerate(self.stats_lines):
            t = self.font_small.render(line, True, COLORS["text_cream"])
            screen.blit(t, (x + 8, self.stats_panel_y + 24 + i * 14))

        exp_hdr = self.font_ui_bold.render("Eksperimen Perbandingan Heuristik", True, COLORS["text_dim"])
        screen.blit(exp_hdr, (x, self.experiment_y - 30))
        self.btn_experiment.draw(screen, self.font_ui)

        table_y = self.btn_experiment.rect.bottom + 10
        if self.experiment_lines:
            headers = ["Kombinasi", "Node", "Biaya", "ms"]
            col_x = [x, x + 150, x + 210, x + 260]
            for i, h in enumerate(headers):
                t = self.font_small.render(h, True, COLORS["text_dim"])
                screen.blit(t, (col_x[i], table_y))
            table_y += 16
            for label, expanded, cost_txt, ms_txt, best in self.experiment_lines:
                color = COLORS["accent_hover"] if best else COLORS["text_cream"]
                vals = [label, str(expanded), cost_txt, ms_txt]
                for i, v in enumerate(vals):
                    t = self.font_small.render(v, True, color)
                    screen.blit(t, (col_x[i], table_y))
                table_y += 15
            table_y += 6
            for line in wrap_text(self.experiment_note, self.font_legend, self.panel_w):
                t = self.font_legend.render(line, True, COLORS["text_dim"])
                screen.blit(t, (x, table_y))
                table_y += 14


# #############################################################################
# MODUL tank_vs_drone_simulasi_ukraina.py
# #############################################################################
MDP_REPORT_FLAG = "--mdp-report"


# =============================================================================
# BAGIAN 18 -- MAIN LOOP
# =============================================================================
def main():
    if TUNE_FLAG in sys.argv[1:]:
        run_tuning_cli(sys.argv[1:])
        return
    if MDP_REPORT_FLAG in sys.argv[1:]:
        run_mdp_report()
        return

    pygame.init()
    pygame.display.set_caption("Tank vs Drone Simulasi Ukraina")

    # RESIZABLE: jendela boleh ditarik / di-maximize. Ukuran layar
    # sebenarnya ikut berubah, bukan sekadar gambar yang diperbesar.
    screen = pygame.display.set_mode((ui.SCREEN_W, ui.SCREEN_H), pygame.RESIZABLE)
    clock = pygame.time.Clock()

    game = Game(screen)

    running = True
    while running:
        now_ms = pygame.time.get_ticks()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE:
                # Jendela ditarik / di-maximize / fullscreen.
                # Kalau ditarik lebih kecil dari minimum, paksa kembali.
                if event.w < MIN_SCREEN_W or event.h < MIN_SCREEN_H:
                    pygame.display.set_mode(
                        (max(MIN_SCREEN_W, event.w), max(MIN_SCREEN_H, event.h)),
                        pygame.RESIZABLE,
                    )
                # Hitung ulang tata letak untuk kedua mode (eksplorasi & battle).
                w, h = pygame.display.get_surface().get_size()
                game.on_resize(w, h)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()  # memicu VIDEORESIZE juga
                else:
                    game.handle_keydown(event.key)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                game.handle_click(event.pos)

            elif event.type == pygame.MOUSEWHEEL:
                game.handle_wheel(pygame.mouse.get_pos(), event.y)

        game.update(now_ms)
        game.draw()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()