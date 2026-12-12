"""Tank vs Drone Simulasi Ukraina -- modul mdp.

BAGIAN 15 -- MDP, VALUE ITERATION, BAYES & MEU
"""
import math
import random
import time
from array import array
from collections import deque

from environment.world import (
    ARTILLERY, COLS, DRONE_TERRAIN_COST, generate_map, is_blocked, pick_random_start_positions,
    ROWS,
)
from reasoning.kb import cell_name, KbTrace


# =============================================================================
# BAGIAN 15 -- MDP, VALUE ITERATION, BAYES & MEU
# =============================================================================
# Pada A*/UCS drone menyusun RENCANA (daftar langkah tetap). Pada mode MDP drone
# memakai KEBIJAKAN pi(s): aturan "di sel ini lakukan aksi itu" yang tetap valid
# walau gerakan meleset (slip), karena dihitung dari model ketidakpastian:
#
#   1. State s            : sel peta. Goal (posisi tank) dan sel artileri = terminal.
#   2. Action             : Atas / Kanan / Kiri / Bawah.
#   3. Transition P(s'|s,a): berhasil (1 - slip), meleset ke dua sisi tegak lurus
#                            masing-masing slip / 2 (angin / jamming). Keluar peta = diam.
#   4. Reward R(s')       : goal +10, artileri -20 (drone jatuh), selain itu
#                            -0.2 x biaya terrain (tanah biasa = -0.2).
#   5. Discount gamma     : 0.8 / 0.9 / 0.95 (default 0.9).
#
# Kenapa langkah -0.2, bukan -2 seperti slide? Diukur dengan --mdp-report (lihat
# README, "Analisis desain reward"): angka slide cocok untuk dunia 4 state, tetapi
# di grid 22x16 dengan jarak ~35 langkah gamma=0.95 membuat berjalan terus
# (-2/(1-gamma) = -40) lebih buruk daripada menabrak artileri (-20) sehingga
# sebagian sel memilih bunuh diri -- jebakan desain reward di slide 23.
#
# Bellman : Q(s,a) = sum_s' P(s'|s,a) [ R(s') + gamma V(s') ]
#           V(s)   = max_a Q(s,a)         (V = 0 pada state terminal)
# Value iteration: V0 = 0, hitung V(k+1) hanya dari V(k), berhenti saat perubahan
# terbesar < MDP_EPS. Padanan slide: slip = f (peluang banjir 0.1 normal / 0.25
# saat peringatan BMKG) -> cuaca "Normal" / "Badai" di game.

MDP_ACTIONS = (("Atas", (-1, 0)), ("Kanan", (0, 1)), ("Kiri", (0, -1)), ("Bawah", (1, 0)))
MDP_GOAL_REWARD = 10.0
MDP_HAZARD_REWARD = -20.0
MDP_STEP_REWARD = -0.2          # per satuan biaya terrain drone
MDP_SLIDE_STEP_REWARD = -2.0    # nilai di slide, hanya untuk analisis --mdp-report
MDP_GAMMAS = (0.8, 0.9, 0.95)
MDP_DEFAULT_GAMMA = 0.9
MDP_WEATHER = {"Normal": 0.10, "Badai": 0.25}    # peluang slip total (analog f pada slide)
WEATHER_PRIOR = {"Normal": 0.7, "Badai": 0.3}     # P(cuaca) sebelum ada bukti
REPORT_ACCURACY = 0.8           # P(laporan cuaca = cuaca sebenarnya)
MDP_EPS = 1e-4
MDP_MAX_ITER = 300
MDP_CACHE_SIZE = 16             # solusi value iteration (goal x cuaca) yang disimpan
BELIEF_LOG_SHOWN = 6            # langkah Bayes terakhir yang ditampilkan di overlay


# ---- 15.1 value iteration untuk satu model transisi ----------------------------
class MDPSolution:
    """Hasil value iteration untuk satu goal pada satu peta, gamma, dan slip.

    Menyimpan seluruh riwayat V_0..V_K supaya tiap iterasi bisa ditampilkan
    (seperti tabel iterasi di slide). Waktu: O(K x S x A); memori: O(K x S)."""

    def __init__(self, grid, goal, gamma, slip, step_reward=MDP_STEP_REWARD):
        t0 = time.perf_counter()
        self.goal, self.gamma, self.slip, self.step_reward = goal, gamma, slip, step_reward
        n = ROWS * COLS
        self.n = n
        self.goal_id = goal[0] * COLS + goal[1]
        self.reward = [0.0] * n
        self.kind = ["free"] * n            # free | goal | hazard
        for r in range(ROWS):
            for c in range(COLS):
                i = r * COLS + c
                terrain = grid[r][c]
                if i == self.goal_id:
                    self.kind[i], self.reward[i] = "goal", MDP_GOAL_REWARD
                elif terrain == ARTILLERY:
                    self.kind[i], self.reward[i] = "hazard", MDP_HAZARD_REWARD
                else:
                    self.reward[i] = step_reward * DRONE_TERRAIN_COST[terrain]
        self.free_ids = [i for i in range(n) if self.kind[i] == "free"]

        # model transisi: outcomes[i][a] = ((p, j), (p, j), (p, j)); j = state pendaratan
        self.outcomes = {}
        for i in self.free_ids:
            r, c = divmod(i, COLS)
            per_action = []
            for _, (dr, dc) in MDP_ACTIONS:
                moves = ((dr, dc, 1 - slip), (dc, dr, slip / 2), (-dc, -dr, slip / 2))
                landing = []
                for mr, mc, p in moves:
                    nr, nc = r + mr, c + mc
                    j = nr * COLS + nc if 0 <= nr < ROWS and 0 <= nc < COLS else i   # keluar peta: diam
                    landing.append((p, j))
                per_action.append(tuple(landing))
            self.outcomes[i] = tuple(per_action)
        # bentuk siap-hitung: (sum p*R(j), p0, j0, p1, j1, p2, j2) per aksi
        fast = {}
        for i, per_action in self.outcomes.items():
            rows = []
            for (p0, j0), (p1, j1), (p2, j2) in per_action:
                base = p0 * self.reward[j0] + p1 * self.reward[j1] + p2 * self.reward[j2]
                rows.append((base, p0, j0, p1, j1, p2, j2))
            fast[i] = tuple(rows)

        # iterasi minimum: gelombang informasi dari goal harus sempat menjangkau sel
        # terjauh (BFS), kalau tidak sel jauh berhenti "mendatar" sebelum kebijakannya jelas.
        depth = self._max_depth()
        gm = gamma
        V = [0.0] * n
        self.history = [array("d", V)]
        k = 0
        while k < MDP_MAX_ITER:
            nxt = V[:]
            delta = 0.0
            for i in self.free_ids:
                best = -math.inf
                for base, p0, j0, p1, j1, p2, j2 in fast[i]:
                    q = base + gm * (p0 * V[j0] + p1 * V[j1] + p2 * V[j2])
                    if q > best:
                        best = q
                nxt[i] = best
                d = abs(best - V[i])
                if d > delta:
                    delta = d
            V = nxt
            k += 1
            self.history.append(array("d", V))
            if delta < MDP_EPS and k >= depth + 2:
                break
        self.iterations = k
        self._policies = {}
        self.time_ms = (time.perf_counter() - t0) * 1000.0

    def _max_depth(self):
        """Jarak BFS terjauh dari goal lewat sel non-artileri (batas bawah iterasi)."""
        seen = {self.goal_id: 0}
        queue = deque((self.goal_id,))
        while queue:
            i = queue.popleft()
            r, c = divmod(i, COLS)
            for _, (dr, dc) in MDP_ACTIONS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    j = nr * COLS + nc
                    if j not in seen and self.kind[j] == "free":
                        seen[j] = seen[i] + 1
                        queue.append(j)
        return max(seen.values())

    # ---- akses nilai / kebijakan ------------------------------------------
    def q_values(self, i, k=None):
        """Q(s, a) untuk keempat aksi, dihitung dari V_k (k=None -> iterasi akhir)."""
        V = self.history[self.iterations if k is None else k]
        out = []
        for per in self.outcomes[i]:
            out.append(sum(p * (self.reward[j] + self.gamma * V[j]) for p, j in per))
        return out

    def policy(self, k=None):
        """pi_k(s): indeks aksi terbaik menurut V_k (-1 untuk state terminal)."""
        k = self.iterations if k is None else k
        if k not in self._policies:
            pol = [-1] * self.n
            for i in self.free_ids:
                q = self.q_values(i, k)
                pol[i] = q.index(max(q))
            self._policies[k] = pol
        return self._policies[k]

    def value(self, i, k=None):
        return self.history[self.iterations if k is None else k][i]

    def rollout(self, pos):
        """Rute yang akan ditempuh bila semua aksi berhasil (tanpa slip), mengikuti pi."""
        pol = self.policy()
        path, seen = [pos], {pos}
        while len(path) <= self.n:
            i = pos[0] * COLS + pos[1]
            a = pol[i]
            if a < 0:
                break
            dr, dc = MDP_ACTIONS[a][1]
            pos = (pos[0] + dr, pos[1] + dc)
            if not (0 <= pos[0] < ROWS and 0 <= pos[1] < COLS) or pos in seen:
                break
            path.append(pos)
            seen.add(pos)
            if self.kind[pos[0] * COLS + pos[1]] != "free":
                break
        return path

    def sample_step(self, pos):
        """Satu langkah NYATA dari pos: aksi pi(s), hasilnya diundi sesuai P(s'|s,a)."""
        i = pos[0] * COLS + pos[1]
        a = self.policy()[i]
        if a < 0:
            return pos
        roll = random.random()
        acc = 0.0
        for p, j in self.outcomes[i][a]:
            acc += p
            if roll < acc:
                return divmod(j, COLS)
        return divmod(self.outcomes[i][a][0][1], COLS)

    # ---- penjelasan Bellman untuk overlay -----------------------------------
    def bellman_trace(self, cell, k=None):
        k = self.iterations if k is None else k
        name = cell_name(cell)
        trace = KbTrace(f"MDP -- Bellman di {name} (iterasi {k}/{self.iterations})")
        i = cell[0] * COLS + cell[1]
        if self.kind[i] != "free":
            what = "goal (posisi tank): reward +10, terminal" if self.kind[i] == "goal" \
                else "artileri anti-udara: reward -20, terminal (drone jatuh)"
            trace.add("hdr", f"{name} adalah state terminal: {what}.")
            trace.add("dim", "V(terminal) = 0; tidak ada aksi yang dipilih di sini.")
            return trace
        q = self.q_values(i, k)
        best = max(q)
        pol = q.index(best)
        trace.add("hdr", "Q(s,a) = sum P(s'|s,a) x [ R(s') + gamma x V(s') ]      V(s) = max_a Q(s,a)")
        trace.add("dim", f"gamma={self.gamma:g}  slip={self.slip * 100:g}%  "
                         f"(berhasil {100 - self.slip * 100:g}%, meleset ke tiap sisi {self.slip * 50:g}%)")
        V = self.history[k]
        for a, (label, _) in enumerate(MDP_ACTIONS):
            style = "good" if a == pol else "normal"
            mark = "   <- pi(s)" if a == pol else ""
            trace.add(style, f"Q({name}, {label}) = {q[a]:+.2f}{mark}")
            for p, j in self.outcomes[i][a]:
                if p <= 0:
                    continue
                tag = {"goal": " goal", "hazard": " ARTILERI"}.get(self.kind[j], "")
                trace.add("dim", f"    {p:.3f} x [ R={self.reward[j]:+.1f} + {self.gamma:g} x V({cell_name(divmod(j, COLS))})"
                                 f"={V[j]:+.2f} ]{tag}")
        trace.add("good", f"V_{k + 1}({name}) = max Q = {best:+.2f}  ->  pi({name}) = {MDP_ACTIONS[pol][0]}")
        return trace


# ---- 15.2 belief cuaca: aturan Bayes ----------------------------------------
class BayesStep:
    __slots__ = ("label", "prior", "likelihood", "evidence", "posterior")

    def __init__(self, label, prior, likelihood, evidence, posterior):
        self.label, self.prior, self.likelihood = label, prior, likelihood
        self.evidence, self.posterior = evidence, posterior


class WeatherBelief:
    """P(cuaca | semua bukti sejauh ini), di-update dengan aturan Bayes:

        P(w | e) = P(e | w) P(w) / P(e),   P(e) = sum_w' P(e | w') P(w')

    Bukti dianggap saling bebas bila cuaca diketahui (naive Bayes), sehingga
    posterior satu langkah menjadi prior langkah berikutnya."""

    def __init__(self, prior=WEATHER_PRIOR):
        self.p = dict(prior)
        self.log = []

    def update(self, label, likelihood):
        evidence = sum(likelihood[w] * self.p[w] for w in self.p)
        if evidence <= 0:
            return
        post = {w: likelihood[w] * self.p[w] / evidence for w in self.p}
        self.log.append(BayesStep(label, dict(self.p), dict(likelihood), evidence, post))
        self.p = post

    def observe_move(self, slipped, slip_prob_by_weather):
        """Percept gerakan: slip_prob_by_weather[w] = P(meleset teramati | w)."""
        lik = {w: (p if slipped else 1 - p) for w, p in slip_prob_by_weather.items()}
        if all(v == lik["Normal"] for v in lik.values()):
            return      # bukti tidak membedakan cuaca
        self.update("gerakan MELESET" if slipped else "gerakan tepat", lik)

    def observe_report(self, reported):
        lik = {w: REPORT_ACCURACY if w == reported else 1 - REPORT_ACCURACY for w in self.p}
        self.update(f"laporan cuaca: {reported}", lik)

    def expected_slip(self):
        return sum(self.p[w] * MDP_WEATHER[w] for w in self.p)

    def key(self):
        return tuple(round(self.p[w], 9) for w in sorted(self.p))

    def add_to_trace(self, trace, shown=BELIEF_LOG_SHOWN):
        trace.add("hdr", "Belief cuaca (Bayes): P(w|e) = P(e|w) P(w) / P(e)")
        if not self.log:
            trace.add("dim", "   belum ada bukti -> belief = prior " + self._fmt(self.p))
        for step in self.log[-shown:]:
            lik = "  ".join(f"P(e|{w})={step.likelihood[w]:.2f}" for w in step.prior)
            trace.add("dim", f"   e = {step.label}:  {lik}  P(e)={step.evidence:.3f}")
            trace.add("normal", f"      {self._fmt(step.prior)}  ->  {self._fmt(step.posterior)}")
        if len(self.log) > shown:
            trace.add("dim", f"   ({len(self.log) - shown} update lebih awal tidak ditampilkan)")
        trace.add("good", f"   belief sekarang {self._fmt(self.p)}; slip harapan {self.expected_slip() * 100:.1f}%")

    @staticmethod
    def _fmt(p):
        return "  ".join(f"P({w})={v:.3f}" for w, v in p.items())


# ---- 15.3 kebijakan MEU di atas belief ----------------------------------------
class BeliefPolicy:
    """Kebijakan MEU: pi(s) = argmax_a EU(a | e),  EU(a | e) = sum_w P(w|e) Q_w(s,a).

    Q_w berasal dari value iteration tiap cuaca (MDPSolution). Ini aproksimasi
    QMDP: belief dipakai untuk memilih aksi sekarang, tetapi nilai masa depan
    dihitung seolah cuaca akan segera diketahui. Antarmukanya sama dengan
    MDPSolution (value/policy/rollout/kind/free_ids) supaya Game & tampilan
    tidak perlu tahu bedanya."""

    def __init__(self, solutions, belief_p, goal_note=""):
        self.solutions = solutions            # {cuaca: MDPSolution}
        self.p = dict(belief_p)
        self.goal_note = goal_note
        any_sol = next(iter(solutions.values()))
        self.goal, self.gamma, self.n = any_sol.goal, any_sol.gamma, any_sol.n
        self.kind, self.free_ids, self.reward = any_sol.kind, any_sol.free_ids, any_sol.reward
        self.outcomes = any_sol.outcomes      # sel pendaratan sama untuk semua cuaca
        self.iterations = max(s.iterations for s in solutions.values())
        self.time_ms = sum(s.time_ms for s in solutions.values())
        self.slip = sum(self.p[w] * s.slip for w, s in solutions.items())
        self._policies = {}
        self._values = {}

    def _k(self, sol, k):
        return sol.iterations if k is None else min(k, sol.iterations)

    def q_by_weather(self, i, k=None):
        return {w: s.q_values(i, self._k(s, k)) for w, s in self.solutions.items()}

    def q_values(self, i, k=None):
        """EU(a | e) untuk keempat aksi."""
        qs = self.q_by_weather(i, k)
        return [sum(self.p[w] * qs[w][a] for w in qs) for a in range(len(MDP_ACTIONS))]

    def value_array(self, k=None):
        """V(s) harapan = sum_w P(w|e) V_w(s)."""
        key = self.iterations if k is None else k
        if key not in self._values:
            out = [0.0] * self.n
            for w, s in self.solutions.items():
                V = s.history[self._k(s, k)]
                for i in range(self.n):
                    out[i] += self.p[w] * V[i]
            self._values[key] = out
        return self._values[key]

    def value(self, i, k=None):
        return self.value_array(k)[i]

    def policy(self, k=None):
        key = self.iterations if k is None else k
        if key not in self._policies:
            pol = [-1] * self.n
            for i in self.free_ids:
                q = self.q_values(i, k)
                pol[i] = q.index(max(q))
            self._policies[key] = pol
        return self._policies[key]

    def rollout(self, pos):
        """Rute bila semua aksi berhasil (tanpa slip), mengikuti pi_MEU."""
        pol = self.policy()
        path, seen = [pos], {pos}
        while len(path) <= self.n:
            a = pol[pos[0] * COLS + pos[1]]
            if a < 0:
                break
            dr, dc = MDP_ACTIONS[a][1]
            pos = (pos[0] + dr, pos[1] + dc)
            if not (0 <= pos[0] < ROWS and 0 <= pos[1] < COLS) or pos in seen:
                break
            path.append(pos)
            seen.add(pos)
            if self.kind[pos[0] * COLS + pos[1]] != "free":
                break
        return path

    def sample_step(self, pos, true_weather, rng=random):
        """Satu langkah NYATA: aksi pi_MEU(s), hasilnya diundi dari P(s'|s,a, cuaca sebenarnya).

        Returns: (sel baru, meleset?, {cuaca: P(meleset teramati | cuaca)})"""
        i = pos[0] * COLS + pos[1]
        a = self.policy()[i]
        if a < 0:
            return pos, False, None
        real = self.solutions[true_weather].outcomes[i][a]
        intended = real[0][1]
        roll, acc, landing = rng.random(), 0.0, intended
        for p, j in real:
            acc += p
            if roll < acc:
                landing = j
                break
        slip_obs = {w: sum(p for p, j in s.outcomes[i][a] if j != intended) for w, s in self.solutions.items()}
        return divmod(landing, COLS), landing != intended, slip_obs

    # ---- penjelasan MEU + Bellman untuk overlay -----------------------------
    def bellman_trace(self, cell, k=None, belief=None):
        name = cell_name(cell)
        shown_k = self.iterations if k is None else k
        trace = KbTrace(f"MDP + MEU -- keputusan di {name} (iterasi {shown_k}/{self.iterations})")
        if belief is not None:
            belief.add_to_trace(trace)
        if self.goal_note:
            trace.add("dim", f"Goal: {self.goal_note}")
        i = cell[0] * COLS + cell[1]
        if self.kind[i] != "free":
            what = "goal (posisi tank): reward +10, terminal" if self.kind[i] == "goal" \
                else "artileri anti-udara: reward -20, terminal (drone jatuh)"
            trace.add("hdr", f"{name} adalah state terminal: {what}.")
            trace.add("dim", "V(terminal) = 0; tidak ada aksi yang dipilih di sini.")
            return trace
        qs = self.q_by_weather(i, k)
        eu = self.q_values(i, k)
        best = eu.index(max(eu))
        weathers = list(self.solutions)
        trace.add("hdr", "MEU: EU(a|e) = " + " + ".join(f"P({w}|e) x Q_{w}(s,a)" for w in weathers))
        for a, (label, _) in enumerate(MDP_ACTIONS):
            parts = " + ".join(f"{self.p[w]:.3f} x {qs[w][a]:+.2f}" for w in weathers)
            mark = "   <- MEU" if a == best else ""
            trace.add("good" if a == best else "normal", f"EU({label}) = {parts} = {eu[a]:+.2f}{mark}")
        for w in weathers:
            alone = qs[w].index(max(qs[w]))
            trace.add("dim", f"   bila pasti {w}: aksi terbaik {MDP_ACTIONS[alone][0]}")
        for w, sol in self.solutions.items():
            kk = self._k(sol, k)
            V = sol.history[kk]
            trace.add("hdr", f"Bellman model {w} (slip {sol.slip * 100:g}%, gamma {sol.gamma:g}, iterasi {kk}): "
                             "Q(s,a) = sum P(s'|s,a) x [R(s') + gamma V(s')]")
            for a, (label, _) in enumerate(MDP_ACTIONS):
                terms = []
                for p, j in sol.outcomes[i][a]:
                    if p > 0:
                        tag = {"goal": "*", "hazard": "!"}.get(sol.kind[j], "")
                        terms.append(f"{p:.3f}x[{sol.reward[j]:+.1f}+{sol.gamma:g}x{V[j]:+.2f}]{tag}")
                trace.add("dim", f"   Q_{w}({label}) = {' + '.join(terms)} = {qs[w][a]:+.2f}")
        trace.add("dim", "   (* = goal, ! = artileri)")
        trace.add("good", f"pi_MEU({name}) = {MDP_ACTIONS[best][0]}   V(s) harapan = {self.value(i, k):+.2f}")
        return trace


class MDPCache:
    """Cache LRU solusi value iteration. Kunci = (goal, gamma, slip, versi peta).

    Profil (--mdp-report): satu solve 10-16 ms; goal = posisi tank, jadi tiap
    tank pindah ke sel BARU butuh solve baru per cuaca (tak terhindarkan karena
    reward goal ikut pindah). Cache tetap berguna untuk Drone A & B yang
    mengejar goal sama, gambar per frame, dan tank yang bolak-balik."""

    def __init__(self, size=MDP_CACHE_SIZE):
        self.size = size
        self.store = {}
        self.hits = self.misses = 0

    def get(self, grid, map_version, goal, gamma, slip, step_reward=MDP_STEP_REWARD):
        key = (goal, gamma, slip, step_reward, map_version)
        sol = self.store.pop(key, None)
        if sol is None:
            self.misses += 1
            sol = MDPSolution(grid, goal, gamma, slip, step_reward)
        else:
            self.hits += 1
        self.store[key] = sol          # pop + insert = tandai paling baru dipakai
        while len(self.store) > self.size:
            self.store.pop(next(iter(self.store)))
        return sol

    def clear(self):
        self.store.clear()


# ---- 15.4 laporan analisis (CLI --mdp-report) ---------------------------------
def rollout_outcome(sol, start):
    """'goal' | 'hazard' | 'stuck' untuk rollout deterministik pi dari start."""
    path = sol.rollout(start)
    end = path[-1]
    kind = sol.kind[end[0] * COLS + end[1]]
    return kind if kind in ("goal", "hazard") else "stuck"


def reward_analysis(seeds=range(5)):
    """Bandingkan langkah -2 (slide) vs -0.2 untuk tiap gamma & cuaca."""
    rows = []
    for step in (MDP_SLIDE_STEP_REWARD, MDP_STEP_REWARD):
        for gamma in MDP_GAMMAS:
            for weather, slip in MDP_WEATHER.items():
                counts = {"goal": 0, "hazard": 0, "stuck": 0}
                iters = ms = 0.0
                for seed in seeds:
                    random.seed(seed)
                    drone, tank = pick_random_start_positions()
                    grid, _ = generate_map(drone, tank)
                    sol = MDPSolution(grid, tank, gamma, slip, step)
                    iters += sol.iterations
                    ms += sol.time_ms
                    for i in sol.free_ids:
                        counts[rollout_outcome(sol, divmod(i, COLS))] += 1
                total = sum(counts.values())
                rows.append((step, gamma, weather, counts["goal"] / total, counts["hazard"] / total,
                             counts["hazard"] // len(seeds), total // len(seeds),
                             iters / len(seeds), ms / len(seeds)))
    return rows


def cache_profile(turns=200, seed=11):
    """Simulasi tank berjalan acak, Drone A & B mengejar memakai MEU (2 cuaca)."""
    random.seed(seed)
    drone, tank = pick_random_start_positions()
    grid, _ = generate_map(drone, tank)
    cache = MDPCache()
    new_cells, visited = 0, {tank}
    t0 = time.perf_counter()
    for _ in range(turns):
        moves = [(tank[0] + dr, tank[1] + dc) for _, (dr, dc) in MDP_ACTIONS]
        moves = [m for m in moves if 0 <= m[0] < ROWS and 0 <= m[1] < COLS and not is_blocked(grid[m[0]][m[1]])]
        if moves:
            tank = random.choice(moves)
        new_cells += tank not in visited
        visited.add(tank)
        for _ in range(2 + 3):          # Drone A + Drone B, lalu 3 panggilan gambar per frame
            for w, slip in MDP_WEATHER.items():
                cache.get(grid, 0, tank, MDP_DEFAULT_GAMMA, slip)
    total = (time.perf_counter() - t0) * 1000
    return {"turns": turns, "new_cells": new_cells, "hits": cache.hits, "misses": cache.misses,
            "total_ms": total, "per_turn_ms": total / turns}


def run_mdp_report():
    print("Analisis desain reward (5 peta acak, rollout deterministik pi dari tiap sel bebas)")
    print(f"{'langkah':>8} {'gamma':>5} {'cuaca':>7} {'ke goal':>8} {'bunuh diri':>10} {'sel/peta':>9} "
          f"{'iterasi':>7} {'ms':>6}")
    for step, gamma, weather, goal, hazard, n_hz, n, iters, ms in reward_analysis():
        print(f"{step:>8g} {gamma:>5g} {weather:>7} {goal * 100:>7.1f}% {hazard * 100:>9.1f}% "
              f"{n_hz:>4d}/{n:<4d} {iters:>7.0f} {ms:>6.1f}")
    prof = cache_profile()
    print("\nProfil cache (tank jalan acak 200 giliran, 2 drone mengejar, 2 cuaca, 3 gambar/frame):")
    print(f"  sel baru dikunjungi tank: {prof['new_cells']}  |  cache hit {prof['hits']}, miss {prof['misses']}"
          f"  |  total {prof['total_ms']:.0f} ms = {prof['per_turn_ms']:.1f} ms/giliran")


