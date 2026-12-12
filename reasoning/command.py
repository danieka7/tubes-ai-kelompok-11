"""Tank vs Drone Simulasi Ukraina -- modul command.

BAGIAN 14 -- PUSAT KOMANDO MUSUH: KB 3 + PLANNER LOGISTIK
"""
import math
from pathlib import Path

from environment.world import ARTILLERY, CAMP, COLS, generate_map, pick_random_start_positions, ROWS
from combat.battle import (
    LOADOUT_BOM, LOADOUT_KAMIKAZE, LOADOUT_MISIL, MAX_ACTIVE_DRONES, MAX_REINFORCEMENTS,
)
from reasoning.kb import build_kb, KB_VERDICT_STYLE, KbTrace
from reasoning.planner import (
    applicable, apply, atom, ground, _is_param, missing_preconditions, plan_forward,
    plan_regression, PlanningGraph, Schema,
)


# =============================================================================
# BAGIAN 14 -- PUSAT KOMANDO MUSUH: KB 3 + PLANNER LOGISTIK
# =============================================================================
# Percept (angka -> simbol proposisi) dihitung di CommandCenter.sense(); KB
# memutuskan APAKAH bantuan dikirim dan PERAN apa yang dibutuhkan; planner
# memutuskan UNIT mana, RUTE-nya lewat sektor peta, dan urutan langkahnya.
COMMAND_GRACE_EXTRA = 3         # ronde tambahan di atas params.reinforce_after sebelum komando boleh memanggil bantuan
# Nilai grace & langkah/ronde dicek dengan simulasi (150 battle per kebijakan, peta acak):
# casual menang 0.47, skilled 0.73, bantuan tiba di 50% / 58% battle -- tetap di pita
# nyaman balance.py (casual 0.35-0.55, skilled 0.65-0.85, bantuan 0.25-0.60).
COMMAND_STEPS_PER_ROUND = 3     # langkah rencana yang dieksekusi tiap akhir ronde (bantuan butuh waktu tiba)
REINFORCE_COOLDOWN = 5          # "Reinforced" bernilai true sekian ronde setelah bantuan tiba
FORCE_WEAK_RATIO = 0.35         # HP drone hidup <= 35% dari total HP semua drone yang pernah muncul
TANK_HEALTHY_RATIO = 0.5
TANK_DAMAGED_RATIO = 0.4
COMMAND_STOCK = {LOADOUT_BOM: 2, LOADOUT_MISIL: 3, LOADOUT_KAMIKAZE: 2}
SECTOR_ROWS, SECTOR_COLS = 4, 4
MAX_BASES = 3
UCS_COMPARE_LIMIT = 3000        # batas ekspansi pembanding UCS (tanpa heuristik)

COMMAND_KB = build_kb("COMMAND")
COMMAND_ROLES = (("NeedFinisher", "finisher"), ("NeedDurable", "durable"), ("NeedPressure", "pressure"))
ROLES = ("finisher", "durable", "pressure")
LOADOUTS = (LOADOUT_BOM, LOADOUT_MISIL, LOADOUT_KAMIKAZE)

# biaya tiap loadout untuk memenuhi suatu peran (loadout "natural" = biaya 1)
ROLE_COST = {
    "finisher": {LOADOUT_KAMIKAZE: 1, LOADOUT_MISIL: 3, LOADOUT_BOM: 4},
    "durable": {LOADOUT_BOM: 1, LOADOUT_MISIL: 2, LOADOUT_KAMIKAZE: 5},
    "pressure": {LOADOUT_MISIL: 1, LOADOUT_BOM: 3, LOADOUT_KAMIKAZE: 5},
}
GUIDED = {(LOADOUT_KAMIKAZE, "finisher")}   # kombinasi yang butuh penunjukan target dulu

# predikat yang diubah dunia (persepsi), bukan oleh aksi -> tidak boleh dianggap statik
PERCEPT_PREDICATES = ("spotter-alive", "slot-free", "window")


def _engage_cost(b):
    return ROLE_COST[b["?r"]][b["?l"]]


DEFAULT_LOGISTICS_SCHEMAS = (
    Schema("arm", (("?u", "unit"), ("?b", "sector")),
           pre=(("idle", "?u"), ("at", "?u", "?b"), ("base", "?b")),
           add=(("armed", "?u"),), dele=(("idle", "?u"),), cost=1,
           doc="persenjatai unit di pangkalan"),
    Schema("fly", (("?u", "unit"), ("?a", "sector"), ("?b", "sector")),
           pre=(("armed", "?u"), ("at", "?u", "?a"), ("adj", "?a", "?b"), ("open", "?b")),
           add=(("at", "?u", "?b"),), dele=(("at", "?u", "?a"),), cost=1,
           doc="terbang ke sektor tetangga yang bebas artileri"),
    Schema("jam", (("?s", "sector"),),
           pre=(("ew-ready",), ("aa", "?s")),
           add=(("suppressed", "?s"),), dele=(("ew-ready",),), cost=2,
           doc="jammer EW (sekali pakai) melumpuhkan artileri di satu sektor"),
    Schema("fly-jammed", (("?u", "unit"), ("?a", "sector"), ("?b", "sector")),
           pre=(("armed", "?u"), ("at", "?u", "?a"), ("adj", "?a", "?b"), ("aa", "?b"), ("suppressed", "?b")),
           add=(("at", "?u", "?b"),), dele=(("at", "?u", "?a"),), cost=1,
           doc="terbang masuk sektor artileri yang sudah di-jam"),
    Schema("designate", (("?s", "sector"),),
           pre=(("spotter-alive",), ("battle", "?s")),
           add=(("target-lock", "?s"),), cost=1,
           doc="drone yang masih bertempur menandai target untuk bantuan berpemandu"),
    Schema("engage", (("?u", "unit"), ("?l", "loadout"), ("?s", "sector"), ("?r", "role")),
           pre=(("armed", "?u"), ("at", "?u", "?s"), ("battle", "?s"), ("loadout", "?u", "?l"),
                ("direct", "?l", "?r"), ("window", "?r"), ("slot-free",)),
           add=(("on-station", "?r"), ("deployed", "?u")), dele=(("armed", "?u"), ("at", "?u", "?s")),
           cost=_engage_cost, doc="unit bergabung ke pertempuran memenuhi peran ?r"),
    Schema("engage-guided", (("?u", "unit"), ("?l", "loadout"), ("?s", "sector"), ("?r", "role")),
           pre=(("armed", "?u"), ("at", "?u", "?s"), ("battle", "?s"), ("loadout", "?u", "?l"),
                ("guided", "?l", "?r"), ("target-lock", "?s"), ("window", "?r"), ("slot-free",)),
           add=(("on-station", "?r"), ("deployed", "?u")), dele=(("armed", "?u"), ("at", "?u", "?s")),
           cost=_engage_cost, doc="seperti engage, tetapi butuh target-lock (kamikaze sebagai finisher)"),
)


# ---- 14.1 pemuat skema aksi (drone_domain.txt + fallback di kode) -----------
PLAN_FILE = Path(__file__).resolve().parent.parent / "data" / "drone_domain.txt"
PLAN_COMMENT_PREFIX = "#"
PLAN_OBJECT_TYPES = ("unit", "sector", "loadout", "role")    # kunci LogisticsWorld.objects
PLAN_SECTION_KEYS = ("pre", "add", "del", "cost", "doc")
# Biaya yang bergantung pada binding tidak bisa ditulis sebagai angka, jadi diacu lewat nama.
PLAN_COST_FUNCTIONS = {"engage-cost": _engage_cost}


class PlanDomainError(ValueError):
    """Teks drone_domain.txt tidak sesuai format."""


def _parse_param(token):
    """'?u:unit' -> ('?u', 'unit'). Raises PlanDomainError bila bentuk/tipe salah."""
    name, separator, type_name = token.partition(":")
    if not name.startswith("?") or not separator or type_name not in PLAN_OBJECT_TYPES:
        raise PlanDomainError(f"parameter '{token}' harus berbentuk ?nama:tipe dengan tipe {PLAN_OBJECT_TYPES}")
    return name, type_name


def _parse_literals(body):
    """'at ?u ?a ; open ?b' -> (('at', '?u', '?a'), ('open', '?b')). Waktu O(panjang body)."""
    return tuple(tuple(part.split()) for part in body.split(";") if part.strip())


def _parse_cost(body):
    """Angka tak-negatif atau nama di PLAN_COST_FUNCTIONS. Raises PlanDomainError bila selain itu."""
    text = body.strip()
    if text in PLAN_COST_FUNCTIONS:
        return PLAN_COST_FUNCTIONS[text]
    try:
        value = float(text)
    except ValueError:
        raise PlanDomainError(f"biaya '{text}' bukan angka atau nama fungsi {tuple(PLAN_COST_FUNCTIONS)}") from None
    if not math.isfinite(value) or value < 0:
        raise PlanDomainError(f"biaya '{text}' harus angka hingga >= 0")
    return int(value) if value.is_integer() else value


def _new_action_block(line):
    """Baris 'action <nama> ?p:tipe ...' -> blok kosong yang diisi baris berikutnya."""
    parts = line.split()[1:]
    if not parts:
        raise PlanDomainError("baris 'action' tanpa nama")
    return {"name": parts[0], "params": tuple(_parse_param(t) for t in parts[1:]),
            "pre": (), "add": (), "del": (), "cost": 1, "doc": ""}


def _read_domain_line(blocks, line):
    """Terapkan satu baris (tanpa komentar) ke daftar blok. Raises PlanDomainError."""
    if line.startswith("action "):
        blocks.append(_new_action_block(line))
        return
    key, separator, body = line.partition(":")
    key = key.strip()
    if not blocks or not separator or key not in PLAN_SECTION_KEYS:
        raise PlanDomainError(f"baris tidak dikenali: {line}")
    if key == "cost":
        blocks[-1][key] = _parse_cost(body)
    elif key == "doc":
        blocks[-1][key] = body.strip()
    else:
        blocks[-1][key] = _parse_literals(body)


def _check_schema(schema):
    """Efek add tidak boleh kosong dan semua variabel harus dideklarasikan di parameter."""
    if not schema.add:
        raise PlanDomainError(f"aksi {schema.name}: efek add kosong")
    declared = {name for name, _ in schema.params}
    for literal in schema.pre + schema.add + schema.dele:
        undeclared = [t for t in literal[1:] if _is_param(t) and t not in declared]
        if undeclared:
            raise PlanDomainError(f"aksi {schema.name}: variabel {undeclared[0]} tidak ada di parameter")


def parse_domain_text(text):
    """Teks drone_domain.txt -> tuple Schema. Waktu O(n) untuk n karakter, memori O(n).

    Raises: PlanDomainError (dengan nomor baris) bila format salah, tidak ada aksi,
    atau nama aksi ganda."""
    blocks = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split(PLAN_COMMENT_PREFIX, 1)[0].strip()
        if not line:
            continue
        try:
            _read_domain_line(blocks, line)
        except PlanDomainError as err:
            raise PlanDomainError(f"baris {number}: {err}") from err
    if not blocks:
        raise PlanDomainError("tidak ada skema aksi")
    schemas = tuple(Schema(b["name"], b["params"], b["pre"], b["add"], b["del"], b["cost"], b["doc"])
                    for b in blocks)
    if len({s.name for s in schemas}) != len(schemas):
        raise PlanDomainError("nama aksi ganda")
    for schema in schemas:
        _check_schema(schema)
    return schemas


def load_logistics_schemas(path=PLAN_FILE):
    """Return (skema, keterangan_sumber). Bila berkas hilang / rusak, skema bawaan kode
    dipakai dan keterangan sumbernya menjelaskan alasannya."""
    name = Path(path).name
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return DEFAULT_LOGISTICS_SCHEMAS, f"bawaan kode ({name} tidak ditemukan)"
    except (OSError, UnicodeDecodeError) as err:
        return DEFAULT_LOGISTICS_SCHEMAS, f"bawaan kode ({name} tidak dapat dibaca: {err})"
    try:
        return parse_domain_text(text), name
    except PlanDomainError as err:
        return DEFAULT_LOGISTICS_SCHEMAS, f"bawaan kode ({name} {err})"


LOGISTICS_SCHEMAS, LOGISTICS_SOURCE = load_logistics_schemas()


def sector_of(cell):
    r, c = cell
    return f"S{r * SECTOR_ROWS // ROWS}{c * SECTOR_COLS // COLS}"


def _sector_rc(name):
    return int(name[1]), int(name[2])


class LogisticsWorld:
    """Objek, fakta statik, dan fakta fluent awal domain logistik untuk satu peta."""

    def __init__(self, grid, tank_pos, stock=COMMAND_STOCK):
        self.sectors = [f"S{r}{c}" for r in range(SECTOR_ROWS) for c in range(SECTOR_COLS)]
        aa, camps = set(), {}
        for r in range(ROWS):
            for c in range(COLS):
                if grid[r][c] == ARTILLERY:
                    aa.add(sector_of((r, c)))
                elif grid[r][c] == CAMP:
                    s = sector_of((r, c))
                    camps[s] = camps.get(s, 0) + 1
        self.aa = aa
        self.battle = sector_of(tank_pos)
        br, bc = _sector_rc(self.battle)

        def dist(s):
            r, c = _sector_rc(s)
            return abs(r - br) + abs(c - bc)

        bases = sorted((s for s in camps if s != self.battle), key=lambda s: (-dist(s), s))[:MAX_BASES]
        if not bases:       # peta tanpa kamp: pangkalan = sektor terjauh dari tank
            bases = [max(self.sectors, key=lambda s: (dist(s), s))]
        self.bases = bases
        self.units = []
        self.unit_loadout = {}
        for key in LOADOUTS:
            for i in range(stock.get(key, 0)):
                name = f"{key.upper()}{i + 1}"
                self.units.append(name)
                self.unit_loadout[name] = key
        self.unit_base = {u: bases[i % len(bases)] for i, u in enumerate(self.units)}

        self.objects = {"unit": self.units, "sector": self.sectors, "loadout": list(LOADOUTS), "role": list(ROLES)}
        static = set()
        for s in self.sectors:
            r, c = _sector_rc(s)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= r + dr < SECTOR_ROWS and 0 <= c + dc < SECTOR_COLS:
                    static.add(atom("adj", s, f"S{r + dr}{c + dc}"))
            static.add(atom("aa", s) if s in aa else atom("open", s))
        static |= {atom("base", b) for b in bases}
        static.add(atom("battle", self.battle))
        static |= {atom("loadout", u, l) for u, l in self.unit_loadout.items()}
        for l in LOADOUTS:
            for r in ROLES:
                static.add(atom("guided" if (l, r) in GUIDED else "direct", l, r))
        self.static = frozenset(static)
        fluent = {atom("ew-ready")}
        for u in self.units:
            fluent |= {atom("idle", u), atom("at", u, self.unit_base[u])}
        self.initial_fluents = frozenset(fluent)
        self.actions, self.grounding = ground(LOGISTICS_SCHEMAS, self.objects, self.static | fluent,
                                              dynamic=PERCEPT_PREDICATES)
        self.static_preds = self.grounding.static_predicates

    def sector_map_lines(self, facts):
        """Peta sektor ASCII: B=pangkalan, X=artileri (j=sudah di-jam), T=tank, angka=unit di sektor."""
        at = {}
        for f in facts:
            if f.startswith("at("):
                u, s = f[3:-1].split(",")
                at[s] = at.get(s, 0) + 1
        rows = []
        for r in range(SECTOR_ROWS):
            cells = []
            for c in range(SECTOR_COLS):
                s = f"S{r}{c}"
                tag = ("T" if s == self.battle else "") + ("B" if s in self.bases else "")
                if s in self.aa:
                    tag += "j" if atom("suppressed", s) in facts else "X"
                if at.get(s):
                    tag += str(at[s])
                cells.append(f"{s}[{tag:<4}]")
            rows.append("   " + " ".join(cells))
        return rows


class CommandCenter:
    """Pusat komando musuh: memutuskan bantuan drone lewat KB + planner logistik.
    Menggantikan peluang acak `reinforce_chance_pct` di mode game."""

    def __init__(self, grid=None, tank_pos=None):
        if grid is None:        # dipakai tanpa peta (mis. simulasi): buat peta acak
            drone, tank_pos = pick_random_start_positions()
            grid, _ = generate_map(drone, tank_pos)
        self.world = LogisticsWorld(grid, tank_pos)
        self.facts = set(self.world.initial_fluents)    # fluent persisten (posisi unit, jammer)
        self.plan = []          # sisa StripsAction yang belum dieksekusi
        self.goal = None
        self.role = None
        self.plan_trace = None  # KbTrace saat rencana dibuat
        self.exec_log = []      # [(gaya, teks)] eksekusi langkah demi langkah
        self.last_reinforce_round = -10 ** 6
        self.last_trace = None

    # ---- persepsi ---------------------------------------------------------
    @property
    def stock(self):
        """Sisa unit per loadout (belum dikerahkan)."""
        left = {key: 0 for key in LOADOUTS}
        for u in self.world.units:
            if atom("deployed", u) not in self.facts:
                left[self.world.unit_loadout[u]] += 1
        return left

    def sense(self, enc):
        """Abstraksi angka -> simbol proposisi (lapisan persepsi)."""
        alive = enc.alive_drones()
        pool = sum(d.loadout.max_hp for d in enc.drones)
        weak = bool(pool) and sum(d.hp for d in alive) <= FORCE_WEAK_RATIO * pool
        return {
            "GraceOver": enc.round_no > enc.params.reinforce_after + COMMAND_GRACE_EXTRA,
            "SlotFree": len(alive) < MAX_ACTIVE_DRONES,
            "QuotaLeft": enc.reinforcement_count < MAX_REINFORCEMENTS and sum(self.stock.values()) > 0,
            "Reinforced": enc.round_no - self.last_reinforce_round <= REINFORCE_COOLDOWN,
            "EnRoute": bool(self.plan),
            "ForceWeak": weak,
            "DroneLost": any(not d.is_alive() for d in enc.drones),
            "MisilAlive": any(d.loadout.key == LOADOUT_MISIL for d in alive),
            "TankHealthy": enc.tank_hp >= TANK_HEALTHY_RATIO * enc.tank_max_hp,
            "TankDamaged": enc.tank_hp <= TANK_DAMAGED_RATIO * enc.tank_max_hp,
        }

    def percept_facts(self, enc, percepts):
        """Fakta persepsi untuk planner (berubah karena dunia, bukan karena aksi)."""
        facts = {atom("window", "durable"), atom("window", "pressure")}
        if percepts["TankDamaged"]:
            facts.add(atom("window", "finisher"))
        if enc.alive_drones():
            facts.add(atom("spotter-alive"))
        if percepts["SlotFree"]:
            facts.add(atom("slot-free"))
        return facts

    def _state(self, enc, percepts):
        return frozenset(self.facts) | self.percept_facts(enc, percepts)

    # ---- keputusan --------------------------------------------------------
    def decide(self, enc):
        """Dipanggil di akhir tiap ronde. Return (loadout_key | None, baris_log)."""
        percepts = self.sense(enc)
        if self.plan:
            return self._execute(enc, percepts)

        kb = COMMAND_KB.copy()
        facts = []
        for name, value in percepts.items():
            facts.append(name if value else f"~{name}")
            kb.tell(facts[-1], label="fakta")
        trace = KbTrace(f"KOMANDO -- evaluasi bantuan, giliran {enc.round_no}")
        answer = kb.ask("CallReinforcement")
        trace.add(KB_VERDICT_STYLE[answer.verdict] if answer.verdict != "TIDAK" else "warn",
                  f"ASK(CallReinforcement) = {answer.verdict}"
                  + ("  -> kirim bantuan" if answer.verdict == "YA" else "  -> tidak ada bantuan ronde ini"))
        trace.add_inference(kb, facts, "CallReinforcement", answer)
        self.last_trace = trace
        if answer.verdict != "YA":
            return None, []

        role = "pressure"
        for symbol, name in COMMAND_ROLES:
            role_answer = kb.ask(symbol)
            if role_answer.verdict == "YA":
                role = name
                trace.add("good", f"ASK({symbol}) = YA  -> peran bantuan: {role}")
                trace.add_inference(kb, facts, symbol, role_answer, show_rules=False)
                break

        state = self._state(enc, percepts)
        goal = frozenset({atom("on-station", role)})
        result = self._plan_with_report(state, goal, trace)
        if not result.found:
            trace.add("bad", "Tidak ada rencana -- bantuan dibatalkan.")
            return None, ["Komando: tidak ada unit/rute untuk memenuhi peran bantuan."]
        self.plan, self.goal, self.role = list(result.plan), goal, role
        self.plan_trace = trace
        self.exec_log = [("hdr", f"Eksekusi ({COMMAND_STEPS_PER_ROUND} langkah/ronde, applicable dicek tiap langkah):")]
        key, lines = self._execute(enc, percepts)
        return key, [f"Komando: peran {role}, rencana {len(result.plan)} langkah"] + lines

    def _plan_with_report(self, state, goal, trace):
        """Jalankan planning graph, A*, UCS, dan regresi; tulis semuanya ke trace."""
        w = self.world
        trace.add("hdr", f"Planner -- domain logistik drone ({len(LOGISTICS_SCHEMAS)} skema berparameter, * = statik):")
        trace.add("dim", f"   Sumber skema: {LOGISTICS_SOURCE}")
        for schema in LOGISTICS_SCHEMAS:
            trace.add("dim", "   " + schema.describe(w.static_preds))
        g = w.grounding
        trace.add("hdr", f"Grounding: {g.naive} kombinasi parameter -> {g.grounded} aksi ground "
                         f"(fakta statik: {', '.join(g.static_predicates)})")
        trace.add("dim", "   " + "  |  ".join(f"{n}: {a}->{b}" for n, (a, b) in g.per_schema.items()))
        trace.add("hdr", "Peta sektor (T=tank, B=pangkalan, X=artileri, j=di-jam, angka=unit):")
        for line in w.sector_map_lines(state):
            trace.add("normal", line)
        fluent = sorted(f for f in state if not f.startswith(("idle(", "at(")))
        trace.add("dim", f"Init: {len(state)} fakta fluent; unit siap: {sum(f.startswith('idle(') for f in state)}; "
                         f"lain: {', '.join(fluent)}")
        trace.add("dim", f"Goal: {{{', '.join(sorted(goal))}}}")

        graph = PlanningGraph(state, goal, w.actions)
        trace.add("hdr", "Planning graph (mutex: inconsistent effects / interference / competing needs / support):")
        for i, n_f, n_fm, n_a, n_am in graph.summary_rows():
            trace.add("dim", f"   S{i}: {n_f} fakta, {n_fm} pasang mutex   A{i}: {n_a} aksi, {n_am} pasang mutex")
        if graph.goal_level is None:
            trace.add("bad", "   goal tidak pernah muncul tanpa mutex -> mustahil dicapai")
        else:
            trace.add("good", f"   goal muncul tanpa mutex di level {graph.goal_level} (set-level: rencana >= "
                              f"{graph.goal_level} langkah); {'level-off' if graph.leveled_off else 'berhenti'} "
                              f"di level {len(graph.levels) - 1}")

        result = plan_forward(state, goal, w.actions, use_heuristic=True)
        trace.add("hdr", f"Forward search {result.method}: h0={result.h0:g}")
        if result.found:
            for step, act in enumerate(result.plan, 1):
                trace.add("normal", f"   {step}. {act.name}   (biaya {act.cost:g})")
            trace.add("good", f"   biaya {result.cost:g}, {result.expanded} state diekspansi")
        ucs = plan_forward(state, goal, w.actions, use_heuristic=False, expansion_limit=UCS_COMPARE_LIMIT)
        ucs_txt = (f">= {ucs.expanded} (batas)" if ucs.limit_hit else f"{ucs.expanded}")
        trace.add("dim", f"   pembanding {ucs.method}: {ucs_txt} state diekspansi"
                         + (f", biaya {ucs.cost:g}" if ucs.found else ""))

        back = plan_regression(state, goal, w.actions, graph=graph)
        trace.add("hdr", f"Backward search {back.method}: relevant & consistent, g' = (g - add) | pre")
        for line in back.trace:
            trace.add("dim", "   " + line)
        if back.found:
            trace.add("good", f"   g' subset init setelah {back.expanded} ekspansi ({back.pruned} subgoal "
                              f"dipangkas mutex); biaya {back.cost:g}: {' -> '.join(back.names)}")
        else:
            trace.add("warn", f"   regresi tidak menemukan rencana ({back.expanded} ekspansi)")
        return result

    def _execute(self, enc, percepts):
        """Eksekusi rencana langkah demi langkah (slide 17): cek applicable(s, a)
        terhadap state NYATA sebelum tiap langkah; bila gagal, replan dari state itu."""
        state = self._state(enc, percepts)
        key, lines, done = None, [], 0
        while self.plan and done < COMMAND_STEPS_PER_ROUND:
            act = self.plan[0]
            if not applicable(state, act):
                miss = ", ".join(missing_preconditions(state, act))
                self.exec_log.append(("bad", f"ronde {enc.round_no}: {act.name} TIDAK applicable (hilang: {miss})"))
                replan = plan_forward(state, self.goal, self.world.actions)
                if replan.found:
                    self.plan = list(replan.plan)
                    self.exec_log.append(("warn", f"   replan dari state sekarang: {' -> '.join(replan.names)}"))
                    continue
                self.exec_log.append(("bad", "   tidak ada rencana baru -> misi bantuan dibatalkan"))
                lines.append("Komando: rencana bantuan gagal di tengah jalan, dibatalkan.")
                self.plan = []
                break
            state = apply(state, act)
            self.plan.pop(0)
            done += 1
            self.exec_log.append(("good", f"ronde {enc.round_no}: {act.name}  [applicable: {', '.join(sorted(act.pre))}]"))
            if act.schema in ("engage", "engage-guided"):
                key = self.world.unit_loadout[act.args[0]]
                self.last_reinforce_round = enc.round_no
                state = frozenset(f for f in state if not f.startswith("on-station("))   # misi selesai
                self.exec_log.append(("good", f"   goal {', '.join(sorted(self.goal))} tercapai -> drone {key} bergabung"))
                self.plan = []
        self.facts = {f for f in state if not f.startswith(tuple(p + "(" for p in PERCEPT_PREDICATES))
                      and f not in PERCEPT_PREDICATES}
        if self.plan:
            lines.append(f"Komando: bantuan dalam perjalanan ({len(self.plan)} langkah lagi).")
        trace = KbTrace(f"KOMANDO -- eksekusi rencana peran {self.role}, giliran {enc.round_no}")
        trace.lines += self.exec_log
        if self.plan:
            trace.add("dim", "Sisa rencana: " + " -> ".join(a.name for a in self.plan))
        if self.plan_trace is not None:
            trace.add("hdr", "---- inferensi & perencanaan saat bantuan diputuskan ----")
            trace.lines += self.plan_trace.lines
        self.last_trace = trace
        return key, lines


