"""Tank vs Drone Simulasi Ukraina -- modul planner.

BAGIAN 13 -- AUTOMATED PLANNING (STRIPS / PDDL)
"""
import heapq
import itertools
import math
from dataclasses import dataclass, field


# =============================================================================
# BAGIAN 13 -- AUTOMATED PLANNING (STRIPS / PDDL)
# =============================================================================


def atom(pred, *args):
    """Fakta ground sebagai string: atom("at", "U1", "S00") -> "at(U1,S00)"."""
    return f"{pred}({','.join(args)})" if args else pred


def _is_param(term):
    return term.startswith("?")


# ---- 13.1 skema aksi & grounding --------------------------------------------
@dataclass(frozen=True)
class Schema:
    """Skema aksi PDDL. Literal ditulis tuple: ("at", "?u", "?from").

    cost boleh angka atau fungsi(binding: dict) -> angka."""
    name: str
    params: tuple          # (("?u", "unit"), ("?from", "sector"), ...)
    pre: tuple
    add: tuple
    dele: tuple = ()
    cost: object = 1
    doc: str = ""

    def signature(self):
        return f"{self.name}({' '.join(p for p, _ in self.params)})"

    def describe(self, static):
        def lits(items):
            return ", ".join(("*" if lit[0] in static else "") + f"{lit[0]}({','.join(lit[1:])})" for lit in items) or "-"
        return f"{self.signature()}  pre: {lits(self.pre)}  add: {lits(self.add)}  del: {lits(self.dele)}"


@dataclass(frozen=True)
class StripsAction:
    """Aksi ground: applicable bila pre <= s;  Result = (s - dele) | add."""
    name: str
    pre: frozenset
    add: frozenset
    dele: frozenset
    cost: float
    schema: str = ""
    args: tuple = ()


@dataclass
class GroundingStats:
    static_predicates: tuple
    per_schema: dict = field(default_factory=dict)   # nama -> (kombinasi naif, aksi ground)

    @property
    def naive(self):
        return sum(n for n, _ in self.per_schema.values())

    @property
    def grounded(self):
        return sum(g for _, g in self.per_schema.values())


def static_predicates(schemas, dynamic=()):
    """Predikat yang tidak pernah muncul di add/del aksi mana pun.
    `dynamic`: predikat persepsi yang diubah DUNIA (bukan aksi), jadi bukan statik."""
    changing = {lit[0] for s in schemas for lit in s.add + s.dele} | set(dynamic)
    used = {lit[0] for s in schemas for lit in s.pre + s.add + s.dele}
    return tuple(sorted(used - changing))


def ground(schemas, objects, init, dynamic=()):
    """Instansiasi semua skema terhadap objek bertipe.

    Prekondisi statik di-join lebih dulu dengan fakta statik di init, sehingga
    kombinasi parameter yang mustahil (mis. fly antar sektor yang tidak
    bertetangga) tidak pernah dibuat. Prekondisi statik lalu dibuang dari aksi
    ground karena selalu benar.

    Args:
        objects: {tipe: [nama objek]}
        init: iterable fakta ground (string) -- sumber fakta statik
        dynamic: predikat persepsi (lihat static_predicates)
    Returns: (list StripsAction, GroundingStats)"""
    static = static_predicates(schemas, dynamic)
    facts_by_pred = {}
    for fact in init:
        pred, _, rest = fact.partition("(")
        if pred in static:
            facts_by_pred.setdefault(pred, []).append(tuple(rest.rstrip(")").split(",")) if rest else ())
    stats = GroundingStats(static)
    actions = []
    for schema in schemas:
        naive = math.prod(len(objects.get(t, ())) for _, t in schema.params)
        types = dict(schema.params)
        static_pre = [lit for lit in schema.pre if lit[0] in static]
        bindings = [{}]
        for lit in static_pre:          # join bertahap (seperti query basis data)
            joined = []
            for b in bindings:
                for args in facts_by_pred.get(lit[0], ()):
                    nb = dict(b)
                    ok = len(args) == len(lit) - 1
                    for term, value in zip(lit[1:], args):
                        if not ok:
                            break
                        if _is_param(term):
                            if nb.setdefault(term, value) != value or value not in objects.get(types[term], ()):
                                ok = False
                        elif term != value:
                            ok = False
                    if ok:
                        joined.append(nb)
            bindings = joined
        free = [p for p, _ in schema.params]
        full = []
        for b in bindings:
            rest = [p for p in free if p not in b]
            for values in itertools.product(*(objects.get(types[p], ()) for p in rest)):
                nb = dict(b)
                nb.update(zip(rest, values))
                full.append(nb)
        made = 0
        for b in full:
            def inst(lit):
                return atom(lit[0], *(b[t] if _is_param(t) else t for t in lit[1:]))
            pre = frozenset(inst(l) for l in schema.pre if l[0] not in static)
            add = frozenset(inst(l) for l in schema.add)
            dele = frozenset(inst(l) for l in schema.dele)
            args = tuple(b[p] for p, _ in schema.params)
            cost = schema.cost(b) if callable(schema.cost) else schema.cost
            actions.append(StripsAction(f"{schema.name}({','.join(args)})", pre, add, dele, cost, schema.name, args))
            made += 1
        stats.per_schema[schema.name] = (naive, made)
    return actions, stats


# ---- 13.2 eksekusi: applicable & result --------------------------------------
def applicable(state, action):
    return action.pre <= state


def missing_preconditions(state, action):
    return sorted(action.pre - state)


def apply(state, action):
    return (frozenset(state) - action.dele) | action.add


# ---- 13.3 heuristik h-max (relaxed planning, ignore delete lists) -------------
class RelaxedReach:
    """Biaya minimum tiap fakta bila delete list diabaikan (h-max).

    Algoritma penghitung prekondisi + antrian prioritas (gaya HSP), O((F + A*P) log F)
    per evaluasi, jauh lebih cepat daripada iterasi titik-tetap berulang."""

    def __init__(self, actions):
        self.actions = actions
        self.by_pre = {}
        for idx, act in enumerate(actions):
            for p in act.pre:
                self.by_pre.setdefault(p, []).append(idx)
        self.no_pre = [idx for idx, act in enumerate(actions) if not act.pre]

    def costs(self, state):
        cost = {}
        heap = [(0.0, f) for f in state]
        remaining = [len(a.pre) for a in self.actions]
        base = [0.0] * len(self.actions)

        def fire(idx, at):
            act = self.actions[idx]
            for f in act.add:
                heapq.heappush(heap, (at + act.cost, f))

        for idx in self.no_pre:
            fire(idx, 0.0)
        while heap:
            c, f = heapq.heappop(heap)
            if f in cost:
                continue
            cost[f] = c
            for idx in self.by_pre.get(f, ()):
                remaining[idx] -= 1
                base[idx] = max(base[idx], c)
                if remaining[idx] == 0:
                    fire(idx, base[idx])
        return cost

    def h(self, state, goal):
        cost = self.costs(state)
        return max((cost.get(g, math.inf) for g in goal), default=0.0)


@dataclass
class PlanResult:
    found: bool
    plan: list             # list StripsAction
    cost: float
    expanded: int
    h0: float
    final_state: frozenset
    method: str = ""
    limit_hit: bool = False
    pruned: int = 0        # regresi: subgoal yang dipangkas mutex
    trace: list = field(default_factory=list)   # cuplikan langkah regresi

    @property
    def names(self):
        return [a.name for a in self.plan]


# ---- 13.4 forward search (A* / UCS) ------------------------------------------
def plan_forward(initial, goal, actions, use_heuristic=True, expansion_limit=4000):
    """Forward state-space search pada state berupa himpunan fakta.
    use_heuristic=True -> A* + h-max (admissible -> optimal); False -> UCS."""
    initial, goal = frozenset(initial), frozenset(goal)
    reach = RelaxedReach(actions)
    h0 = reach.h(initial, goal)
    method = "A* (h-max)" if use_heuristic else "UCS (h=0)"
    if h0 == math.inf:
        return PlanResult(False, [], math.inf, 0, h0, initial, method)
    tie = itertools.count()
    frontier = [(h0 if use_heuristic else 0.0, 0.0, next(tie), initial, ())]
    best_g = {initial: 0.0}
    expanded = 0
    while frontier:
        _, g, _, state, plan = heapq.heappop(frontier)
        if g > best_g.get(state, math.inf):
            continue
        if goal <= state:
            return PlanResult(True, list(plan), g, expanded, h0, state, method)
        if expanded >= expansion_limit:
            return PlanResult(False, [], math.inf, expanded, h0, initial, method, limit_hit=True)
        expanded += 1
        for act in actions:
            if not act.pre <= state:
                continue
            nxt = (state - act.dele) | act.add
            g2 = g + act.cost
            if g2 >= best_g.get(nxt, math.inf):
                continue
            h = reach.h(nxt, goal) if use_heuristic else 0.0
            if h == math.inf:
                continue
            best_g[nxt] = g2
            heapq.heappush(frontier, (g2 + h, g2, next(tie), nxt, plan + (act,)))
    return PlanResult(False, [], math.inf, expanded, h0, initial, method)


# ---- 13.5 planning graph (GraphPlan) dengan mutex ------------------------------
def _bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


@dataclass
class GraphLevel:
    facts: int             # bitmask fakta di level S_i
    fact_mutex: dict       # indeks fakta -> bitmask fakta yang mutex dengannya
    actions: int = 0       # bitmask aksi di A_i (termasuk no-op)
    action_mutex_pairs: int = 0


class PlanningGraph:
    """S0, A0, S1, A1, ... sampai goal muncul tanpa mutex dan graf level-off.

    Mutex aksi : inconsistent effects, interference, competing needs.
    Mutex fakta: inconsistent support (semua pasangan pencapai saling mutex).
    Representasi bitset (int Python) supaya pasangan mutex dihitung cepat."""

    def __init__(self, init, goal, actions, max_levels=40):
        self.goal = frozenset(goal)
        facts = sorted(set(init) | {f for a in actions for f in a.pre | a.add | a.dele} | self.goal)
        self.fact_names = facts
        self.fid = {f: i for i, f in enumerate(facts)}
        self.real_actions = list(actions)
        n_real = len(actions)
        # aksi nyata + satu no-op (persistence) per fakta
        self.pre, self.add, self.dele = [], [], []
        for a in actions:
            self.pre.append(self._mask(a.pre))
            self.add.append(self._mask(a.add))
            self.dele.append(self._mask(a.dele))
        for i in range(len(facts)):
            self.pre.append(1 << i)
            self.add.append(1 << i)
            self.dele.append(0)
        n = len(self.pre)
        self.n_real = n_real
        needers, adders, deleters = {}, {}, {}
        for j in range(n):
            for f in _bits(self.pre[j]):
                needers[f] = needers.get(f, 0) | (1 << j)
            for f in _bits(self.add[j]):
                adders[f] = adders.get(f, 0) | (1 << j)
            for f in _bits(self.dele[j]):
                deleters[f] = deleters.get(f, 0) | (1 << j)
        self.needers = needers
        # mutex statik: inconsistent effects + interference (tidak bergantung level)
        self.static_mx = []
        for j in range(n):
            m = 0
            for f in _bits(self.dele[j]):
                m |= needers.get(f, 0) | adders.get(f, 0)
            for f in _bits(self.pre[j] | self.add[j]):
                m |= deleters.get(f, 0)
            self.static_mx.append(m & ~(1 << j))
        self.levels = [GraphLevel(self._mask(init), {})]
        self.goal_level = None
        self.leveled_off = False
        goal_mask = self._mask(self.goal)
        for _ in range(max_levels):
            if self.goal_level is None and self._goal_ok(self.levels[-1], goal_mask):
                self.goal_level = len(self.levels) - 1
            nxt = self._expand(self.levels[-1])
            if nxt.facts == self.levels[-1].facts and nxt.fact_mutex == self.levels[-1].fact_mutex:
                self.leveled_off = True
                break
            self.levels.append(nxt)
        if self.goal_level is None and self._goal_ok(self.levels[-1], goal_mask):
            self.goal_level = len(self.levels) - 1

    def _mask(self, facts):
        m = 0
        for f in facts:
            if f in self.fid:
                m |= 1 << self.fid[f]
        return m

    @staticmethod
    def _goal_ok(level, goal_mask):
        if goal_mask & ~level.facts:
            return False
        return all(not (level.fact_mutex.get(g, 0) & goal_mask) for g in _bits(goal_mask))

    def _expand(self, level):
        fm = level.fact_mutex
        active = 0
        for j in range(len(self.pre)):
            pre = self.pre[j]
            if pre & ~level.facts:
                continue
            if any(fm.get(p, 0) & pre for p in _bits(pre)):
                continue            # prekondisi saling mutex -> aksi tidak mungkin
            active |= 1 << j
        # competing needs: prekondisi a mutex dengan prekondisi b
        need_mx = {}
        for p in fm:
            m = 0
            for q in _bits(fm[p]):
                m |= self.needers.get(q, 0)
            need_mx[p] = m
        amx = {}
        pairs = 0
        for j in _bits(active):
            m = self.static_mx[j]
            for p in _bits(self.pre[j]):
                m |= need_mx.get(p, 0)
            m &= active & ~(1 << j)
            amx[j] = m
            pairs += bin(m).count("1")
        facts = 0
        achievers = {}
        for j in _bits(active):
            facts |= self.add[j]
            for f in _bits(self.add[j]):
                achievers[f] = achievers.get(f, 0) | (1 << j)
        # inconsistent support: p,q mutex bila SETIAP pencapai p mutex dengan SETIAP pencapai q
        common = {}
        for f, ach in achievers.items():
            c = -1
            for j in _bits(ach):
                c &= amx[j]
            common[f] = c
        fact_mutex = {}
        flist = list(_bits(facts))
        for idx, p in enumerate(flist):
            for q in flist[idx + 1:]:
                if achievers[q] & ~common[p] == 0:
                    fact_mutex[p] = fact_mutex.get(p, 0) | (1 << q)
                    fact_mutex[q] = fact_mutex.get(q, 0) | (1 << p)
        level.actions = active
        level.action_mutex_pairs = pairs // 2
        return GraphLevel(facts, fact_mutex)

    # ---- kueri ----------------------------------------------------------
    def mutex_final(self, f, g):
        """True bila f dan g mutex di level terakhir (mustahil benar bersamaan)."""
        last = self.levels[-1]
        i, j = self.fid.get(f), self.fid.get(g)
        if i is None or j is None:
            return True
        return bool(last.fact_mutex.get(i, 0) >> j & 1)

    def reachable_final(self, f):
        i = self.fid.get(f)
        return i is not None and bool(self.levels[-1].facts >> i & 1)

    def summary_rows(self):
        rows = []
        for i, lv in enumerate(self.levels):
            n_facts = bin(lv.facts).count("1")
            n_fmx = sum(bin(m).count("1") for m in lv.fact_mutex.values()) // 2
            n_act = bin(lv.actions & ((1 << self.n_real) - 1)).count("1") if lv.actions else 0
            rows.append((i, n_facts, n_fmx, n_act, lv.action_mutex_pairs))
        return rows


# ---- 13.6 backward (regression) search ----------------------------------------
def plan_regression(initial, goal, actions, graph=None, expansion_limit=4000, trace_steps=6):
    """Regression search: mulai dari goal, mundur sampai g' subset init.

    relevant  : add(a) beririsan dengan g
    consistent: del(a) tidak beririsan dengan g
    regress   : g' = (g - add(a)) | pre(a)
    A* dengan h(g') = max_{f in g'} biaya h-max f dari init (admissible).
    Subgoal yang memuat pasangan mutex (planning graph, level akhir) dipangkas."""
    initial, goal = frozenset(initial), frozenset(goal)
    cost_from_init = RelaxedReach(actions).costs(initial)
    achievers = {}
    for act in actions:
        for f in act.add:
            achievers.setdefault(f, []).append(act)

    def h(g):
        return max((cost_from_init.get(f, math.inf) for f in g), default=0.0)

    h0 = h(goal)
    method = "regresi (A* mundur)"
    if h0 == math.inf:
        return PlanResult(False, [], math.inf, 0, h0, goal, method)
    tie = itertools.count()
    frontier = [(h0, 0.0, next(tie), goal, ())]
    best = {goal: 0.0}
    expanded = pruned = 0
    trace = []
    while frontier:
        _, g_cost, _, g, plan = heapq.heappop(frontier)
        if g_cost > best.get(g, math.inf):
            continue
        if g <= initial:
            return PlanResult(True, list(plan), g_cost, expanded, h0, g, method, pruned=pruned, trace=trace)
        if expanded >= expansion_limit:
            break
        expanded += 1
        relevant = {a for f in g for a in achievers.get(f, ())}
        for act in sorted(relevant, key=lambda a: a.name):
            if act.dele & g:
                continue                        # tidak konsisten
            g2 = (g - act.add) | act.pre
            if graph is not None and any(graph.mutex_final(x, y) for x, y in itertools.combinations(g2, 2)):
                pruned += 1
                continue
            c2 = g_cost + act.cost
            if c2 >= best.get(g2, math.inf):
                continue
            hv = h(g2)
            if hv == math.inf:
                continue
            best[g2] = c2
            if len(trace) < trace_steps:
                trace.append(f"regress({act.name}): {{{', '.join(sorted(g))}}} -> {{{', '.join(sorted(g2))}}}")
            heapq.heappush(frontier, (c2 + hv, c2, next(tie), g2, (act,) + plan))
    return PlanResult(False, [], math.inf, expanded, h0, goal, method, limit_hit=expanded >= expansion_limit,
                      pruned=pruned, trace=trace)


