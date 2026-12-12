"""Tank vs Drone Simulasi Ukraina -- modul kb.

BAGIAN 12 -- KNOWLEDGE BASE & RESOLUSI (FOL)
BAGIAN 12.5 -- PEMUAT ATURAN (kb_rules.txt + fallback di kode)
BAGIAN 12.6 -- KB 1: PENASIHAT TANK (pusat komando sekutu)
BAGIAN 12.7 -- KB 2: INTERAKSI NPC <-> NPC (drone saling berbagi kontak)
"""
import heapq
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from world import is_blocked
from pathfinding import has_line_of_sight
from battle import BATTLE_TRIGGER_DISTANCE


# =============================================================================
# BAGIAN 12 -- KNOWLEDGE BASE & RESOLUSI (FOL)
# =============================================================================
MAX_CLAUSE_LITERALS = 5        # pengaman: resolvent lebih panjang dibuang
MAX_GENERATED_CLAUSES = 1500   # pengaman: batas klausa baru per pembuktian
MAX_TRACE_STEPS = 10           # langkah pencarian yang dicatat untuk pembuktian yang gagal

_TOKEN_RE = re.compile(r"\s*(<=>|=>|[()~&|,]|[A-Za-z_][A-Za-z0-9_]*)")


def _is_var(term):
    return term[0].islower()


# ---- 12.1 parser teks -> pohon formula ---------------------------------------
def _tokenize(text):
    tokens, pos, text = [], 0, text.strip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match:
            raise ValueError(f"Sintaks KB tidak dikenal di: '{text[pos:]}'")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


class _FormulaParser:
    """Presedensi (kuat -> lemah): ~  &  |  =>  <=>"""

    def __init__(self, text):
        self.tokens = _tokenize(text)
        self.i = 0

    def _peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _take(self, expected=None):
        tok = self._peek()
        if tok is None or (expected is not None and tok != expected):
            raise ValueError(f"Sintaks KB: diharapkan '{expected}', dapat '{tok}'")
        self.i += 1
        return tok

    def parse(self):
        node = self._iff()
        if self._peek() is not None:
            raise ValueError(f"Sintaks KB: sisa token '{self._peek()}'")
        return node

    def _iff(self):
        left = self._imp()
        while self._peek() == "<=>":
            self._take()
            left = ("iff", left, self._imp())
        return left

    def _imp(self):
        left = self._or()
        if self._peek() == "=>":
            self._take()
            return ("imp", left, self._imp())
        return left

    def _or(self):
        left = self._and()
        while self._peek() == "|":
            self._take()
            left = ("or", left, self._and())
        return left

    def _and(self):
        left = self._unary()
        while self._peek() == "&":
            self._take()
            left = ("and", left, self._unary())
        return left

    def _unary(self):
        if self._peek() == "~":
            self._take()
            return ("not", self._unary())
        if self._peek() == "(":
            self._take()
            node = self._iff()
            self._take(")")
            return node
        return self._atom()

    def _atom(self):
        name = self._take()
        if not re.match(r"[A-Za-z_]", name):
            raise ValueError(f"Sintaks KB: diharapkan nama predikat, dapat '{name}'")
        args = []
        if self._peek() == "(":
            self._take()
            args.append(self._take())
            while self._peek() == ",":
                self._take()
                args.append(self._take())
            self._take(")")
        return ("atom", name, tuple(args))


# ---- 12.2 konversi ke CNF (4 langkah di slide) --------------------------------
def _eliminate_arrows(node):
    """Langkah 1-2: buang <=> lalu =>  (a => b  menjadi  ~a | b)."""
    kind = node[0]
    if kind == "atom":
        return node
    if kind == "not":
        return ("not", _eliminate_arrows(node[1]))
    if kind in ("and", "or"):
        return (kind, _eliminate_arrows(node[1]), _eliminate_arrows(node[2]))
    a, b = _eliminate_arrows(node[1]), _eliminate_arrows(node[2])
    if kind == "imp":
        return ("or", ("not", a), b)
    return ("and", ("or", ("not", a), b), ("or", ("not", b), a))   # iff


def _push_negation(node, negated=False):
    """Langkah 3: De Morgan & negasi ganda -> negasi hanya menempel di atom."""
    kind = node[0]
    if kind == "atom":
        return ("lit", negated, node[1], node[2])
    if kind == "not":
        return _push_negation(node[1], not negated)
    left, right = _push_negation(node[1], negated), _push_negation(node[2], negated)
    if kind == "and":
        return ("or" if negated else "and", left, right)
    return ("and" if negated else "or", left, right)


def _distribute(node):
    """Langkah 4: distribusikan | atas &  -> daftar klausa (daftar literal)."""
    if node[0] == "lit":
        return [[(node[1], node[2], node[3])]]
    left, right = _distribute(node[1]), _distribute(node[2])
    if node[0] == "and":
        return left + right
    return [l + r for l in left for r in right]


def _canonical(literals):
    """Klausa kanonik: tanpa duplikat, variabel diberi nama v1,v2,... urut
    kemunculan. Return None bila tautologi (P | ~P), () bila klausa kosong."""
    unique = set(literals)
    for neg, pred, args in unique:
        if (not neg, pred, args) in unique:
            return None
    ordered = sorted(unique, key=lambda l: (l[1], l[0], tuple("_" if _is_var(x) else x for x in l[2])))
    naming, result = {}, []
    for neg, pred, args in ordered:
        renamed = []
        for term in args:
            if _is_var(term):
                naming.setdefault(term, f"v{len(naming) + 1}")
                renamed.append(naming[term])
            else:
                renamed.append(term)
        result.append((neg, pred, tuple(renamed)))
    return tuple(dict.fromkeys(result))


def formula_to_clauses(text):
    """Teks formula -> daftar klausa CNF (tuple literal), tautologi dibuang."""
    tree = _FormulaParser(text).parse()
    clauses = []
    for lits in _distribute(_push_negation(_eliminate_arrows(tree))):
        clause = _canonical(lits)
        if clause is not None:
            clauses.append(clause)
    return clauses


# ---- 12.3 unifikasi & resolusi ------------------------------------------------
def _walk(term, subst):
    while _is_var(term) and term in subst:
        term = subst[term]
    return term


def _unify(args_a, args_b):
    subst = {}
    for x, y in zip(args_a, args_b):
        x, y = _walk(x, subst), _walk(y, subst)
        if x == y:
            continue
        if _is_var(x):
            subst[x] = y
        elif _is_var(y):
            subst[y] = x
        else:
            return None
    return subst


def _rename_apart(clause):
    return tuple((n, p, tuple(f"{t}_2" if _is_var(t) else t for t in a)) for n, p, a in clause)


def _resolve_pair(c1, i, c2, j):
    """Resolvent dari literal ke-i di c1 dan literal ke-j di c2 (c2 di-rename
    dulu). Return klausa kanonik, None bila tak bisa diunifikasi / tautologi /
    terlalu panjang. Kompleksitas O(|c1| + |c2|)."""
    c2 = _rename_apart(c2)
    (n1, p1, a1), (n2, p2, a2) = c1[i], c2[j]
    if p1 != p2 or n1 == n2 or len(a1) != len(a2):
        return None
    subst = _unify(a1, a2)
    if subst is None:
        return None
    rest = [(n, p, tuple(_walk(t, subst) for t in a)) for k, (n, p, a) in enumerate(c1) if k != i]
    rest += [(n, p, tuple(_walk(t, subst) for t in a)) for k, (n, p, a) in enumerate(c2) if k != j]
    merged = _canonical(rest)
    if merged is not None and len(merged) <= MAX_CLAUSE_LITERALS:
        return merged
    return None


def format_literal(lit):
    neg, pred, args = lit
    return ("~" if neg else "") + pred + (f"({','.join(args)})" if args else "")


def format_clause(clause):
    return "[] (klausa kosong)" if not clause else " | ".join(format_literal(l) for l in clause)


@dataclass
class ProofResult:
    proved: bool
    lines: list            # baris bukti siap tampil
    rules_used: list       # label aturan KB yang dipakai
    generated: int         # jumlah klausa baru yang dibangkitkan
    saturated: bool = False   # True: semua resolvent habis (bukan kena batas) tanpa klausa kosong
    goal: str = ""            # kalimat yang coba dibuktikan
    negated: list = field(default_factory=list)   # klausa negasi goal
    steps: list = field(default_factory=list)     # cuplikan langkah pencarian (untuk yang gagal)


@dataclass
class Answer:
    verdict: str           # "YA" | "TIDAK" | "TIDAK PASTI"
    proof: ProofResult     # bukti untuk verdict (atau percobaan terakhir bila tidak pasti)
    generated: int
    saturated: bool = False   # untuk TIDAK PASTI: kedua pembuktian benar-benar jenuh
    attempts: list = field(default_factory=list)  # semua ProofResult yang dicoba (q lalu ~q)


class KnowledgeBase:
    """Kumpulan klausa CNF + mesin resolution refutation.

    tell(): tambah fakta/kalimat.  ask(): jawab YA (KB |= q), TIDAK (KB |= ~q),
    atau TIDAK PASTI (keduanya tidak terbukti -> butuh informasi tambahan)."""

    def __init__(self, rules=(), name="KB", source="kode"):
        self.name = name
        self.source = source
        self.rules = list(rules)   # [(label, teks)] untuk ditampilkan
        self.clauses = []          # [(label, clause)]
        for label, text in self.rules:
            for clause in formula_to_clauses(text):
                self.clauses.append((label, clause))
        self.rule_clause_count = len(self.clauses)

    def copy(self):
        clone = KnowledgeBase(name=self.name, source=self.source)
        clone.rules = self.rules
        clone.clauses = list(self.clauses)
        clone.rule_clause_count = self.rule_clause_count
        return clone

    def tell(self, text, label="fakta"):
        for clause in formula_to_clauses(text):
            self.clauses.append((label, clause))

    def entails(self, text):
        """KB |= text ?  Resolution refutation dengan strategi set-of-support
        (hanya turunan dari negasi goal yang dikembangkan), input resolution
        (turunan hanya di-resolve dengan klausa KB), satu literal terpilih per
        klausa (seperti SLD), klausa terpendek lebih dulu.
        Dengan konstanta berhingga & batas panjang, selalu berhenti."""
        negated = formula_to_clauses(f"~({text})")
        info, seen = {}, {}
        usable = []
        for label, clause in self.clauses:
            cid = len(info) + 1
            info[cid] = (clause, (), label)
            seen.setdefault(clause, cid)
            usable.append(cid)

        # indeks (tanda, predikat) -> [(id klausa input, posisi literal)]
        index = {}
        for cid in usable:
            for pos, (neg, pred, _) in enumerate(info[cid][0]):
                index.setdefault((neg, pred), []).append((cid, pos))

        heap = []
        for clause in negated:
            cid = len(info) + 1
            info[cid] = (clause, (), "negasi goal")
            seen.setdefault(clause, cid)
            heapq.heappush(heap, (len(clause), cid))

        generated, empty_id, steps = 0, None, []
        while heap and generated < MAX_GENERATED_CLAUSES and empty_id is None:
            _, cid = heapq.heappop(heap)
            clause = info[cid][0]
            # literal terpilih = yang kandidat lawannya paling sedikit (first-fail).
            # Literal tanpa kandidat tidak mungkin dihabiskan -> klausa buntu, buang.
            options = [index.get((not neg, pred), []) for neg, pred, _ in clause]
            dead = next((k for k, cands in enumerate(options) if not cands), None)
            if dead is not None:
                if len(steps) < MAX_TRACE_STEPS:
                    steps.append(f"{format_clause(clause)}  -> buntu: tidak ada klausa yang memuat "
                                 f"lawan dari {format_literal(clause[dead])}")
                continue

            # literal yang cocok dengan sebuah fakta dihabiskan dulu (klausa tetap
            # pendek), lalu yang kandidatnya paling sedikit
            def fact_match(k):
                return any(info[c][2].startswith("fakta") and _unify(clause[k][2], info[c][0][p][2]) is not None
                           for c, p in options[k])
            chosen = min(range(len(clause)), key=lambda k: (0 if fact_match(k) else 1, len(options[k])))
            made = 0
            for other, pos in options[chosen]:
                res = _resolve_pair(clause, chosen, info[other][0], pos)
                if res is None or res in seen:
                    continue
                new_id = len(info) + 1
                info[new_id] = (res, (cid, other), "resolusi")
                seen[res] = new_id
                generated += 1
                made += 1
                if not res:
                    empty_id = new_id
                    break
                heapq.heappush(heap, (len(res), new_id))
            if len(steps) < MAX_TRACE_STEPS:
                steps.append(f"{format_clause(clause)}  -> resolusi pada {format_literal(clause[chosen])}: "
                             f"{made} resolvent baru")

        if empty_id is None:
            return ProofResult(False, [], [], generated, saturated=not heap, goal=text,
                               negated=negated, steps=steps)
        result = self._extract_proof(info, empty_id, generated)
        result.goal, result.negated = text, negated
        return result

    @staticmethod
    def _extract_proof(info, empty_id, generated):
        needed, stack = set(), [empty_id]
        while stack:
            cid = stack.pop()
            if cid in needed:
                continue
            needed.add(cid)
            stack.extend(info[cid][1])
        number, lines, rules = {}, [], []
        for cid in sorted(needed):
            clause, parents, label = info[cid]
            if label == "negasi goal":
                number[cid] = len(number) + 1
                lines.append(f"({number[cid]}) {format_clause(clause)}   [negasi goal]")
            elif not parents:
                if label not in rules and not label.startswith("fakta"):
                    rules.append(label)

        def describe(pid):
            clause, parents, label = info[pid]
            if pid in number:
                return f"({number[pid]})"
            if label.startswith("fakta"):
                return f"fakta {format_clause(clause)}"
            return f"{label} [{format_clause(clause)}]"

        for cid in sorted(needed):
            clause, parents, label = info[cid]
            if not parents:
                continue
            number[cid] = len(number) + 1
            lines.append(f"({number[cid]}) {format_clause(clause)}   <- {describe(parents[0])} + {describe(parents[1])}")
        return ProofResult(True, lines, rules, generated)

    def ask(self, query):
        """Return Answer. Dua pembuktian: query, lalu ~query."""
        yes = self.entails(query)
        if yes.proved:
            return Answer("YA", yes, yes.generated, attempts=[yes])
        no = self.entails(f"~({query})")
        if no.proved:
            return Answer("TIDAK", no, yes.generated + no.generated, attempts=[yes, no])
        return Answer("TIDAK PASTI", no, yes.generated + no.generated,
                      saturated=yes.saturated and no.saturated, attempts=[yes, no])


# ---- 12.4 penampung hasil inferensi untuk overlay -----------------------------
KB_VERDICT_STYLE = {"YA": "good", "TIDAK": "bad", "TIDAK PASTI": "warn"}


class KbTrace:
    """Judul + baris ber-gaya yang digambar overlay inferensi.
    gaya: hdr | good | bad | warn | dim | normal"""

    def __init__(self, title):
        self.title = title
        self.lines = []

    def add(self, style, text):
        self.lines.append((style, text))

    def add_proof(self, proof, header="Bukti resolusi (negasikan goal, cari klausa kosong):"):
        self.add("hdr", header)
        for line in proof.lines:
            self.add("normal", line)
        if proof.rules_used:
            self.add("dim", "Aturan KB dipakai: " + ", ".join(proof.rules_used) + f"  |  klausa dibangkitkan: {proof.generated}")

    def add_kb(self, kb, step="1."):
        """Daftar aturan KB beserta jumlah klausa CNF-nya."""
        self.add("hdr", f"{step} KB {kb.name}: {len(kb.rules)} aturan -> {kb.rule_clause_count} klausa CNF "
                        f"(sumber: {kb.source})")
        for label, text in kb.rules:
            self.add("dim", f"   {label}: {text}")

    def add_attempt(self, proof, tag):
        """Satu percobaan resolution refutation, berhasil maupun gagal."""
        self.add("hdr", f"   [{tag}] buktikan KB |= {proof.goal}")
        self.add("dim", "      negasi goal: " + "; ".join(format_clause(c) for c in proof.negated))
        if proof.proved:
            for line in proof.lines:
                self.add("normal", "      " + line)
            rules = ", ".join(proof.rules_used) or "(hanya fakta)"
            self.add("good", f"      klausa kosong ditemukan -> terbukti.  Aturan: {rules}  |  "
                             f"{proof.generated} klausa dibangkitkan")
            return
        for line in proof.steps:
            self.add("dim", "      " + line)
        why = ("jenuh: semua resolvent sudah dicoba" if proof.saturated
               else f"berhenti di batas {MAX_GENERATED_CLAUSES} klausa")
        self.add("warn", f"      tidak ada klausa kosong ({proof.generated} klausa dibangkitkan, {why}) -> tidak terbukti")

    def add_inference(self, kb, facts, goal, answer, show_rules=True):
        """Proses inferensi lengkap: KB -> TELL -> ASK (kedua percobaan) -> kesimpulan."""
        step = 1
        if show_rules:
            self.add_kb(kb, f"{step}.")
            step += 1
        self.add("hdr", f"{step}. TELL {len(facts)} fakta persepsi:")
        self.add("normal", "   " + "; ".join(facts))
        step += 1
        self.add("hdr", f"{step}. ASK {goal}  (resolution refutation, set-of-support)")
        for proof, tag in zip(answer.attempts, ("a", "b")):
            self.add_attempt(proof, tag)
        step += 1
        meaning = {"YA": f"KB |= {goal}", "TIDAK": f"KB |= ~{goal}",
                   "TIDAK PASTI": f"KB tidak memuat {goal} maupun ~{goal} -> butuh informasi tambahan"}
        self.add(KB_VERDICT_STYLE[answer.verdict], f"{step}. Kesimpulan: {answer.verdict}  ({meaning[answer.verdict]})")


# =============================================================================
# BAGIAN 12.5 -- PEMUAT ATURAN (kb_rules.txt + fallback di kode)
# =============================================================================
RULES_FILE = Path(__file__).with_name("kb_rules.txt")

# Fallback bila kb_rules.txt hilang / salah sintaks. Isinya sama dengan file.
DEFAULT_RULES = {
    "ADVISOR": [
        ("K1", "InRange(c,d) & LineOfSight(c,d) => SeenBy(c,d)"),
        ("K2", "~InRange(c,d) => Hidden(c,d)"),
        ("K3", "~LineOfSight(c,d) => Hidden(c,d)"),
        ("K4", "SeenBy(c,d) => Visible(c)"),
        ("K5", "FirstDrone(d) & Hidden(c,d) => HiddenUpTo(c,d)"),
        ("K6", "HiddenUpTo(c,d) & NextDrone(d,e) & Hidden(c,e) => HiddenUpTo(c,e)"),
        ("K7", "HiddenUpTo(c,d) & LastDrone(d) => NotVisible(c)"),
        ("K8", "NotVisible(c) => ~Visible(c)"),
        ("K9", "Close(c,d) => Contact(c)"),
        ("K10", "FirstDrone(d) & ~Close(c,d) => FarUpTo(c,d)"),
        ("K11", "FarUpTo(c,d) & NextDrone(d,e) & ~Close(c,e) => FarUpTo(c,e)"),
        ("K12", "FarUpTo(c,d) & LastDrone(d) => NoContact(c)"),
        ("K13", "Passable(c) & NotVisible(c) & NoContact(c) => Safe(c)"),
        ("K14", "Visible(c) => ~Safe(c)"),
        ("K15", "Contact(c) => ~Safe(c)"),
        ("K16", "~Passable(c) => ~Safe(c)"),
    ],
    "NPC": [
        ("S1", "Ally(d,e) => Ally(e,d)"),
        ("S2", "Spotted(d) & Ally(d,e) => Alerted(e)"),
        ("S3", "Alerted(e) & ~Chasing(e) => Investigate(e)"),
    ],
    "COMMAND": [
        ("R1", "Outnumbered <=> ForceWeak | (DroneLost & TankHealthy)"),
        ("R2", "Busy <=> Reinforced | EnRoute"),
        ("R3", "CallReinforcement <=> Outnumbered & ~Busy & GraceOver & SlotFree & QuotaLeft"),
        ("R4", "TankDamaged & MisilAlive => NeedFinisher"),
        ("R5", "TankDamaged & ~MisilAlive => NeedPressure"),
        ("R6", "~TankDamaged & ForceWeak => NeedDurable"),
        ("R7", "~TankDamaged & ~ForceWeak => NeedPressure"),
    ],
}

_SECTION_RE = re.compile(r"^\[([A-Za-z_]\w*)\]$")
_RULE_RE = re.compile(r"^([A-Za-z]\w*)\s*:\s*(.+)$")


def parse_rules_text(text):
    """Teks kb_rules.txt -> ({nama_kb: [(label, formula)]}, {nama_kb: pesan_error}).

    Tiap formula langsung dicoba dikonversi ke CNF, sehingga salah sintaks
    ketahuan saat program mulai (bukan di tengah permainan)."""
    sections, errors, current = {}, {}, None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        header = _SECTION_RE.match(line)
        if header:
            current = header.group(1).upper()
            sections.setdefault(current, [])
            continue
        rule = _RULE_RE.match(line)
        if current is None or rule is None:
            errors.setdefault(current or "?", f"baris {lineno}: format bukan 'LABEL: formula'")
            continue
        label, formula = rule.group(1), rule.group(2).strip()
        try:
            formula_to_clauses(formula)
        except ValueError as exc:
            errors.setdefault(current, f"baris {lineno} ({label}): {exc}")
            continue
        sections[current].append((label, formula))
    return sections, errors


def load_rule_sets(path=RULES_FILE):
    """Return {nama_kb: (aturan, keterangan_sumber)}. Bagian yang hilang/salah
    memakai DEFAULT_RULES; keterangan sumbernya menjelaskan alasannya."""
    try:
        sections, errors = parse_rules_text(Path(path).read_text(encoding="utf-8"))
        missing_file = None
    except OSError:
        sections, errors, missing_file = {}, {}, f"{Path(path).name} tidak ditemukan"
    result = {}
    for name, defaults in DEFAULT_RULES.items():
        if missing_file:
            result[name] = (defaults, f"bawaan kode ({missing_file})")
        elif name in errors:
            result[name] = (defaults, f"bawaan kode ({Path(path).name} [{name}] {errors[name]})")
        elif not sections.get(name):
            result[name] = (defaults, f"bawaan kode (bagian [{name}] kosong/tidak ada)")
        else:
            result[name] = (sections[name], Path(path).name)
    return result


RULE_SETS = load_rule_sets()


def build_kb(name):
    rules, source = RULE_SETS[name]
    return KnowledgeBase(rules, name=name, source=source)


# =============================================================================
# BAGIAN 12.6 -- KB 1: PENASIHAT TANK (pusat komando sekutu)
# =============================================================================
# Tank menghubungi pusat komando lewat radio. Komando hanya punya fakta dari
# radar-nya sendiri; tiap drone yang ada di jangkauan radar menghasilkan fakta
# geometri (InRange / LineOfSight / Close) untuk sel yang ditanyakan. Roster
# drone (FirstDrone / NextDrone / LastDrone) berasal dari intel: komando tahu
# BERAPA drone musuh yang ada, tetapi posisinya hanya bila terdeteksi radar.
# Jadi drone di luar radar membuat jawabannya TIDAK PASTI (not entailed).
COMMAND_RADAR_RADIUS = 9           # jangkauan radar komando (sel, Euclid dari tank)

ADVISOR_KB = build_kb("ADVISOR")
ADVISOR_QUESTION = {"Safe": "aman", "Visible": "terlihat"}


def cell_name(cell):
    return f"R{cell[0]}C{cell[1]}"


def roster_facts(names):
    """Fakta urutan roster drone: FirstDrone, NextDrone, LastDrone."""
    names = list(names)
    if not names:
        return []
    facts = [f"FirstDrone({names[0]})", f"LastDrone({names[-1]})"]
    facts += [f"NextDrone({a},{b})" for a, b in zip(names, names[1:])]
    return facts


def advisor_ask(grid, drone_positions, vision_radius, radar_center, cell, query):
    """Tanya komando: `query` ("Safe" | "Visible") untuk `cell`.

    Args:
        drone_positions: {"DroneA": (r,c), "DroneB": (r,c), ...} -- jumlah drone bebas
        radar_center: posisi tank (pusat jangkauan radar komando)
    Returns: (Answer, KbTrace)"""
    cname = cell_name(cell)
    kb = ADVISOR_KB.copy()
    facts = []

    passable = not is_blocked(grid[cell[0]][cell[1]])
    facts.append(f"Passable({cname})" if passable else f"~Passable({cname})")
    facts += roster_facts(drone_positions)

    radar_notes, missing = [], []
    for drone, pos in drone_positions.items():
        if math.hypot(pos[0] - radar_center[0], pos[1] - radar_center[1]) > COMMAND_RADAR_RADIUS:
            radar_notes.append(f"{drone} tak terdeteksi")
            missing.append(drone)
            continue
        radar_notes.append(f"{drone} terdeteksi di {cell_name(pos)}")
        in_range = math.hypot(pos[0] - cell[0], pos[1] - cell[1]) <= vision_radius
        los = has_line_of_sight(grid, pos, cell)
        close = abs(pos[0] - cell[0]) + abs(pos[1] - cell[1]) <= BATTLE_TRIGGER_DISTANCE
        for pred, value in (("InRange", in_range), ("LineOfSight", los), ("Close", close)):
            facts.append(f"{'' if value else '~'}{pred}({cname},{drone})")
    for fact in facts:
        kb.tell(fact, label="fakta")

    goal = f"{query}({cname})"
    answer = kb.ask(goal)

    trace = KbTrace(f"KOMANDO -- {cname} {ADVISOR_QUESTION[query]}?   [ASK {goal}]")
    yes_text, no_text = {"Safe": ("aman dilewati", "tidak aman"),
                         "Visible": ("terlihat drone", "tidak terlihat drone")}[query]
    # Visible: terlihat = bahaya (merah), tidak terlihat = baik (hijau)
    yes_style, no_style = ("bad", "good") if query == "Visible" else ("good", "bad")
    if answer.verdict == "YA":
        trace.add(yes_style, f"YA -- {cname} {yes_text}.")
    elif answer.verdict == "TIDAK":
        trace.add(no_style, f"TIDAK -- {cname} {no_text}.")
    else:
        trace.add("warn", "TIDAK PASTI -- data belum cukup untuk menjawab.")
        if missing:
            trace.add("warn", "Posisi " + ", ".join(missing) + " di luar radar.")
    trace.add("dim", "Radar: " + " | ".join(radar_notes))
    trace.add_inference(kb, facts, goal, answer)
    return answer, trace


# =============================================================================
# BAGIAN 12.7 -- KB 2: INTERAKSI NPC <-> NPC (drone saling berbagi kontak)
# =============================================================================
NPC_KB = build_kb("NPC")


def npc_share_ask(spotter, receiver, receiver_chasing):
    """Apakah `receiver` harus menyelidiki karena `spotter` melihat tank?
    Return (Answer, KbTrace)."""
    kb = NPC_KB.copy()
    facts = [f"Spotted({spotter})", f"Ally({spotter},{receiver})",
             f"{'' if receiver_chasing else '~'}Chasing({receiver})"]
    for fact in facts:
        kb.tell(fact)
    goal = f"Investigate({receiver})"
    answer = kb.ask(goal)
    trace = KbTrace(f"INTERAKSI NPC -- {spotter} -> {receiver}   [ASK {goal}] = {answer.verdict}")
    trace.add_inference(kb, facts, goal, answer)
    return answer, trace


