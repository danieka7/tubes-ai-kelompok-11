"""Tank vs Drone Simulasi Ukraina -- modul battle.

BAGIAN 8 -- MODE BATTLE: MINIMAX / ALPHA-BETA (ADVERSARIAL SEARCH)
BAGIAN 8.1 -- BERBAGAI FUNGSI EVALUASI (untuk eksperimen "tingkah laku NPC")
BAGIAN 8.2 -- LOADOUT DRONE, GELOMBANG MUSUH & PARAMETER KESEIMBANGAN
BAGIAN 8.3 -- ENCOUNTER: TANK MELAWAN BANYAK DRONE + BANTUAN MUSUH
BAGIAN 8.4 -- PROYEKSI & SIMULASI DUEL UNTUK AGEN LLM (tanpa pygame)
"""
import math
from dataclasses import dataclass


# =============================================================================
# BAGIAN 8 -- MODE BATTLE: MINIMAX / ALPHA-BETA (ADVERSARIAL SEARCH)
# =============================================================================
# Begitu drone cukup dekat dengan tank, permainan berpindah dari pathfinding
# di grid (UCS/A*) ke sub-sistem battle terpisah yang state-nya sederhana
# (HP, kit reparasi, status bertahan) dan dikendalikan Minimax/Alpha-Beta.
#
# Dua kelas algoritma pencarian AI yang berbeda dipakai untuk dua masalah
# yang berbeda:
#   - A* / UCS   -> pathfinding: pencarian rute di ruang keadaan grid.
#   - Minimax    -> pengambilan keputusan adversarial: game dua pemain,
#                   giliran bergantian, tujuan berlawanan.

PLAYER = "PLAYER"
NPC = "NPC"

ACT_ATTACK = "ATTACK"
ACT_DEFEND = "DEFEND"
ACT_REPAIR = "REPAIR"
ACTION_LABELS = {ACT_ATTACK: "Serang", ACT_DEFEND: "Bertahan", ACT_REPAIR: "Reparasi", None: "ROOT"}

BATTLE_START_REPAIR_KITS = 3
ATTACK_DAMAGE = 18
DEFEND_REDUCTION = 0.5          # damage masuk dikurangi 50% kalau lawan bertahan
REPAIR_HEAL_AMOUNT = 30         # HP yang dipulihkan mesin per satu kit reparasi

BATTLE_WIN_SCORE = 1000.0
BATTLE_DEFAULT_DEPTH = 4        # MAX_DEPTH -- batas cutoff, branching <=3 aksi

BATTLE_TRIGGER_DISTANCE = 1     # jarak (Manhattan) drone<->tank yang memicu battle
BATTLE_LOG_MAX = 6
ROSTER_TOP = 132          # offset daftar drone dari atas area battle
ROSTER_ROW_H = 20
ROSTER_BAR_X = 96
ROSTER_BAR_W = 64
ROSTER_BAR_H = 8
ROSTER_TAG_X = 232
BATTLE_ACTION_TOP = 306   # offset tombol aksi dari atas area battle
BATTLE_ACTION_H = 36

# Mode algoritma pengambilan keputusan NPC (dipilih lewat tombol, bukan toggle)
MODE_MINIMAX = "minimax"
MODE_ALPHABETA = "alphabeta"
MODE_EXPECTIMAX = "expectimax"
MODE_HILL = "hillclimb"
MODE_ANNEAL = "anneal"
MODE_LLM = "llm"                # Operator Drone multi-agent LLM (llm_agents.py)
LOCAL_MODES = (MODE_HILL, MODE_ANNEAL)


# =============================================================================
# BAGIAN 8.1 -- BERBAGAI FUNGSI EVALUASI (untuk eksperimen "tingkah laku NPC")
# =============================================================================
# Semua Eval(s) di bawah dipakai HANYA pada cutoff non-terminal (depth limit),
# bukan sebagai utility. Bobot berbeda -> "kepribadian" NPC berbeda meski
# algoritma pencariannya (minimax/alpha-beta) sama persis.

def battle_eval_seimbang(state):
    """Seimbang: HP jadi prioritas utama, kit reparasi & status bertahan sekunder."""
    score = 1.0 * (state.npcHP - state.playerHP)
    score += 6.0 * (state.npcRepairKits - state.playerRepairKits)
    score += 8.0 * (1 if state.npcDefending else 0)
    score -= 8.0 * (1 if state.playerDefending else 0)
    return score


def battle_eval_agresif(state):
    """Agresif: selisih HP dibobot sangat tinggi, kit reparasi/bertahan nyaris
    diabaikan -> NPC cenderung terus menyerang, jarang bertahan/reparasi diri."""
    score = 4.0 * (state.npcHP - state.playerHP)
    score += 1.0 * (state.npcRepairKits - state.playerRepairKits)
    score += 2.0 * (1 if state.npcDefending else 0)
    score -= 2.0 * (1 if state.playerDefending else 0)
    return score


def battle_eval_defensif(state):
    """Defensif: status bertahan & HP sendiri dibobot sangat tinggi ->
    NPC cenderung bertahan/reparasi diri lebih sering, menghindari HP rendah."""
    score = 1.0 * (state.npcHP - state.playerHP)
    score += 5.0 * (state.npcRepairKits - state.playerRepairKits)
    score += 20.0 * (1 if state.npcDefending else 0)
    score -= 20.0 * (1 if state.playerDefending else 0)
    if state.npcHP < 40:
        score += 25.0  # panik kalau HP sendiri kritis -> makin ingin bertahan/reparasi
    return score


def battle_eval_hemat_reparasi(state):
    """Hemat reparasi: selisih jumlah kit reparasi dibobot paling berat -> NPC
    berusaha menimbun/tidak boros kit reparasi dibanding menyerang."""
    score = 0.5 * (state.npcHP - state.playerHP)
    score += 15.0 * (state.npcRepairKits - state.playerRepairKits)
    score += 4.0 * (1 if state.npcDefending else 0)
    score -= 4.0 * (1 if state.playerDefending else 0)
    return score


# key -> (fungsi, label tampilan)
EVAL_FUNCTIONS = {
    "seimbang": (battle_eval_seimbang, "Seimbang"),
    "agresif": (battle_eval_agresif, "Agresif"),
    "defensif": (battle_eval_defensif, "Defensif"),
    "hemat": (battle_eval_hemat_reparasi, "Hemat Reparasi"),
}

# Dipertahankan agar nama lama tetap bisa dipakai di tempat lain / kompatibel.
battle_eval_default = battle_eval_seimbang

# key -> (urutan aksi, label tampilan) -- dipakai utk eksperimen "urutan aksi"
# terhadap efisiensi alpha-beta pruning (move ordering).
ACTION_ORDERS = {
    "default": ([ACT_ATTACK, ACT_DEFEND, ACT_REPAIR], "Serang -> Bertahan -> Reparasi"),
    "bertahan_dulu": ([ACT_DEFEND, ACT_ATTACK, ACT_REPAIR], "Bertahan -> Serang -> Reparasi"),
    "reparasi_dulu": ([ACT_REPAIR, ACT_DEFEND, ACT_ATTACK], "Reparasi -> Bertahan -> Serang"),
}


# =============================================================================
# BAGIAN 8.2 -- LOADOUT DRONE, GELOMBANG MUSUH & PARAMETER KESEIMBANGAN
# =============================================================================
# Semua angka keseimbangan (HP tank, jumlah drone, statistik tiap loadout,
# aturan bantuan musuh) dikumpulkan di BalanceParams supaya bisa dicari
# otomatis oleh local search (BAGIAN 9, balance.py), bukan ditebak manual.

MAX_ACTIVE_DRONES = 6           # batas drone hidup bersamaan (muat di daftar HUD)
MAX_REINFORCEMENTS = 6          # batas total drone bantuan per pertempuran
PERCENT_BASE = 100

LOADOUT_BOM = "bom"
LOADOUT_MISIL = "misil"
LOADOUT_KAMIKAZE = "kamikaze"

# Sifat tetap tiap loadout (bukan hasil tuning): yang di-tuning hanya HP & damage.
BOM_ACT_INTERVAL = 2            # lambat: bertindak tiap 2 ronde
BOM_REPAIR_KITS = 1
BOM_PIERCE = 0.0
MISIL_ACT_INTERVAL = 1
MISIL_REPAIR_KITS = 2
MISIL_PIERCE = 0.5              # misil menembus separuh efek bertahan tank
KAMIKAZE_ACT_INTERVAL = 1
KAMIKAZE_REPAIR_KITS = 0
KAMIKAZE_PIERCE = 0.0

# Bobot kemunculan loadout saat drone awal / bantuan dipilih acak.
LOADOUT_SPAWN_WEIGHTS = {LOADOUT_BOM: 3, LOADOUT_MISIL: 4, LOADOUT_KAMIKAZE: 3}


@dataclass(frozen=True)
class Loadout:
    """Statistik satu jenis drone. frozen=True agar aman dipakai sebagai kunci cache."""
    key: str
    name: str
    max_hp: int
    damage: int
    act_interval: int      # bertindak sekali tiap N ronde (beda "turn")
    repair_kits: int
    pierce: float          # 0..1: porsi efek bertahan lawan yang diabaikan
    suicide: bool          # True: hancur setelah menyerang (kamikaze)


@dataclass(frozen=True)
class BalanceParams:
    """Vektor parameter yang dicari oleh local search."""
    tank_hp: int = 160
    initial_drones: int = 3
    bom_hp: int = 70
    bom_damage: int = 26
    misil_hp: int = 50
    misil_damage: int = 17
    kamikaze_hp: int = 24
    kamikaze_damage: int = 38
    reinforce_after: int = 6          # bantuan baru boleh muncul setelah ronde ke-N
    reinforce_chance_pct: int = 25    # peluang (%) bantuan muncul tiap ronde setelahnya

    def __post_init__(self):
        if not 1 <= self.initial_drones <= MAX_ACTIVE_DRONES:
            raise ValueError(f"initial_drones harus 1..{MAX_ACTIVE_DRONES}, dapat {self.initial_drones}")
        if not 0 <= self.reinforce_chance_pct <= PERCENT_BASE:
            raise ValueError(f"reinforce_chance_pct harus 0..{PERCENT_BASE}, dapat {self.reinforce_chance_pct}")
        positive_fields = (self.tank_hp, self.bom_hp, self.bom_damage, self.misil_hp,
                           self.misil_damage, self.kamikaze_hp, self.kamikaze_damage)
        if min(positive_fields) <= 0:
            raise ValueError("HP dan damage harus > 0")


# Hasil local search terakhir (lihat `python <file> --tune`). Dipakai game.
TUNED_PARAMS = BalanceParams(tank_hp=225, initial_drones=3, bom_hp=40, bom_damage=18, misil_hp=35, misil_damage=14, kamikaze_hp=24, kamikaze_damage=47, reinforce_after=6, reinforce_chance_pct=20)

def build_loadouts(params):
    """Bangun tabel loadout dari parameter keseimbangan.

    Args:
        params: BalanceParams.
    Returns:
        dict key loadout -> Loadout.
    Kompleksitas: O(1) waktu & memori.
    """
    return {
        LOADOUT_BOM: Loadout(LOADOUT_BOM, "Bom", params.bom_hp, params.bom_damage,
                             BOM_ACT_INTERVAL, BOM_REPAIR_KITS, BOM_PIERCE, False),
        LOADOUT_MISIL: Loadout(LOADOUT_MISIL, "Misil", params.misil_hp, params.misil_damage,
                               MISIL_ACT_INTERVAL, MISIL_REPAIR_KITS, MISIL_PIERCE, False),
        LOADOUT_KAMIKAZE: Loadout(LOADOUT_KAMIKAZE, "Kamikaze", params.kamikaze_hp, params.kamikaze_damage,
                                  KAMIKAZE_ACT_INTERVAL, KAMIKAZE_REPAIR_KITS, KAMIKAZE_PIERCE, True),
    }


DEFAULT_NPC_LOADOUT = build_loadouts(TUNED_PARAMS)[LOADOUT_MISIL]


class BattleState:
    """State duel 1 lawan 1 (tank vs SATU drone) yang dipakai pohon minimax.

    s = (playerHP, npcHP, playerRepairKits, npcRepairKits,
         playerDefending, npcDefending, turnOwner, turnIndex)
    ditambah playerMaxHP (batas reparasi tank) dan npcSpec (Loadout drone).
    Pertempuran banyak drone dipecah jadi beberapa duel semacam ini oleh Encounter.
    """
    __slots__ = (
        "playerHP", "npcHP", "playerRepairKits", "npcRepairKits",
        "playerDefending", "npcDefending", "turnOwner", "turnIndex",
        "playerMaxHP", "npcSpec",
    )

    def __init__(self, playerHP, npcHP, playerRepairKits, npcRepairKits,
                 playerDefending, npcDefending, turnOwner, turnIndex,
                 playerMaxHP=None, npcSpec=None):
        self.playerHP = playerHP
        self.npcHP = npcHP
        self.playerRepairKits = playerRepairKits
        self.npcRepairKits = npcRepairKits
        self.playerDefending = playerDefending
        self.npcDefending = npcDefending
        self.turnOwner = turnOwner
        self.turnIndex = turnIndex
        self.playerMaxHP = TUNED_PARAMS.tank_hp if playerMaxHP is None else playerMaxHP
        self.npcSpec = DEFAULT_NPC_LOADOUT if npcSpec is None else npcSpec

    @staticmethod
    def initial():
        return BattleState(
            playerHP=TUNED_PARAMS.tank_hp, npcHP=DEFAULT_NPC_LOADOUT.max_hp,
            playerRepairKits=BATTLE_START_REPAIR_KITS, npcRepairKits=DEFAULT_NPC_LOADOUT.repair_kits,
            playerDefending=False, npcDefending=False,
            turnOwner=PLAYER, turnIndex=0,
        )

    def is_terminal(self):
        """Terminal(s) = (playerHP <= 0) or (npcHP <= 0)."""
        return self.playerHP <= 0 or self.npcHP <= 0

    def legal_actions(self, order=None):
        """Branching <=3: ATTACK, DEFEND selalu ada; REPAIR hilang kalau stok habis.

        `order` (opsional): urutan pengecekan aksi (list of ACT_*), dipakai
        untuk eksperimen "urutan aksi" (move ordering) terhadap efisiensi
        alpha-beta pruning. Default: ATTACK, DEFEND, REPAIR."""
        order = order or ACTION_ORDERS["default"][0]
        repair_kits = self.playerRepairKits if self.turnOwner == PLAYER else self.npcRepairKits
        actions = []
        for a in order:
            if a == ACT_REPAIR and repair_kits <= 0:
                continue
            actions.append(a)
        return actions

    def _attack_damage(self, is_player_turn, opp_defending):
        """Damage serangan giliran ini setelah memperhitungkan bertahan lawan.

        Serangan drone memakai damage loadout-nya dan bisa menembus sebagian
        efek bertahan tank (pierce); serangan tank memakai ATTACK_DAMAGE."""
        if is_player_turn:
            base_damage, pierce = ATTACK_DAMAGE, 0.0
        else:
            base_damage, pierce = self.npcSpec.damage, self.npcSpec.pierce
        if not opp_defending:
            return base_damage
        return base_damage * (1.0 - DEFEND_REDUCTION * (1.0 - pierce))

    def apply_action(self, action):
        """Kembalikan BattleState BARU (tidak memutasi state ini) supaya aman
        dipakai berulang kali di pohon pencarian minimax."""
        is_player = self.turnOwner == PLAYER
        own_hp, opp_hp = (self.playerHP, self.npcHP) if is_player else (self.npcHP, self.playerHP)
        own_kits = self.playerRepairKits if is_player else self.npcRepairKits
        opp_defending = self.npcDefending if is_player else self.playerDefending
        own_max_hp = self.playerMaxHP if is_player else self.npcSpec.max_hp

        if action == ACT_ATTACK:
            opp_hp -= self._attack_damage(is_player, opp_defending)
            if not is_player and self.npcSpec.suicide:
                own_hp = 0  # kamikaze hancur bersama ledakannya
        elif action == ACT_REPAIR:
            own_hp = min(own_max_hp, own_hp + REPAIR_HEAL_AMOUNT)
            own_kits -= 1
        # ACT_DEFEND: tidak menyerang, tidak memulihkan -- hanya set flag di bawah

        own_defending = (action == ACT_DEFEND)
        next_owner = NPC if is_player else PLAYER

        if is_player:
            return BattleState(
                playerHP=own_hp, npcHP=opp_hp,
                playerRepairKits=own_kits, npcRepairKits=self.npcRepairKits,
                playerDefending=own_defending, npcDefending=opp_defending,
                turnOwner=next_owner, turnIndex=self.turnIndex + 1,
                playerMaxHP=self.playerMaxHP, npcSpec=self.npcSpec,
            )
        return BattleState(
            playerHP=opp_hp, npcHP=own_hp,
            playerRepairKits=self.playerRepairKits, npcRepairKits=own_kits,
            playerDefending=opp_defending, npcDefending=own_defending,
            turnOwner=next_owner, turnIndex=self.turnIndex + 1,
            playerMaxHP=self.playerMaxHP, npcSpec=self.npcSpec,
        )


def battle_utility(state):
    """U(s) -- hanya didefinisikan di terminal SEJATI, sudut pandang NPC (MAX).

    U(s) = +WIN_SCORE - turnIndex   jika playerHP <= 0 (NPC menang)
    U(s) = -WIN_SCORE + turnIndex   jika npcHP <= 0    (player menang)

    -turnIndex / +turnIndex membuat NPC lebih menyukai kemenangan cepat
    dan kekalahan lambat -- ini asumsi desain, bukan hasil perhitungan.
    """
    if state.playerHP <= 0:
        return BATTLE_WIN_SCORE - state.turnIndex
    return -BATTLE_WIN_SCORE + state.turnIndex


class TreeNode:
    """Satu node di pohon pencarian minimax, dicatat untuk visualisasi debug.

    `action`  -- aksi yang membawa dari parent ke node ini (None untuk root).
    `owner`   -- 'MAX' (giliran NPC) atau 'MIN' (giliran player) di node ini.
    `kind`    -- 'internal' | 'terminal' | 'cutoff' (lihat Cutoff(s, depth) di desain).
    `pruned`  -- True kalau node ini sendiri TIDAK PERNAH dieksplorasi karena
                 alpha-beta memangkas cabang saudaranya (dipakai untuk menggambar
                 cabang yang terpotong, contoh klasik "move ordering").
    `prob`    -- probabilitas cabang ini di node CHANCE (mode Expectimax saja).
    `snapshot`-- salinan ringkas state di node ini (HP/kit reparasi/bertahan/
                 turnIndex), dipakai HANYA untuk panel debug "arahkan mouse
                 ke node".
    """
    __slots__ = (
        "action", "depth", "owner", "value", "kind", "pruned", "prob",
        "snapshot", "children", "x", "y",
    )

    def __init__(self, action, depth, owner=None):
        self.action = action
        self.depth = depth
        self.owner = owner
        self.value = None
        self.kind = None
        self.pruned = False
        self.prob = None
        self.snapshot = None
        self.children = []
        self.x = 0.0
        self.y = 0.0


def _snapshot_of(state):
    return (
        state.playerHP, state.npcHP, state.playerRepairKits, state.npcRepairKits,
        state.playerDefending, state.npcDefending, state.turnIndex,
    )


class MinimaxAgent:
    """Agen NPC: memilih aksi lewat Minimax / Alpha-Beta / Expectimax.

    Mencatat nodes_expanded, terminal_count, cutoff_count, pruned_count &
    root_action_scores -- semuanya dibutuhkan untuk panel debug di BattleHUD --
    dan opsional membangun `last_tree` (TreeNode) untuk divisualisasikan.
    """

    def __init__(self):
        self.nodes_expanded = 0
        self.terminal_count = 0
        self.cutoff_count = 0
        self.pruned_count = 0
        self.root_action_scores = []  # [(action, score), ...] milik keputusan terakhir
        self.last_tree = None         # TreeNode root milik keputusan terakhir (untuk visualisasi)

    def _search(self, state, depth, alpha, beta, max_depth, mode, eval_fn, action_order, node):
        self.nodes_expanded += 1
        if node is not None:
            if state.turnOwner == NPC:
                node.owner = "MAX"
            elif mode == MODE_EXPECTIMAX:
                node.owner = "CHANCE"
            else:
                node.owner = "MIN"
            node.snapshot = _snapshot_of(state)

        # Cutoff(s, depth) = Terminal(s) or (depth >= MAX_DEPTH)
        if state.is_terminal():
            val = battle_utility(state)            # terminal sejati -> utility
            self.terminal_count += 1
            if node is not None:
                node.kind = "terminal"
                node.value = val
            return val
        if depth >= max_depth:
            val = eval_fn(state)                    # cutoff karena depth -> evaluation
            self.cutoff_count += 1
            if node is not None:
                node.kind = "cutoff"
                node.value = val
            return val

        if node is not None:
            node.kind = "internal"

        actions = state.legal_actions(action_order)

        if state.turnOwner == NPC:  # node MAX -- giliran NPC, selalu deterministik
            best = -math.inf
            for i, a in enumerate(actions):
                child = TreeNode(a, depth + 1) if node is not None else None
                val = self._search(state.apply_action(a), depth + 1, alpha, beta, max_depth, mode, eval_fn, action_order, child)
                if child is not None:
                    child.value = val
                    node.children.append(child)
                if val > best:
                    best = val
                if mode == MODE_ALPHABETA:
                    alpha = max(alpha, best)
                    if alpha >= beta:
                        self.pruned_count += len(actions[i + 1:])
                        if node is not None:
                            for remaining in actions[i + 1:]:
                                stub = TreeNode(remaining, depth + 1)
                                stub.pruned = True
                                node.children.append(stub)
                        break  # beta cutoff
            if node is not None:
                node.value = best
            return best

        elif mode == MODE_EXPECTIMAX:  # node CHANCE -- giliran player dimodelkan acak
            # Asumsi desain: NPC TIDAK tahu persis aksi player berikutnya, jadi
            # menganggap semua aksi legal player sama mungkin (uniform) dan
            # memilih aksi yang memaksimalkan NILAI HARAPAN (expected value),
            # bukan skenario terburuk seperti Minimax/Alpha-Beta murni.
            total = 0.0
            prob = 1.0 / len(actions) if actions else 0.0
            for a in actions:
                child = TreeNode(a, depth + 1) if node is not None else None
                val = self._search(state.apply_action(a), depth + 1, -math.inf, math.inf, max_depth, mode, eval_fn, action_order, child)
                if child is not None:
                    child.value = val
                    child.prob = prob
                    node.children.append(child)
                total += prob * val
            if node is not None:
                node.value = total
            return total

        else:  # node MIN -- Minimax biasa atau Alpha-Beta
            best = math.inf
            for i, a in enumerate(actions):
                child = TreeNode(a, depth + 1) if node is not None else None
                val = self._search(state.apply_action(a), depth + 1, alpha, beta, max_depth, mode, eval_fn, action_order, child)
                if child is not None:
                    child.value = val
                    node.children.append(child)
                if val < best:
                    best = val
                if mode == MODE_ALPHABETA:
                    beta = min(beta, best)
                    if beta <= alpha:
                        self.pruned_count += len(actions[i + 1:])
                        if node is not None:
                            for remaining in actions[i + 1:]:
                                stub = TreeNode(remaining, depth + 1)
                                stub.pruned = True
                                node.children.append(stub)
                        break  # alpha cutoff
            if node is not None:
                node.value = best
            return best

    def choose_action(self, state, depth=BATTLE_DEFAULT_DEPTH, mode=MODE_ALPHABETA,
                       eval_fn=battle_eval_default, action_order=None, build_tree=True):
        self.nodes_expanded = 0
        self.terminal_count = 0
        self.cutoff_count = 0
        self.pruned_count = 0
        self.root_action_scores = []
        self.last_tree = None

        alpha, beta = -math.inf, math.inf
        best_action = None
        best_score = -math.inf

        root = TreeNode(None, 0, "MAX" if state.turnOwner == NPC else "MIN") if build_tree else None
        if root is not None:
            root.snapshot = _snapshot_of(state)

        # Catatan: di root sendiri SEMUA aksi tetap dicoba (tidak dipangkas) supaya
        # root_action_scores lengkap untuk overlay debug -- pruning hanya terjadi
        # di level yang lebih dalam.
        for a in state.legal_actions(action_order):
            child_state = state.apply_action(a)
            child_node = TreeNode(a, 1) if build_tree else None
            score = self._search(child_state, 1, alpha, beta, depth, mode, eval_fn, action_order, child_node)
            if child_node is not None:
                child_node.value = score
                root.children.append(child_node)
            self.root_action_scores.append((a, score))
            if score > best_score:
                best_score = score
                best_action = a
            if mode == MODE_ALPHABETA:
                alpha = max(alpha, best_score)

        if build_tree:
            root.value = best_score
            root.kind = "internal"
            self.last_tree = root

        return best_action




# =============================================================================
# BAGIAN 8.3 -- ENCOUNTER: TANK MELAWAN BANYAK DRONE + BANTUAN MUSUH
# =============================================================================
# Model murni (tanpa pygame) supaya bisa dipakai game DAN simulasi tuning.
# Tiap drone memilih aksi lewat duel 1-lawan-1 (BattleState) melawan tank,
# sehingga seluruh agen minimax/alpha-beta/expectimax lama tetap dipakai apa adanya.

class Drone:
    """Satu drone musuh di medan battle."""
    __slots__ = ("drone_id", "loadout", "hp", "repair_kits", "defending", "charge")

    def __init__(self, drone_id, loadout):
        self.drone_id = drone_id
        self.loadout = loadout
        self.hp = float(loadout.max_hp)
        self.repair_kits = loadout.repair_kits
        self.defending = False
        self.charge = 0

    def is_alive(self):
        return self.hp > 0

    def is_ready(self):
        """True bila drone ini akan bertindak pada fase drone berikutnya."""
        return self.charge + 1 >= self.loadout.act_interval


class Encounter:
    """Satu pertempuran: satu tank vs banyak drone dengan loadout berbeda.

    Urutan satu ronde: tank bertindak -> tiap drone yang sudah siap bertindak
    -> cek bantuan musuh. Bantuan hanya mungkin muncul setelah ronde
    `reinforce_after` (supaya pertempuran yang berlarut-larut makin berat).
    """

    def __init__(self, params, rng, command=None):
        self.params = params
        self.rng = rng
        # command=None -> bantuan acak (reinforce_chance_pct), dipakai simulasi tuning.
        # command=CommandCenter -> bantuan diputuskan KB + planner (mode game).
        self.command = command
        self.loadouts = build_loadouts(params)
        self.tank_max_hp = params.tank_hp
        self.tank_hp = float(params.tank_hp)
        self.tank_repair_kits = BATTLE_START_REPAIR_KITS
        self.tank_defending = False
        self.drones = []
        self.next_drone_id = 1
        self.round_no = 1
        self.reinforcement_count = 0
        self.damage_by_loadout = {key: 0.0 for key in self.loadouts}
        for _ in range(params.initial_drones):
            self._spawn_drone()

    # ---- kueri ----------------------------------------------------------
    def alive_drones(self):
        return [d for d in self.drones if d.is_alive()]

    def is_over(self):
        return self.tank_hp <= 0 or not self.alive_drones()

    def winner(self):
        """PLAYER / NPC, atau None bila pertempuran belum selesai."""
        if not self.is_over():
            return None
        return NPC if self.tank_hp <= 0 else PLAYER

    def incoming_damage_estimate(self):
        """Total damage maksimal yang akan masuk pada fase drone berikutnya."""
        return sum(d.loadout.damage for d in self.alive_drones() if d.is_ready())

    def projection(self, drone, turn_owner):
        """Duel 1-lawan-1 antara tank dan `drone` (dipakai agen minimax)."""
        return BattleState(
            playerHP=self.tank_hp, npcHP=drone.hp,
            playerRepairKits=self.tank_repair_kits, npcRepairKits=drone.repair_kits,
            playerDefending=self.tank_defending, npcDefending=drone.defending,
            turnOwner=turn_owner, turnIndex=self.round_no,
            playerMaxHP=self.tank_max_hp, npcSpec=drone.loadout,
        )

    # ---- aksi -----------------------------------------------------------
    def play_round(self, action, target_id, chooser):
        """Mainkan satu ronde penuh.

        Args:
            action: ACT_ATTACK / ACT_DEFEND / ACT_REPAIR untuk tank.
            target_id: drone_id yang diserang (diabaikan untuk non-serang).
            chooser: fungsi(BattleState)->aksi, memilih aksi drone non-kamikaze.
        Returns:
            list teks log kejadian ronde ini.
        Raises:
            ValueError: pertempuran sudah selesai, kit habis, atau target tidak valid.
        Kompleksitas: O(D * biaya chooser), D = jumlah drone hidup.
        """
        lines = self.player_turn(action, target_id)
        if self.is_over():
            return lines
        lines += self.drones_turn(chooser)
        if self.is_over():
            return lines
        return lines + self.end_round()

    def player_turn(self, action, target_id):
        if self.is_over():
            raise ValueError("Pertempuran sudah berakhir.")
        if action == ACT_REPAIR and self.tank_repair_kits <= 0:
            raise ValueError("Kit reparasi tank habis.")
        target = self._find_target(target_id) if action == ACT_ATTACK else self.alive_drones()[0]
        new_state = self.projection(target, PLAYER).apply_action(action)
        self._absorb(target, new_state)
        return [self._player_line(action, target)]

    def drones_turn(self, chooser):
        lines = []
        queue = self.alive_drones()
        index = 0
        # while (bukan for+break): berhenti begitu tank hancur, sisa drone tidak perlu bertindak.
        while index < len(queue) and self.tank_hp > 0:
            lines += self._drone_act(queue[index], chooser)
            index += 1
        return lines

    def end_round(self):
        """Naikkan nomor ronde dan putuskan apakah bantuan musuh tiba."""
        self.round_no += 1
        if self.command is not None:
            key, lines = self.command.decide(self)
            if key is None:
                return lines
            drone = self._spawn_drone(key)
            self.reinforcement_count += 1
            return lines + [f"BANTUAN! Drone {drone.loadout.name} #{drone.drone_id} tiba."]
        if not self._should_reinforce():
            return []
        drone = self._spawn_drone()
        self.reinforcement_count += 1
        return [f"BANTUAN! Drone {drone.loadout.name} #{drone.drone_id} tiba."]

    # ---- internal -------------------------------------------------------
    def _spawn_drone(self, key=None):
        if key is None:
            keys = list(LOADOUT_SPAWN_WEIGHTS)
            weights = [LOADOUT_SPAWN_WEIGHTS[k] for k in keys]
            key = self.rng.choices(keys, weights=weights, k=1)[0]
        drone = Drone(self.next_drone_id, self.loadouts[key])
        self.next_drone_id += 1
        self.drones.append(drone)
        return drone

    def _should_reinforce(self):
        if self.round_no <= self.params.reinforce_after:
            return False
        if len(self.alive_drones()) >= MAX_ACTIVE_DRONES:
            return False
        if self.reinforcement_count >= MAX_REINFORCEMENTS:
            return False
        return self.rng.random() * PERCENT_BASE < self.params.reinforce_chance_pct

    def _find_target(self, target_id):
        matches = [d for d in self.alive_drones() if d.drone_id == target_id]
        if not matches:
            raise ValueError(f"Target drone #{target_id} tidak ada atau sudah hancur.")
        return matches[0]

    def _absorb(self, drone, new_state):
        """Salin hasil duel 1-lawan-1 kembali ke tank & drone sungguhan."""
        tank_damage = self.tank_hp - new_state.playerHP
        if tank_damage > 0:
            self.damage_by_loadout[drone.loadout.key] += tank_damage
        self.tank_hp = new_state.playerHP
        self.tank_repair_kits = new_state.playerRepairKits
        self.tank_defending = new_state.playerDefending
        drone.hp = new_state.npcHP
        drone.repair_kits = new_state.npcRepairKits
        drone.defending = new_state.npcDefending

    def _drone_act(self, drone, chooser):
        drone.charge += 1
        if drone.charge < drone.loadout.act_interval:
            return []  # masih mengisi daya; tidak ada kejadian untuk dilaporkan
        drone.charge = 0
        state = self.projection(drone, NPC)
        action = ACT_ATTACK if drone.loadout.suicide else chooser(state)
        if action not in (ACT_ATTACK, ACT_DEFEND, ACT_REPAIR):
            raise ValueError(f"Aksi drone tidak dikenal: {action!r}")
        self._absorb(drone, state.apply_action(action))
        return [self._drone_line(drone, action)]

    def _player_line(self, action, target):
        if action == ACT_ATTACK:
            return f"Tank: Serang #{target.drone_id} {target.loadout.name} (HP {max(0, target.hp):.0f})"
        return f"Tank: {ACTION_LABELS[action]} (HP {max(0, self.tank_hp):.0f})"

    def _drone_line(self, drone, action):
        label = "MELEDAK" if drone.loadout.suicide and action == ACT_ATTACK else ACTION_LABELS[action]
        return f"#{drone.drone_id} {drone.loadout.name}: {label} (HP tank {max(0, self.tank_hp):.0f})"


# =============================================================================
# BAGIAN 8.4 -- PROYEKSI & SIMULASI DUEL UNTUK AGEN LLM (tanpa pygame)
# =============================================================================
def damage_race(state, first):
    """Proyeksi untuk agen LLM: drone melakukan `first`, lalu tiap ronde tank menyerang
    drone ini dan drone membalas: REPAIR bila serangan tank berikutnya akan
    menghancurkannya dan kit masih ada, selain itu ATTACK. Berhenti bila salah satu hancur.

    Returns (total damage ke tank, jumlah ronde, tank hancur?). Asumsi terburuk bagi
    drone: tank selalu menargetkan drone ini dan tidak reparasi."""
    s, rounds = state.apply_action(first), 1
    while not s.is_terminal() and rounds < 60:
        s = s.apply_action(ACT_ATTACK)          # giliran tank
        if s.is_terminal():
            break
        doomed = s.npcHP <= ATTACK_DAMAGE and s.npcRepairKits > 0 and not s.npcSpec.suicide
        s, rounds = s.apply_action(ACT_REPAIR if doomed else ACT_ATTACK), rounds + 1
    return state.playerHP - max(0.0, s.playerHP), rounds, s.playerHP <= 0


def battle_situation(state, drones_alive):
    """Duel 1-lawan-1 -> dict polos untuk agen LLM (dibaca llm_agents.describe).

    Nomor ronde sengaja tidak dimasukkan supaya state yang sama di ronde lain
    tetap kena cache Operator Drone."""
    spec = state.npcSpec
    return {
        "loadout": spec.name, "drone_hp": round(state.npcHP, 1), "drone_max_hp": spec.max_hp,
        "drone_kits": state.npcRepairKits, "drone_damage": spec.damage, "drone_pierce": spec.pierce,
        "drone_defending": state.npcDefending,
        "tank_hp": round(state.playerHP, 1), "tank_max_hp": state.playerMaxHP,
        "tank_kits": state.playerRepairKits, "tank_defending": state.playerDefending,
        "tank_damage": ATTACK_DAMAGE, "defend_reduction": DEFEND_REDUCTION,
        "repair_heal": REPAIR_HEAL_AMOUNT, "drones_alive": drones_alive,
        "legal": state.legal_actions(),
        "proyeksi": {a: [round(d, 1), r] for a in state.legal_actions() for d, r, _ in [damage_race(state, a)]},
    }


def battle_simulator(state):
    """Tool `simulasi_aksi` untuk agen LLM: dry-run satu aksi drone dari duel `state`.

    Memakai apply_action() yang sama dengan Minimax (state tidak dimutasi), lalu
    proyeksi damage_race(): berapa total damage drone ini ke tank sebelum hancur, dan
    nilai Alpha-Beta aksi itu (komputasi presisi sebagai tool, Materi 10)."""
    minimax = MinimaxAgent()
    best = minimax.choose_action(state, build_tree=False)
    scores = dict(minimax.root_action_scores)

    def simulate(aksi):
        after = state.apply_action(aksi)
        text = (f"Setelah {aksi}: HP drone {max(0, after.npcHP):.0f}/{state.npcSpec.max_hp}, "
                f"kit drone {after.npcRepairKits}, HP tank {max(0, after.playerHP):.0f}/{state.playerMaxHP} "
                f"(damage ke tank sekarang: {state.playerHP - max(0, after.playerHP):.0f}).")
        if after.playerHP <= 0:
            return text + " Tank HANCUR, drone menang."
        if after.npcHP <= 0:
            return text + " Drone ikut hancur."
        total, rounds, tank_dead = damage_race(state, aksi)
        return text + (f" Proyeksi bila setelah ini drone ATTACK (REPAIR saat nyaris hancur) dan tank terus "
                       f"menyerang drone ini: "
                       f"total damage ke tank {total:.0f} dalam {rounds} ronde"
                       + (", tank HANCUR." if tank_dead else ", lalu drone hancur.")
                       + f" Nilai Alpha-Beta aksi ini: {scores[aksi]:.0f} (lebih tinggi lebih baik bagi drone; "
                       f"terbaik menurut Alpha-Beta: {best}).")
    return simulate


