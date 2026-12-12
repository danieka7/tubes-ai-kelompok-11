"""Tank vs Drone Simulasi Ukraina -- modul battle_ui.

BAGIAN 11 -- VISUALISASI & KONTROL MODE BATTLE
"""
import math
import random
import threading
import time

import pygame

from llm import llm_agents                   # Paket 4: Operator Drone (multi-agent) + Agen Pelatih
from llm.llm_client import LLMError
from interface import ui
from interface.ui import BATTLE_AREA_MARGIN, BOARD_Y, Button, COLORS, draw_kb_overlay, wrap_text
from combat.battle import (
    ACT_ATTACK, ACT_DEFEND, ACT_REPAIR, ACTION_LABELS, ACTION_ORDERS, BATTLE_ACTION_H,
    BATTLE_ACTION_TOP, BATTLE_DEFAULT_DEPTH, BATTLE_LOG_MAX, battle_simulator, battle_situation,
    Encounter, EVAL_FUNCTIONS, LOCAL_MODES, MAX_ACTIVE_DRONES, MinimaxAgent, MODE_ALPHABETA,
    MODE_ANNEAL, MODE_EXPECTIMAX, MODE_HILL, MODE_LLM, MODE_MINIMAX, NPC, PLAYER, ROSTER_BAR_H,
    ROSTER_BAR_W, ROSTER_BAR_X, ROSTER_ROW_H, ROSTER_TAG_X, ROSTER_TOP, TUNED_PARAMS,
)
from combat.npc_local_search import (
    ADVERSARIAL_EXPERIMENT_HEADERS, EXPERIMENT_SEED, LOCAL_DEFAULT_HORIZON,
    LOCAL_EXPERIMENT_HEADERS, LocalSearchAgent,
)
from reasoning.kb import KbTrace
from reasoning.command import COMMAND_KB, CommandCenter


# =============================================================================
# BAGIAN 11 -- VISUALISASI & KONTROL MODE BATTLE
# =============================================================================
# -----------------------------------------------------------------------
# Visualisasi pohon pencarian (debug): layout + gambar TreeNode sebagai
# kotak-kotak yang terhubung garis, mirip diagram pohon minimax di textbook.
# Kedalaman yang digambar (vis_depth) sengaja dibatasi terpisah dari
# kedalaman pencarian sesungguhnya (bisa sampai 6) supaya tetap terbaca --
# node di batas vis_depth yang masih punya anak diberi label "+N cabang...".
# Ukuran node dan jarak antar-baris menyesuaikan tinggi area, dan kedalaman
# tampil diturunkan otomatis bila lebar/tinggi area tidak cukup, sehingga
# pohon selalu utuh walau jendela tidak full screen.
# -----------------------------------------------------------------------
TREE_ROW_GAP = 60              # jarak antar-baris maksimum (saat area lega)
TREE_NODE_H = 34               # tinggi node maksimum
TREE_MIN_NODE_H = 30           # tinggi node minimum; dua baris teks font 12 masih muat
TREE_MIN_ROW_SPACING = 6       # celah minimum antar-baris node agar garis tetap terlihat
TREE_MARGIN_X = 40
TREE_TOP_PADDING = 20
TREE_BOTTOM_RESERVED = 36      # ruang bawah: label "+N cabang" (14) + hint/catatan (18) + cadangan
TREE_MIN_NODE_W = 30
TREE_NODE_GAP_X = 12


def _tree_visible_children(node, vis_depth):
    if node.depth >= vis_depth:
        return []
    return node.children


def _tree_count_leaves(node, vis_depth):
    children = _tree_visible_children(node, vis_depth)
    if not children:
        return 1
    return sum(_tree_count_leaves(c, vis_depth) for c in children)


def _tree_fit_vertical(depth, area_h):
    """Cari ukuran node & jarak baris agar pohon `depth` tingkat muat di tinggi `area_h`.

    Node dicoba dari ukuran terbesar dulu, lalu diperkecil ke minimum. Ini
    menghindari pengurangan kedalaman tampilan kalau cukup dengan memperkecil
    jarak antar-baris.

    Args:
        depth: jumlah tingkat di bawah root yang akan digambar (>= 1).
        area_h: tinggi area gambar pohon dalam piksel.

    Returns:
        (node_h, row_gap) jika muat, atau None jika tidak muat.

    Kompleksitas: O(1) waktu dan memori.
    """
    usable = area_h - TREE_TOP_PADDING - TREE_BOTTOM_RESERVED
    for node_h in (TREE_NODE_H, TREE_MIN_NODE_H):
        row_gap = (usable - node_h) / depth
        if row_gap >= node_h + TREE_MIN_ROW_SPACING:
            return node_h, min(TREE_ROW_GAP, row_gap)
    return None


def _tree_best_fit_depth(root, requested_depth, max_leaves, area_h):
    """Turunkan kedalaman tampilan sampai pohon muat DI LEBAR maupun DI TINGGI area.

    Args:
        root: TreeNode akar pohon.
        requested_depth: kedalaman tampilan yang diminta pengguna.
        max_leaves: jumlah daun maksimum yang muat di lebar area.
        area_h: tinggi area gambar pohon dalam piksel.

    Returns:
        (depth, node_h, row_gap) -- kedalaman efektif beserta ukuran vertikalnya.

    Kompleksitas: O(D * N) waktu (D = kedalaman diminta, N = jumlah node
    tercatat, karena tiap percobaan menghitung daun), O(D) memori rekursi.
    """
    depth = max(1, min(requested_depth, root.depth + 6))
    while depth > 1 and (
        _tree_count_leaves(root, depth) > max_leaves
        or _tree_fit_vertical(depth, area_h) is None
    ):
        depth -= 1

    # Fallback untuk area yang sangat pendek: depth 1 dengan ukuran terkecil,
    # agar tetap ada gambar alih-alih error.
    layout = _tree_fit_vertical(depth, area_h) or (TREE_MIN_NODE_H, TREE_MIN_NODE_H + TREE_MIN_ROW_SPACING)
    return depth, layout[0], layout[1]


def _tree_assign_positions(node, vis_depth, node_w, gap, leaf_counter,
                            origin_x, origin_y, node_h, row_gap):
    node.y = origin_y + node_h / 2.0 + node.depth * row_gap
    children = _tree_visible_children(node, vis_depth)
    if not children:
        node.x = origin_x + leaf_counter[0] * (node_w + gap) + node_w / 2.0
        leaf_counter[0] += 1
        return node.x
    xs = [
        _tree_assign_positions(c, vis_depth, node_w, gap, leaf_counter, origin_x, origin_y, node_h, row_gap)
        for c in children
    ]
    node.x = sum(xs) / len(xs)
    return node.x


MODE_LABELS = {
    MODE_MINIMAX: "Minimax", MODE_ALPHABETA: "Alpha-Beta", MODE_EXPECTIMAX: "Expectimax",
    MODE_HILL: "Hill Climbing", MODE_ANNEAL: "Simulated Annealing", MODE_LLM: "Multi-Agent (LLM)",
}
KIND_LABELS = {"terminal": "terminal (utility)", "cutoff": "cutoff (evaluasi)", "internal": "internal"}


def _draw_node_tooltip(screen, fonts, node, mouse_pos):
    """Panel debug: detail satu node pohon saat mouse diarahkan ke sana --
    action, pemilik (MAX/MIN/CHANCE), kedalaman, jenis node, nilai, DAN
    snapshot state (HP/kit reparasi/status bertahan) di titik itu."""
    font = fonts["small"]
    lines = []
    label = ACTION_LABELS.get(node.action, node.action or "ROOT")
    if node.pruned:
        lines.append((f"{label}  (DIPANGKAS alpha-beta)", COLORS["danger"]))
    else:
        owner_txt = {"MAX": "MAX (giliran NPC)", "MIN": "MIN (giliran Player)", "CHANCE": "CHANCE (Expectimax)"}.get(node.owner, "?")
        lines.append((f"Aksi: {label}", COLORS["text_cream"]))
        lines.append((f"Pemilik node: {owner_txt}", COLORS["text_dim"]))
        lines.append((f"Kedalaman: {node.depth}   Jenis: {KIND_LABELS.get(node.kind, node.kind)}", COLORS["text_dim"]))
        val_txt = f"{node.value:.2f}" if node.value is not None else "?"
        if node.prob is not None:
            val_txt += f"   (p={node.prob:.2f})"
        lines.append((f"Nilai: {val_txt}", COLORS["accent_hover"]))
        if node.snapshot:
            php, nhp, prep, nrep, pdef, ndef, tidx = node.snapshot
            lines.append((f"HP Player/NPC: {int(php)} / {int(nhp)}   Giliran ke-{tidx}", COLORS["text_dim"]))
            lines.append((
                f"Reparasi P/N: {prep}/{nrep}   Bertahan P:{'Y' if pdef else 'n'} N:{'Y' if ndef else 'n'}",
                COLORS["text_dim"],
            ))

    pad = 8
    w = max(font.size(t)[0] for t, _ in lines) + pad * 2
    h = len(lines) * 15 + pad * 2
    x, y = mouse_pos[0] + 14, mouse_pos[1] + 14
    x = min(x, screen.get_width() - w - 4)
    y = min(y, screen.get_height() - h - 4)
    box = pygame.Rect(x, y, w, h)
    pygame.draw.rect(screen, (16, 24, 13), box, border_radius=6)
    pygame.draw.rect(screen, COLORS["accent"], box, width=1, border_radius=6)
    for i, (text, color) in enumerate(lines):
        t = font.render(text, True, color)
        screen.blit(t, (box.x + pad, box.y + pad + i * 15))


def draw_search_tree(screen, fonts, root, vis_depth, area, mouse_pos=None):
    """Gambar pohon pencarian NPC (root = TreeNode) di dalam `area` (pygame.Rect).

    Kedalaman tampilan, tinggi node, dan jarak antar-baris disesuaikan otomatis
    dengan lebar DAN tinggi `area`, sehingga pohon selalu utuh walau jendela
    tidak full screen. Kalau `mouse_pos` berada di atas sebuah node, node itu
    disorot dan detailnya ditampilkan lewat tooltip (panel debug pohon).
    """
    font_small = fonts["small"]

    if root is None:
        t = fonts["ui"].render("Belum ada pohon pencarian -- tunggu NPC mengambil keputusan.", True, COLORS["text_dim"])
        screen.blit(t, (area.x + 20, area.y + 20))
        return

    avail_w = max(200, area.w - 2 * TREE_MARGIN_X)
    max_leaves = max(1, avail_w // (TREE_MIN_NODE_W + TREE_NODE_GAP_X))
    eff_depth, node_h, row_gap = _tree_best_fit_depth(root, vis_depth, max_leaves, area.h)

    leaves = _tree_count_leaves(root, eff_depth)
    node_w = int(max(TREE_MIN_NODE_W, min(96, avail_w / leaves - TREE_NODE_GAP_X)))

    leaf_counter = [0]
    _tree_assign_positions(
        root, eff_depth, node_w, TREE_NODE_GAP_X, leaf_counter,
        area.x + TREE_MARGIN_X, area.y + TREE_TOP_PADDING, node_h, row_gap,
    )

    show_text = node_w >= 40
    hover_node = [None]

    def draw_edges(node):
        for c in _tree_visible_children(node, eff_depth):
            col = (80, 100, 64) if not c.pruned else (66, 58, 52)
            pygame.draw.line(
                screen, col,
                (node.x, node.y + node_h / 2), (c.x, c.y - node_h / 2),
                1,
            )
            draw_edges(c)

    draw_edges(root)

    def draw_node(node):
        rect = pygame.Rect(0, 0, node_w, node_h)
        rect.center = (int(node.x), int(node.y))
        is_hover = mouse_pos is not None and rect.collidepoint(mouse_pos)
        if is_hover:
            hover_node[0] = node

        if node.pruned:
            bg, border = (38, 44, 34), (110, 70, 62)
        elif node.owner == "MAX":
            bg, border = (46, 39, 30), COLORS["drone"]
        elif node.owner == "CHANCE":
            bg, border = (42, 34, 46), (150, 110, 200)
        else:
            bg, border = (32, 52, 30), COLORS["tank"]
        pygame.draw.rect(screen, bg, rect, border_radius=6)
        width = (3 if is_hover else 2) if node.kind == "terminal" else (2 if is_hover else 1)
        pygame.draw.rect(screen, (COLORS["accent_hover"] if is_hover else border), rect, width=width, border_radius=6)

        if show_text:
            label = ACTION_LABELS.get(node.action, node.action or "ROOT")
            if node.pruned:
                t1 = font_small.render(label, True, (150, 120, 110))
                t2 = font_small.render("(prune)", True, (130, 105, 98))
            else:
                val_txt = f"{node.value:.1f}" if node.value is not None else "?"
                t1 = font_small.render(label, True, COLORS["text_cream"])
                t2 = font_small.render(val_txt, True, COLORS["text_dim"])
            screen.blit(t1, t1.get_rect(center=(rect.centerx, rect.centery - 7)))
            screen.blit(t2, t2.get_rect(center=(rect.centerx, rect.centery + 7)))

        if not node.pruned and node.depth == eff_depth and node.children:
            more = font_small.render(f"+{len(node.children)} cabang...", True, COLORS["text_dim"])
            screen.blit(more, (rect.centerx - more.get_width() // 2, rect.bottom + 2))

        for c in _tree_visible_children(node, eff_depth):
            draw_node(c)

    draw_node(root)

    if eff_depth < vis_depth:
        note = font_small.render(
            f"(kedalaman tampil diturunkan otomatis ke {eff_depth} dari {vis_depth} agar tetap terbaca)",
            True, COLORS["text_dim"],
        )
        screen.blit(note, (area.x + TREE_MARGIN_X, area.bottom - 18))
    else:
        hint = font_small.render("Arahkan mouse ke sebuah node untuk lihat detail (debug).", True, COLORS["text_dim"])
        screen.blit(hint, (area.x + TREE_MARGIN_X, area.bottom - 18))

    if hover_node[0] is not None:
        _draw_node_tooltip(screen, fonts, hover_node[0], mouse_pos)


# -----------------------------------------------------------------------
# Visualisasi local search: grafik konvergensi (skor rencana yang dipegang vs
# skor terbaik per iterasi) + rencana terbaik per ronde. Menggantikan pohon
# pencarian saat mode NPC adalah Hill Climbing / Simulated Annealing.
# -----------------------------------------------------------------------
LOCAL_CHART_HEIGHT_RATIO = 0.45   # porsi tinggi area untuk grafik
LOCAL_CHART_MIN_HEIGHT = 70
LOCAL_CHART_LEFT_MARGIN = 52      # ruang label sumbu-Y
LOCAL_CHART_MIN_SPAN = 1.0        # cegah pembagian nol saat semua skor sama
LOCAL_CHART_TOP_OFFSET = 24       # ruang legenda di atas grafik
LOCAL_CHART_INSET = 1             # garis tepi grafik 1 px, supaya polyline tidak menimpanya
LOCAL_CHART_LINE_WIDTH = 2
LOCAL_CAPTION_GAP = 2
LOCAL_VIEW_LINE_H = 16
LOCAL_VIEW_SECTION_GAP = 6
LOCAL_VIEW_MESSAGE_OFFSET = 20
LOCAL_LEGEND_SWATCH = 10
LOCAL_LEGEND_SWATCH_TOP = 3
LOCAL_LEGEND_TEXT_GAP = 16
LOCAL_LEGEND_ITEM_GAP = 14
LOCAL_VIEW_BG = (20, 29, 17)


def _chart_points(trace, rect, low, high):
    """Ubah deret skor menjadi titik layar polyline di dalam `rect`.

    Kompleksitas: waktu O(n), memori O(n).
    """
    span = max(high - low, LOCAL_CHART_MIN_SPAN)
    last = max(1, len(trace) - 1)
    usable_w = rect.w - LOCAL_CHART_INSET
    usable_h = rect.h - 2 * LOCAL_CHART_INSET
    return [
        (rect.x + usable_w * index / last, rect.bottom - LOCAL_CHART_INSET - usable_h * (value - low) / span)
        for index, value in enumerate(trace)
    ]


def _plan_lines(agent):
    """Teks rencana terbaik per ronde, mis. 'Putaran +0: Serang'.

    Kompleksitas: waktu O(horizon), memori O(horizon).
    """
    return [f"Putaran +{offset}: {ACTION_LABELS[kind]}" for offset, kind in enumerate(agent.best_plan)]


def _draw_chart_legend(screen, fonts, area):
    legend_x = area.x
    for label, color in (("skor rencana yang dipegang", COLORS["drone"]), ("skor terbaik", COLORS["accent_hover"])):
        pygame.draw.rect(
            screen, color,
            (legend_x, area.y + LOCAL_LEGEND_SWATCH_TOP, LOCAL_LEGEND_SWATCH, LOCAL_LEGEND_SWATCH),
            border_radius=2,
        )
        text = fonts["small"].render(label, True, COLORS["text_dim"])
        screen.blit(text, (legend_x + LOCAL_LEGEND_TEXT_GAP, area.y))
        legend_x += LOCAL_LEGEND_TEXT_GAP + text.get_width() + LOCAL_LEGEND_ITEM_GAP


def _draw_convergence_chart(screen, fonts, agent, area):
    """Gambar grafik konvergensi; kembalikan koordinat Y tepat di bawah grafik."""
    font_small = fonts["small"]
    _draw_chart_legend(screen, fonts, area)

    chart = pygame.Rect(
        area.x + LOCAL_CHART_LEFT_MARGIN, area.y + LOCAL_CHART_TOP_OFFSET,
        area.w - LOCAL_CHART_LEFT_MARGIN, max(LOCAL_CHART_MIN_HEIGHT, int(area.h * LOCAL_CHART_HEIGHT_RATIO)),
    )
    pygame.draw.rect(screen, LOCAL_VIEW_BG, chart, border_radius=4)
    pygame.draw.rect(screen, COLORS["panel_border"], chart, width=1, border_radius=4)

    low = min(min(agent.current_trace), min(agent.best_trace))
    high = max(max(agent.current_trace), max(agent.best_trace))
    screen.blit(font_small.render(f"{high:.0f}", True, COLORS["text_dim"]), (area.x, chart.y))
    screen.blit(font_small.render(f"{low:.0f}", True, COLORS["text_dim"]), (area.x, chart.bottom - LOCAL_VIEW_LINE_H))

    for trace, color in ((agent.current_trace, COLORS["drone"]), (agent.best_trace, COLORS["accent_hover"])):
        points = _chart_points(trace, chart, low, high)
        if len(points) >= 2:
            pygame.draw.lines(screen, color, False, points, LOCAL_CHART_LINE_WIDTH)

    caption = f"iterasi 1 .. {len(agent.best_trace)}"
    screen.blit(font_small.render(caption, True, COLORS["text_dim"]), (chart.x, chart.bottom + LOCAL_CAPTION_GAP))
    return chart.bottom + LOCAL_CAPTION_GAP + LOCAL_VIEW_LINE_H + LOCAL_VIEW_SECTION_GAP


def draw_local_search_view(screen, fonts, agent, area):
    """Gambar hasil keputusan local search terakhir di dalam `area` (pygame.Rect).

    Kompleksitas: waktu O(n + horizon), n = jumlah iterasi tercatat.
    """
    if not agent.best_trace:
        text = fonts["ui"].render(
            "Belum ada rencana local search -- tunggu NPC mengambil keputusan.", True, COLORS["text_dim"],
        )
        screen.blit(text, (area.x + LOCAL_VIEW_MESSAGE_OFFSET, area.y + LOCAL_VIEW_MESSAGE_OFFSET))
        return

    y = _draw_convergence_chart(screen, fonts, agent, area)
    title = f"Rencana terbaik {agent.root_state.npcSpec.name} (aksi per putaran):"
    screen.blit(fonts["ui_bold"].render(title, True, COLORS["text_dim"]), (area.x, y))
    y += LOCAL_VIEW_LINE_H + LOCAL_VIEW_SECTION_GAP

    max_lines = max(0, (area.bottom - y) // LOCAL_VIEW_LINE_H)
    for line in _plan_lines(agent)[:max_lines]:
        screen.blit(fonts["small"].render(line, True, COLORS["text_cream"]), (area.x, y))
        y += LOCAL_VIEW_LINE_H


# Jarak vertikal panel kontrol kanan (mode Battle). Sebelumnya label tiap
# baris tombol digambar cuma 16px di atas barisnya sendiri, padahal jarak
# antar-grup tombol cuma 6px -- akibatnya label baris berikutnya tertindih
# tombol baris sebelumnya ("tulisan menyatu dengan tombol"). Konstanta di
# bawah memberi ruang yang cukup supaya tiap label selalu berada di celah
# kosong, bukan di atas tombol lain.
ROW_LABEL_OFFSET = 16    # jarak label digambar di atas baris tombolnya sendiri
ROW_GROUP_GAP = 16       # jarak ekstra antar-grup tombol, di luar gap internal baris
FIRST_ROW_TOP_PADDING = 60  # jarak baris tombol pertama dari atas area (di bawah judul)


def _make_option_row(x, y, width, items, height=26, gap=6, cols=None):
    """items: list of (label, callback). Bikin satu baris tombol pilihan
    (BUKAN toggle -- masing-masing tombol memilih SATU nilai spesifik,
    disorot lewat .primary saat itu yang aktif). Kalau jumlah item > cols,
    dibungkus ke baris berikutnya. Mengembalikan (list_of_Button, y_berikutnya)."""
    buttons = []
    n = len(items)
    if n == 0:
        return buttons, y
    if cols is None or n <= cols:
        w = (width - gap * (n - 1)) / n
        for i, (label, cb) in enumerate(items):
            buttons.append(Button((x + i * (w + gap), y, w, height), label, cb))
        return buttons, y + height + gap
    rows = math.ceil(n / cols)
    idx = 0
    cur_y = y
    for _ in range(rows):
        row_items = items[idx: idx + cols]
        m = len(row_items)
        w = (width - gap * (m - 1)) / m
        for i, (label, cb) in enumerate(row_items):
            buttons.append(Button((x + i * (w + gap), cur_y, w, height), label, cb))
        idx += cols
        cur_y += height + gap
    return buttons, cur_y


class BattleController:
    """Mesin giliran mode battle:
    input player (lewat tombol) -> apply -> cek terminal ->
    giliran NPC lewat MinimaxAgent (Minimax/Alpha-Beta/Expectimax, dipilih
    lewat tombol) -> apply -> cek terminal -> ulang.

    Semua parameter (algoritma, fungsi evaluasi, urutan aksi, kedalaman,
    kedalaman pohon yang digambar, tampilan pohon/tabel eksperimen) dipilih
    lewat tombol khusus -- tidak ada toggle keyboard."""

    def __init__(self, game):
        self.game = game
        self.enc = Encounter(TUNED_PARAMS, random.Random(),
                             command=CommandCenter(self.game.grid, self.game.tank))
        self.target_id = None
        self.agent = MinimaxAgent()
        self.local_agent = LocalSearchAgent()
        self.cmd_scroll = 0
        self.cmd_max_scroll = 0
        self.canvas_rect = pygame.Rect(0, 0, 0, 0)

        self.depth = BATTLE_DEFAULT_DEPTH
        self.horizon = LOCAL_DEFAULT_HORIZON
        self.mode = MODE_ALPHABETA
        self.eval_key = "seimbang"
        self.order_key = "default"
        self.tree_vis_depth = 2
        self.view = "tree"  # 'tree' | 'experiment' | 'komando'

        self.awaiting_player = True
        self.log = [f"Battle dimulai! {len(self.enc.drones)} drone menyerang. Klik drone untuk memilih target."]
        self.result_text = None
        self.last_npc_action = None

        self.experiment_rows = []   # [(label, res_tuple_or_None), ...]
        self.experiment_headers = ADVERSARIAL_EXPERIMENT_HEADERS
        self.experiment_note = ""

        # Papan skor ulangan: tetap ada selama sesi battle ini (tidak direset
        # oleh restart_battle), hanya hilang kalau kembali ke eksplorasi.
        self.round_no = 1
        self.player_wins = 0
        self.npc_wins = 0

        # Dev Mode: ubah HP / kit reparasi kedua pihak secara instan, untuk
        # menguji skenario tertentu (mis. HP kritis, kit reparasi habis)
        # tanpa harus memainkannya sampai ke sana secara manual.
        self.dev_mode = False

        # Paket 4 (LLM): ronde mode Multi-Agent dijalankan di thread terpisah
        # supaya layar tidak membeku selama Operator Drone berdiskusi.
        self.council = llm_agents.OperatorDrone()
        self.briefing = llm_agents.load_briefing()
        self.council_lines = []     # transkrip operator ronde terakhir: [(gaya, teks), ...]
        self.trace = []             # log battle lengkap untuk Agen Pelatih
        self._round_notes = []
        self.llm_used = False
        self.coach_result = None    # None | {"status": "running"|"done"|"error", ...}
        self.busy = False
        self._fresh_transcript = False
        self._round_results = []    # [(encounter, baris log)] hasil worker thread

        self._build_buttons()

    # ------------------------------------------------------------------
    # SETUP TOMBOL
    # ------------------------------------------------------------------
    def _build_buttons(self):
        area = pygame.Rect(BATTLE_AREA_MARGIN, BOARD_Y, ui.SCREEN_W - 2 * BATTLE_AREA_MARGIN,
                            ui.SCREEN_H - BOARD_Y - BATTLE_AREA_MARGIN)
        self.area = area

        left_w = 300
        self.left_x = area.x + 20
        self.left_w = left_w
        self.right_x = self.left_x + left_w + 20
        self.right_w = area.w - left_w - 60

        # ---- Tombol aksi player (kiri) ----
        act_y = area.y + BATTLE_ACTION_TOP
        act_h = BATTLE_ACTION_H
        self.btn_attack = Button((self.left_x, act_y, self.left_w, act_h),
                                  "[Serang]", lambda: self.on_player_action(ACT_ATTACK))
        self.btn_defend = Button((self.left_x, act_y + act_h + 8, self.left_w, act_h),
                                  "[Bertahan]", lambda: self.on_player_action(ACT_DEFEND))
        self.btn_repair = Button((self.left_x, act_y + 2 * (act_h + 8), self.left_w, act_h),
                                  "[Reparasi]", lambda: self.on_player_action(ACT_REPAIR))
        self.player_buttons = [self.btn_attack, self.btn_defend, self.btn_repair]
        # Tombol konfirmasi kembali ke mode eksplorasi. Posisinya sama dengan
        # tombol [Serang] karena saat battle selesai, tombol aksi disembunyikan
        # dan digantikan tombol ini. enabled=False supaya tidak bisa diklik
        # sebelum pertempuran berakhir.
        self.btn_return = Button(
            (self.left_x, act_y + act_h + 8, self.left_w, act_h),
            "Kembali ke Mode Eksplorasi",
            self.on_return_to_explore,
            enabled=False,
        )
        # Tombol ulang setelah battle selesai (slot paling atas, menonjol).
        self.btn_rematch = Button(
            (self.left_x, act_y, self.left_w, act_h),
            "Ulangi Pertarungan",
            self.restart_battle,
            primary=True,
            enabled=False,
        )
        # Tombol kecil yang selalu tersedia, juga di tengah battle.
        self.btn_restart_small = Button(
            (self.left_x + self.left_w - 110, self.btn_repair.rect.bottom + 14, 110, 22),
            "Mulai Ulang",
            self.restart_battle,
        )

        # ---- Dev Mode (kiri-bawah): ubah HP & kit reparasi secara instan ----
        # Diberi jangkar dari area.bottom (bukan dari bawah log) supaya
        # posisinya tetap stabil walau jumlah baris log berubah-ubah.
        dev_h = 176
        dev_y = area.bottom - dev_h
        self.dev_y = dev_y
        self.btn_dev_toggle = Button((self.left_x, dev_y, self.left_w, 24),
                                      "Dev Mode: NONAKTIF", self.toggle_dev_mode)
        row_y = dev_y + 24 + 20  # +20 utk baris label "MODE DEV -- ..."
        btn_w = (self.left_w - 3 * 6) // 4

        def hp_row(y, owner):
            btns = []
            for i, delta in enumerate((-10, -1, 1, 10)):
                sign = "+" if delta > 0 else ""
                bx = self.left_x + i * (btn_w + 6)
                btns.append(Button((bx, y, btn_w, 22), f"{sign}{delta} HP",
                                    lambda d=delta, o=owner: self.dev_adjust_hp(o, d)))
            return btns

        def kit_row(y, owner):
            half_w = (self.left_w - 6) // 2
            return [
                Button((self.left_x, y, half_w, 22), "-1 Kit", lambda o=owner: self.dev_adjust_kit(o, -1)),
                Button((self.left_x + half_w + 6, y, half_w, 22), "+1 Kit", lambda o=owner: self.dev_adjust_kit(o, 1)),
            ]

        self.dev_btns_tank_hp = hp_row(row_y, PLAYER)
        row_y += 22 + 6
        self.dev_btns_tank_kit = kit_row(row_y, PLAYER)
        row_y += 22 + 14
        self.dev_btns_drone_hp = hp_row(row_y, NPC)
        row_y += 22 + 6
        self.dev_btns_drone_kit = kit_row(row_y, NPC)

        self.dev_adjust_buttons = (
            self.dev_btns_tank_hp + self.dev_btns_tank_kit +
            self.dev_btns_drone_hp + self.dev_btns_drone_kit
        )

        # ---- Panel kontrol kanan: algoritma / eval / urutan / depth / view ----
        # Tiap baris tombol diberi ROW_GROUP_GAP ekstra setelahnya supaya
        # label baris berikutnya (digambar ROW_LABEL_OFFSET di atas tombol,
        # lihat draw_combined) selalu jatuh di ruang kosong, bukan menindih
        # tombol baris sebelumnya.
        x, w = self.right_x, self.right_w
        y = area.y + FIRST_ROW_TOP_PADDING

        self.row_mode, y = _make_option_row(x, y, w, [
            ("Hill Climbing", lambda: self.set_mode(MODE_HILL)),
            ("Simulated Annealing", lambda: self.set_mode(MODE_ANNEAL)),
            ("Minimax", lambda: self.set_mode(MODE_MINIMAX)),
            ("Alpha-Beta", lambda: self.set_mode(MODE_ALPHABETA)),
            ("Expectimax", lambda: self.set_mode(MODE_EXPECTIMAX)),
            ("Multi-Agent (LLM)", lambda: self.set_mode(MODE_LLM)),
        ], cols=3)
        y += ROW_GROUP_GAP

        self.row_eval, y = _make_option_row(x, y, w, [
            (label, (lambda k=key: self.set_eval(k))) for key, (_, label) in EVAL_FUNCTIONS.items()
        ], cols=4)
        y += ROW_GROUP_GAP

        self.row_order, y = _make_option_row(x, y, w, [
            ("Serang dulu", lambda: self.set_order("default")),
            ("Bertahan dulu", lambda: self.set_order("bertahan_dulu")),
            ("Reparasi dulu", lambda: self.set_order("reparasi_dulu")),
        ])
        y += ROW_GROUP_GAP

        self.row_depth, y = _make_option_row(x, y, w, [
            (str(d), (lambda dd=d: self.set_depth(dd))) for d in range(1, 7)
        ], height=24, cols=6)
        y += ROW_GROUP_GAP

        self.row_tree_depth, y = _make_option_row(x, y, w, [
            (str(d), (lambda dd=d: self.set_tree_depth(dd))) for d in range(1, 7)
        ], height=24, cols=6)
        y += ROW_GROUP_GAP

        self.row_view, y = _make_option_row(x, y, w, [
            ("Pohon Pencarian", lambda: self.set_view("tree")),
            ("Tabel Eksperimen", lambda: self.set_view("experiment")),
            ("Komando (KB)", lambda: self.set_view("komando")),
        ])
        y += ROW_GROUP_GAP

        self.btn_experiment = Button((x, y, w, 30), "Jalankan Eksperimen", self.on_run_experiment, primary=True)
        y += 30 + 10

        self.debug_y = y
        self.debug_h = 92
        self.canvas_y = self.debug_y + self.debug_h + 10  # area pohon / tabel mulai di sini
        self._sync_view_labels()

    def all_buttons(self):
        return (
            self.player_buttons + [self.btn_rematch, self.btn_return, self.btn_restart_small] +
            self.row_mode + self.row_eval + self.row_order +
            self.row_depth + self.row_tree_depth + self.row_view + [self.btn_experiment] +
            [self.btn_dev_toggle] + self.dev_adjust_buttons
        )

    # ------------------------------------------------------------------
    # SETTER (dipanggil tombol -- memilih SATU nilai, bukan toggle)
    # ------------------------------------------------------------------
    def is_local_mode(self):
        """True kalau algoritma NPC yang dipilih adalah local search."""
        return self.mode in LOCAL_MODES

    def search_depth(self):
        """Nilai yang diatur tombol 1-6: horizon rencana (local search) atau MAX_DEPTH (adversarial)."""
        return self.horizon if self.is_local_mode() else self.depth

    def _sync_view_labels(self):
        """Label tombol tampilan pertama mengikuti algoritma: grafik konvergensi atau pohon."""
        self.row_view[0].label = "Konvergensi" if self.is_local_mode() else "Pohon Pencarian"

    def set_mode(self, mode):
        if mode == MODE_LLM and self.mode != MODE_LLM:
            self._log(f"Operator Drone LLM aktif. Briefing: {len(self.briefing)} pelajaran (Tab Komando).")
        self.mode = mode
        self._sync_view_labels()

    def set_eval(self, key):
        self.eval_key = key

    def set_order(self, key):
        self.order_key = key

    def set_depth(self, d):
        if self.is_local_mode():
            self.horizon = d
            return
        self.depth = d
        self.tree_vis_depth = min(self.tree_vis_depth, d)

    def set_tree_depth(self, d):
        self.tree_vis_depth = min(d, self.depth)

    def set_view(self, v):
        self.view = v

    # ------------------------------------------------------------------
    # DEV MODE -- ubah HP & kit reparasi kedua pihak secara instan (testing).
    # Tidak lewat apply_action(); mengubah state.playerHP/npcHP dkk langsung.
    # ------------------------------------------------------------------
    def toggle_dev_mode(self):
        self.dev_mode = not self.dev_mode

    def dev_adjust_hp(self, owner, delta):
        if not self.dev_mode or self.result_text is not None or self.busy:
            return
        if owner == PLAYER:
            self.enc.tank_hp = max(0, min(self.enc.tank_max_hp, self.enc.tank_hp + delta))
            self._log(f"[Dev] Tank HP -> {int(self.enc.tank_hp)}")
        else:
            target = self.selected_target()
            target.hp = max(0, min(target.loadout.max_hp, target.hp + delta))
            self._log(f"[Dev] Drone #{target.drone_id} HP -> {int(target.hp)}")
        if self.enc.is_over():
            self._finish()

    def dev_adjust_kit(self, owner, delta):
        if not self.dev_mode or self.result_text is not None or self.busy:
            return
        if owner == PLAYER:
            self.enc.tank_repair_kits = max(0, min(9, self.enc.tank_repair_kits + delta))
            self._log(f"[Dev] Kit Tank -> {self.enc.tank_repair_kits}")
        else:
            target = self.selected_target()
            target.repair_kits = max(0, min(9, target.repair_kits + delta))
            self._log(f"[Dev] Kit Drone #{target.drone_id} -> {target.repair_kits}")

    # ------------------------------------------------------------------
    # ALUR BATTLE
    # ------------------------------------------------------------------
    def _log(self, text):
        self.log.append(text)
        if len(self.log) > BATTLE_LOG_MAX:
            self.log.pop(0)

    def selected_target(self):
        """Drone yang sedang ditargetkan; otomatis pindah ke drone hidup pertama bila sudah hancur."""
        alive = self.enc.alive_drones()
        matches = [d for d in alive if d.drone_id == self.target_id]
        return matches[0] if matches else alive[0]

    def focus_state(self):
        """Duel 1-lawan-1 tank vs target saat ini (untuk eksperimen & debug)."""
        return self.enc.projection(self.selected_target(), NPC)

    def on_player_action(self, action):
        if self.result_text is not None or not self.awaiting_player:
            return
        if action == ACT_REPAIR and self.enc.tank_repair_kits <= 0:
            self._log("Kit reparasi habis!")
            return
        self.player_act(action)

    def _run_selected_agent(self, state):
        """Minta aksi ke agen yang sesuai dengan algoritma NPC terpilih."""
        eval_fn = EVAL_FUNCTIONS[self.eval_key][0]
        if self.is_local_mode():
            return self.local_agent.choose_action(state, horizon=self.horizon, mode=self.mode, eval_fn=eval_fn)
        return self.agent.choose_action(
            state, depth=self.depth, mode=self.mode, eval_fn=eval_fn,
            action_order=ACTION_ORDERS[self.order_key][0],
        )

    def _choose_drone_action(self, state):
        """Chooser untuk Encounter: jalankan agen terpilih & catat untuk panel debug."""
        action = self._choose_llm_action(state) if self.mode == MODE_LLM else self._run_selected_agent(state)
        self.last_npc_action = action
        return action

    def _choose_llm_action(self, state):
        """Operator Drone memutuskan; Alpha-Beta selalu dihitung sebagai pembanding & fallback."""
        baseline = self.agent.choose_action(
            state, depth=self.depth, mode=MODE_ALPHABETA, eval_fn=EVAL_FUNCTIONS[self.eval_key][0],
            action_order=ACTION_ORDERS[self.order_key][0],
        )
        self.llm_used = True
        if self._fresh_transcript:  # transkrip ronde lalu tetap tampil sampai ada keputusan baru
            self.council_lines = []
            self._fresh_transcript = False
        header = (f"{state.npcSpec.name} (HP {state.npcHP:.0f}/{state.npcSpec.max_hp}, "
                  f"kit {state.npcRepairKits}) -- ronde {state.turnIndex}")
        try:
            rec = self.council.decide(battle_situation(state, len(self.enc.alive_drones())), self.briefing,
                                      battle_simulator(state))
        except LLMError as e:
            self.council_lines += [("dim", ""), ("hdr", header), ("bad", f"  LLM gagal: {e}"),
                                   ("warn", f"  Fallback Alpha-Beta: {ACTION_LABELS[baseline]}")]
            self._round_notes.append(f"   (LLM gagal, {state.npcSpec.name} memakai Alpha-Beta)")
            return baseline
        self.council_lines += llm_agents.format_decision(header, rec, baseline)
        fixes = f", {rec['koreksi']} koreksi" if rec.get("koreksi") else ""
        self._round_notes.append(f"   alasan operator ({state.npcSpec.name}{fixes}): {rec['alasan']}")
        return rec["aksi"]

    def player_act(self, action):
        target_id = self.selected_target().drone_id
        self.awaiting_player = False
        self._round_notes = []
        if self.mode != MODE_LLM:
            self._apply_round(self.enc.play_round(action, target_id, self._choose_drone_action))
            return
        # Mode LLM: satu ronde bisa makan beberapa detik -> jalankan di worker thread,
        # hasilnya diambil update() tiap frame.
        self.busy = True
        self._fresh_transcript = True
        enc = self.enc

        def work():
            try:
                lines = enc.play_round(action, target_id, self._choose_drone_action)
            except Exception as e:  # jangan sampai battle macet menunggu thread yang mati
                lines = [f"Error ronde: {e}"]
            self._round_results.append((enc, lines))

        threading.Thread(target=work, daemon=True).start()

    def _apply_round(self, lines):
        round_no = len([t for t in self.trace if t.startswith("Ronde ")]) + 1
        self.trace.append(f"Ronde {round_no}:")
        for line in lines:
            self._log(line)
            self.trace.append("   " + line)
        self.trace += self._round_notes
        self.cmd_scroll = 0
        if self.enc.is_over():
            self._finish()
            return
        self.awaiting_player = True

    def _finish(self):
        """Battle berakhir. Hanya menyimpan hasil dan menampilkan tombol
        konfirmasi. TIDAK lagi memanggil end_battle() otomatis; pemain
        sendiri yang memutuskan kapan kembali ke mode eksplorasi."""
        self.awaiting_player = False
        if self.enc.winner() == NPC:
            self.result_text = "DRONE MENANG -- tank hancur!"
            self.npc_wins += 1
        else:
            self.result_text = "PLAYER MENANG -- semua drone dilumpuhkan!"
            self.player_wins += 1
        self._log(self.result_text)
        if self.llm_used:
            self._start_coach()

    def _start_coach(self):
        """Agen Pelatih (Materi 10) merefleksikan battle ini di background thread."""
        enc = self.enc
        outcome = (f"Drone {'MENANG' if enc.winner() == NPC else 'KALAH'} setelah {enc.round_no} ronde "
                   f"(HP tank tersisa {max(0, enc.tank_hp):.0f}/{enc.tank_max_hp})")
        trace = self.trace + [self.result_text]
        self.coach_result = {"status": "running"}
        self._log("Agen Pelatih mengevaluasi battle (Tab Komando).")

        def work():
            try:
                res = llm_agents.run_coach(trace, outcome)
            except (LLMError, OSError) as e:
                self.coach_result = {"status": "error", "error": str(e)}
                return
            self.briefing = llm_agents.load_briefing()
            self.coach_result = dict(res, status="done")

        threading.Thread(target=work, daemon=True).start()

    def llm_view_lines(self):
        """Bagian LLM di Tab Komando: briefing, transkrip operator, hasil Pelatih."""
        # Urutan: keputusan ronde ini dulu (paling sering dibaca), briefing statis di akhir.
        lines = [("hdr", "OPERATOR DRONE -- keputusan ronde terakhir"),
                 ("dim", "Orchestrator + spesialis Ofensif/Defensif/Logistik, tools: simulasi_aksi, putuskan")]
        if self.busy:
            lines.append(("warn", "Operator sedang berdiskusi..."))
        lines += self.council_lines or [("dim", "Belum ada keputusan operator. Mainkan satu ronde dulu.")]
        coach = self.coach_result
        if coach:
            lines += [("dim", ""), ("hdr", "AGEN PELATIH -- refleksi pasca-battle (episodic memory)")]
            if coach["status"] == "running":
                lines.append(("warn", "Pelatih sedang membaca log battle..."))
            elif coach["status"] == "error":
                lines.append(("bad", f"Pelatih gagal: {coach['error']}"))
            else:
                lines.append(("normal", f"Evaluasi: {coach['evaluasi']}"))
                lines += [("good", f"Pelajaran baru: {p}") for p in coach["pelajaran"]]
                lines.append(("dim", f"Disimpan ke agent_memory.md ({coach['tokens']} token); "
                                     "dibacakan sebagai briefing di battle berikutnya."))
        lines += [("dim", ""), ("hdr", f"BRIEFING -- {len(self.briefing)} pelajaran terakhir dari agent_memory.md")]
        if self.briefing:
            lines += [("normal", f"  {i}. {b}") for i, b in enumerate(self.briefing, 1)]
        else:
            lines.append(("dim", "  Belum ada; Agen Pelatih menulisnya setelah battle mode LLM selesai."))
        lines.append(("dim", ""))
        return lines

    def update(self, now_ms):
        """Ambil hasil ronde dari worker thread mode LLM (bila sudah selesai)."""
        while self._round_results:
            enc, lines = self._round_results.pop(0)
            if enc is self.enc:   # abaikan hasil ronde dari battle yang sudah di-restart
                self.busy = False
                self._apply_round(lines)

    def restart_battle(self):
        """Ulangi pertarungan dari awal (HP & kit reparasi penuh, giliran
        player) TANPA keluar dari mode battle. Pengaturan algoritma, fungsi
        evaluasi, urutan aksi, kedalaman, dan tampilan tetap dipertahankan.
        Peta, posisi tank, dan drone di mode eksplorasi tidak disentuh."""
        self.round_no += 1
        self.enc = Encounter(TUNED_PARAMS, random.Random(),
                             command=CommandCenter(self.game.grid, self.game.tank))
        self.cmd_scroll = 0
        self.target_id = None
        self.agent = MinimaxAgent()   # bersihkan skor debug & pohon lama
        self.local_agent = LocalSearchAgent()   # bersihkan grafik & rencana lama
        self.awaiting_player = True
        self.result_text = None
        self.last_npc_action = None
        self.experiment_rows = []
        self.experiment_note = ""
        self.busy = False
        self.council_lines = []
        self.trace = []
        self.llm_used = False
        self.log = [f"Ronde {self.round_no} dimulai! Pilih aksi lewat tombol di bawah."]

    def on_return_to_explore(self):
        """Dipanggil saat tombol konfirmasi diklik. Baru di sini Game
        diminta kembali ke mode eksplorasi."""
        if self.result_text is not None:
            self.game.end_battle()

    def roster_row_rect(self, index):
        return pygame.Rect(self.left_x, self.area.y + ROSTER_TOP + index * ROSTER_ROW_H,
                           self.left_w, ROSTER_ROW_H - 2)

    def handle_click(self, pos):
        for btn in self.all_buttons():
            if btn.handle_click(pos):
                return
        self._select_target_at(pos)

    def handle_wheel(self, pos, dy):
        if self.view == "komando" and self.canvas_rect.collidepoint(pos):
            self.cmd_scroll = max(0, min(self.cmd_max_scroll, self.cmd_scroll - dy * 3))

    def _select_target_at(self, pos):
        if self.result_text is not None:
            return
        for index, drone in enumerate(self.enc.alive_drones()):
            if self.roster_row_rect(index).collidepoint(pos):
                self.target_id = drone.drone_id


    def draw(self, screen, fonts):
        BattleHUD.draw_combined(screen, fonts, self)

    # ------------------------------------------------------------------
    # EKSPERIMEN (poin 1-6 laporan): dijalankan HANYA saat tombol ditekan.
    # Semua kombinasi dihitung dari state SAAT INI, tapi "dipaksa" seolah
    # giliran NPC (turnOwner=NPC, status bertahan direset) supaya semua
    # kombinasi dibandingkan dari titik tolak yang sama & adil.
    # ------------------------------------------------------------------
    def on_run_experiment(self):
        """Jalankan eksperimen sesuai keluarga algoritma NPC yang sedang dipilih."""
        if self.busy or not self.enc.alive_drones():
            self._log("Eksperimen butuh state battle yang aktif (tunggu operator / battle belum selesai).")
            return
        if self.is_local_mode():
            self._run_local_experiment()
        else:
            self._run_adversarial_experiment()

    def _run_local_experiment(self):
        """Bandingkan algoritma local search, fungsi evaluasi, dan horizon dari state yang sama.

        Tiap kombinasi memakai RNG ber-seed sama (EXPERIMENT_SEED) supaya selisih hasil berasal
        dari konfigurasinya, bukan dari keberuntungan acak.
        """
        if self.result_text is not None:
            self._log("Eksperimen tidak tersedia: battle sudah selesai.")
            return
        base = self.focus_state()
        base.playerDefending = False
        base.npcDefending = False

        def run_one(mode, eval_key, horizon):
            agent = LocalSearchAgent(random.Random(EXPERIMENT_SEED))
            t0 = time.perf_counter()
            action = agent.choose_action(
                base, horizon=horizon, mode=mode, eval_fn=EVAL_FUNCTIONS[eval_key][0],
            )
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "action_label": ACTION_LABELS[action], "score": agent.best_score, "ms": ms,
                "extra": (str(agent.evaluations), str(agent.restarts_done), str(agent.accepted_moves)),
            }

        cm, ce, ch = self.mode, self.eval_key, self.horizon
        mlabel = MODE_LABELS[cm]
        rows = [(f"(1) Algoritma -- eval={EVAL_FUNCTIONS[ce][1]}, horizon={ch}", None)]
        for mkey in LOCAL_MODES:
            rows.append((MODE_LABELS[mkey], run_one(mkey, ce, ch)))

        rows.append((f"(2) Fungsi evaluasi -- {mlabel}, horizon={ch}", None))
        for ekey, (_, elabel) in EVAL_FUNCTIONS.items():
            rows.append((elabel, run_one(cm, ekey, ch)))

        rows.append((f"(3) Horizon -- {mlabel}, eval={EVAL_FUNCTIONS[ce][1]}", None))
        for horizon in range(1, 7):
            rows.append((f"horizon = {horizon}", run_one(cm, ce, horizon)))

        self.experiment_rows = rows
        self.experiment_headers = LOCAL_EXPERIMENT_HEADERS
        self.experiment_note = (
            "(1) HC dan SA memakai anggaran evaluasi sama; HC hanya menerima neighbor yang lebih baik "
            "(bisa terjebak di optimum lokal, dibantu restart), SA kadang menerima yang lebih buruk "
            "saat suhu tinggi. Hasilnya acak (seed tetap di eksperimen ini), bukan jaminan optimal. "
            "(2) Fungsi evaluasi mengubah aksi pilihan NPC -- 'kepribadian' NPC. "
            "(3) Horizon makin panjang = ruang rencana membesar (satu slot per putaran) sementara anggaran "
            "evaluasi tetap, jadi peluang menemukan rencana terbaik bisa turun walau waktu per evaluasi naik."
        )
        self.view = "experiment"

    def _run_adversarial_experiment(self):
        base = self.focus_state()
        base.playerDefending = False
        base.npcDefending = False

        def run_one(mode, eval_key, order_key, depth):
            agent = MinimaxAgent()
            t0 = time.perf_counter()
            action = agent.choose_action(
                base, depth=depth, mode=mode,
                eval_fn=EVAL_FUNCTIONS[eval_key][0],
                action_order=ACTION_ORDERS[order_key][0],
                build_tree=False,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            best_score = max((s for _, s in agent.root_action_scores), default=0.0)
            return {
                "action_label": ACTION_LABELS[action], "score": best_score, "ms": ms,
                "extra": (
                    str(agent.nodes_expanded), f"{agent.terminal_count}/{agent.cutoff_count}",
                    str(agent.pruned_count),
                ),
            }

        # Mode LLM: blok (2)-(4) memakai Alpha-Beta sebagai baseline, LLM diadu di blok (5).
        cm = MODE_ALPHABETA if self.mode == MODE_LLM else self.mode
        ce, co, cd = self.eval_key, self.order_key, self.depth
        rows = []

        rows.append((f"(1) Algoritma pencarian -- eval={EVAL_FUNCTIONS[ce][1]}, depth={cd}", None))
        for mkey, mlabel in ((MODE_MINIMAX, "Minimax (tanpa pruning)"),
                             (MODE_ALPHABETA, "Alpha-Beta"),
                             (MODE_EXPECTIMAX, "Expectimax")):
            rows.append((mlabel, run_one(mkey, ce, co, cd)))

        # Blok (2)-(4) memakai algoritma yang SEDANG KAMU PILIH (cm) sebagai
        # baseline, bukan selalu dipaksa Alpha-Beta -- supaya kalau kamu ganti
        # ke Minimax/Expectimax di panel kiri, seluruh tabel eksperimen (selain
        # blok 1, yang memang membandingkan algoritma) ikut memakainya.
        mlabel = MODE_LABELS[cm]

        rows.append((f"(2) Fungsi evaluasi -- {mlabel}, depth={cd}", None))
        for ekey, (_, elabel) in EVAL_FUNCTIONS.items():
            rows.append((elabel, run_one(cm, ekey, co, cd)))

        rows.append((f"(3) Urutan aksi -- {mlabel}, eval={EVAL_FUNCTIONS[ce][1]}, depth={cd}", None))
        for okey, (_, olabel) in ACTION_ORDERS.items():
            rows.append((olabel, run_one(cm, ce, okey, cd)))

        rows.append((f"(4) Kedalaman -- {mlabel}, eval={EVAL_FUNCTIONS[ce][1]}", None))
        for d in range(1, 7):
            rows.append((f"depth = {d}", run_one(cm, ce, co, d)))

        self.experiment_rows = rows
        self.experiment_headers = ADVERSARIAL_EXPERIMENT_HEADERS
        pruning_note = (
            "Dipangkas hanya akan >0 kalau algoritmanya Alpha-Beta -- Minimax murni & Expectimax "
            "tidak pernah memangkas cabang (nilainya akan selalu 0 di blok 2-4)."
            if cm != MODE_ALPHABETA else
            "Urutan yang menaruh aksi terbaik lebih dulu memangkas lebih banyak (move ordering)."
        )
        self.experiment_note = (
            "(1) Alpha-Beta selalu mengekspansi node <= Minimax murni (nilai/aksi terpilih sama; "
            "Expectimax beda karena giliran player dianggap ACAK, bukan lawan optimal, jadi bisa "
            "memilih aksi lebih 'berani'). "
            f"(2) Fungsi evaluasi diuji memakai algoritma yang sedang aktif ({mlabel}) -- mengubah AKSI "
            "yang dipilih NPC pada HP/kit reparasi sama menunjukkan 'kepribadian' NPC (Agresif condong "
            "Serang, Defensif condong Bertahan/Reparasi). "
            f"(3) Urutan aksi (dgn {mlabel}) TIDAK mengubah aksi/skor akhir karena pencarian tetap "
            f"exhaustive/optimal, tapi bisa mengubah jumlah node dipangkas. {pruning_note} "
            f"(4) Dengan {mlabel}, semakin dalam depth, node & waktu makin naik cepat (branching <=3), "
            "tapi keputusan biasanya menstabil setelah depth tertentu."
        )
        if self.mode == MODE_LLM:
            self._add_llm_experiment(rows, base, ce, co, cd)
        self.view = "experiment"

    def _add_llm_experiment(self, rows, base, eval_key, order_key, depth):
        """Blok (5): agen LLM tunggal vs Operator Drone dari state yang sama.

        Skor = nilai Alpha-Beta untuk aksi yang dipilih LLM, jadi kualitas keputusan
        LLM bisa dibandingkan langsung dengan skor terbaik di blok (1). Panggilan
        LLM butuh beberapa detik, jadi barisnya diisi dari worker thread."""
        judge = MinimaxAgent()
        judge.choose_action(base, depth=depth, mode=MODE_ALPHABETA, eval_fn=EVAL_FUNCTIONS[eval_key][0],
                            action_order=ACTION_ORDERS[order_key][0], build_tree=False)
        scores = dict(judge.root_action_scores)
        pending = {"action_label": "menunggu", "score": 0.0, "ms": 0.0, "extra": ("-", "-", "-")}
        # Ditaruh paling atas supaya tidak terpotong batas tinggi tabel.
        rows[0:0] = [("(5) LLM vs Alpha-Beta -- Skor = nilai Alpha-Beta aksi pilihan LLM", None),
                     ("Agen tunggal + tools", pending), ("Operator Drone (4 agen)", pending)]
        start = 1
        self.experiment_note += (
            " (5) Baris LLM: kolom Node = jumlah panggilan LLM, Terminal/Cutoff = token, Dipangkas = "
            "langkah execution loop / koreksi diri, atau 'cache' bila diambil dari llm_cache.json.")
        situasi = battle_situation(base, len(self.enc.alive_drones()))
        simulate = battle_simulator(base)
        briefing = list(self.briefing)

        def work():
            for offset, decide in enumerate((self.council.decide_single, self.council.decide)):
                try:
                    rec = decide(situasi, briefing, simulate)
                    loop = "cache" if rec["cached"] else f"{rec['langkah']} lk/{rec['koreksi']} kor"
                    res = {"action_label": ACTION_LABELS[rec["aksi"]], "score": scores.get(rec["aksi"], 0.0),
                           "ms": rec["ms"], "extra": (f"{rec['calls']} pgl", f"{rec['tokens']} tok", loop)}
                except LLMError as e:
                    res = dict(pending, action_label="gagal")
                    if self.experiment_rows is rows:
                        self.experiment_note += f" LLM gagal: {e}"
                rows[start + offset] = (rows[start + offset][0], res)

        threading.Thread(target=work, daemon=True).start()


class BattleHUD:
    """Render seluruh layar mode battle: HP bar, log, tombol aksi player,
    panel kontrol (algoritma/eval/urutan/depth/tampilan -- semua tombol,
    tanpa toggle keyboard), panel debug (skor aksi & node count), DAN
    pohon pencarian / tabel eksperimen (dipilih lewat tombol tampilan)."""

    @staticmethod
    def _hp_bar(screen, x, y, w, h, hp, max_hp, color_fg, font):
        pygame.draw.rect(screen, (20, 29, 17), (x, y, w, h), border_radius=5)
        ratio = max(0.0, min(1.0, hp / max_hp))
        fill_w = int((w - 4) * ratio)
        if fill_w > 0:
            pygame.draw.rect(screen, color_fg, (x + 2, y + 2, fill_w, h - 4), border_radius=4)
        pygame.draw.rect(screen, COLORS["panel_border"], (x, y, w, h), width=1, border_radius=5)
        txt = font.render(f"{max(0, int(hp))} / {int(max_hp)}", True, COLORS["text_cream"])
        screen.blit(txt, txt.get_rect(center=(x + w // 2, y + h // 2)))

    @staticmethod
    def _draw_row_label(screen, font, text, x, y):
        t = font.render(text, True, COLORS["text_dim"])
        screen.blit(t, (x, y))

    @staticmethod
    def _row_label_y(row):
        """Posisi Y label sebuah baris tombol -- ROW_LABEL_OFFSET di atas
        tombol pertamanya. `row` harus punya gap sisa dari ROW_GROUP_GAP
        (lihat BattleController._build_buttons) supaya tidak menindih
        baris tombol sebelumnya."""
        return row[0].rect.y - ROW_LABEL_OFFSET

    @staticmethod
    def _draw_button_row(screen, font, buttons, active_predicate):
        for btn in buttons:
            btn.primary = active_predicate(btn)
            btn.draw(screen, font)

    @staticmethod
    def _draw_roster(screen, fonts, controller):
        """Daftar drone hidup: nama loadout, bar HP, status siap/isi daya, bertahan.
        Baris yang dipilih (target serangan tank) diberi garis tepi aksen."""
        font_small = fonts["small"]
        alive = controller.enc.alive_drones()
        # alive bisa kosong sesaat: ronde mode LLM berjalan di thread, result_text menyusul.
        selected_id = None if controller.result_text or not alive else controller.selected_target().drone_id
        header = font_small.render(f"Drone hidup: {len(alive)} (klik untuk menargetkan)", True, COLORS["text_dim"])
        screen.blit(header, (controller.left_x, controller.area.y + ROSTER_TOP - 16))
        for index, drone in enumerate(alive):
            row = controller.roster_row_rect(index)
            is_selected = drone.drone_id == selected_id
            pygame.draw.rect(screen, (20, 29, 17), row, border_radius=4)
            border = COLORS["accent"] if is_selected else COLORS["panel_border"]
            pygame.draw.rect(screen, border, row, width=2 if is_selected else 1, border_radius=4)
            label = font_small.render(f"#{drone.drone_id} {drone.loadout.name}", True, COLORS["text_cream"])
            screen.blit(label, (row.x + 6, row.y + 2))
            bar = pygame.Rect(row.x + ROSTER_BAR_X, row.y + 5, ROSTER_BAR_W, ROSTER_BAR_H)
            pygame.draw.rect(screen, COLORS["panel_border"], bar)
            fill_w = int(ROSTER_BAR_W * max(0.0, drone.hp) / drone.loadout.max_hp)
            pygame.draw.rect(screen, COLORS["drone"], (bar.x, bar.y, fill_w, bar.h))
            hp_text = font_small.render(f"{int(drone.hp)}", True, COLORS["text_dim"])
            screen.blit(hp_text, (bar.right + 4, row.y + 2))
            tag = ("SIAP" if drone.is_ready() else "ISI") + (" DEF" if drone.defending else "")
            tag_text = font_small.render(tag, True, COLORS["text_dim"])
            screen.blit(tag_text, (row.x + ROSTER_TAG_X, row.y + 2))

    @staticmethod
    def draw_combined(screen, fonts, controller):
        font_ui = fonts["ui"]
        font_ui_bold = fonts["ui_bold"]
        font_small = fonts["small"]
        font_title = fonts["title"]

        area = controller.area
        pygame.draw.rect(screen, COLORS["panel"], area, border_radius=12)
        pygame.draw.rect(screen, COLORS["panel_border"], area, width=1, border_radius=12)

        title = font_title.render("MODE BATTLE -- Local Search (Hill Climbing / SA) + Adversarial Search + Multi-Agent LLM", True, COLORS["text_cream"])
        screen.blit(title, (area.x + 20, area.y + 12))

        enc = controller.enc
        left_x = controller.left_x
        left_w = controller.left_w
        bars_y = area.y + 44

        lbl_p = font_ui_bold.render("TANK (Player)", True, COLORS["tank"])
        screen.blit(lbl_p, (left_x, bars_y))
        BattleHUD._hp_bar(screen, left_x, bars_y + 20, left_w, 26, enc.tank_hp, enc.tank_max_hp, COLORS["tank"], font_small)
        repair_p = font_small.render(
            f"Reparasi: {enc.tank_repair_kits}  {'| BERTAHAN' if enc.tank_defending else ''}",
            True, COLORS["text_dim"],
        )
        screen.blit(repair_p, (left_x, bars_y + 50))

        BattleHUD._draw_roster(screen, fonts, controller)

        turn_y = area.y + ROSTER_TOP + MAX_ACTIVE_DRONES * ROSTER_ROW_H + 6
        if controller.result_text:
            txt = font_ui_bold.render(controller.result_text, True, COLORS["accent"])
        elif controller.awaiting_player:
            txt = font_ui_bold.render("Giliranmu -- pilih target & aksi:", True, COLORS["text_cream"])
        else:
            thinking = "Operator Drone LLM berdiskusi..." if controller.busy else "Drone berpikir..."
            txt = font_ui_bold.render(thinking, True, COLORS["text_dim"])
        screen.blit(txt, (left_x, turn_y))

        score = font_small.render(
            f"Percobaan {controller.round_no} | Giliran {enc.round_no} | Bantuan: {enc.reinforcement_count} | "
            f"Menang T:{controller.player_wins} D:{controller.npc_wins}",
            True, COLORS["text_dim"],
        )
        screen.blit(score, (left_x, turn_y + 22))

        # ---- Tombol aksi player ATAU tombol konfirmasi ----
        battle_over = controller.result_text is not None

        if battle_over:
            # Pertempuran selesai: tombol aksi disembunyikan (juga dinonaktifkan
            # supaya tidak bisa terklik), diganti tombol konfirmasi.
            for btn in controller.player_buttons:
                btn.enabled = False
            controller.btn_rematch.enabled = True
            controller.btn_return.enabled = True
            controller.btn_restart_small.enabled = False
            controller.btn_rematch.draw(screen, font_ui_bold)
            controller.btn_return.draw(screen, font_ui_bold)
        else:
            controller.btn_rematch.enabled = False
            controller.btn_return.enabled = False
            controller.btn_restart_small.enabled = False
            can_act = controller.awaiting_player
            controller.btn_attack.enabled = can_act
            controller.btn_defend.enabled = can_act
            controller.btn_repair.enabled = can_act and enc.tank_repair_kits > 0
            if enc.alive_drones():
                target = controller.selected_target()
                controller.btn_attack.label = f"[Serang #{target.drone_id} {target.loadout.name}]"
            for btn in controller.player_buttons:
                btn.primary = False
                btn.draw(screen, font_ui_bold)

        if not battle_over:
            controller.btn_restart_small.enabled = True
            controller.btn_restart_small.draw(screen, font_small)

        log_y = controller.btn_repair.rect.bottom + 16
        log_hdr = font_ui_bold.render("Log Pertarungan", True, COLORS["text_dim"])
        screen.blit(log_hdr, (left_x, log_y))
        log_y += 20
        # Log dibatasi supaya tidak menabrak panel Dev Mode di bawahnya
        # (posisi dev panel dijangkar dari area.bottom, lihat _build_buttons).
        max_log_y = controller.dev_y - 18
        for line in controller.log[-BATTLE_LOG_MAX:]:
            if log_y > max_log_y:
                break
            t = font_small.render(line, True, COLORS["text_cream"])
            screen.blit(t, (left_x, log_y))
            log_y += 16

        # ---- Dev Mode: ubah HP & kit reparasi secara instan ----
        battle_active = controller.result_text is None
        controller.btn_dev_toggle.primary = controller.dev_mode
        controller.btn_dev_toggle.label = "Dev Mode: AKTIF" if controller.dev_mode else "Dev Mode: NONAKTIF"
        controller.btn_dev_toggle.draw(screen, font_ui_bold)

        for btn in controller.dev_adjust_buttons:
            btn.enabled = controller.dev_mode and battle_active
        if controller.dev_mode:
            hint = font_small.render("Tank:", True, COLORS["text_dim"])
            screen.blit(hint, (left_x, controller.dev_btns_tank_hp[0].rect.y - 14))
            hint2 = font_small.render("Drone:", True, COLORS["text_dim"])
            screen.blit(hint2, (left_x, controller.dev_btns_drone_hp[0].rect.y - 14))
        for btn in controller.dev_adjust_buttons:
            btn.draw(screen, font_small)

        # ==================================================================
        # KOLOM KANAN -- panel kontrol (semua tombol) + debug + pohon/tabel
        # ==================================================================
        rx, rw = controller.right_x, controller.right_w

        BattleHUD._draw_row_label(screen, font_small, "Algoritma NPC:", rx, BattleHUD._row_label_y(controller.row_mode))
        BattleHUD._draw_button_row(screen, font_ui, controller.row_mode, lambda b: _btn_matches_mode(b, controller.mode))

        BattleHUD._draw_row_label(screen, font_small, "Fungsi Evaluasi (kepribadian NPC):", rx, BattleHUD._row_label_y(controller.row_eval))
        BattleHUD._draw_button_row(screen, font_ui, controller.row_eval, lambda b: b.label == EVAL_FUNCTIONS[controller.eval_key][1])

        BattleHUD._draw_row_label(screen, font_small, "Urutan Aksi (move ordering):", rx, BattleHUD._row_label_y(controller.row_order))
        for btn in controller.row_order:
            btn.enabled = not controller.is_local_mode()  # move ordering hanya relevan untuk alpha-beta
        order_label = {"default": "Serang dulu", "bertahan_dulu": "Bertahan dulu", "reparasi_dulu": "Reparasi dulu"}[controller.order_key]
        BattleHUD._draw_button_row(screen, font_ui, controller.row_order, lambda b: b.label == order_label)

        depth_title = "Horizon Rencana (putaran):" if controller.is_local_mode() else "Kedalaman Pencarian (MAX_DEPTH):"
        BattleHUD._draw_row_label(screen, font_small, depth_title, rx, BattleHUD._row_label_y(controller.row_depth))
        BattleHUD._draw_button_row(screen, font_small, controller.row_depth, lambda b: b.label == str(controller.search_depth()))

        BattleHUD._draw_row_label(screen, font_small, "Kedalaman Pohon Digambar:", rx, BattleHUD._row_label_y(controller.row_tree_depth))
        for btn in controller.row_tree_depth:
            btn.enabled = not controller.is_local_mode() and int(btn.label) <= controller.depth
            btn.primary = btn.label == str(controller.tree_vis_depth)
            btn.draw(screen, font_small)

        BattleHUD._draw_row_label(screen, font_small, "Tampilan:", rx, BattleHUD._row_label_y(controller.row_view))
        view_keys = ("tree", "experiment", "komando")
        BattleHUD._draw_button_row(screen, font_ui, controller.row_view,
                                    lambda b: view_keys[controller.row_view.index(b)] == controller.view)

        controller.btn_experiment.draw(screen, font_ui_bold)

        BattleHUD._draw_debug_panel(screen, fonts, controller)

        # ---- Area besar: grafik local search / pohon pencarian / tabel eksperimen ----
        canvas_area = pygame.Rect(rx, controller.canvas_y, rw, area.bottom - 16 - controller.canvas_y)
        controller.canvas_rect = canvas_area
        if controller.view == "komando":
            BattleHUD._draw_command_view(screen, fonts, controller, canvas_area)
        elif controller.view == "experiment":
            BattleHUD._draw_experiment_table(screen, fonts, controller, canvas_area)
        elif controller.is_local_mode():
            draw_local_search_view(screen, fonts, controller.local_agent, canvas_area)
        else:
            BattleHUD._draw_tree_view(screen, fonts, controller, canvas_area)

    @staticmethod
    def _debug_content(controller):
        """(judul, agen, teks hitungan) untuk panel debug sesuai keluarga algoritma terpilih."""
        eval_label = EVAL_FUNCTIONS[controller.eval_key][1]
        if controller.is_local_mode():
            agent = controller.local_agent
            header = f"[Debug] {controller.mode}  eval={eval_label}  horizon={controller.horizon}"
            counts = (
                f"Evaluasi: {agent.evaluations}   Restart: {agent.restarts_done}   "
                f"Diterima: {agent.accepted_moves}   Skor terbaik: {agent.best_score:.1f}"
            )
            return header, agent, counts
        agent = controller.agent
        header = f"[Debug] {controller.mode}  eval={eval_label}  depth={controller.depth}"
        if controller.mode == MODE_LLM:
            header = f"[Debug] Operator LLM | skor = Alpha-Beta depth={controller.depth} | <- = pilihan Operator"
        counts = (
            f"Node diekspansi: {agent.nodes_expanded}   Terminal: {agent.terminal_count}   "
            f"Cutoff: {agent.cutoff_count}   Dipangkas: {agent.pruned_count}"
        )
        return header, agent, counts

    @staticmethod
    def _draw_debug_panel(screen, fonts, controller):
        """Panel debug: skor aksi root + hitungan pencarian (berbeda untuk local search / adversarial)."""
        font_small, font_ui_bold = fonts["small"], fonts["ui_bold"]
        rx, rw = controller.right_x, controller.right_w
        header, agent, counts = BattleHUD._debug_content(controller)

        dbg_y = controller.debug_y
        dbg_box = pygame.Rect(rx, dbg_y, rw, controller.debug_h)
        pygame.draw.rect(screen, (20, 29, 17), dbg_box, border_radius=6)
        pygame.draw.rect(screen, COLORS["panel_border"], dbg_box, width=1, border_radius=6)
        ty = dbg_y + 6
        screen.blit(font_ui_bold.render(header, True, COLORS["text_dim"]), (rx + 8, ty))
        ty += 18
        if not agent.root_action_scores:
            screen.blit(font_small.render("(belum ada keputusan NPC)", True, COLORS["text_dim"]), (rx + 8, ty))
            return
        score_txt = "  |  ".join(
            f"{ACTION_LABELS[a]}: {s:.1f}{' <-' if a == controller.last_npc_action else ''}"
            for a, s in agent.root_action_scores
        )
        for line in wrap_text(score_txt, font_small, rw - 16):
            screen.blit(font_small.render(line, True, COLORS["text_cream"]), (rx + 8, ty))
            ty += 15
        screen.blit(font_small.render(counts, True, COLORS["text_dim"]), (rx + 8, ty))

    @staticmethod
    def _draw_command_view(screen, fonts, controller, area):
        """Tab Komando: inferensi KB + rencana planner untuk bantuan musuh."""
        command = controller.enc.command
        last = command.last_trace if command else None
        view = KbTrace(last.title if last else "KOMANDO -- belum ada evaluasi")
        if command:
            view.add("dim", "Stok komando: " + ", ".join(f"{k}={v}" for k, v in command.stock.items())
                     + f"  |  bantuan terkirim: {controller.enc.reinforcement_count}")
        if controller.mode == MODE_LLM or controller.coach_result:
            view.lines += controller.llm_view_lines()
            view.add("hdr", "KOMANDO MUSUH -- KB + planner bantuan")
        if last:
            view.lines += last.lines
        else:
            view.add("dim", "Komando mengevaluasi bantuan di akhir tiap ronde (TELL persepsi -> ASK CallReinforcement"
                            " -> peran -> planner -> eksekusi). Mainkan satu ronde dulu.")
            if command:
                view.add_kb(COMMAND_KB)
                view.add("hdr", "Peta sektor logistik (T=tank, B=pangkalan, X=artileri, angka=unit):")
                for line in command.world.sector_map_lines(command.facts):
                    view.add("normal", line)
        _, controller.cmd_max_scroll = draw_kb_overlay(screen, fonts, view, area, controller.cmd_scroll,
                                                       translucent=False, with_close=False)
        controller.cmd_scroll = max(0, min(controller.cmd_scroll, controller.cmd_max_scroll))

    @staticmethod
    def _draw_tree_view(screen, fonts, controller, canvas_area):
        """Legenda + pohon pencarian adversarial (Minimax / Alpha-Beta / Expectimax)."""
        font_small = fonts["small"]
        legend_x = canvas_area.x
        legend_y = canvas_area.y
        for label, color in (("MAX (NPC)", COLORS["drone"]), ("MIN (Player)", COLORS["tank"]),
                              ("CHANCE (Expectimax)", (150, 110, 200)), ("dipangkas", (110, 70, 62))):
            pygame.draw.rect(screen, color, (legend_x, legend_y + 3, 10, 10), border_radius=2)
            t = font_small.render(label, True, COLORS["text_dim"])
            screen.blit(t, (legend_x + 16, legend_y))
            legend_x += 16 + t.get_width() + 14
        tree_area = pygame.Rect(canvas_area.x, canvas_area.y + 22, canvas_area.w, canvas_area.h - 22)
        draw_search_tree(screen, fonts, controller.agent.last_tree, controller.tree_vis_depth,
                          tree_area, pygame.mouse.get_pos())

    @staticmethod
    def _draw_experiment_table(screen, fonts, controller, area):
        font_small = fonts["small"]
        font_ui_bold = fonts["ui_bold"]
        if not controller.experiment_rows:
            t = font_ui_bold.render(
                'Belum ada hasil -- tekan tombol "Jalankan Eksperimen" di atas.',
                True, COLORS["text_dim"],
            )
            screen.blit(t, (area.x, area.y))
            return

        col_x = [area.x, area.x + int(area.w * 0.34), area.x + int(area.w * 0.46),
                 area.x + int(area.w * 0.58), area.x + int(area.w * 0.68), area.x + int(area.w * 0.78),
                 area.x + int(area.w * 0.88)]
        headers = controller.experiment_headers
        y = area.y
        for i, h in enumerate(headers):
            t = font_small.render(h, True, COLORS["text_dim"])
            screen.blit(t, (col_x[i], y))
        y += 18
        pygame.draw.line(screen, COLORS["panel_border"], (area.x, y), (area.right, y), 1)
        y += 6

        max_rows_y = area.bottom - 60
        for label, res in controller.experiment_rows:
            if y > max_rows_y:
                more = font_small.render("... (lebih banyak baris, perkecil daftar dgn eksperimen ulang)", True, COLORS["text_dim"])
                screen.blit(more, (area.x, y))
                break
            if res is None:
                t = font_ui_bold.render(label, True, COLORS["accent_hover"])
                screen.blit(t, (area.x, y))
                y += 20
                continue
            vals = [
                label, res["action_label"], f'{res["score"]:.1f}',
                *res["extra"], f'{res["ms"]:.2f}',
            ]
            for i, v in enumerate(vals):
                t = font_small.render(v, True, COLORS["text_cream"])
                screen.blit(t, (col_x[i], y))
            y += 15

        y += 8
        for line in wrap_text(controller.experiment_note, fonts["small"], area.w):
            t = font_small.render(line, True, COLORS["text_dim"])
            screen.blit(t, (area.x, y))
            y += 14


def _btn_matches_mode(btn, mode):
    return {
        "Hill Climbing": MODE_HILL, "Simulated Annealing": MODE_ANNEAL,
        "Minimax": MODE_MINIMAX, "Alpha-Beta": MODE_ALPHABETA, "Expectimax": MODE_EXPECTIMAX,
        "Multi-Agent (LLM)": MODE_LLM,
    }.get(btn.label) == mode


