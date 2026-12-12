"""Tank vs Drone Simulasi Ukraina -- modul ui.

BAGIAN 5 -- WARNA & KONSTANTA TAMPILAN
BAGIAN 6 -- WIDGET UI SEDERHANA (tombol, teks terbungkus, panah)
BAGIAN 7 -- OVERLAY INFERENSI (mode eksplorasi & tab Komando di battle)
"""
import pygame

from environment.world import COLS, ROWS


# =============================================================================
# BAGIAN 5 -- WARNA & KONSTANTA TAMPILAN
# =============================================================================
COLORS = {
    "bg_deep": (26, 36, 22),
    "panel": (36, 50, 30),
    "panel_border": (84, 104, 66),
    "text_cream": (220, 234, 196),
    "text_dim": (160, 182, 128),
    "accent": (163, 199, 98),
    "accent_hover": (200, 230, 140),

    "dirt": (138, 122, 84),
    "dirt_alt": (127, 111, 75),
    "tree_canopy": (75, 90, 46),
    "tree_trunk": (74, 54, 35),
    "rock": (110, 106, 98),
    "rock_dark": (84, 81, 74),
    "river": (74, 102, 112),
    "river_alt": (82, 112, 129),
    "bridge": (122, 91, 58),
    "artillery_body": (62, 65, 54),
    "artillery_barrel": (42, 44, 36),
    "camp_tent": (140, 122, 78),
    "camp_tent_dark": (110, 95, 60),
    "ruin_wall": (122, 117, 106),
    "ruin_crack": (78, 74, 66),

    "tank": (92, 107, 60),
    "tank_dark": (64, 73, 42),
    "drone": (193, 68, 58),
    "drone_dark": (140, 46, 39),
    "drone_b": (150, 110, 200),
    "drone_b_dark": (104, 74, 146),
    "path": (240, 212, 139),
    "danger": (193, 68, 58),

    "search_active": (110, 168, 254),
    "search_trail": (94, 181, 199),
    "vision_ring": (224, 134, 43),

    "investigate_path": (217, 164, 65),
    "lkp_marker": (240, 160, 75),

    "scan_wave_near": (143, 217, 232),
    "scan_wave_far": (91, 63, 160),
    "scan_frontier": (224, 134, 43),

    "cost_label": (245, 240, 224),
    "cost_label_blocked": (240, 160, 75),
}

SCAN_REVEAL_PER_TICK = 2
SCAN_TICK_MS = 45
SCAN_PATH_PAUSE_MS = 550
INTRO_MOVE_TICK_MS = 320
AUTO_CHASE_TICK_MS = 450

CELL = 30
BOARD_X, BOARD_Y = 20, 56
BOARD_W, BOARD_H = COLS * CELL, ROWS * CELL

PANEL_X = BOARD_X + BOARD_W + 24
PANEL_Y = 20
PANEL_W = 320

LEGEND_Y = BOARD_Y + BOARD_H + 12
STATUS_Y = LEGEND_Y + 190

SCREEN_W = PANEL_X + PANEL_W + 20
SCREEN_H = max(STATUS_Y + 60, PANEL_Y + 840)

# Mode battle memakai layar penuh (board+panel eksplorasi digantikan sepenuhnya
# oleh HUD battle: HP/log/tombol aksi di kiri, panel kontrol algoritma +
# pohon pencarian / tabel eksperimen di kanan).
BATTLE_AREA_MARGIN = 20

# Ukuran desain awal dipakai sebagai batas minimum jendela, supaya UI
# tidak pernah lebih sempit dari yang dirancang (kalau lebih sempit,
# tombol dan teks akan bertumpuk).
MIN_SCREEN_W = SCREEN_W
MIN_SCREEN_H = SCREEN_H
BASE_CELL = 30          # ukuran petak minimum (= nilai CELL awal)
PANEL_MIN_W = 320       # lebar panel kanan minimum
LEGEND_BLOCK_H = 190    # tinggi ruang legenda di bawah papan
STATUS_BLOCK_H = 60     # tinggi ruang kotak status di bawah legenda


def apply_layout(win_w, win_h):
    """Hitung ulang semua konstanta tata letak mode eksplorasi
    berdasarkan ukuran jendela (win_w x win_h).

    Aturannya:
      - Papan dibesarkan dengan menaikkan CELL, dibatasi oleh tinggi DAN
        lebar jendela (dipilih yang lebih kecil) supaya tidak ada yang
        keluar layar.
      - Sisa lebar diberikan ke panel kanan, jadi panel ikut melebar.
    """
    # Variabel-variabel ini global karena dibaca oleh banyak fungsi gambar.
    # Modul lain wajib membacanya lewat ui.CELL dst.; `from ui import CELL` menyalin nilai lama.
    global CELL, BOARD_W, BOARD_H, PANEL_X, PANEL_W
    global LEGEND_Y, STATUS_Y, SCREEN_W, SCREEN_H

    # Jendela tidak boleh lebih kecil dari ukuran desain awal.
    SCREEN_W = max(MIN_SCREEN_W, win_w)
    SCREEN_H = max(MIN_SCREEN_H, win_h)

    # Petak terbesar yang masih muat secara vertikal
    # (papan + legenda + status harus muat di tinggi jendela).
    cell_by_h = (SCREEN_H - BOARD_Y - 12 - LEGEND_BLOCK_H - STATUS_BLOCK_H) // ROWS
    # Petak terbesar yang masih muat secara horizontal
    # (papan + jarak 24 + panel minimum + margin kanan 20).
    cell_by_w = (SCREEN_W - BOARD_X - 24 - PANEL_MIN_W - 20) // COLS

    # Ambil yang lebih kecil, tetapi tidak boleh di bawah ukuran dasar.
    CELL = max(BASE_CELL, min(cell_by_h, cell_by_w))

    BOARD_W, BOARD_H = COLS * CELL, ROWS * CELL

    # Panel menempati seluruh sisa lebar di kanan papan.
    PANEL_X = BOARD_X + BOARD_W + 24
    PANEL_W = SCREEN_W - PANEL_X - 20

    LEGEND_Y = BOARD_Y + BOARD_H + 12
    STATUS_Y = LEGEND_Y + LEGEND_BLOCK_H


def lerp_color(c_near, c_far, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c_near, c_far))


LEGEND_ITEMS = [
    ("tank", "Tank (pemain)"),
    ("drone", "Drone A (merah) -- pengejar"),
    ("drone_b", "Drone B (ungu) -- pengejar kedua"),
    ("tree_canopy", "Pohon -- tank terhalang, drone lewat (biaya 4)"),
    ("rock", "Bebatuan -- tank terhalang, drone lewat (biaya 2)"),
    ("river", "Sungai -- tank terhalang, drone lewat (biaya 2)"),
    ("bridge", "Jembatan (biaya 1, tank & drone)"),
    ("artillery_body", "Artileri anti-udara -- terhalang tank & drone"),
    ("camp_tent", "Kamp tentara -- tank terhalang, drone lewat (biaya 6)"),
    ("ruin_wall", "Bangunan runtuh -- tank terhalang, drone lewat (biaya 2)"),
    ("path", "Jalur kejar (tahu posisi tank)"),
    ("scan_wave_near", "Tersisir -- biaya rendah (dekat)"),
    ("scan_wave_far", "Tersisir -- biaya tinggi (jauh)"),
    ("scan_frontier", "Ujung gelombang saat ini"),
    ("search_active", "Jalur pencarian (belum tahu)"),
    ("search_trail", "Jejak area tersisir"),
    ("investigate_path", "Jalur menuju posisi terakhir"),
    ("lkp_marker", "Penanda posisi terakhir tank"),
]


# =============================================================================
# BAGIAN 6 -- WIDGET UI SEDERHANA (tombol, teks terbungkus, panah)
# =============================================================================
MDP_HEAT_LOW = (176, 64, 52)      # V(s) terendah
MDP_HEAT_HIGH = (96, 204, 112)     # V(s) tertinggi


def draw_arrow(surface, color, center, direction, length):
    """Panah dari `center` menunjuk `direction` = (dx, dy) satuan; panjang total = 2 x length."""
    cx, cy = center
    ux, uy = direction
    tip = (cx + ux * length, cy + uy * length)
    tail = (cx - ux * length, cy - uy * length)
    base = (tip[0] - ux * length * 0.7, tip[1] - uy * length * 0.7)
    wing = length * 0.45
    pygame.draw.line(surface, color, tail, base, 2)
    pygame.draw.polygon(surface, color, (tip, (base[0] - uy * wing, base[1] + ux * wing),
                                         (base[0] + uy * wing, base[1] - ux * wing)))


class Button:
    def __init__(self, rect, label, on_click, primary=False, enabled=True):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.on_click = on_click
        self.primary = primary
        self.enabled = enabled

    def draw(self, screen, font):
        if not self.enabled:
            bg = (50, 68, 42)
            fg = COLORS["text_dim"]
        elif self.primary:
            bg = COLORS["accent"]
            fg = (24, 34, 20)
        else:
            bg = (50, 68, 42)
            fg = COLORS["text_cream"]
        pygame.draw.rect(screen, bg, self.rect, border_radius=7)
        pygame.draw.rect(screen, COLORS["panel_border"], self.rect, width=1, border_radius=7)
        txt = font.render(self.label, True, fg)
        screen.blit(txt, txt.get_rect(center=self.rect.center))

    def handle_click(self, pos):
        if self.enabled and self.rect.collidepoint(pos):
            self.on_click()
            return True
        return False


def wrap_text(text, font, max_width):
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.size(trial)[0] <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines




# =============================================================================
# BAGIAN 7 -- OVERLAY INFERENSI (mode eksplorasi & tab Komando di battle)
# =============================================================================
OVERLAY_LINE_H = 14
OVERLAY_COLORS = {
    "hdr": (200, 230, 140), "good": (150, 220, 120), "bad": (226, 100, 90),
    "warn": (240, 170, 80), "dim": (160, 182, 128), "normal": (220, 234, 196),
}


def overlay_wrapped_lines(trace, font, width):
    rows = []
    for style, text in trace.lines:
        # wrap_text membuang spasi depan; simpan indentasi supaya hierarki baris tetap terlihat
        lead = " " * (len(text) - len(text.lstrip(" ")))
        cont = lead + "  "      # baris lanjutan sedikit menjorok dari baris induknya
        parts = wrap_text(text.strip(), font, width - font.size(cont)[0])
        for idx, part in enumerate(parts or [""]):
            rows.append((style, (cont if idx else lead) + part))
    return rows


_OVERLAY_VEILS = {}     # ukuran -> surface selubung transparan (dibuat sekali)


def draw_kb_overlay(screen, fonts, trace, rect, scroll, translucent=True, with_close=True):
    """Gambar panel inferensi di `rect`. Return (close_rect | None, max_scroll)."""
    font_small = fonts.get("overlay", fonts["small"])
    font_bold = fonts.get("overlay_bold", fonts["ui_bold"])
    line_h = max(OVERLAY_LINE_H, font_small.get_linesize() + 1)
    if translucent:
        veil = _OVERLAY_VEILS.get(rect.size)
        if veil is None:
            veil = _OVERLAY_VEILS[rect.size] = pygame.Surface(rect.size, pygame.SRCALPHA)
            veil.fill((12, 20, 10, 238))
        screen.blit(veil, rect.topleft)
    else:
        pygame.draw.rect(screen, (20, 29, 17), rect, border_radius=6)
    pygame.draw.rect(screen, COLORS["accent"], rect, width=2, border_radius=6)

    screen.blit(font_bold.render(trace.title, True, COLORS["accent_hover"]), (rect.x + 10, rect.y + 7))
    close_rect = None
    if with_close:
        close_rect = pygame.Rect(rect.right - 84, rect.y + 5, 76, 24)
        pygame.draw.rect(screen, (70, 40, 36), close_rect, border_radius=5)
        label = font_small.render("Tutup X", True, COLORS["text_cream"])
        screen.blit(label, label.get_rect(center=close_rect.center))

    rows = overlay_wrapped_lines(trace, font_small, rect.w - 28)
    top = rect.y + 10 + font_bold.get_linesize() + 6
    visible = max(1, (rect.bottom - 8 - top) // line_h)
    if len(rows) > visible:     # sisakan satu baris di bawah untuk petunjuk gulir
        visible = max(1, visible - 1)
    max_scroll = max(0, len(rows) - visible)
    scroll = max(0, min(scroll, max_scroll))
    for i, (style, text) in enumerate(rows[scroll:scroll + visible]):
        screen.blit(font_small.render(text, True, OVERLAY_COLORS[style]), (rect.x + 12, top + i * line_h))
    if max_scroll:
        hint = font_small.render(f"gulir: roda mouse ({scroll + 1}-{min(len(rows), scroll + visible)}/{len(rows)})",
                                 True, COLORS["text_dim"])
        screen.blit(hint, (rect.right - 12 - hint.get_width(), rect.bottom - 6 - line_h))
    return close_rect, max_scroll


