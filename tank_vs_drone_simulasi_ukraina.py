"""Tank vs Drone Simulasi Ukraina -- titik masuk dan main loop.

Kode dipecah per fungsi ke folder environment/, combat/, reasoning/, llm/ dan
interface/, dengan urutan dependensi: world, pathfinding, ui, battle, balance,
npc_local_search, kb, planner, command, mdp, battle_ui, game, lalu file ini.
Nomor BAGIAN di tiap modul sama dengan versi satu file.

Basis pengetahuan tetap dibaca dari data/kb_rules.txt; bila file
itu tidak ada, aturan bawaan (DEFAULT_RULES) yang dipakai.
Skema aksi planner logistik dibaca dari data/drone_domain.txt; bila file itu tidak ada
atau salah sintaks, DEFAULT_LOGISTICS_SCHEMAS yang dipakai.

Jalankan:  python tank_vs_drone_simulasi_ukraina.py [--tune [n] | --mdp-report]
"""
import sys

import pygame

from interface import ui
from interface.ui import MIN_SCREEN_H, MIN_SCREEN_W
from combat.balance import run_tuning_cli, TUNE_FLAG
from reasoning.mdp import run_mdp_report
from interface.game import Game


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