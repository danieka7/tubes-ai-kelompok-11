"""Training Operator Drone lewat self-play tanpa layar (Materi 10: episodic memory + reflection).

Tiap battle: drone dikendalikan Operator Drone LLM, tank dikendalikan skilled_policy
(pemain mahir: memprioritaskan kamikaze & drone HP terendah, reparasi/bertahan tepat
waktu) supaya pelajaran yang terkumpul berguna melawan pemain yang bermain bagus.
Setelah battle, Agen Pelatih menulis pelajaran ke agent_memory.md dan briefing
berikutnya memakai pelajaran terbaru. Sebagai patokan tingkat tantangan, seed yang
sama juga dimainkan drone Alpha-Beta.

Jalankan (server LLM harus menyala):  py train_agent.py [jumlah_battle] [seed_awal]
"""
import os
import random
import sys
import time
from collections import Counter

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from llm import llm_agents  # noqa: E402
from combat.battle import battle_simulator, battle_situation, Encounter, NPC, TUNED_PARAMS  # noqa: E402
from combat.balance import CachedChooser, SIM_ROUND_LIMIT, skilled_policy  # noqa: E402
from llm.llm_client import LLMError  # noqa: E402


def play(seed, chooser):
    """Satu battle penuh melawan skilled_policy. Returns (Encounter, baris log)."""
    rng = random.Random(seed)
    enc = Encounter(TUNED_PARAMS, rng)
    chooser.enc = enc   # Operator perlu tahu jumlah drone hidup
    trace = []
    while not enc.is_over() and enc.round_no <= SIM_ROUND_LIMIT:
        trace.append(f"-- Ronde {enc.round_no} | HP tank {max(0, enc.tank_hp):.0f}/{enc.tank_max_hp}, "
                     f"kit tank {enc.tank_repair_kits}")
        action, target = skilled_policy(enc, rng)
        trace += enc.play_round(action, target, chooser)
        trace += chooser.notes
        chooser.notes = []
    return enc, trace


class AlphaBetaChooser(CachedChooser):
    """Drone Alpha-Beta sebagai patokan tantangan."""
    enc, notes = None, []


class OperatorChooser:
    """chooser(BattleState) -> aksi untuk Encounter, memakai Operator Drone + fallback Alpha-Beta."""

    def __init__(self, briefing):
        self.council = llm_agents.OperatorDrone()
        self.fallback = CachedChooser()
        self.briefing, self.enc = briefing, None
        self.actions, self.calls, self.fallbacks, self.notes = Counter(), 0, 0, []

    def __call__(self, state):
        alive = len(self.enc.alive_drones())
        try:
            rec = self.council.decide(battle_situation(state, alive), self.briefing, battle_simulator(state))
        except LLMError as e:
            self.fallbacks += 1
            self.notes.append(f"   (LLM gagal: {e}; {state.npcSpec.name} memakai Alpha-Beta)")
            return self.fallback(state)
        self.calls += rec["calls"]
        self.actions[rec["aksi"]] += 1
        self.notes.append(f"   alasan operator ({state.npcSpec.name} HP {state.npcHP:.0f}): {rec['alasan']}")
        return rec["aksi"]


def summary(enc):
    lost = enc.tank_max_hp - max(0.0, enc.tank_hp)
    return lost, 100.0 * lost / enc.tank_max_hp


def main():
    battles = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    print(f"Training {battles} battle melawan skilled_policy, memori: {llm_agents.MEMORY_PATH}")
    rows = []
    for i in range(battles):
        seed = seed0 + i
        base_enc, _ = play(seed, AlphaBetaChooser())
        base_lost, base_pct = summary(base_enc)

        chooser = OperatorChooser(llm_agents.load_briefing())
        t0 = time.perf_counter()
        enc, trace = play(seed, chooser)
        lost, pct = summary(enc)
        won = enc.winner() == NPC
        outcome = (f"Drone {'MENANG' if won else 'KALAH'} setelah {enc.round_no} ronde "
                   f"(HP tank tersisa {max(0, enc.tank_hp):.0f}/{enc.tank_max_hp})")
        acts = ", ".join(f"{a} {n}x" for a, n in chooser.actions.most_common())
        stats = [f"STATISTIK: aksi drone {acts}; damage ke tank {lost:.0f} ({pct:.0f}% HP). "
                 f"Pembanding drone Alpha-Beta di battle yang sama: damage {base_lost:.0f} ({base_pct:.0f}% HP)."]
        try:
            coach = llm_agents.run_coach(trace + stats, outcome)
            lessons = coach["pelajaran"]
        except LLMError as e:
            lessons = [f"(Pelatih gagal: {e})"]
        rows.append((seed, won, enc.round_no, pct, base_pct, acts, chooser.fallbacks))
        print(f"\n[{i + 1}/{battles}] seed {seed}: {outcome} | damage {pct:.0f}% HP tank "
              f"(Alpha-Beta {base_pct:.0f}%) | {acts} | fallback {chooser.fallbacks} | "
              f"{time.perf_counter() - t0:.0f} s")
        for lesson in lessons:
            print(f"   + {lesson}")

    print("\nRingkasan:")
    print(f"{'seed':>6} {'hasil':>7} {'ronde':>6} {'LLM %':>6} {'AB %':>6}  aksi")
    for seed, won, rounds, pct, base_pct, acts, _ in rows:
        print(f"{seed:>6} {'MENANG' if won else 'KALAH':>7} {rounds:>6} {pct:>6.0f} {base_pct:>6.0f}  {acts}")
    avg = sum(r[3] for r in rows) / len(rows)
    avg_ab = sum(r[4] for r in rows) / len(rows)
    print(f"Rata-rata damage ke tank: Operator LLM {avg:.0f}% vs Alpha-Beta {avg_ab:.0f}%")


if __name__ == "__main__":
    main()
