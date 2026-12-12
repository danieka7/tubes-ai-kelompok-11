"""Agen LLM untuk mode battle Tank vs Drone (Paket 4).

Materi 10 -- LLM sebagai agent:
    * Orchestrator dan agen tunggal adalah agen dengan EXECUTION LOOP
      (assemble -> inferensi -> branch -> act -> loop, maks MAX_LANGKAH langkah)
      dan TOOLS lewat tool calling native: simulasi_aksi (dry-run aksi di
      BattleState) dan putuskan (keputusan akhir).
    * Harness memverifikasi setiap panggilan tool (guardrail). Bila ditolak,
      pesan error dikembalikan ke agen supaya ia memperbaiki diri
      (in-loop self-correction), bukan langsung fallback.
    * Chain of Thought: agen menulis `pertimbangan` sebelum `aksi`.
    * Agen Pelatih: setelah battle, membaca log + memori lama di
      agent_memory.md (episodic memory), mengkritik keputusan drone
      (self-critique), dan menyimpan pelajaran baru (reflection). Pelajaran
      terakhir dibacakan sebagai briefing di battle berikutnya.

Materi 11 -- Multi-agent, pola Agent-as-a-Tool (centralized orchestration):
    Orchestrator memanggil spesialis Ofensif / Defensif / Logistik lewat tool
    tanya_spesialis. Spesialis yang diminta dalam satu langkah dijalankan
    paralel. Orchestrator tetap memegang kendali dan memutuskan aksi.
    Keputusan per state disimpan di llm_cache.json supaya state yang sama
    (mis. di Tabel Eksperimen) tidak dihitung ulang.

Modul ini tidak bergantung pada pygame maupun file game; state battle
dikirim sebagai dict `situasi` dan tool simulasi sebagai fungsi `simulate`
(lihat battle_situation() dan battle_simulator() di file game).
"""
import hashlib
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from llm.llm_client import HERE, LLMError, chat_json, chat_tools

MEMORY_PATH = HERE / "agent_memory.md"
CACHE_PATH = HERE / "llm_cache.json"
BRIEFING_SIZE = 5          # jumlah pelajaran terakhir yang dibacakan sebagai briefing
TRACE_TAIL = 60            # baris log battle terakhir yang dikirim ke Pelatih
MAX_LANGKAH = 6            # batas execution loop (mencegah infinite loop / thrashing)

ACTION_LABELS = {"ATTACK": "Serang", "DEFEND": "Bertahan", "REPAIR": "Reparasi"}

SPECIALISTS = {
    "Ofensif": ("Kamu Spesialis Ofensif. Fokusmu: memberi damage sebesar-besarnya ke tank "
                "dan menghancurkannya secepat mungkin."),
    "Defensif": ("Kamu Spesialis Defensif. Fokusmu: umur drone, tetapi umur hanya berharga bila "
                 "dipakai menyerang. Usulkan DEFEND HANYA bila proyeksinya memberi total damage ke "
                 "tank LEBIH BESAR daripada ATTACK; bila sama atau lebih kecil, usulkan ATTACK."),
    "Logistik": ("Kamu Spesialis Logistik. Fokusmu: kit reparasi drone. Usulkan REPAIR bila proyeksinya "
                 "memberi total damage ke tank lebih besar daripada ATTACK; selain itu usulkan ATTACK "
                 "dan simpan kit."),
}

RULES = (
    "Kamu bagian dari tim Operator Drone yang mengendalikan drone musuh dalam game Tank vs Drone. "
    "Aturan: tiap ronde tank bertindak dulu, lalu drone. ATTACK memberi damage ke tank. "
    "DEFEND membuat serangan tank berikutnya ke drone ini hanya setengah damage. "
    "REPAIR memulihkan HP drone dan memakai 1 kit. Drone menang bila HP tank habis. "
    "Drone yang bertahan hidup lebih lama memberi waktu bagi bantuan drone baru untuk datang. "
    "PENTING: DEFEND dan REPAIR memberi 0 damage; bertahan terus membuat tank tidak pernah hancur. "
    "Ukuran keputusan yang benar adalah TOTAL DAMAGE KE TANK sebelum drone ini hancur (lihat proyeksi): "
    "pilih aksi dengan proyeksi TERBESAR. REPAIR bisa unggul bila HP drone rendah; kit yang belum terpakai "
    "saat drone hancur terbuang percuma."
)

# Naikkan bila prompt / aturan berubah supaya keputusan lama di llm_cache.json tidak dipakai lagi.
PROMPT_VERSION = 5


def _schema_action(legal):
    """Jawaban spesialis: pertimbangan ditulis DULU (chain of thought), baru aksi."""
    return {
        "type": "object",
        "properties": {"pertimbangan": {"type": "string"},
                       "aksi": {"type": "string", "enum": list(legal)},
                       "alasan": {"type": "string"}},
        "required": ["pertimbangan", "aksi", "alasan"], "additionalProperties": False,
    }


def _tool(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


def _tools(legal, with_specialists):
    aksi = {"type": "string", "enum": list(legal), "description": "Salah satu aksi legal."}
    tools = [
        _tool("simulasi_aksi",
              "Dry-run satu aksi drone: HP setelah aksi, proyeksi total damage ke tank, dan nilai Alpha-Beta aksi itu.",
              {"aksi": aksi}, ["aksi"]),
        _tool("putuskan",
              "Keputusan akhir. Tulis pertimbangan langkah demi langkah DULU, baru aksi. Mengakhiri giliran.",
              {"pertimbangan": {"type": "string", "description": "Penalaran langkah demi langkah, maks 3 kalimat."},
               "aksi": aksi,
               "alasan": {"type": "string", "description": "Ringkasan alasan, maks 20 kata."}},
              ["pertimbangan", "aksi", "alasan"]),
    ]
    if with_specialists:
        tools.insert(0, _tool(
            "tanya_spesialis",
            "Minta usulan satu spesialis tim Operator Drone. Panggil beberapa kali dalam satu langkah untuk bertanya paralel.",
            {"nama": {"type": "string", "enum": list(SPECIALISTS), "description": "Nama spesialis."}}, ["nama"]))
    return tools


SCHEMA_COACH = {
    "type": "object",
    "properties": {
        "evaluasi": {"type": "string"},
        "pelajaran": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["evaluasi", "pelajaran"], "additionalProperties": False,
}


def describe(s):
    """Ubah dict situasi jadi teks; angka turunan dihitung di sini agar model 4B tidak salah hitung."""
    yn = {True: "ya", False: "tidak"}
    drone_hit = s["drone_damage"]
    if s["tank_defending"]:
        drone_hit *= 1.0 - s["defend_reduction"] * (1.0 - s["drone_pierce"])
    tank_hit = s["tank_damage"] * (1.0 - s["defend_reduction"]) if s["drone_defending"] else s["tank_damage"]
    lines = [
        f"Drone yang mengambil keputusan: {s['loadout']} "
        f"(HP {s['drone_hp']:.0f}/{s['drone_max_hp']}, kit reparasi {s['drone_kits']}, "
        f"sedang bertahan: {yn[s['drone_defending']]}).",
        f"Tank: HP {s['tank_hp']:.0f}/{s['tank_max_hp']}, kit reparasi {s['tank_kits']}, "
        f"sedang bertahan: {yn[s['tank_defending']]}. Drone lain yang masih hidup: {s['drones_alive'] - 1}.",
        f"Jika drone ATTACK sekarang: tank kena {drone_hit:.0f} damage "
        f"(perlu sekitar {math.ceil(s['tank_hp'] / max(drone_hit, 1)):.0f} serangan untuk menghancurkan tank).",
        f"Serangan tank berikutnya ke drone ini: {tank_hit:.0f} damage, atau "
        f"{s['tank_damage'] * (1.0 - s['defend_reduction']):.0f} bila drone DEFEND. "
        f"Drone hancur setelah sekitar {math.ceil(s['drone_hp'] / s['tank_damage']):.0f} serangan tank.",
        f"REPAIR memulihkan {s['repair_heal']} HP (maksimal sampai {s['drone_max_hp']}).",
        f"Aksi legal: {', '.join(s['legal'])}.",
    ]
    for aksi, (damage, rounds) in (s.get("proyeksi") or {}).items():
        lines.append(f"Proyeksi {aksi} sekarang lalu ATTACK, REPAIR saat nyaris hancur (tank terus menyerang drone ini): "
                     f"total damage ke tank {damage:.0f} dalam {rounds} ronde.")
    return "\n".join(lines)


def _briefing_text(briefing):
    if not briefing:
        return "Belum ada pelajaran dari pertempuran sebelumnya."
    return "Pelajaran dari pertempuran sebelumnya:\n" + "\n".join(f"- {b}" for b in briefing)


def _system_prompt(with_specialists, briefing):
    steps = ["Kerjakan dalam beberapa langkah dengan memanggil tool."]
    if with_specialists:
        steps.append("1. Panggil tanya_spesialis untuk spesialis yang relevan (boleh beberapa sekaligus).")
    steps.append(f"{len(steps)}. Panggil simulasi_aksi untuk SETIAP aksi legal (boleh sekaligus) untuk melihat "
                 "akibatnya dan nilai Alpha-Beta-nya. Nilai Alpha-Beta adalah patokan kuat; menyimpang hanya bila "
                 "pelajaran briefing memberi alasan jelas.")
    steps.append(f"{len(steps)}. Akhiri dengan memanggil tool putuskan. Tulis pertimbangan langkah demi langkah "
                 "DI DALAM argumen putuskan, jangan sebagai teks biasa.")
    steps.append("Selalu jawab dengan memanggil tool, tidak pernah dengan teks biasa.")
    role = ("Kamu Orchestrator (komandan) tim Operator Drone dan memegang keputusan akhir."
            if with_specialists else "Kamu agen tunggal pengendali drone ini.")
    return f"{RULES}\n{role}\n" + "\n".join(steps) + f"\n{_briefing_text(briefing)}"


class _Run:
    """State satu execution loop: pesan, jejak untuk Tab Komando, dan statistik."""

    def __init__(self):
        self.jejak = []          # [[gaya, teks], ...] -- disimpan di cache, jadi list biasa
        self.konsultasi = []     # [[nama, aksi, alasan], ...]
        self.calls = 0
        self.tokens = 0
        self.koreksi = 0

    def note(self, style, text):
        self.jejak.append([style, text])


class OperatorDrone:
    """Orchestrator + 3 spesialis. Thread-safe untuk dipanggil dari worker thread game."""

    def __init__(self, cache_path=CACHE_PATH):
        self.cache_path = cache_path
        self._lock = threading.Lock()
        try:
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.cache = {}

    def _key(self, kind, situasi, briefing):
        raw = json.dumps([PROMPT_VERSION, kind, situasi, briefing], sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _cached(self, key):
        with self._lock:
            rec = self.cache.get(key)
        return dict(rec, cached=True, calls=0, tokens=0, ms=0.0) if rec else None

    def _store(self, key, rec):
        with self._lock:
            self.cache[key] = rec
            try:
                self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass  # cache hanya mempercepat; gagal simpan tidak boleh menghentikan battle

    def _ask_specialist(self, name, desc, legal):
        """Sub-agen (dipanggil sebagai tool). Returns (nama, aksi, alasan, pertimbangan, token)."""
        obj, tokens = chat_json(
            f"Spesialis-{name}",
            [{"role": "system", "content": f"{RULES}\n{SPECIALISTS[name]}\nTulis pertimbangan langkah demi "
                                           "langkah (maks 2 kalimat), lalu aksi usulanmu dan alasan maks 15 kata."},
             {"role": "user", "content": desc}],
            _schema_action(legal), max_tokens=200,
        )
        if obj.get("aksi") not in legal:
            raise LLMError(f"spesialis {name} mengusulkan aksi tidak legal: {obj.get('aksi')!r}")
        return name, obj["aksi"], str(obj.get("alasan", "")).strip(), str(obj.get("pertimbangan", "")).strip(), tokens

    def decide(self, situasi, briefing, simulate):
        """Keputusan Operator Drone (multi-agent) untuk satu drone. Raises LLMError bila gagal."""
        return self._run("operator", situasi, briefing, simulate, with_specialists=True)

    def decide_single(self, situasi, briefing, simulate):
        """Agen LLM tunggal (tools sama, tanpa spesialis) -- pembanding di Tabel Eksperimen."""
        return self._run("tunggal", situasi, briefing, simulate, with_specialists=False)

    def _run(self, kind, situasi, briefing, simulate, with_specialists):
        key = self._key(kind, situasi, briefing)
        hit = self._cached(key)
        if hit:
            return hit
        t0 = time.perf_counter()
        legal = situasi["legal"]
        desc = describe(situasi)
        agent = "Orchestrator" if with_specialists else "Agen-tunggal"
        tools = _tools(legal, with_specialists)
        messages = [{"role": "system", "content": _system_prompt(with_specialists, briefing)},
                    {"role": "user", "content": desc}]
        run = _Run()

        for step in range(1, MAX_LANGKAH + 1):               # execution loop
            msg, tokens = chat_tools(f"{agent}-langkah{step}", messages, tools)   # inferensi
            run.calls += 1
            run.tokens += tokens
            calls = msg.get("tool_calls") or []
            reply = {"role": "assistant", "content": msg.get("content") or ""}
            messages.append(dict(reply, tool_calls=calls) if calls else reply)
            if calls:                                         # branch -> act
                final = self._act(calls, messages, run, step, desc, legal, simulate, with_specialists)
            else:
                final = self._force_decision(agent, messages, run, step, legal, with_specialists)
            if final:
                rec = dict(final, jejak=run.jejak, panggil=[k[0] for k in run.konsultasi],
                           usulan=run.konsultasi, langkah=step, koreksi=run.koreksi)
                self._store(key, rec)
                return dict(rec, cached=False, calls=run.calls, tokens=run.tokens,
                            ms=(time.perf_counter() - t0) * 1000.0)
        raise LLMError(f"{agent} tidak memanggil putuskan dalam {MAX_LANGKAH} langkah")

    def _force_decision(self, agent, messages, run, step, legal, with_specialists):
        """Model menjawab teks biasa, bukan tool. LM Studio tidak bisa memaksa satu tool tertentu,
        jadi harness meminta keputusan berbentuk JSON schema lalu tetap memverifikasinya."""
        run.koreksi += 1
        run.note("warn", f"   L{step}: menjawab teks, bukan tool -> harness meminta keputusan terstruktur")
        obj, tokens = chat_json(
            f"{agent}-langkah{step}-terstruktur",
            messages + [{"role": "user", "content": "Ubah jawabanmu menjadi keputusan: pertimbangan singkat, "
                                                    "aksi, dan alasan."}],
            _schema_action(legal), max_tokens=200,
        )
        run.calls += 1
        run.tokens += tokens
        result, final = self._verify(obj, legal, run, with_specialists)
        if final is None:
            run.koreksi += 1
            run.note("warn", f"   L{step}: keputusan {obj.get('aksi')} DITOLAK harness -> {result}")
            messages.append({"role": "user", "content": result})
        return final

    def _act(self, calls, messages, run, step, desc, legal, simulate, with_specialists):
        """Jalankan tool yang diminta model. Returns dict keputusan bila putuskan diterima."""
        parsed = []
        for i, call in enumerate(calls):
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = None
            parsed.append((call.get("id") or f"call_{step}_{i}", fn.get("name"), args))

        # Spesialis yang diminta dalam satu langkah dijalankan paralel lebih dulu.
        asks = [(cid, args["nama"]) for cid, name, args in parsed
                if name == "tanya_spesialis" and with_specialists and isinstance(args, dict)
                and args.get("nama") in SPECIALISTS]
        answers = {}
        if asks:
            with ThreadPoolExecutor(max_workers=len(asks)) as pool:
                done = list(pool.map(lambda a: self._ask_specialist(a[1], desc, legal), asks))
            for (cid, _), (nama, aksi, alasan, pertimbangan, tokens) in zip(asks, done):
                run.calls += 1
                run.tokens += tokens
                run.konsultasi.append([nama, aksi, alasan])
                run.note("normal", f"   L{step}: tanya_spesialis({nama}) -> {ACTION_LABELS[aksi]}: {alasan}")
                answers[cid] = f"{nama} mengusulkan {aksi}. Pertimbangan: {pertimbangan} Alasan: {alasan}"

        final = None
        for cid, name, args in parsed:
            if cid in answers:
                result = answers[cid]
            elif not isinstance(args, dict):
                result = f"ERROR: argumen {name} bukan JSON yang valid."
                run.koreksi += 1
                run.note("warn", f"   L{step}: {name} -> {result}")
            elif name == "simulasi_aksi":
                if args.get("aksi") in legal:
                    result = simulate(args["aksi"])
                    run.note("dim", f"   L{step}: simulasi_aksi({args['aksi']}) -> {result}")
                else:
                    result = f"ERROR: aksi {args.get('aksi')!r} tidak legal. Aksi legal: {', '.join(legal)}."
            elif name == "putuskan":
                result, final = self._verify(args, legal, run, with_specialists)
                if final is None:
                    run.koreksi += 1
                    run.note("warn", f"   L{step}: putuskan({args.get('aksi')}) DITOLAK harness -> {result}")
            else:
                result = f"ERROR: tool {name!r} tidak tersedia."
            if result.startswith("ERROR") and name != "putuskan" and isinstance(args, dict):
                run.koreksi += 1
                run.note("warn", f"   L{step}: {name} -> {result}")
            messages.append({"role": "tool", "tool_call_id": cid, "content": result})
        return final

    @staticmethod
    def _verify(args, legal, run, with_specialists):
        """Guardrail di harness, bukan di prompt. Returns (teks hasil tool, keputusan | None)."""
        aksi = args.get("aksi")
        if aksi not in legal:
            return f"ERROR: aksi {aksi!r} tidak legal di state ini. Aksi legal: {', '.join(legal)}. Perbaiki.", None
        if with_specialists and not run.konsultasi:
            return "ERROR: Operator wajib mendengar minimal satu spesialis dulu. Panggil tanya_spesialis.", None
        decision = {"aksi": aksi, "alasan": str(args.get("alasan", "")).strip(),
                    "pertimbangan": str(args.get("pertimbangan", "")).strip()}
        return "Keputusan diterima.", decision


_STEP_RE = re.compile(r"^\s*L(\d+): (\w+)\((.*?)\) -> (.*)$")


def _num(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def _short_simulation(text):
    """Ringkas hasil simulasi_aksi (paragraf untuk LLM) menjadi satu baris angka.
    Teks tak dikenal dikembalikan apa adanya supaya tidak ada info yang hilang."""
    drone, tank = _num(r"HP drone (\d+/\d+)", text), _num(r"HP tank (\d+/\d+)", text)
    if not (drone and tank):
        return re.sub(r"^Setelah \w+: ", "", text)
    dmg = _num(r"damage ke tank sekarang: (\d+)", text)
    parts = [f"drone {drone}", f"tank {tank}" + (f" (-{dmg})" if dmg and dmg != "0" else "")]
    if "Tank HANCUR" in text:
        parts.append("TANK HANCUR")
    elif "Drone ikut hancur" in text:
        parts.append("drone ikut hancur")
    balas = _num(r"HP drone menjadi (\d+)", text)
    if balas:
        parts.append(f"dibalas tank -> drone {balas}" + (" HANCUR" if "(drone HANCUR)" in text else ""))
    total, rounds = _num(r"total damage ke tank (\d+)", text), _num(r"dalam (\d+) ronde", text)
    if total:
        parts.append(f"proyeksi {total} dmg/{rounds} ronde" + (" (tank hancur)" if "tank HANCUR" in text else ""))
    nilai = _num(r"Nilai Alpha-Beta aksi ini: (-?\d+)", text)
    if nilai:
        parts.append(f"nilai AB {nilai}")
    return " | ".join(parts)


def _format_step(style, text):
    """Satu baris jejak execution loop -> 'L1 spesialis Ofensif -> Serang: ...'."""
    m = _STEP_RE.match(text)
    if not m:
        return style, "    " + text.strip()
    step, tool, arg, result = m.groups()
    if tool == "tanya_spesialis":
        return style, f"    L{step} spesialis {arg} -> {result}"
    if tool == "simulasi_aksi":
        return style, f"    L{step} simulasi {ACTION_LABELS.get(arg, arg)} -> {_short_simulation(result)}"
    return style, f"    L{step} {tool}({arg}) -> {result}"


def format_decision(header, rec, baseline=None):
    """Baris (gaya, teks) untuk Tab Komando. gaya: hdr|good|bad|warn|dim|normal.

    Urutan: keputusan dulu (yang paling dicari saat debug), lalu jejak execution
    loop per langkah, pertimbangan CoT, dan statistik biaya di baris terakhir."""
    verdict = ""
    if baseline:
        verdict = ("   | Alpha-Beta juga " if baseline == rec["aksi"] else "   | Alpha-Beta BEDA: ") \
            + ACTION_LABELS[baseline]
    lines = [("dim", ""), ("hdr", header),
             ("good", f"  Keputusan: {ACTION_LABELS[rec['aksi']].upper()}{verdict}"),
             ("normal", f"    Alasan: {rec['alasan']}")]
    if rec.get("jejak"):
        lines.append(("dim", "  Jejak execution loop (L = langkah):"))
        lines += [_format_step(style, text) for style, text in rec["jejak"]]
    if rec.get("pertimbangan"):
        lines.append(("dim", f"  Pertimbangan (CoT): {rec['pertimbangan']}"))
    if rec.get("cached"):
        stats = "diambil dari llm_cache.json (0 panggilan LLM)"
    else:
        stats = (f"{rec['langkah']} langkah, {rec['koreksi']} koreksi, {rec['calls']} panggilan LLM, "
                 f"{rec['tokens']} token, {rec['ms'] / 1000:.1f} s")
    lines.append(("dim", f"  Biaya: {stats}"))
    return lines


# ---------------------------------------------------------------------------
# Agen Pelatih + memori episodik
# ---------------------------------------------------------------------------
def load_lessons(path=MEMORY_PATH):
    """Semua pelajaran (baris '- ...') di agent_memory.md, urut dari yang terlama."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    return [line[2:].strip() for line in text.splitlines() if line.startswith("- ") and line[2:].strip()]


def load_briefing(path=MEMORY_PATH):
    return load_lessons(path)[-BRIEFING_SIZE:]


def run_coach(trace_lines, outcome, path=MEMORY_PATH):
    """Refleksi pasca-battle. Menulis pelajaran baru ke agent_memory.md.

    Returns: {"evaluasi": str, "pelajaran": [str], "tokens": int}. Raises LLMError.
    """
    old = load_lessons(path)
    known = "\n".join(f"- {x}" for x in old[-10:]) or "(kosong)"
    log = "\n".join(trace_lines[-TRACE_TAIL:])
    obj, tokens = chat_json(
        "Pelatih",
        [{"role": "system", "content": (
            f"{RULES}\nKamu Agen Pelatih untuk Operator Drone drone. Baca log pertempuran, kritik keputusan "
            "DRONE (bukan tank): kapan keputusannya tepat atau keliru. Lalu tulis maksimal 3 pelajaran baru "
            "yang konkret, berbentuk aturan 'Jika ... maka ...', dan belum ada di memori. "
            "Syarat 'Jika' hanya boleh memakai hal yang dilihat drone saat memutuskan: HP drone, HP tank, "
            "kit reparasi, tank sedang bertahan atau tidak, jenis drone (Misil/Bom), dan proyeksi damage. "
            "Bila ada baris STATISTIK, bandingkan damage Operator dengan Alpha-Beta: bila Operator lebih kecil, "
            "cari keputusan yang membuang damage. "
            "Evaluasi maksimal 2 kalimat. Format jawaban: "
            '{"evaluasi": "...", "pelajaran": ["Jika ... maka ...", "..."]}')},
         {"role": "user", "content": f"Hasil: {outcome}\n\nMemori lama:\n{known}\n\nLog pertempuran:\n{log}"}],
        SCHEMA_COACH, max_tokens=400,
    )
    evaluasi = str(obj.get("evaluasi", "")).strip()
    lessons = [" ".join(str(p).split()) for p in obj.get("pelajaran", []) if str(p).strip()][:3]
    new = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if new:
            f.write("# Memori Agen Pelatih (Operator Drone)\n\n"
                    "Ditulis otomatis setelah tiap battle mode Multi-Agent (LLM). "
                    "Baris berawalan '- ' dibacakan sebagai briefing.\n")
        f.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')} -- {outcome}\n")
        f.write(f"Evaluasi: {' '.join(evaluasi.split())}\n")
        for lesson in lessons:
            f.write(f"- {lesson}\n")
    return {"evaluasi": evaluasi, "pelajaran": lessons, "tokens": tokens}
