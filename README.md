# Tahap 5 — LLM sebagai Agent dan Multi-Agent System

Dokumen ini hanya menjelaskan tambahan **Tahap 5** pada simulasi *Tank vs Drone*, yaitu:

| Materi | Topik                                              | Bagian kode                                                     |
| ------ | -------------------------------------------------- | --------------------------------------------------------------- |
| 10     | LLM sebagai agent (tools, execution loop, memori)  | [`llm_agents.py`](llm/llm_agents.py), [`llm_client.py`](llm/llm_client.py) |
| 11     | Multi-agent system (Agent-as-a-Tool)               | `OperatorDrone` di [`llm_agents.py`](llm/llm_agents.py)         |

LLM lokal dipasang ke mode battle. Integrasinya ke game ada di `BattleController` pada [`battle_ui.py`](interface/battle_ui.py). Penjelasan Tahap 4 (Materi 07–09) ada di branch `Tahap-4`.

---

## Menjalankan

```bash
pip install pygame
python tank_vs_drone_simulasi_ukraina.py   # permainan
python train_agent.py 6 1000               # training Agen Pelatih tanpa layar
python -m unittest discover -s tests -t .  # tes offline
```

---

## Struktur kode

Kode game dikelompokkan per fungsi ke dalam folder (paket Python). Urutan di tabel juga urutan impor: sebuah modul hanya mengimpor modul di atasnya. Jalankan semua perintah dari akar proyek.

| Folder         | File                                                                 | Isi                                                        |
| -------------- | -------------------------------------------------------------------- | ---------------------------------------------------------- |
| `environment/` | [`world.py`](environment/world.py)                                   | Konstanta medan, pembangkit peta (CSP)                     |
|                | [`pathfinding.py`](environment/pathfinding.py)                       | UCS / A*, line of sight, pola pencarian                    |
| `interface/`   | [`ui.py`](interface/ui.py)                                           | Warna, tata letak layar, tombol, overlay inferensi         |
| `combat/`      | [`battle.py`](combat/battle.py)                                      | Minimax / Alpha-Beta, loadout, `Encounter`, simulasi duel untuk LLM |
|                | [`balance.py`](combat/balance.py)                                    | Local search untuk keseimbangan, `--tune`                  |
|                | [`npc_local_search.py`](combat/npc_local_search.py)                  | Hill Climbing & Simulated Annealing untuk NPC              |
| `reasoning/`   | [`kb.py`](reasoning/kb.py)                                           | Knowledge base FOL, resolusi, pemuat `data/kb_rules.txt`   |
|                | [`planner.py`](reasoning/planner.py)                                 | STRIPS, planning graph                                     |
|                | [`command.py`](reasoning/command.py)                                 | Pusat komando musuh (KB + planner logistik, `data/drone_domain.txt`) |
|                | [`mdp.py`](reasoning/mdp.py)                                         | MDP, value iteration, Bayes & MEU, `--mdp-report`          |
| `llm/`         | [`llm_client.py`](llm/llm_client.py)                                 | Klien HTTP LLM, `.env`, log `llm_log.jsonl`                |
|                | [`llm_agents.py`](llm/llm_agents.py)                                 | Operator Drone (multi-agent) dan Agen Pelatih              |
| `interface/`   | [`battle_ui.py`](interface/battle_ui.py)                             | `BattleController` dan `BattleHUD` (mode battle)           |
|                | [`game.py`](interface/game.py)                                       | Kelas `Game` (mode eksplorasi)                             |
| (akar)         | [`tank_vs_drone_simulasi_ukraina.py`](tank_vs_drone_simulasi_ukraina.py) | `main()`: titik masuk dan main loop                    |
|                | [`train_agent.py`](train_agent.py)                                   | Training Agen Pelatih tanpa layar                          |
| `data/`        | `kb_rules.txt`, `drone_domain.txt`                                   | Aturan KB dan skema aksi planner                           |
| `tests/`       | [`test_llm_agents.py`](tests/test_llm_agents.py)                     | Tes offline modul LLM                                      |

File runtime (`.env`, `agent_memory.md`, `llm_cache.json`, `llm_log.jsonl`) tetap di akar proyek.

Ukuran tata letak (`CELL`, `PANEL_X`, `SCREEN_W`, dan lainnya) diubah `apply_layout()` saat jendela di-resize. Modul lain membacanya lewat `ui.CELL`, bukan `from ui import CELL`, agar nilai terbaru yang terbaca.

---

## Menyiapkan model

1. Buka **LM Studio**, muat `Qwen3-4B-Instruct-2507-Q8_0.gguf` dengan GPU offload maksimal, lalu jalankan Local Server (Developer → Start Server, alamat `http://127.0.0.1:1234/v1`).
2. Opsional: salin [`.env.example`](.env.example) menjadi `.env` untuk memakai server lain, misalnya Ollama, llama.cpp server, atau API cloud yang kompatibel dengan OpenAI.
3. Jalankan game seperti biasa. Tidak ada pustaka baru yang perlu dipasang; klien LLM hanya memakai pustaka standar Python.

Jika server tidak menyala, setiap giliran drone otomatis memakai Alpha-Beta, dan Tab Komando menampilkan alasannya.

## Materi 11 — Operator Drone (Agent-as-a-Tool)

Di mode battle, pilih **Algoritma NPC → Multi-Agent (LLM)**. Setiap kali drone non-kamikaze mendapat giliran, **Orchestrator** menjalankan *execution loop* (assemble → inferensi → branch → act → loop, maksimal 6 langkah) dengan *tool calling* native. Tool yang tersedia:

| Tool              | Fungsi                                                                                              |
| ----------------- | --------------------------------------------------------------------------------------------------- |
| `tanya_spesialis` | Memanggil spesialis **Ofensif**, **Defensif**, atau **Logistik** (Agent-as-a-Tool). Beberapa panggilan dalam satu langkah dijalankan paralel. |
| `simulasi_aksi`   | *Dry-run* satu aksi lewat `BattleState.apply_action` yang sama dengan Minimax: HP setelah aksi, proyeksi total damage ke tank, dan nilai Alpha-Beta aksi itu (tool komputasi presisi). |
| `putuskan`        | Keputusan akhir. Argumennya `pertimbangan` (*chain of thought*), `aksi`, dan `alasan`.              |

Orchestrator memutuskan sendiri spesialis mana yang ditanya, aksi mana yang disimulasikan, dan kapan berhenti. Spesialis juga menulis `pertimbangan` sebelum mengusulkan aksi.

### Ukuran keputusan: total damage ke tank

Deskripsi situasi yang dibaca semua agen memuat **proyeksi** untuk setiap aksi legal, dihitung oleh `damage_race()` di file game. Asumsinya: drone melakukan aksi itu, lalu tiap ronde tank menyerang drone ini. Drone membalas dengan ATTACK, atau REPAIR bila serangan tank berikutnya akan menghancurkannya dan kit masih ada. Hasilnya adalah total damage ke tank sebelum drone hancur, beserta jumlah rondenya.

Aturan agen: pilih aksi dengan proyeksi terbesar, karena DEFEND dan REPAIR memberi 0 damage. Spesialis Defensif dan Logistik hanya mengusulkan DEFEND atau REPAIR bila proyeksinya lebih besar dari ATTACK.

Aturan ini ditambahkan karena versi awal yang hanya melihat HP drone setelah satu serangan selalu memilih DEFEND, sehingga battle berlarut-larut. Konstanta `PROMPT_VERSION` di `llm/llm_agents.py` ikut masuk ke kunci cache, supaya keputusan lama tidak dipakai lagi setelah prompt berubah.

Keamanan dijaga di *harness*, bukan di prompt:

- Argumen `aksi` dibatasi enum aksi legal, lalu diperiksa ulang di Python.
- `putuskan` ditolak bila aksinya ilegal, atau bila Operator belum mendengar satu spesialis pun.
- **In-loop self-correction:** pesan error penolakan dikembalikan ke agen sebagai hasil tool, lalu agen memperbaiki keputusannya di langkah berikutnya. Bila agen menjawab dengan teks biasa, harness meminta keputusan berbentuk JSON schema dan tetap memverifikasinya.
- Bila 6 langkah habis atau server mati, drone memakai Alpha-Beta.

Satu ronde dijalankan di *thread* terpisah, sehingga layar tidak membeku selama operator berdiskusi. **Tab Komando** menampilkan jejak setiap langkah (tool yang dipanggil dan hasilnya, penolakan harness), pertimbangan, keputusan, jumlah langkah/koreksi, dan aksi Alpha-Beta sebagai pembanding.

Di mode ini, **Tabel Eksperimen** menambahkan blok **(5)** di bagian atas. Blok itu membandingkan **agen LLM tunggal** (tool `simulasi_aksi` dan `putuskan`, tanpa spesialis) dengan **Operator Drone (4 agen)** dari state yang sama. Kolom *Dipangkas* berisi jumlah langkah dan koreksi diri. Kolom *Skor* berisi nilai Alpha-Beta untuk aksi yang dipilih LLM, sehingga kualitas keputusan LLM bisa dibandingkan langsung dengan blok (1). Jawaban per state disimpan di `llm_cache.json`, jadi menjalankan ulang eksperimen tidak memanggil model lagi.

## Materi 10 — Agen Pelatih (episodic memory + reflection)

Setelah battle yang memakai mode LLM selesai, **Agen Pelatih** membaca log pertempuran dan memori lama di `agent_memory.md`. Agen ini mengkritik keputusan drone, lalu menambahkan maksimal tiga pelajaran baru berbentuk aturan "Jika … maka …". Lima pelajaran terakhir dimuat sebagai **briefing** di battle berikutnya dan ikut dibaca Orchestrator.

### Training tanpa layar

```
py train_agent.py 6 1000
```

Skrip [`train_agent.py`](train_agent.py) memainkan beberapa battle otomatis. Argumen pertama adalah jumlah battle dan argumen kedua seed awal.

- **Drone** dikendalikan Operator Drone.
- **Tank** dikendalikan `skilled_policy`, yaitu pemain mahir yang sama dengan yang dipakai tuning keseimbangan. Tank memprioritaskan kamikaze dan drone dengan HP terendah, serta reparasi dan bertahan tepat waktu.

Setelah setiap battle, Agen Pelatih menulis pelajaran ke `agent_memory.md`. Briefing di battle berikutnya memakai pelajaran terbaru.

Seed yang sama juga dimainkan oleh drone Alpha-Beta. Skrip lalu mencetak perbandingan persentase HP tank yang berhasil dihancurkan, sebagai ukuran seberapa menantang drone LLM.

Hasil training dengan Qwen3-4B (seed 1000–1005, persentase = HP tank yang dihancurkan):

| Seed          | Putaran 1 (LLM / AB) | Putaran 2 (LLM / AB) | Hasil putaran 2   |
| ------------- | -------------------- | -------------------- | ----------------- |
| 1000          | 49% / 57%            | 57% / 57%            | kalah, 8 ronde    |
| 1001          | 50% / 50%            | 50% / 50%            | kalah, 4 ronde    |
| 1002          | 100% / 100%          | 100% / 100%          | menang, 21 ronde  |
| 1003          | 58% / 100%           | 100% / 100%          | menang, 25 ronde  |
| 1004          | 40% / 84%            | 90% / 84%            | kalah, 14 ronde   |
| 1005          | 64% / 77%            | 71% / 77%            | kalah, 8 ronde    |
| **Rata-rata** | **60% / 78%**        | **78% / 78%**        | menang 2 dari 6   |

Putaran 1 memakai proyeksi tanpa reparasi lanjutan, sehingga drone menyerang terus dan habis di ronde 6, sebelum bantuan drone datang. Putaran 2 memakai proyeksi dengan reparasi dan nilai Alpha-Beta di `simulasi_aksi`. Hasilnya, Operator Drone setara Alpha-Beta dan menang 2 dari 6 battle melawan pemain mahir: menantang, tetapi tidak mustahil.

## PEAS drone

| PEAS            | Fase eksplorasi (peta grid)                                                          | Fase battle (giliran)                                                                      |
| --------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| **Performance** | Menemukan dan mencapai tank dengan biaya jalur kecil (`search()` UCS/A*, atau MDP)   | `battle_utility()`: menang cepat / kalah lambat; di mode LLM, total damage ke tank          |
| **Environment** | Grid hasil CSP: tembok, hutan, bahaya, cuaca; tank bergerak; dua drone               | `BattleState` / `Encounter`: satu tank (pemain) vs beberapa drone, bantuan setelah ronde 6 |
| **Actuators**   | Bergerak satu sel; status `searching` / `chasing` / `investigating`                  | `ATTACK`, `DEFEND`, `REPAIR` (`legal_actions()`, `apply_action()`)                          |
| **Sensors**     | `can_detect_tank()` (radius pandang + line of sight), posisi terakhir dari KB, percept cuaca untuk `WeatherBelief` | `Encounter.projection()`: HP, kit, status bertahan kedua pihak; di mode LLM ditambah briefing |

Fase eksplorasi bersifat *partially observable*, stokastik di mode MDP, dan dinamis. Fase battle bersifat *fully observable*, deterministik, dan kompetitif (*zero-sum*).

## File yang dihasilkan saat game berjalan

| File               | Isi                                                                  |
| ------------------ | -------------------------------------------------------------------- |
| `agent_memory.md`  | Memori episodik Agen Pelatih (evaluasi + pelajaran per battle)       |
| `llm_cache.json`   | Cache keputusan Operator Drone dan agen tunggal per state              |
| `llm_log.jsonl`    | Log tiap panggilan LLM: agen, model, latensi, token, jawaban, error  |

Tes offline (tanpa server LLM): `py -m unittest test_llm_agents`.
