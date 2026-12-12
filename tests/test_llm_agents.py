"""Tes offline Paket 4 (tanpa server LLM). Jalankan: py -m unittest test_llm_agents"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llm import llm_agents
from llm.llm_client import LLMError, parse_json_reply

SITUASI = {
    "loadout": "Misil", "drone_hp": 20.0, "drone_max_hp": 35, "drone_kits": 0, "drone_damage": 14,
    "drone_pierce": 0.5, "drone_defending": False, "tank_hp": 120.0, "tank_max_hp": 225, "tank_kits": 2,
    "tank_defending": True, "tank_damage": 18, "defend_reduction": 0.5, "repair_heal": 30,
    "drones_alive": 2, "legal": ["ATTACK", "DEFEND"],
}


def fake_chat(agent, messages, schema, **kw):
    if "pelajaran" in schema["properties"]:
        return {"evaluasi": "Terlalu pasif.", "pelajaran": ["Jika tank bertahan maka tetap serang.", " "]}, 10
    return {"pertimbangan": "HP drone rendah.", "aksi": "DEFEND", "alasan": "bertahan dulu"}, 10


def call(name, **args):
    return {"id": f"c_{name}_{len(args)}", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted_tools(*steps):
    """chat_tools tiruan: tiap panggilan mengembalikan langkah berikutnya dari skrip."""
    replies = iter(steps)
    return lambda agent, messages, tools, **kw: ({"content": "", "tool_calls": next(replies)}, 100)


class TestLlmAgents(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_parse_json_reply_strips_think_and_prose(self):
        self.assertEqual(parse_json_reply('<think>{"x":0}</think> Jawab: {"aksi": "ATTACK"} ok'), {"aksi": "ATTACK"})
        with self.assertRaises(LLMError):
            parse_json_reply("tidak ada json")

    def test_chat_json_retries_without_schema_on_empty_reply(self):
        from llm import llm_client
        replies = [{"choices": [{"message": {"content": ""}}]},
                   {"choices": [{"message": {"content": '{"aksi": "DEFEND", "alasan": "x"}'}}]}]
        sent = []

        def fake_request(path, payload=None, timeout=None):
            sent.append(dict(payload))
            return replies[len(sent) - 1]

        with mock.patch.object(llm_client, "_request", side_effect=fake_request), \
                mock.patch.object(llm_client, "model_name", return_value="m"), \
                mock.patch.object(llm_client, "LOG_PATH", self.dir / "log.jsonl"):
            obj, _ = llm_client.chat_json("tes", [{"role": "user", "content": "?"}],
                                          llm_agents._schema_action(["DEFEND"]))
        self.assertEqual(obj["aksi"], "DEFEND")
        self.assertIn("response_format", sent[0])
        self.assertNotIn("response_format", sent[1])

    def test_describe_uses_pierce_when_tank_defends(self):
        text = llm_agents.describe(SITUASI)
        self.assertIn("tank kena 10 damage", text)   # 14 * (1 - 0.5 * (1 - 0.5)) = 10.5
        self.assertIn("Aksi legal: ATTACK, DEFEND", text)

    def test_operator_loop_self_corrects_then_caches(self):
        """L1 putuskan tanpa spesialis -> ditolak; L2 spesialis + simulasi; L3 aksi ilegal -> ditolak; L4 diterima."""
        operator = llm_agents.OperatorDrone(cache_path=self.dir / "cache.json")
        simulated = []
        tools = scripted_tools(
            [call("putuskan", pertimbangan="p", aksi="ATTACK", alasan="a")],
            [call("tanya_spesialis", nama="Defensif"), call("simulasi_aksi", aksi="DEFEND")],
            [call("putuskan", pertimbangan="p", aksi="REPAIR", alasan="a")],
            [call("putuskan", pertimbangan="HP rendah, tank kuat.", aksi="DEFEND", alasan="selamatkan drone")],
        )
        with mock.patch.object(llm_agents, "chat_tools", side_effect=tools),                 mock.patch.object(llm_agents, "chat_json", side_effect=fake_chat) as chat:
            rec = operator.decide(SITUASI, [], lambda a: simulated.append(a) or f"hasil {a}")
            again = operator.decide(SITUASI, [], lambda a: "x")
        self.assertEqual((rec["aksi"], rec["langkah"], rec["koreksi"], rec["panggil"]), ("DEFEND", 4, 2, ["Defensif"]))
        self.assertEqual(rec["calls"], 5)            # 4 langkah orchestrator + 1 spesialis
        self.assertEqual(simulated, ["DEFEND"])
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(rec["pertimbangan"], "HP rendah, tank kuat.")
        self.assertTrue(again["cached"])
        text = " ".join(t for _, t in llm_agents.format_decision("h", rec))
        self.assertIn("DITOLAK", text)
        self.assertIn("Pertimbangan (CoT)", text)

    def test_loop_stops_at_max_steps(self):
        operator = llm_agents.OperatorDrone(cache_path=self.dir / "cache.json")
        steps = [[call("simulasi_aksi", aksi="ATTACK")]] * llm_agents.MAX_LANGKAH
        with mock.patch.object(llm_agents, "chat_tools", side_effect=scripted_tools(*steps)):
            with self.assertRaises(LLMError):
                operator.decide_single(SITUASI, [], lambda a: "ok")

    def test_single_agent_has_no_specialist_tool(self):
        operator = llm_agents.OperatorDrone(cache_path=self.dir / "cache.json")
        tools = scripted_tools([call("tanya_spesialis", nama="Ofensif")],
                               [call("putuskan", pertimbangan="p", aksi="ATTACK", alasan="a")])
        with mock.patch.object(llm_agents, "chat_tools", side_effect=tools) as chat:
            rec = operator.decide_single(SITUASI, [], lambda a: "ok")
        names = [t["function"]["name"] for t in chat.call_args.args[2]]
        self.assertNotIn("tanya_spesialis", names)
        self.assertEqual((rec["aksi"], rec["koreksi"]), ("ATTACK", 1))

    def test_text_reply_is_forced_into_verified_decision(self):
        operator = llm_agents.OperatorDrone(cache_path=self.dir / "cache.json")
        with mock.patch.object(llm_agents, "chat_tools", side_effect=scripted_tools([])),                 mock.patch.object(llm_agents, "chat_json", side_effect=fake_chat):
            rec = operator.decide_single(SITUASI, [], lambda a: "ok")
        self.assertEqual((rec["aksi"], rec["koreksi"], rec["calls"]), ("DEFEND", 1, 2))

    def test_damage_race_projection(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        from combat import battle as g
        spec = g.build_loadouts(g.TUNED_PARAMS)[g.LOADOUT_MISIL]
        st = g.BattleState(playerHP=40, npcHP=12, playerRepairKits=0, npcRepairKits=2, playerDefending=False,
                           npcDefending=False, turnOwner=g.NPC, turnIndex=5, playerMaxHP=225, npcSpec=spec)
        self.assertEqual(g.damage_race(st, g.ACT_ATTACK), (14, 1, False))   # satu serangan, lalu hancur
        self.assertEqual(g.damage_race(st, g.ACT_REPAIR)[:2], (14, 3))     # lebih lama, damage sama
        self.assertIn("terbaik menurut Alpha-Beta: REPAIR", g.battle_simulator(st)(g.ACT_ATTACK))
        self.assertIn("Proyeksi ATTACK", llm_agents.describe(g.battle_situation(st, 1)))

    def test_coach_appends_lessons_to_memory(self):
        memory = self.dir / "agent_memory.md"
        with mock.patch.object(llm_agents, "chat_json", side_effect=fake_chat):
            res = llm_agents.run_coach(["Ronde 1:", "   Tank: Serang"], "Drone KALAH", path=memory)
        self.assertEqual(res["pelajaran"], ["Jika tank bertahan maka tetap serang."])
        self.assertEqual(llm_agents.load_briefing(memory), ["Jika tank bertahan maka tetap serang."])


if __name__ == "__main__":
    unittest.main()
