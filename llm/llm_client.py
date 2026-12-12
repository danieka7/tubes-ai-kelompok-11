"""Klien LLM minimal untuk server yang kompatibel dengan OpenAI Chat Completions.

Server yang bisa dipakai cukup dengan mengganti LLM_BASE_URL: LM Studio
(default), Ollama (http://localhost:11434/v1), llama.cpp server, atau API cloud
seperti Groq. Hanya memakai pustaka standar Python, jadi tidak ada dependensi baru.

Konfigurasi dibaca dari variabel lingkungan atau file .env
(lihat .env.example) di akar proyek:
  LLM_BASE_URL  alamat server, default http://127.0.0.1:1234/v1 (LM Studio). Pakai
                127.0.0.1, bukan localhost: di Windows localhost dicoba lewat IPv6
                dulu dan tiap panggilan tertunda ~2 detik.
  LLM_API_KEY   kunci API; server lokal mengabaikannya
  LLM_MODEL     ID model; kosong = model chat pertama dari GET /models
  LLM_TIMEOUT   batas waktu satu panggilan dalam detik, default 60

Setiap panggilan dicatat ke llm_log.jsonl (agen, latensi, token, error) untuk
debugging dan bahan tabel eksperimen di laporan.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent   # akar proyek: .env, log, cache, memori
LOG_PATH = HERE / "llm_log.jsonl"


def _load_env(path):
    """Isi os.environ dari file KEY=VALUE; variabel yang sudah ada tidak ditimpa."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env(HERE / ".env")

BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY", "lm-studio")
TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "60"))

_model = os.environ.get("LLM_MODEL", "").strip() or None
_model_lock = threading.Lock()
_log_lock = threading.Lock()
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMError(RuntimeError):
    """Server tidak terjangkau, timeout, HTTP error, atau jawaban bukan JSON yang valid."""


OFFLINE_COOLDOWN = 15.0     # detik: setelah server gagal dihubungi, langsung gagal tanpa mencoba lagi
_offline_until = 0.0


def _request(path, payload=None, timeout=TIMEOUT):
    global _offline_until
    wait = _offline_until - time.monotonic()
    if wait > 0:
        # Di Windows tiap koneksi ditolak makan ~2 detik; tanpa ini tiap giliran drone ikut tersendat.
        raise LLMError(f"server LLM tidak terjangkau di {BASE_URL} (dicoba lagi dalam {wait:.0f} s)")
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path, data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read()[:300].decode("utf-8", "replace")
        raise LLMError(f"HTTP {e.code}: {body}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        _offline_until = time.monotonic() + OFFLINE_COOLDOWN
        raise LLMError(f"server LLM tidak terjangkau di {BASE_URL} ({e})") from e
    except json.JSONDecodeError as e:
        raise LLMError(f"respons server bukan JSON: {e}") from e


def model_name():
    """ID model yang dipakai: LLM_MODEL, atau model chat pertama yang ditawarkan server."""
    global _model
    with _model_lock:
        if _model is None:
            ids = [m.get("id", "") for m in _request("/models", timeout=5).get("data") or []]
            chat_ids = [i for i in ids if i and "embed" not in i.lower()]
            if not chat_ids:
                raise LLMError("server LLM menyala tetapi belum ada model chat yang dimuat")
            _model = chat_ids[0]
        return _model


def _log(entry):
    with _log_lock, LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def parse_json_reply(text):
    """Ambil objek JSON dari jawaban model (buang blok <think> dan teks di luar {...})."""
    match = _JSON_RE.search(_THINK_RE.sub("", text or ""))
    if not match:
        raise LLMError(f"jawaban model tidak berisi JSON: {text[:120]!r}")
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON dari model rusak: {e}") from e
    if not isinstance(obj, dict):
        raise LLMError("JSON dari model bukan objek")
    return obj


def _usage(resp, entry):
    usage = resp.get("usage") or {}
    entry.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
    return int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)


def _message(resp):
    try:
        return resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"format respons server tidak dikenal: {str(resp)[:120]}") from e


def _complete(payload, entry):
    """Kirim satu request chat; kembalikan (dict JSON jawaban, total token)."""
    resp = _request("/chat/completions", payload)
    tokens = _usage(resp, entry)
    content = _message(resp).get("content")
    entry["reply"] = content
    return parse_json_reply(content), tokens


@contextmanager
def _logged(agent):
    """Catat satu panggilan (agen, model, latensi, token, error) ke llm_log.jsonl."""
    t0 = time.perf_counter()
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "agent": agent}
    try:
        entry["model"] = model_name()
        yield entry
    except LLMError as e:
        entry["error"] = str(e)
        raise
    finally:
        entry["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        try:
            _log(entry)
        except OSError:
            pass  # log gagal ditulis tidak boleh menghentikan game


def chat_json(agent, messages, schema, max_tokens=200, temperature=0.7):
    """Satu panggilan chat yang jawabannya dipaksa berbentuk JSON sesuai `schema`.

    Returns: (dict hasil, jumlah token prompt+jawaban).
    Raises: LLMError bila server gagal atau jawaban tidak bisa dibaca.
    """
    with _logged(agent) as entry:
        payload = {
            "model": entry["model"], "messages": messages, "temperature": temperature, "top_p": 0.8,
            "max_tokens": max_tokens, "stream": False,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "jawaban", "strict": True, "schema": schema}},
        }
        try:
            return _complete(payload, entry)
        except LLMError as e:
            # Tanpa grammar JSON, sekali lagi: server yang menolak json_schema (HTTP 400), atau
            # model kecil yang terjebak mengulang spasi di dalam grammar sampai max_tokens.
            if str(e).startswith("server LLM tidak terjangkau"):
                raise
            entry["retry_without_schema"] = str(e)
            payload.pop("response_format")
            keys = ", ".join(f'"{k}"' for k in schema["properties"])
            payload["messages"] = messages + [{"role": "system", "content":
                                               f"Jawab HANYA dengan satu objek JSON berkunci {keys}, tanpa teks lain."}]
            return _complete(payload, entry)


def chat_tools(agent, messages, tools, max_tokens=250, temperature=0.7):
    """Satu langkah agen dengan tool calling native (format OpenAI `tools`).

    Model diwajibkan memanggil tool (tool_choice "required"); server yang tidak
    mendukungnya diulang dengan "auto".
    Returns: (pesan assistant {"content", "tool_calls"}, jumlah token).
    """
    with _logged(agent) as entry:
        payload = {"model": entry["model"], "messages": messages, "tools": tools, "tool_choice": "required",
                   "temperature": temperature, "top_p": 0.8, "max_tokens": max_tokens, "stream": False}
        try:
            resp = _request("/chat/completions", payload)
        except LLMError as e:
            if not str(e).startswith("HTTP 400"):
                raise
            payload["tool_choice"] = "auto"
            resp = _request("/chat/completions", payload)
        tokens = _usage(resp, entry)
        msg = _message(resp)
        entry["reply"] = msg.get("content")
        entry["tool_calls"] = [(c.get("function") or {}).get("name") for c in msg.get("tool_calls") or []]
        return msg, tokens
