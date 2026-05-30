# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote_plus, urlparse

try:
    import websockets
except Exception:
    websockets = None


DEFAULT_MODEL = "gemini-3.1-flash-live-preview"
DEFAULT_VOICE = "Zephyr"
DEFAULT_LINES_PER_CHUNK = 20
DEFAULT_TIMEOUT_SEC = 180
DEFAULT_MAX_RETRIES = 3
DEFAULT_THINKING_LEVEL = "high"

DEFAULT_SYSTEM_INSTRUCTION = """You are a professional subtitle translation engine.
Translate every provided subtitle line into natural Vietnamese.
Keep the exact numeric index at the start of each output line.
Return only lines in this format:
1: translated text
2: translated text
Do not explain, greet, add notes, add markdown, merge indexes, or output timecodes.
"""

INDEXED_LINE_RE = re.compile(r"^\s*(\d{1,6})\s*[:\t]\s*(.+?)\s*$", re.MULTILINE)
TIME_RANGE_RE = re.compile(
    r"\b\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*"
    r"\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\b"
)


@dataclass(frozen=True)
class SubtitleLine:
    index: int
    text: str


def normalize_model_name(model: str) -> str:
    value = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return value if value.startswith("models/") else f"models/{value}"


def short_model_name(model: str) -> str:
    value = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return value[7:] if value.startswith("models/") else value


def decode_ws_json_frame(message: str | bytes) -> Optional[str]:
    if isinstance(message, bytes):
        try:
            return message.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return message


def extract_text_from_server_message(message: str | bytes) -> Tuple[str, bool, Optional[str]]:
    decoded = decode_ws_json_frame(message)
    if decoded is None:
        return "", False, None
    try:
        data = json.loads(decoded)
    except Exception:
        return "", False, None

    if "error" in data:
        return "", False, json.dumps(data["error"], ensure_ascii=False)

    text_parts: List[str] = []
    server_content = data.get("serverContent") or data.get("server_content") or {}

    for key in ("outputTranscription", "output_transcription"):
        trans = server_content.get(key) or data.get(key)
        if isinstance(trans, dict) and trans.get("text"):
            text_parts.append(str(trans["text"]))
        elif isinstance(trans, str):
            text_parts.append(trans)

    model_turn = server_content.get("modelTurn") or server_content.get("model_turn") or {}
    parts = model_turn.get("parts") or []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and part.get("text"):
                text_parts.append(str(part["text"]))

    turn_complete = bool(
        server_content.get("turnComplete")
        or server_content.get("turn_complete")
        or data.get("turnComplete")
        or data.get("turn_complete")
    )
    return "".join(text_parts), turn_complete, None


def clean_translation_text(text: str) -> str:
    value = TIME_RANGE_RE.sub(" ", text or "").strip()
    value = re.sub(r"^```(?:json|text)?", "", value, flags=re.I).strip()
    value = re.sub(r"```$", "", value).strip()
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(
        r"^(translation|translated text|result|answer|ban dich|ket qua)\s*[:\-]?\s*",
        "",
        value,
        flags=re.I,
    ).strip()
    return value


def parse_indexed_translations(raw: str, expected_indexes: Iterable[int]) -> Dict[int, str]:
    expected = list(dict.fromkeys(int(i) for i in expected_indexes if int(i) > 0))
    expected_set = set(expected)
    result: Dict[int, str] = {}
    if not raw or not expected:
        return result

    text = raw.replace("\r", "\n")
    text = re.sub(r"[\t\u00a0]+", " ", text)
    line_pattern = re.compile(r"^\s*[\[\(]?\s*(\d{1,6})\s*[\]\)]?\s*[:\.\)\-]\s*(.*)$")

    current: Optional[int] = None
    buffer: List[str] = []

    def flush() -> None:
        nonlocal current, buffer
        if current is not None and current in expected_set:
            value = clean_translation_text(" ".join(buffer))
            if value:
                result[current] = value
        current = None
        buffer = []

    for line in text.splitlines():
        stripped = line.strip()
        match = line_pattern.match(stripped)
        if match and int(match.group(1)) in expected_set:
            flush()
            current = int(match.group(1))
            buffer.append(match.group(2).strip())
        elif current is not None:
            buffer.append(stripped)
    flush()

    missing = [index for index in expected if index not in result]
    if missing:
        compact = " " + re.sub(r"\s+", " ", text).strip() + " "
        markers: List[Tuple[int, int, int]] = []
        for index in expected:
            pat = re.compile(rf"(?<!\d)[\[\(]?\s*{re.escape(str(index))}\s*[\]\)]?\s*[:\.\)\-]\s+")
            match = pat.search(compact)
            if match:
                markers.append((match.start(), match.end(), index))
        markers.sort(key=lambda item: item[0])

        for pos, (_start, end, index) in enumerate(markers):
            next_start = markers[pos + 1][0] if pos + 1 < len(markers) else len(compact)
            value = clean_translation_text(compact[end:next_start])
            if index in expected_set and value:
                result[index] = value

    if len(result) < len(expected):
        ordered_lines: List[str] = []
        for line in text.splitlines():
            value = clean_translation_text(line)
            if not value:
                continue
            value = re.sub(r"^\s*[\[\(]?\s*\d{1,6}\s*[\]\)]?\s*[:\.\)\-]?\s*", "", value).strip()
            value = clean_translation_text(value)
            if value:
                ordered_lines.append(value)
        if len(ordered_lines) == len(expected):
            for index, value in zip(expected, ordered_lines):
                result.setdefault(index, value)

    return {index: result[index] for index in expected if result.get(index)}


def subtitle_text_for_prompt(text: str) -> str:
    value = TIME_RANGE_RE.sub(" ", text or "")
    lines: List[str] = []
    for line in value.replace("\r", "\n").split("\n"):
        cleaned = TIME_RANGE_RE.sub(" ", line).strip()
        if cleaned:
            lines.append(cleaned)
    value = " ".join(lines)
    value = re.sub(r"\s+", " ", value).strip()
    return value or "."


def build_chunk_prompt(lines: List[SubtitleLine], is_retry: bool = False) -> str:
    expected = ", ".join(str(line.index) for line in lines)
    body = "\n".join(f"{line.index}: {subtitle_text_for_prompt(line.text)}" for line in lines)
    retry_note = "This is a retry for missing subtitle indexes. " if is_retry else ""
    return (
        retry_note
        + "Translate the following subtitle lines into Vietnamese. "
        + "Input uses index: source text, with no timecodes. "
        + f"You must return all indexes exactly once: {expected}. "
        + "Return only index: translated text lines.\n\n"
        + body
    )


def build_live_system_instruction(base_instruction: str, chunk_prompt: str) -> str:
    base = (base_instruction or DEFAULT_SYSTEM_INSTRUCTION).strip() or DEFAULT_SYSTEM_INSTRUCTION.strip()
    return f"{base}\n\nGEMINI LIVE TRANSLATION PAYLOAD:\n{chunk_prompt}".strip()


def split_chunks(lines: List[SubtitleLine], chunk_size: int) -> List[List[SubtitleLine]]:
    size = max(1, min(200, int(chunk_size or DEFAULT_LINES_PER_CHUNK)))
    return [lines[start:start + size] for start in range(0, len(lines), size)]


def read_json_body(handler: BaseHTTPRequestHandler) -> Dict[str, Any]:
    length = int(handler.headers.get("Content-Length") or "0")
    if length <= 0:
        return {}
    raw = handler.rfile.read(length)
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def get_auth_bearer(handler: BaseHTTPRequestHandler) -> str:
    auth = handler.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def first_string(payload: Dict[str, Any], *names: str) -> str:
    for name in names:
        value = payload.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def first_int(payload: Dict[str, Any], default: int, *names: str) -> int:
    for name in names:
        value = payload.get(name)
        try:
            if value is not None:
                return int(value)
        except Exception:
            continue
    return default


def normalize_thinking_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    raw = payload.get("thinking_config") or payload.get("thinkingConfig")
    thinking_level = ""
    if isinstance(raw, dict):
        thinking_level = first_string(raw, "thinkingLevel", "thinking_level", "level")
    elif isinstance(raw, str):
        thinking_level = raw.strip()

    if not thinking_level:
        thinking_level = first_string(payload, "thinkingLevel", "thinking_level")

    return {
        "thinkingLevel": (thinking_level or DEFAULT_THINKING_LEVEL).strip().lower(),
    }


def message_content(message: Dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def extract_messages(payload: Dict[str, Any]) -> Tuple[str, str]:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return "", ""

    system_parts: List[str] = []
    user_parts: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").lower()
        content = message_content(message)
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            user_parts.append(content)

    return "\n\n".join(system_parts).strip(), "\n\n".join(user_parts).strip()


def lines_from_indexed_content(content: str) -> List[SubtitleLine]:
    result: List[SubtitleLine] = []
    for match in INDEXED_LINE_RE.finditer(content or ""):
        try:
            index = int(match.group(1))
        except Exception:
            continue
        text = match.group(2).strip()
        if index > 0 and text:
            result.append(SubtitleLine(index=index, text=text))
    return result


def extract_lines(payload: Dict[str, Any], content: str) -> List[SubtitleLine]:
    raw_lines = payload.get("lines")
    result: List[SubtitleLine] = []
    if isinstance(raw_lines, list):
        for pos, item in enumerate(raw_lines, start=1):
            if isinstance(item, dict):
                raw_index = item.get("index", item.get("lineIndex", item.get("id", pos)))
                text = item.get("text", item.get("originalText", item.get("content", "")))
            else:
                raw_index = pos
                text = str(item)
            try:
                index = int(raw_index)
            except Exception:
                index = pos
            value = str(text or "").strip()
            if index > 0 and value:
                result.append(SubtitleLine(index=index, text=value))

    if not result:
        result = lines_from_indexed_content(content)
    return result


def normalize_request(payload: Dict[str, Any], handler: BaseHTTPRequestHandler) -> Dict[str, Any]:
    system_from_messages, user_from_messages = extract_messages(payload)
    content = first_string(payload, "content", "prompt", "input", "user_prompt", "userPrompt")
    if not content:
        content = user_from_messages

    system_instruction = first_string(payload, "system_instruction", "systemInstruction")
    if not system_instruction:
        system_instruction = system_from_messages or DEFAULT_SYSTEM_INSTRUCTION

    api_key = first_string(payload, "api_key", "apiKey", "gemini_api_key", "geminiApiKey")
    if not api_key:
        api_key = get_auth_bearer(handler)

    model = first_string(payload, "model", "model_name", "modelName") or DEFAULT_MODEL
    lines_per_chunk = first_int(
        payload,
        DEFAULT_LINES_PER_CHUNK,
        "lines_per_chunk",
        "linesPerChunk",
        "chunk_size",
        "chunkSize",
    )
    timeout_sec = first_int(payload, DEFAULT_TIMEOUT_SEC, "timeout_sec", "timeoutSec", "timeout")
    max_retries = first_int(payload, DEFAULT_MAX_RETRIES, "max_retries", "maxRetries")

    lines = extract_lines(payload, content)
    return {
        "api_key": api_key,
        "model": short_model_name(model),
        "thinking_config": normalize_thinking_config(payload),
        "system_instruction": system_instruction,
        "content": content,
        "lines": lines,
        "lines_per_chunk": max(1, min(200, lines_per_chunk)),
        "timeout_sec": max(15, min(900, timeout_sec)),
        "max_retries": max(0, min(10, max_retries)),
    }


class GeminiLiveTranslator:
    def __init__(self, api_key: str, model: str, timeout_sec: int, thinking_config: Dict[str, Any]):
        self.api_key = api_key.strip()
        self.model = normalize_model_name(model)
        self.timeout_sec = timeout_sec
        self.thinking_config = thinking_config or {"thinkingLevel": DEFAULT_THINKING_LEVEL}

    def make_setup_message(self, system_instruction: str) -> Dict[str, Any]:
        generation_config: Dict[str, Any] = {
            "responseModalities": ["AUDIO"],
            "temperature": 0.1,
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": DEFAULT_VOICE,
                    }
                }
            },
            "thinkingConfig": self.thinking_config,
        }
        return {
            "setup": {
                "model": self.model,
                "generationConfig": generation_config,
                "systemInstruction": {
                    "parts": [{"text": system_instruction.strip()}],
                },
                "outputAudioTranscription": {},
            }
        }

    async def connect(self, system_instruction: str):
        if websockets is None:
            raise RuntimeError("Missing dependency: pip install websockets")
        if not self.api_key:
            raise RuntimeError("Gemini API key is required.")

        url = (
            "wss://generativelanguage.googleapis.com/ws/"
            "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
            f"?key={quote_plus(self.api_key)}"
        )
        ws = await websockets.connect(
            url,
            max_size=64 * 1024 * 1024,
            ping_interval=20,
            close_timeout=10,
            open_timeout=30,
        )
        try:
            await ws.send(json.dumps(self.make_setup_message(system_instruction), ensure_ascii=False))
            while True:
                msg = await asyncio.wait_for(ws.recv(), timeout=30)
                decoded = decode_ws_json_frame(msg)
                if decoded is None:
                    continue
                data = json.loads(decoded)
                if "setupComplete" in data or "setup_complete" in data:
                    return ws
                if "error" in data:
                    raise RuntimeError(json.dumps(data["error"], ensure_ascii=False))
                if "goAway" in data:
                    raise RuntimeError("Gemini Live connection was closed by the server.")
                if "serverContent" in data or "server_content" in data:
                    return ws
        except Exception:
            try:
                await ws.close()
            except Exception:
                pass
            raise

    async def translate_once(self, system_instruction: str, expected_indexes: List[int]) -> Tuple[Dict[int, str], str]:
        ws = await self.connect(system_instruction)
        try:
            trigger = {
                "clientContent": {
                    "turns": [
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "text": (
                                        "Start translation now. Use only the subtitle lines included "
                                        "in the system instruction. Return only indexed translation lines."
                                    )
                                }
                            ],
                        }
                    ],
                    "turnComplete": True,
                }
            }
            await ws.send(json.dumps(trigger, ensure_ascii=False))
            raw_parts: List[str] = []
            while True:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=self.timeout_sec)
                except asyncio.TimeoutError:
                    raise RuntimeError("Gemini Live response timed out.")
                piece, complete, err = extract_text_from_server_message(msg)
                if err:
                    raise RuntimeError(err)
                if piece:
                    raw_parts.append(piece)
                if complete:
                    break
            raw = "".join(raw_parts).strip()
            return parse_indexed_translations(raw, expected_indexes), raw
        finally:
            try:
                await ws.close()
            except Exception:
                pass

    async def translate_chunk(
        self,
        base_system_instruction: str,
        lines: List[SubtitleLine],
        max_retries: int,
    ) -> Tuple[Dict[int, str], str]:
        expected = [line.index for line in lines]
        collected: Dict[int, str] = {}
        raw_history: List[str] = []
        remaining = list(lines)
        last_error = ""

        for attempt in range(max_retries + 1):
            prompt = build_chunk_prompt(remaining, is_retry=attempt > 0)
            live_system_instruction = build_live_system_instruction(base_system_instruction, prompt)
            try:
                parsed, raw = await self.translate_once(
                    live_system_instruction,
                    [line.index for line in remaining],
                )
                raw_history.append(raw)
                collected.update(parsed)
                remaining = [line for line in lines if not collected.get(line.index)]
                if not remaining:
                    return {index: collected[index] for index in expected if collected.get(index)}, "\n".join(raw_history)
                last_error = f"missing {len(remaining)}/{len(lines)} lines"
                await asyncio.sleep(0.2)
            except Exception as exc:
                last_error = str(exc) or repr(exc)
                if attempt >= max_retries:
                    break
                await asyncio.sleep(0.5)

        raise RuntimeError(last_error or "Gemini Live translation failed.")


async def translate_request(normalized: Dict[str, Any]) -> Dict[str, Any]:
    lines: List[SubtitleLine] = normalized["lines"]
    if not lines:
        raise ValueError("No indexed subtitle lines were provided.")

    translator = GeminiLiveTranslator(
        api_key=normalized["api_key"],
        model=normalized["model"],
        timeout_sec=normalized["timeout_sec"],
        thinking_config=normalized["thinking_config"],
    )

    translations: Dict[int, str] = {}
    raw_outputs: List[str] = []
    chunks = split_chunks(lines, normalized["lines_per_chunk"])
    for chunk in chunks:
        parsed, raw = await translator.translate_chunk(
            base_system_instruction=normalized["system_instruction"],
            lines=chunk,
            max_retries=normalized["max_retries"],
        )
        translations.update(parsed)
        raw_outputs.append(raw)

    ordered = {line.index: translations[line.index] for line in lines if translations.get(line.index)}
    if not ordered:
        raise RuntimeError("Gemini Live returned no parseable translation.")

    return {
        "model": normalized["model"],
        "lines_per_chunk": normalized["lines_per_chunk"],
        "thinking_config": normalized["thinking_config"],
        "translated_count": len(ordered),
        "total_lines": len(lines),
        "translations": ordered,
        "text": "\n".join(f"{index}: {text}" for index, text in ordered.items()),
        "raw": "\n\n".join(raw_outputs),
    }


class GeminiLiveHttpHandler(BaseHTTPRequestHandler):
    server_version = "GeminiLiveServer/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), fmt % args))

    def send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_json(200, {"ok": True})

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path in ("/", "/health", "/v1/models", "/models"):
            self.send_json(200, {
                "ok": True,
                "service": "gemini-live",
                "default_model": DEFAULT_MODEL,
                "default_thinking_level": DEFAULT_THINKING_LEVEL,
                "websockets": websockets is not None,
            })
            return
        self.send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            payload = read_json_body(self)
            normalized = normalize_request(payload, self)
            result = asyncio.run(translate_request(normalized))

            if path in ("/v1/chat/completions", "/chat/completions"):
                now = int(time.time())
                self.send_json(200, {
                    "id": f"gemini-live-{now}",
                    "object": "chat.completion",
                    "created": now,
                    "model": result["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": result["text"],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "translations": {str(k): v for k, v in result["translations"].items()},
                })
                return

            if path in ("/translate", "/chat"):
                self.send_json(200, {
                    "ok": True,
                    **result,
                    "translations": {str(k): v for k, v in result["translations"].items()},
                })
                return

            self.send_json(404, {"ok": False, "error": "not_found"})
        except Exception as exc:
            status = 400 if isinstance(exc, ValueError) else 500
            self.send_json(status, {
                "ok": False,
                "error": str(exc) or repr(exc),
                "trace": traceback.format_exc(limit=8),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Gemini Live subtitle translation server.")
    parser.add_argument("--host", default=os.environ.get("GEMINI_LIVE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GEMINI_LIVE_PORT", "8765")))
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), GeminiLiveHttpHandler)
    print(f"Gemini Live server listening on http://{args.host}:{args.port}", flush=True)
    print(f"Default model: {DEFAULT_MODEL}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
