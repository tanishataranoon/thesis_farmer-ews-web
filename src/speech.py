"""🔊 Listen button: a short spoken version of the page, read aloud by a Gemini voice model.

The spoken TEXT is built here by fixed rules from the fact sheet (levels, hottest-day range, the short
action titles), so the voice can never add or change a fact; the model only reads it aloud.
Settings in configs/advisory/llm.yaml: tts_model, tts_backup_models, tts_voice.
Audio is cached in outputs/.../advisory/audio/ so the same message is made only once.
"""

from __future__ import annotations

import base64
import hashlib
import io
import wave
from pathlib import Path

from src.advisory import LEVEL_BN, LEVEL_EN, bn
from src.llm import api_key

DRY = {"bn": "শুষ্ক মৌসুম", "en": "dry season"}
# Bangla number words 0-50 (temperatures are read as words, as in the voice test that sounded best)
BN_WORDS = ("শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ বিশ "
            "একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ ঊনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ "
            "ছত্রিশ সাঁইত্রিশ আটত্রিশ ঊনচল্লিশ চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ "
            "সাতচল্লিশ আটচল্লিশ ঊনপঞ্চাশ পঞ্চাশ").split()


def bn_word(x: int) -> str:
    return BN_WORDS[x] if 0 <= x < len(BN_WORDS) else bn(x)


def speech_text(f: dict, lang: str = "bn") -> str:
    B = lang == "bn"
    L = LEVEL_BN if B else LEVEL_EN
    h = f["hazards"]
    lv = lambda x: DRY[lang] if x < 0 else L[x]
    out = [f"{f['district_bn']} জেলা, {f['crop_bn']}। আগামী সাত দিনের পূর্বাভাস।" if B else
           f"{f['district']} district, {f['crop_en']}. Forecast for the next seven days."]
    out.append(f"খরা: {lv(h['drought']['level'])}।" if B else f"Drought: {lv(h['drought']['level'])}.")
    x = h["heat"]
    s = f"তাপপ্রবাহ: {lv(x['level'])}।" if B else f"Heatwave: {lv(x['level'])}."
    if "hottest_day_c" in x:
        lo, hi = x["hottest_day_c"]
        s += (f" সবচেয়ে গরম দিন {bn_word(lo)} থেকে {bn_word(hi)} ডিগ্রি সেলসিয়াস হতে পারে।" if B else
              f" The hottest day may reach {lo} to {hi} degrees Celsius.")
    out.append(s)
    c = h["compound"]["level"]
    if c >= 1:
        out.append(f"খরা ও গরম একসাথে: {L[c]}।" if B else f"Drought and heat together: {L[c]}.")
    if f["in_season"]:
        out.append(f"আপনার ফসলের পর্যায়: {f['stage_bn']}।" if B else f"Your crop is at: {f['stage_en']}.")
    acts = [a.get("short_bn" if B else "short_en") or "" for a in f["advice"][:3]]
    acts = [a for a in acts if a]
    if acts:
        out.append(("করণীয়: " if B else "What to do: ") + ("। " if B else ". ").join(acts) + ("।" if B else "."))
    out.append("নিজের জমির জন্য স্থানীয় কৃষি কর্মকর্তার পরামর্শ নিন।" if B else
               "For your own field, ask your local agriculture officer.")
    return " ".join(out)


def _wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _audio_bytes(r) -> tuple:
    """(data bytes, mime type) of the first audio part of a reply."""
    for part in r.candidates[0].content.parts:
        d = getattr(part, "inline_data", None)
        if d is not None and d.data:
            data = d.data if isinstance(d.data, bytes) else base64.b64decode(d.data)
            return data, (d.mime_type or "").lower()
    raise ValueError("no audio in the reply")


def _to_wav(data: bytes, mime: str) -> bytes:
    """Newer TTS models (e.g. gemini-3.8-flash-tts) return a complete WAV file (starts with 'RIFF');
    older ones return raw 16-bit PCM, which gets a WAV header here."""
    if data[:4] == b"RIFF" or "wav" in mime:
        return data
    rate = int(mime.split("rate=")[1].split(";")[0]) if "rate=" in mime else 24000
    return _wav(data, rate)


def _new_style(model: str) -> bool:
    """gemini-3.8-flash-tts and later read the text WORD FOR WORD; the speaking style must be sent separately
    (speech_metadata), otherwise the instruction itself is read aloud. Older preview models (gemini-3.1-flash-tts-preview,
    gemini-2.5-...-preview-tts) take the instruction inside the text."""
    return "preview" not in model


def synth(text: str, lang: str, cfg: dict, cache_dir: Path | None = None) -> tuple:
    """(wav bytes or None, model or error text). Models are tried in the order of llm.yaml
    (tts_model, then tts_backup_models); the first one that returns audio is used."""
    voice = cfg.get("tts_voice", "Puck")
    models = [cfg.get("tts_model", "gemini-3.1-flash-tts-preview")] + list(cfg.get("tts_backup_models") or [])
    key = hashlib.sha1(f"{models[0]}|{voice}|{text}".encode("utf-8")).hexdigest()[:16]
    if cache_dir is not None:
        f = cache_dir / f"{key}.wav"
        if f.exists():
            return f.read_bytes(), "cache"
    k = api_key()
    if not k:
        return None, "No Gemini key on this PC"
    from google import genai
    from google.genai import types

    ms = int(float(cfg.get("timeout_seconds", 90)) * 1000)
    # "Unknown name speechConfig at generation_config" means the request went to an API version without
    # speech settings; the TTS models are served on v1beta, so that version is tried first.
    clients = [("v1beta", genai.Client(api_key=k, http_options=types.HttpOptions(api_version="v1beta", timeout=ms))),
               ("default", genai.Client(api_key=k, http_options=types.HttpOptions(timeout=ms)))]
    style = ("a native Bangladeshi Bangla speaker; warm, calm and slow, like a rural radio farm announcer"
             if lang == "bn" else "warm, calm and slow, clear for farmers")
    how = ("Read this Bangla message aloud slowly and clearly, in a warm, calm voice, like a radio farm announcer:\n"
           if lang == "bn" else "Read this message aloud slowly and clearly, in a warm, calm voice:\n")
    errors = []
    for m in models:
        if _new_style(m):        # text is read word for word; style goes separately
            contents = [{"role": "user", "parts": [{"text": text, "speech_metadata": {"style": style}}]}]
            conf = {"response_modalities": ["AUDIO"], "speech_config": {"voice_config": {"voice": voice}}}
        else:                    # older preview models: instruction + text, old voice setting
            contents = how + text
            conf = {"response_modalities": ["AUDIO"],
                    "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": voice}}}}
        for v, client in clients:
            try:
                r = client.models.generate_content(model=m, contents=contents, config=conf)
                wav = _to_wav(*_audio_bytes(r))
                if cache_dir is not None:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    (cache_dir / f"{key}.wav").write_bytes(wav)
                return wav, m
            except Exception as e:
                errors.append(f"{m} ({v}): {type(e).__name__}: {str(e)[:120]}")
    return None, " | ".join(errors)
