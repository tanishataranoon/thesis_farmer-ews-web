"""LLM step of the bulletin: Gemini rewrites the template in plain words; a checker guards it.

    fact sheet (src/advisory.py)  ->  template bulletin (always works)
                                  ->  prompt = rules + fact sheet + template
                                  ->  Gemini (temperature 0.2)  ->  raw reply
                                  ->  checker: numbers, level words, names, banned words, length
                                  ->  pass: Gemini text + fixed safety note   |   fail: template

The LLM never sees the observed weather and never decides a level or a number: it only
re-words what the forecast and the rules already say.

API key: environment variable GEMINI_API_KEY, or the file secrets/gemini_key.txt in the
project folder (one line). Never put the key in code, configs or a zip.
Settings: configs/advisory/llm.yaml (model IDs: run  python scripts/llm_bulletin.py --list-models).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import yaml

from src.advisory import ICON, LEVEL_BN, LEVEL_EN

ROOT = Path(__file__).resolve().parents[1]
BN_TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BANNED = {"en": ["guarantee", "certainly", "definitely", "will surely", "100%", "pesticide", "fungicide",
                 "insecticide", "fertilizer", "urea", "spray"],
          "bn": ["গ্যারান্টি", "অবশ্যই ক্ষতি", "নিশ্চিতভাবে", "কীটনাশক", "ছত্রাকনাশক", "বালাইনাশক", "ইউরিয়া", "স্প্রে"]}


def load_llm_config(path: Path = ROOT / "configs" / "advisory" / "llm.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def api_key() -> str | None:
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if k:
        return k
    f = ROOT / "secrets" / "gemini_key.txt"
    if f.exists():
        k = f.read_text(encoding="utf-8").strip()
        return k or None
    return None


# ----------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------
def template_body(template_text: str) -> str:
    """Template without its last line (the fixed safety note, which is always added after the LLM)."""
    return "\n".join(template_text.strip().split("\n")[:-1])


def llm_facts(f: dict) -> dict:
    """The fact sheet as given to the LLM (no sources, no file notes)."""
    keep = ["district", "district_bn", "date", "crop_en", "crop_bn", "in_season", "stage_en", "stage_bn",
            "next_stage_en", "next_stage_bn", "hazards", "crop_heat", "why_en", "why_bn"]
    out = {k: f[k] for k in keep if k in f}
    out["advice"] = [{"hazard": a["hazard"], "en": a["en"], "bn": a["bn"]} for a in f["advice"]]
    if out.get("crop_heat"):
        out["crop_heat"] = {k: v for k, v in out["crop_heat"].items() if k != "source"}
    return out


def required_levels(f: dict, lang: str) -> list:
    L = LEVEL_EN if lang == "en" else LEVEL_BN
    req = []
    for hz in ("drought", "heat", "compound"):
        lv = f["hazards"][hz]["level"]
        if lv >= 1:
            req.append(L[lv])
    return sorted(set(req))


def build_prompt(f: dict, template_text: str, lang: str, max_words: int) -> str:
    language = "Bangla (Bengali script, Bangla digits)" if lang == "bn" else "simple English"
    levels = required_levels(f, lang)
    lv_rule = (f"Keep these warning level words exactly as written: {', '.join(levels)}." if levels
               else "There is no Watch, Warning or Severe level today; do not invent one.")
    return f"""You write a short weather and crop bulletin for a farmer in {f['district']} district, Bangladesh.
Write it in {language}, for a farmer with little schooling: short sentences, everyday words.

STRICT RULES
1. Use ONLY the facts in the FACT SHEET and the TEMPLATE. Do not add any new fact, advice, chemical, fertilizer,
   variety, crop or place.
2. Every number you write must appear in the TEMPLATE, written the same way. Do not round, add or compute numbers.
3. {lv_rule}
4. Name the district and the crop.
5. You may reorder and merge advice that repeats, and drop the technical "Why" details if they are hard to
   understand, but keep the main reason in plain words.
6. Never say that damage will certainly happen.
7. Do not write a closing safety note or sign-off; it is added automatically. No greeting and no forms of
   address (such as "ভাই-বোন" / "brothers and sisters"): start directly with the district and the crop.
8. At most {max_words} words. Output only the bulletin text, no title line about yourself, no markdown table.

FACT SHEET (JSON)
{json.dumps(llm_facts(f), ensure_ascii=False, indent=1)}

TEMPLATE ({'Bangla' if lang == 'bn' else 'English'})
{template_body(template_text)}
"""


# ----------------------------------------------------------------------
# Checker
# ----------------------------------------------------------------------
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_in(text: str) -> set:
    t = text.translate(BN_TO_ASCII)
    out = set()
    for m in NUM.findall(t):
        m = m.lstrip("-")
        if "." in m:
            m = m.rstrip("0").rstrip(".")
        out.add(m.lstrip("0") or "0")             # '04' = '4', '2.0' = '2'
    return out


def check(reply: str, f: dict, template_text: str, lang: str, max_words: int) -> dict:
    body = template_body(template_text)
    checks = []
    text = (reply or "").strip()
    checks.append(("Reply is not empty", bool(text), "" if text else "empty reply"))
    extra = sorted(numbers_in(text) - numbers_in(body) - {"7"}, key=lambda s: float(s))
    checks.append(("Every number is in the template", not extra,
                   "ok" if not extra else "new numbers: " + ", ".join(extra)))
    low, body_low = text.lower(), body.lower()
    missing = [w for w in required_levels(f, lang) if w.lower() not in low]
    checks.append(("Warning level words kept", not missing, "ok" if not missing else "missing: " + ", ".join(missing)))
    # a level word that is NOT in the template (e.g. 'Severe' when the level is Warning) is not allowed
    allowed = set(required_levels(f, lang)) | {LEVEL_EN[0], LEVEL_BN[0]}
    wrong = [w for w in (LEVEL_EN if lang == "en" else LEVEL_BN)[1:] if w not in allowed and w.lower() in low]
    checks.append(("No level that was not forecast", not wrong, "ok" if not wrong else "added: " + ", ".join(wrong)))
    names = [f["district"], f["crop_en"].split()[0]] if lang == "en" else [f["district_bn"], f["crop_bn"].split()[0]]
    miss_n = [n for n in names if n.lower() not in low]
    checks.append(("District and crop named", not miss_n, "ok" if not miss_n else "missing: " + ", ".join(miss_n)))
    bad = [w for w in BANNED[lang] if w.lower() in low and w.lower() not in body_low]
    checks.append(("No banned words (chemicals, certainty)", not bad, "ok" if not bad else "found: " + ", ".join(bad)))
    n_words = len(text.split())
    checks.append((f"At most {max_words} words", n_words <= max_words, f"{n_words} words"))
    return {"passed": all(ok for _, ok, _ in checks), "checks": checks}


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def call_gemini(prompt: str, model: str, temperature: float, key: str, max_tokens: int = 4096,
                timeout_s: float = 90, thinking: str | None = "low") -> str:
    """One call with a time limit (no endless waiting). thinking='low' asks Gemini 3.x to think less
    (much faster); if this model or library version does not know the setting, it is dropped."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
    kw = {"temperature": temperature, "max_output_tokens": max_tokens}
    if thinking and not model.startswith("gemma"):
        try:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=str(thinking).upper())
        except Exception:                                  # older google-genai: no thinking_level
            pass
    try:
        r = client.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(**kw))
    except Exception as e:
        if "thinking_config" in kw and "think" in str(e).lower():
            kw.pop("thinking_config")                      # model does not accept it: try once without
            r = client.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(**kw))
        else:
            raise
    return (r.text or "").strip()


def list_models(key: str) -> list:
    from google import genai

    client = genai.Client(api_key=key)
    out = []
    for m in client.models.list():
        acts = getattr(m, "supported_actions", None) or []
        if not acts or "generateContent" in acts:
            out.append(m.name.replace("models/", ""))
    return out


def mock_reply(f: dict, template_text: str, lang: str, bad: bool = False) -> str:
    """Offline demo (no key): a 'rewrite' made from the template; bad=True adds an invented number."""
    lines = [l.lstrip("- ").strip() for l in template_body(template_text).split("\n")[1:]]
    lines = [l for l in lines if l and not l.startswith(("What to do", "করণীয়", "Why:", "কারণ:"))]
    for i in ICON + ["🌾"]:
        lines = [l.replace(i, "").strip() for l in lines]
    head = (f"{f['district']} farmers growing {f['crop_en']}:" if lang == "en"
            else f"{f['district_bn']} জেলার {f['crop_bn']} চাষিদের জন্য:")
    txt = head + " " + " ".join(lines)
    if bad:
        txt += (" About 80 mm of rain will surely come next week." if lang == "en"
                else " আগামী সপ্তাহে নিশ্চিতভাবে প্রায় ৮০ মিমি বৃষ্টি হবে।")
    return txt


def write_bulletin(f: dict, template_text: str, lang: str, cfg: dict, engine: str = "gemini",
                   log_file: Path | None = None) -> dict:
    """engine = 'gemini' | 'mock_good' | 'mock_bad'. Returns every step (for the website and the log)."""
    max_words = int(cfg.get("max_words", 150))
    prompt = build_prompt(f, template_text, lang, max_words)
    hedge = f["hedge_en"] if lang == "en" else f["hedge_bn"]
    res = {"engine": engine, "prompt": prompt, "model": None, "reply": "", "error": None, "tried": []}
    t0 = time.time()
    if engine.startswith("mock"):
        res["model"] = "offline demo (no LLM)"
        res["reply"] = mock_reply(f, template_text, lang, bad=engine == "mock_bad")
    else:
        key = api_key()
        if not key:
            res["error"] = "No API key: set GEMINI_API_KEY or create secrets/gemini_key.txt"
        else:
            for m in [cfg["model"]] + list(cfg.get("backup_models") or []):
                try:
                    res["reply"] = call_gemini(prompt, m, float(cfg.get("temperature", 0.2)), key,
                                               timeout_s=float(cfg.get("timeout_seconds", 90)),
                                               thinking=cfg.get("thinking", "low"))
                    res["model"] = m
                    if res["reply"]:
                        break
                    res["tried"].append(f"{m}: empty reply")
                except Exception as e:                  # quota, wrong model ID, network ...
                    res["tried"].append(f"{m}: {type(e).__name__}: {str(e)[:200]}")
            if not res["reply"]:
                res["error"] = "All models failed: " + " | ".join(res["tried"])
    res["seconds"] = round(time.time() - t0, 2)
    res["check"] = check(res["reply"], f, template_text, lang, max_words)
    res["used"] = "llm" if res["check"]["passed"] else "template"
    res["reason"] = "" if res["used"] == "llm" else (
        "no_key" if res["error"] and res["error"].startswith("No API key") else reason_of(res["reply"], res["model"], res["tried"],
                                                                                         res["check"]["checks"]))
    res["final"] = (res["reply"].strip() + "\n" + hedge) if res["used"] == "llm" else template_text
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "district": f["district"], "date": f["date"],
                                 "crop": f["crop"], "lang": lang, "engine": engine, "model": res["model"],
                                 "reply": res["reply"], "checks": res["check"]["checks"], "used": res["used"],
                                 "error": res["error"], "seconds": res["seconds"], "reason": res["reason"]}, ensure_ascii=False) + "\n")
    return res


# ----------------------------------------------------------------------
# Farmer chat and photo check (website). Same safety idea: Gemini may only use the facts it is given,
# a checker looks at numbers and banned words, and anything doubtful becomes a safe fixed answer.
# ----------------------------------------------------------------------
SAFE_ANSWER = {
    "bn": "দুঃখিত, এই প্রশ্নের নিশ্চিত উত্তর এই পূর্বাভাসে নেই। স্থানীয় উপসহকারী কৃষি কর্মকর্তার (SAAO) সাথে কথা বলুন।",
    "en": "Sorry, this forecast does not have a reliable answer to that. Please ask your local agriculture officer (SAAO)."}
PHOTO_TAIL = {"bn": "এটি কম্পিউটারের অনুমান, নিশ্চিত রোগ নির্ণয় নয়। ছবিটি স্থানীয় উপসহকারী কৃষি কর্মকর্তাকে দেখান।",
              "en": "This is a computer's guess, not a diagnosis. Show the photo to your local agriculture officer (SAAO)."}


def reason_of(reply: str, model, tried: list, checks: list) -> str:
    """Why a safe/template answer was shown (shown as a small tag on the website and logged):
    'no_key' | 'slow' (every model timed out) | 'unavailable' (errors, quota, no reply) | 'check' (a check failed) | ''."""
    if tried == ["no API key"]:
        return "no_key"
    if not reply:
        slow = [t for t in tried if any(w in t.lower() for w in ("timeout", "timed out", "deadline"))]
        return "slow" if tried and len(slow) == len(tried) else "unavailable"
    return "" if all(c[1] for c in checks) else "check"


def ask(contents, cfg: dict, timeout_s: float | None = None):
    """(text, model, tried): main model, then the backups. timeout_s: seconds per model
    (chat uses the shorter chat_timeout_seconds so the farmer is not kept waiting)."""
    key = api_key()
    if not key:
        return "", None, ["no API key"]
    tried = []
    for m in [cfg["model"]] + list(cfg.get("backup_models") or []):
        if isinstance(contents, list) and m.startswith("gemma"):
            continue                                   # photos: Gemini models only
        try:
            txt = call_gemini(contents, m, float(cfg.get("temperature", 0.2)), key,
                              timeout_s=float(timeout_s or cfg.get("timeout_seconds", 90)), thinking=cfg.get("thinking", "low"))
            if txt:
                return txt, m, tried
            tried.append(f"{m}: empty reply")
        except Exception as e:
            tried.append(f"{m}: {type(e).__name__}: {str(e)[:160]}")
    return "", None, tried


def _facts_text(f: dict, template_text: str, lang: str) -> str:
    tips = [x["bn"] if lang == "bn" else x["en"] for x in f.get("tips", [])]
    return template_body(template_text) + ("\n" + ("চাষ পরামর্শ: " if lang == "bn" else "Farming tips: ") + " ".join(tips) if tips else "")


def chat_reply(f: dict, template_text: str, history: list, question: str, lang: str, cfg: dict, log_file=None) -> dict:
    facts = _facts_text(f, template_text, lang)
    language = "Bangla (Bengali script, Bangla digits)" if lang == "bn" else "simple English"
    conv = "\n".join(f"{'Farmer' if h.get('role') == 'user' else 'Assistant'}: {h.get('text', '')}" for h in history[-6:])
    prompt = f"""You are a helpful farm advisor answering a farmer in {f['district']} district, Bangladesh, who grows {f['crop_en']}.
Answer in {language}, in 1-4 short sentences, friendly and simple, like a chat message.

RULES
1. Use ONLY the information below (this week's forecast, the advice and the farming tips). Do not add new facts.
2. Every number you write must appear in the information below. Do not compute or invent numbers.
3. Never name a pesticide, fungicide, fertilizer, dose or brand, and never promise that something will or will not happen.
4. No greeting and no forms of address such as "ভাই-বোন".
5. If the question is not answered by the information below (for example diseases, medicines, prices, loans,
   other places), say briefly that you do not know and that the farmer should ask the local agriculture officer (SAAO).

INFORMATION
{facts}

CONVERSATION SO FAR
{conv or '(none)'}

Farmer: {question}
Assistant:"""
    t0 = time.time()
    reply, model, tried = ask(prompt, cfg, float(cfg.get("chat_timeout_seconds", 30)))
    allowed = numbers_in(facts) | numbers_in(question) | numbers_in(conv) | {"7"}
    extra = sorted(numbers_in(reply) - allowed)
    low, base = reply.lower(), facts.lower()
    bad = [w for w in BANNED[lang] if w.lower() in low and w.lower() not in base]
    checks = [("Reply is not empty", bool(reply), ""),
              ("Every number is in the forecast facts", not extra, "ok" if not extra else "new: " + ", ".join(extra)),
              ("No chemicals or certainty words", not bad, "ok" if not bad else ", ".join(bad)),
              ("Short (at most 120 words)", len(reply.split()) <= 120, f"{len(reply.split())} words")]
    ok = all(c[1] for c in checks)
    res = {"model": model, "reply": reply, "checks": checks, "used": "llm" if ok else "safe",
           "final": reply if ok else SAFE_ANSWER[lang], "seconds": round(time.time() - t0, 2),
           "error": None if model else ("No Gemini key on this PC" if tried == ["no API key"] else " | ".join(tried)),
           "reason": reason_of(reply, model, tried, checks)}
    _log(log_file, {"kind": "chat", "district": f["district"], "date": f["date"], "crop": f["crop"], "lang": lang,
                    "question": question, **{k: res[k] for k in ("model", "reply", "used", "seconds", "error", "reason")},
                    "checks": checks})
    return res


def photo_reply(f: dict, image: bytes, mime: str, note: str, lang: str, cfg: dict, log_file=None) -> dict:
    try:
        from google.genai import types
    except ImportError:
        return {"model": None, "reply": "", "checks": [], "used": "safe", "final": "", "seconds": 0,
                "error": "google-genai is not installed: run  venv\\Scripts\\python.exe -m pip install google-genai"}

    language = "Bangla (Bengali script)" if lang == "bn" else "simple English"
    stage = f.get("stage_en", "not in the field according to the calendar")
    prompt = f"""A farmer in {f['district']}, Bangladesh, sends this photo of their {f['crop_en']} (crop stage: {stage}).
Farmer's note: {note or '(none)'}
Answer in {language}, at most 90 words, in three short parts:
1. What you can see in the photo (plain words). If the photo is not clearly this crop, or too blurry, say so and stop.
2. What it MIGHT be (use "may be" / "সম্ভবত"), naming at most two possibilities. Never say it is certain.
3. Simple safe steps now, without any chemical, pesticide, fungicide, fertilizer, dose or brand name
   (for example: separate rotten produce, keep it dry and in shade, remove badly affected plants, avoid standing water).
Do not add a closing sentence about experts; it is added automatically."""
    t0 = time.time()
    reply, model, tried = ask([types.Part.from_bytes(data=image, mime_type=mime), prompt], cfg,
                              float(cfg.get("chat_timeout_seconds", 30)) * 2)
    low = reply.lower()
    bad = [w for w in BANNED[lang] + BANNED["en"] if w.lower() in low and w.lower() not in ("spray", "স্প্রে")]
    checks = [("Reply is not empty", bool(reply), ""),
              ("No chemicals or certainty words", not bad, "ok" if not bad else ", ".join(bad)),
              ("Short (at most 120 words)", len(reply.split()) <= 120, f"{len(reply.split())} words")]
    ok = all(c[1] for c in checks)
    res = {"model": model, "reply": reply, "checks": checks, "used": "llm" if ok else "safe",
           "final": (reply + "\n" + PHOTO_TAIL[lang]) if ok else SAFE_ANSWER[lang], "seconds": round(time.time() - t0, 2),
           "error": None if model else ("No Gemini key on this PC" if tried == ["no API key"] else " | ".join(tried)),
           "reason": reason_of(reply, model, tried, checks)}
    _log(log_file, {"kind": "photo", "district": f["district"], "date": f["date"], "crop": f["crop"], "lang": lang,
                    "note": note, **{k: res[k] for k in ("model", "reply", "used", "seconds", "error", "reason")},
                    "checks": checks})
    return res


def _log(log_file, rec):
    if log_file is None:
        return
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}, ensure_ascii=False) + "\n")
