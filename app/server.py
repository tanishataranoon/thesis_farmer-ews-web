"""Farmer advisory demo website (runs on your own PC; nothing is uploaded).

    python app/server.py              then open  http://127.0.0.1:8501
    python app/server.py --port 8600

Replays the saved forecasts of the main model (test years 2022-25 and validation 2018-21):
pick a district, a crop and a day -> warning levels, crop stage, advice, why, the template
bulletin, and a "Write with Gemini" button that shows every step of the LLM:
fact sheet -> prompt -> raw reply -> checker -> what the farmer sees.

Only the Python standard library is needed for the website itself; the Gemini button needs
`pip install google-genai` and the key in secrets/gemini_key.txt (or GEMINI_API_KEY).
The offline demo buttons work without any key.

Public mode (Render, or the Cloudflare tunnel backup):
    python app/server.py --online
  - listens on 0.0.0.0 and on the port in the PORT environment variable (Render sets it)
  - shows only the live forecasts and the 2022-25 test replay
  - photo check switched off, "research demo" note on the page
  - limits on Gemini use: per visitor per minute and per day, and a total per day
    (settings: env LIMIT_PER_MIN, LIMIT_PER_DAY_IP, LIMIT_PER_DAY_ALL)
  The Gemini key is read from GEMINI_API_KEY (set it in Render's Environment page, never in the code).
"""

import argparse
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Bangla text in the Windows console / log

from src.advisory import fact_sheet, load_forecasts, load_tables, observed, std_week, template
import base64

from src.speech import speech_text, synth
from src.llm import api_key, chat_reply, check, llm_facts, load_llm_config, photo_reply, write_bulletin
from src.utils import load_config, resolve

STATE = {"online": False, "splits": ("live", "test", "val")}
MAX_BODY = 6_000_000            # bytes of one request (a shrunk photo is far below this)
MAX_QUESTION = 300              # characters of one chat question (public mode)
BUSY = {"bn": "অনলাইন ডেমোতে এখন অনেক প্রশ্ন এসেছে। একটু পরে আবার চেষ্টা করুন, অথবা স্থানীয় উপসহকারী কৃষি কর্মকর্তার (SAAO) সাথে কথা বলুন।",
        "en": "The online demo has had many requests just now. Please try again a little later, or ask your local agriculture officer (SAAO)."}


class Limiter:
    """Counts Gemini calls in public mode: per visitor per minute, per visitor per day, all visitors per day."""

    def __init__(self, per_min: int, per_day_ip: int, per_day_all: int):
        self.per_min, self.per_day_ip, self.per_day_all = per_min, per_day_ip, per_day_all
        self.lock = threading.Lock()
        self.day, self.recent, self.ip_day, self.total = None, {}, {}, 0

    def allow(self, ip: str) -> bool:
        now = time.time()
        today = time.strftime("%Y-%m-%d", time.gmtime(now))
        with self.lock:
            if today != self.day:                                   # new day: start counting again
                self.day, self.recent, self.ip_day, self.total = today, {}, {}, 0
            r = [t for t in self.recent.get(ip, []) if now - t < 60]
            if len(r) >= self.per_min or self.ip_day.get(ip, 0) >= self.per_day_ip or self.total >= self.per_day_all:
                self.recent[ip] = r
                return False
            r.append(now)
            self.recent[ip] = r
            self.ip_day[ip] = self.ip_day.get(ip, 0) + 1
            self.total += 1
            return True
IMG_DIR = Path(__file__).parent / "img"
IMG_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def pictures() -> dict:
    """{name: url} of the pictures in app/img/ (not app/img/raw/). Missing ones -> the page uses its drawings."""
    out = {}
    if IMG_DIR.is_dir():
        for f in sorted(IMG_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_TYPES:
                out.setdefault(f.stem, f"/img/{f.name}?v={int(f.stat().st_mtime)}")
    return out


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    raise TypeError(type(o))


def load(config: str):
    cfg = load_config(config)
    root = resolve(cfg["data"]["results_root"])
    mode = cfg["evaluation"]["mode"]
    STATE["tables"] = load_tables()
    STATE["data"] = {}
    for split in STATE["splits"]:
        try:
            STATE["data"][split] = load_forecasts(root, split, mode=mode)
            d = STATE["data"][split]
            print(f"  {split}: {len(d):,} forecasts, {d.issue_date.min():%Y-%m-%d} to {d.issue_date.max():%Y-%m-%d}")
        except (FileNotFoundError, SystemExit) as e:
            print(f"  {split}: not available ({'run run_forecast_now.bat for live forecasts' if split == 'live' else e})")
    if not STATE["data"]:
        raise SystemExit("No forecasts found. Run the evaluate step and scripts/ews.py first.")
    STATE["llm_cfg"] = load_llm_config()
    STATE["log"] = root / "advisory" / "website_llm_log.jsonl"


def get_row(q):
    d = STATE["data"][q["split"]]
    r = d[(d.district == q["district"]) & (d.issue_date == pd.Timestamp(q["date"]))]
    if r.empty:
        raise KeyError(f"No forecast for {q['district']} on {q['date']}")
    return r.iloc[0]


def forecast(q):
    t = STATE["tables"]
    row = get_row(q)
    plant = q.get("planting") or None
    f = fact_sheet(row, q["crop"], t, plant)
    reg = t.region.loc[q["district"]].region
    cal = t.calendar[(t.calendar.region == reg) & (t.calendar.crop == q["crop"])]
    # last 30 days and next days of levels for the strip
    d = STATE["data"][q["split"]]
    day = pd.Timestamp(q["date"])
    s = d[(d.district == q["district"]) & (d.issue_date >= day - pd.Timedelta(days=29)) & (d.issue_date <= day)]
    strip = [{"date": x.issue_date.strftime("%d %b"), "drought": int(x.drought_level), "heat": int(x.heat_level),
              "compound": int(x.compound_level)} for x in s.itertuples()]
    return {"facts": f, "template_en": template(f, "en"), "template_bn": template(f, "bn"), "observed": observed(row),
            "calendar": cal[["stage", "stage_en", "stage_bn", "start_week", "end_week"]].to_dict("records"),
            "week": std_week(day), "strip": strip,
            "sources": {k: t.sources.loc[k].citation for k in {a["source"] for a in f["advice"]}
                        | ({f["crop_heat"]["source"]} if f["crop_heat"] else set()) if k in t.sources.index}}


def options():
    t = STATE["tables"]
    out = {"districts": list(t.region.index), "districts_bn": list(t.region.district_bn), "crops": [{"key": k, "en": r.crop_en, "bn": r.crop_bn} for k, r in t.crops.iterrows()],
           "splits": {}, "has_key": api_key() is not None, "model": STATE["llm_cfg"]["model"],
           "online": STATE["online"], "photo": not STATE["online"]}
    for s, d in STATE["data"].items():
        out["splits"][s] = {"min": d.issue_date.min().strftime("%Y-%m-%d"), "max": d.issue_date.max().strftime("%Y-%m-%d")}
    out["default"] = "live" if "live" in out["splits"] else "test"
    out["images"] = pictures()
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else json.dumps(body, default=jsonable, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, fmt, *args):
        pass

    def client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "")                # Render / Cloudflare put the visitor's address here
        return fwd.split(",")[0].strip() if fwd else self.client_address[0]

    def allowed(self) -> bool:
        lim = STATE.get("limiter")
        return lim is None or lim.allow(self.client_ip())

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/options":
                self._send(200, options())
            elif u.path == "/api/forecast":
                self._send(200, forecast(q))
            elif u.path.startswith("/img/"):          # pictures made for the website (app/img/)
                f = IMG_DIR / Path(u.path).name
                if f.suffix.lower() not in IMG_TYPES or not f.is_file():
                    return self._send(404, {"error": "no such picture"})
                self.send_response(200)
                self.send_header("Content-Type", IMG_TYPES[f.suffix.lower()])
                self.send_header("Cache-Control", "max-age=3600")
                b = f.read_bytes()
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                return self._send(413, {"error": "request too large"})
            q = json.loads(self.rfile.read(n) or b"{}")
            path = urlparse(self.path).path
            t = STATE["tables"]
            if path == "/api/chat":
                f = fact_sheet(get_row(q), q["crop"], t, q.get("planting") or None)
                lang = q.get("lang", "bn")
                log = STATE["log"].with_name("website_chat_log.jsonl")
                if STATE["online"]:
                    if q.get("image"):
                        return self._send(403, {"error": "The photo check is switched off in the online demo."})
                    q["question"] = str(q.get("question", ""))[:MAX_QUESTION]
                    if not self.allowed():
                        return self._send(200, {"model": None, "reply": "", "checks": [], "used": "safe",
                                                "final": BUSY.get(lang, BUSY["en"]), "seconds": 0, "error": "limit",
                                                "reason": "limit"})
                if q.get("image"):                     # data URL from the browser
                    head, b64 = q["image"].split(",", 1)
                    mime = head.split(";")[0].replace("data:", "") or "image/jpeg"
                    return self._send(200, photo_reply(f, base64.b64decode(b64), mime, q.get("question", ""), lang,
                                                       STATE["llm_cfg"], log))
                return self._send(200, chat_reply(f, template(f, lang), q.get("history", []), q.get("question", ""), lang,
                                                  STATE["llm_cfg"], log))
            if path == "/api/speak":                  # 🔊: fixed spoken text -> Gemini voice -> wav
                f = fact_sheet(get_row(q), q["crop"], t, q.get("planting") or None)
                lang = q.get("lang", "bn")
                text = speech_text(f, lang)
                if not self.allowed():
                    return self._send(429, {"error": BUSY.get(lang, BUSY["en"]), "text": text})
                wav, info = synth(text, lang, STATE["llm_cfg"], STATE["log"].parent / "audio")
                if wav is None:
                    return self._send(400, {"error": info, "text": text})
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.end_headers()
                return self.wfile.write(wav)
            if path != "/api/llm":
                return self._send(404, {"error": "not found"})
            lang, engine = q.get("lang", "bn"), q.get("engine", "gemini")
            key = (q["split"], q["district"], q["date"], q["crop"], q.get("planting") or "", lang, engine)
            cache = STATE.setdefault("llm_cache", {})
            if key not in cache:                      # each message is written once per run of the website
                f = fact_sheet(get_row(q), q["crop"], t, q.get("planting") or None)
                if engine == "gemini" and not self.allowed():      # limit reached: rule-based template, not cached
                    tpl = template(f, lang)
                    mw = int(STATE["llm_cfg"].get("max_words", 150))
                    return self._send(200, {"engine": engine, "model": None, "reply": "", "tried": [], "seconds": 0,
                                            "error": "limit of the online demo reached: rule-based template shown",
                                            "check": check("", f, tpl, lang, mw), "used": "template", "final": tpl,
                                            "reason": "limit"})
                res = write_bulletin(f, template(f, lang), lang, STATE["llm_cfg"], engine, STATE["log"])
                res["facts_sent"] = llm_facts(f)
                if res["model"] is None and engine == "gemini":
                    return self._send(200, res)       # failed call: do not keep, try again next time
                cache[key] = res
            self._send(200, cache[key])
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--online", action="store_true", help="public mode: live + test only, no photo, Gemini limits")
    ap.add_argument("--host", default=None, help="default 127.0.0.1; 0.0.0.0 with --online")
    a = ap.parse_args()
    online = a.online or os.environ.get("EWS_ONLINE") == "1"
    host = a.host or ("0.0.0.0" if online else "127.0.0.1")
    port = int(os.environ.get("PORT", a.port)) if online else a.port
    if online:
        STATE["online"] = True
        STATE["splits"] = tuple(s.strip() for s in os.environ.get("WEB_SPLITS", "live,test").split(",") if s.strip())
        STATE["limiter"] = Limiter(int(os.environ.get("LIMIT_PER_MIN", 6)), int(os.environ.get("LIMIT_PER_DAY_IP", 40)),
                                   int(os.environ.get("LIMIT_PER_DAY_ALL", 400)))
        lim = STATE["limiter"]
        print(f"PUBLIC MODE: data {', '.join(STATE['splits'])}; photo check off; Gemini limits "
              f"{lim.per_min}/min and {lim.per_day_ip}/day per visitor, {lim.per_day_all}/day in total")
    print("Loading forecasts ...")
    load(a.config)
    print(f"Gemini key found: {'yes' if api_key() else 'no (offline demo buttons still work)'}")
    url = f"http://127.0.0.1:{port}"
    print(f"\nWebsite running at {url}   (close this window or press Ctrl+C to stop)")
    if not (a.no_browser or online):
        webbrowser.open(url)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
