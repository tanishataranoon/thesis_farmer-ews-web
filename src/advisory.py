"""Crop advisory layer (rule-based; no new model).

forecast (levels + quantiles)  +  district -> region  +  BAMIS crop calendar (stage by standard week)
    -> fact sheet (everything a bulletin may say, with numbers)  -> template bulletin (EN / BN)

The tables live in configs/advisory/ and can be edited without touching code:
    district_region.csv   district -> BAMIS calendar region (Rangpur / Rajshahi)
    crops.csv             crop keys and names
    crop_calendar.csv     region x crop x stage -> standard weeks (week 1 = 1-7 Jan)
    crop_thresholds.csv   crop x stages -> Tmax limit (deg C) for the crop-specific heat check
    advisory_rules.csv    crop x stages x hazard x level -> advice (EN / BN) + source key
    sources.csv           source key -> citation

Levels (from scripts/ews.py): drought -1 dry season, 0 normal, 1 Watch, 2 Warning, 3 Severe;
heat 0-3 (2 = 36-39.9 C, 3 = 40 C+); compound 0-2. Crop heat: P(hottest day of the next 7 >= limit)
from the forecast quantiles; 1 = possible (>= 20 %), 2 = likely (>= 50 %). These two cut-offs are
fixed display rules (not tuned on any data).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.structured import cdf_from_quantiles

ADVISORY_DIR = Path(__file__).resolve().parents[1] / "configs" / "advisory"
CROP_HEAT_POSSIBLE, CROP_HEAT_LIKELY = 0.20, 0.50
SMALL_NEED_MM = 5.0                              # display rule only (levels and scores unchanged)
MAX_ADVICE = 4                                   # keep the bulletin short
LEVEL_EN = ["Normal", "Watch", "Warning", "Severe"]
LEVEL_BN = ["স্বাভাবিক", "নজর রাখুন", "সতর্কবার্তা", "চরম সতর্কতা"]
ICON = ["🟢", "🟡", "🟠", "🔴"]
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
HEDGE_EN = ("The forecast shows a risk; it does not confirm crop damage. "
            "For advice on your own field, ask your local agriculture officer (SAAO).")
HEDGE_BN = ("এই পূর্বাভাস ঝুঁকি দেখায়; ফসলের ক্ষতি নিশ্চিত করে না। "
            "নিজের জমির জন্য পরামর্শ পেতে স্থানীয় উপসহকারী কৃষি কর্মকর্তার (SAAO) সাথে কথা বলুন।")
BRANCH_EN = {"met": "recent weather (temperature, humidity, rain)",
             "veg": "crop and land condition seen by satellite (NDVI, land temperature)",
             "eng": "heat and drought indices (heat index, SPI)"}
BRANCH_BN = {"met": "সাম্প্রতিক আবহাওয়া (তাপমাত্রা, আর্দ্রতা, বৃষ্টি)",
             "veg": "স্যাটেলাইটে দেখা ফসল ও জমির অবস্থা (NDVI, ভূমির তাপমাত্রা)",
             "eng": "তাপ ও খরা সূচক (তাপ সূচক, SPI)"}


def bn(x) -> str:
    return str(x).translate(BN_DIGITS)


def pct(p) -> int:
    """Chance in % for display, kept within 1-99 (a forecast is never certain)."""
    p = float(p)
    return 0 if not np.isfinite(p) else int(min(max(round(100 * p), 1), 99))


def _str(row, name: str, default: str = "") -> str:
    """Optional text column of a table row ('' / default when missing or empty)."""
    v = getattr(row, name, None)
    return v if isinstance(v, str) and v else default


def std_week(day) -> int:
    """Standard meteorological week (BAMIS / IMD): week 1 = 1-7 Jan, week 52 = 24-31 Dec;
    in a leap year 29 Feb belongs to week 9."""
    day = pd.Timestamp(day)
    doy = day.dayofyear
    if day.is_leap_year and doy >= 60:
        doy -= 1
    return int(min((doy - 1) // 7 + 1, 52))


def _in_weeks(w: int, a: int, b: int) -> bool:
    return a <= w <= b if a <= b else (w >= a or w <= b)          # ranges may cross the new year


def _wrap(w: int) -> int:
    return (w - 1) % 52 + 1


@dataclass
class Tables:
    region: pd.DataFrame
    crops: pd.DataFrame
    calendar: pd.DataFrame
    thresholds: pd.DataFrame
    rules: pd.DataFrame
    sources: pd.DataFrame
    tips: pd.DataFrame = None


def load_tables(folder: Path = ADVISORY_DIR) -> Tables:
    r = lambda n: pd.read_csv(folder / n, encoding="utf-8-sig")   # also reads files saved by Excel as "CSV UTF-8"
    t = Tables(r("district_region.csv").set_index("district"), r("crops.csv").set_index("crop"),
               r("crop_calendar.csv"), r("crop_thresholds.csv"), r("advisory_rules.csv"),
               r("sources.csv").set_index("key"),
               r("crop_tips.csv") if (folder / "crop_tips.csv").exists() else None)
    t.rules["min_level"] = t.rules["min_level"].astype(int)
    return t


def crop_stage(t: Tables, region: str, crop: str, week: int, offset: int = 0):
    """Stage row of the calendar for this week (None = crop not in the field). offset = weeks the
    farmer planted later (+) or earlier (-) than the calendar."""
    cal = t.calendar[(t.calendar.region == region) & (t.calendar.crop == crop)]
    w = _wrap(week - offset)
    for _, s in cal.iterrows():
        if _in_weeks(w, int(s.start_week), int(s.end_week)):
            return s
    return None


def planting_offset(t: Tables, region: str, crop: str, planting_date) -> int:
    """Weeks between the farmer's planting date and the calendar's planting stage start."""
    if planting_date is None or pd.isna(planting_date):
        return 0
    cal = t.calendar[(t.calendar.region == region) & (t.calendar.crop == crop) & (t.calendar.anchor == 1)]
    if cal.empty:
        return 0
    d = std_week(planting_date) - int(cal.start_week.iloc[0])
    return int((d + 26) % 52 - 26)                                  # shortest way round the year


def quantile_columns(cols, var: str):
    """Names and levels of the saved forecast quantiles (all 21 after the re-run, else q10/q50/q90)."""
    found = sorted((int(m.group(1)), c) for c in cols if (m := re.fullmatch(fr"{var}_q(\d\d)", c)))
    return [c for _, c in found], np.array([q / 100 for q, _ in found])


def p_tmax_at_least(row: pd.Series, limit: float) -> float:
    cols, lev = quantile_columns(row.index, "tmax7")
    if len(cols) < 3:
        return np.nan
    q = row[cols].to_numpy(float)[None, :]
    return float(1 - cdf_from_quantiles(q, np.array([limit - 0.05]), lev)[0])   # >= limit (0.1 C data)


def _rule_hits(t: Tables, crop: str, stage: str | None, hazard: str, level: int):
    r = t.rules[t.rules.hazard == hazard]
    lv_ok = (r.min_level == level) if level == -1 else ((r.min_level >= 1) & (r.min_level <= level))
    r = r[lv_ok]
    st = r.stages.astype(str).str.split(";")
    specific = r[(r.crop == crop) & st.apply(lambda s: stage is not None and stage in s)]
    generic = r[(r.crop == "all") & (r.stages == "all")]
    out = []
    if len(specific):
        out.append(specific.sort_values("min_level").iloc[-1])
    if len(generic) and not (hazard == "drought" and level == -1 and out):
        out.append(generic.sort_values("min_level").iloc[-1])
    return out


def fact_sheet(row: pd.Series, crop: str, t: Tables, planting_date=None) -> dict:
    """Everything a bulletin may say for one district, day and crop (numbers already rounded)."""
    day = pd.Timestamp(row.issue_date)
    dist = row.district
    reg = t.region.loc[dist]
    week = std_week(day)
    off = planting_offset(t, reg.region, crop, planting_date)
    st = crop_stage(t, reg.region, crop, week, off)
    st_next = crop_stage(t, reg.region, crop, std_week(day + pd.Timedelta(days=7)), off)
    c = t.crops.loc[crop]
    d1, d7 = day + pd.Timedelta(days=1), day + pd.Timedelta(days=7)
    f = {"district": dist, "district_bn": reg.district_bn, "date": f"{day:%d %b %Y}", "date_bn": bn(f"{day:%d-%m-%Y}"),
         "valid_en": f"{d1:%d %b} - {d7:%d %b %Y}", "valid_bn": bn(f"{d1:%d-%m} থেকে {d7:%d-%m-%Y}"),
         "region": reg.region, "calendar_note": reg.calendar_note, "crop": crop, "crop_en": c.crop_en, "crop_bn": c.crop_bn,
         "std_week": week, "planting_shift_weeks": off, "in_season": st is not None}
    if st is not None:
        f.update(stage=st.stage, stage_en=st.stage_en, stage_bn=st.stage_bn,
                 stage_weeks=f"{int(st.start_week)}-{int(st.end_week)}", calendar_source=st.source,
                 calendar_extra=st.note if isinstance(st.note, str) else "")
        if st_next is not None and st_next.stage != st.stage:
            f.update(next_stage_en=st_next.stage_en, next_stage_bn=st_next.stage_bn)

    # ---- hazards (levels from the EWS; numbers rounded the way the bulletin shows them)
    dl, hl, cl = int(row.drought_level), int(row.heat_level), int(row.compound_level)
    need = float(row.get("rain_needed", np.nan))
    hz = {"drought": {"level": dl, "chance_pct": pct(row.p_drought)},
          "heat": {"level": hl, "chance_36_pct": pct(row.p_heat1 + row.p_heat2),
                   "chance_40_pct": pct(row.p_heat2)},
          "compound": {"level": cl, "chance_pct": pct(row.p_compound)}}
    if np.isfinite(need):
        hz["drought"]["rain_needed_mm"] = int(round(max(need, 0)))
        # only a few mm are missing (typical at the start of the dry months): same level, softer wording
        hz["drought"]["tiny_need"] = bool(dl >= 1 and need < SMALL_NEED_MM)
    if pd.notna(row.get("rain7_q10")):
        hz["drought"]["rain_expected_mm"] = [int(round(max(row.rain7_q10, 0))), int(round(max(row.rain7_q90, 0)))]
    if pd.notna(row.get("tmax7_q10")):
        hz["heat"]["hottest_day_c"] = [int(round(row.tmax7_q10)), int(round(row.tmax7_q90))]
    if pd.notna(row.get("spi_now")):
        hz["drought"]["spi_now"] = round(float(row.spi_now), 1)

    # ---- crop-specific heat limit (only in the sensitive stages)
    crop_heat = None
    if st is not None:
        th = t.thresholds[(t.thresholds.crop == crop) & t.thresholds.stages.str.split(";").apply(lambda s: st.stage in s)]
        if len(th):
            th = th.iloc[0]
            p = p_tmax_at_least(row, float(th.tmax_c))
            if np.isfinite(p):
                lv = 2 if p >= CROP_HEAT_LIKELY else 1 if p >= CROP_HEAT_POSSIBLE else 0
                crop_heat = {"limit_c": int(th.tmax_c), "chance_pct": pct(p), "level": lv,
                             "effect_en": th.effect_en, "effect_bn": th.effect_bn, "source": th.source}
    f["hazards"] = hz
    f["crop_heat"] = crop_heat

    # ---- advice
    adv = []
    stage = st.stage if st is not None else None
    for name, lv in (("compound", cl), ("drought", dl), ("heat", hl), ("crop_heat", crop_heat["level"] if crop_heat else 0)):
        if lv == 0 or (name == "crop_heat" and stage is None):
            continue
        for r in _rule_hits(t, crop if stage else "__none__", stage, name, lv):
            adv.append({"hazard": name, "level": lv, "en": r.advice_en, "bn": r.advice_bn, "source": r.source,
                        "crop_specific": r.crop != "all", "icon": _str(r, "icon", "info"), "image": _str(r, "image"),
                        "short_en": _str(r, "short_en"), "short_bn": _str(r, "short_bn")})
    seen, uniq = set(), []
    adv.sort(key=lambda a: not a["crop_specific"])  # crop-specific advice first (stable: hazard order kept)
    for a in adv:                                   # same sentence from two hazards -> once
        if a["en"] not in seen:
            seen.add(a["en"])
            uniq.append(a)
    f["advice"] = uniq[:MAX_ADVICE]

    # ---- basic farming tips for this stage (shown every week, warning or not)
    f["tips"] = []
    if stage is not None and t.tips is not None:
        tp = t.tips[(t.tips.crop == crop) & t.tips.stages.str.split(";").apply(lambda s: stage in s)]
        f["tips"] = [{"en": x.tip_en, "bn": x.tip_bn, "icon": x.icon, "source": x.source, "image": _str(x, "image"),
                      "short_en": _str(x, "short_en"), "short_bn": _str(x, "short_bn")} for x in tp.itertuples()]

    # ---- why (drought: data facts; heat: the heat gate, which agreed with Integrated Gradients)
    why_en, why_bn = [], []
    d = hz["drought"]
    if dl >= 1 and "rain_needed_mm" in d:
        s = f"Drought: {d['rain_needed_mm']} mm of rain is needed this week to stay out of drought"
        b = f"খরা: খরা এড়াতে এই সপ্তাহে {bn(d['rain_needed_mm'])} মিমি বৃষ্টি দরকার"
        if "rain_expected_mm" in d:
            lo, hi = d["rain_expected_mm"]
            s += f", and the forecast expects {lo}-{hi} mm"
            b += f", পূর্বাভাসে {bn(lo)}-{bn(hi)} মিমি বৃষ্টির সম্ভাবনা"
        if "spi_now" in d and d["spi_now"] < 0:
            s += f"; the last months were already dry (SPI {d['spi_now']})"
            b += f"; গত কয়েক মাস ইতিমধ্যে শুষ্ক ছিল (SPI {bn(d['spi_now'])})"
        why_en.append(s + ".")
        why_bn.append(b + "।")
    gh = [f"gate_heat_{k}" for k in ("met", "veg", "eng")]
    if hl >= 1 and all(c in row.index for c in gh) and pd.notna(row[gh[0]]):
        k = ("met", "veg", "eng")[int(np.argmax([row[c] for c in gh]))]
        w = int(round(100 * row[f"gate_heat_{k}"]))
        why_en.append(f"Heat: the model relied most on {BRANCH_EN[k]} ({w}% weight).")
        why_bn.append(f"তাপ: মডেল সবচেয়ে বেশি গুরুত্ব দিয়েছে {BRANCH_BN[k]}-কে ({bn(w)}% গুরুত্ব)।")
    f["why_en"], f["why_bn"] = why_en, why_bn
    # explanation shown on the website every day (warning or not): fusion gate weights (mean over the 30 days)
    f["gates"] = {}
    for g in ("drought", "heat"):
        cols = [f"gate_{g}_{k}" for k in ("met", "veg", "eng")]
        if all(c in row.index for c in cols) and pd.notna(row[cols[0]]):
            f["gates"][g] = {k: int(round(100 * row[c])) for k, c in zip(("met", "veg", "eng"), cols)}
    f["hedge_en"], f["hedge_bn"] = HEDGE_EN, HEDGE_BN
    return f


def observed(row: pd.Series) -> dict:
    """What actually happened (replay only; never given to the LLM)."""
    o = {}
    if pd.notna(row.get("rain7_observed")):
        o["rain_next7_mm"] = round(float(row.rain7_observed), 1)
    if pd.notna(row.get("tmax_future")):
        o["hottest_day_c"] = round(float(row.tmax_future), 1)
    for k in ("drought_future", "heat_future", "compound_future"):
        if pd.notna(row.get(k)):
            o[k] = int(row[k])
    return o


# ----------------------------------------------------------------------
# Template bulletin (always available; also the fallback when the LLM text fails the checks)
# ----------------------------------------------------------------------
def template(f: dict, lang: str = "en") -> str:
    E = lang == "en"
    L = LEVEL_EN if E else LEVEL_BN
    h = f["hazards"]
    out = [f"{f['district']}, {f['date']}: 7-day outlook. Crop: {f['crop_en']}" if E else
           f"{f['district_bn']}, {f['date_bn']}: আগামী ৭ দিনের পূর্বাভাস। ফসল: {f['crop_bn']}"]
    if f["in_season"]:
        s = (f"Crop stage (BAMIS calendar): {f['stage_en']}" if E else f"ফসলের পর্যায় (BAMIS ক্যালেন্ডার): {f['stage_bn']}")
        if "next_stage_en" in f:
            s += f", moving to {f['next_stage_en']}" if E else f", শীঘ্রই {f['next_stage_bn']}"
        out.append(s + ("." if E else "।"))
    else:
        out.append(f"{f['crop_en']} is not in the field this week according to the BAMIS calendar. General outlook only."
                   if E else f"BAMIS ক্যালেন্ডার অনুযায়ী এই সপ্তাহে মাঠে {f['crop_bn']} নেই। শুধু সাধারণ পূর্বাভাস।")
    d = h["drought"]
    if d["level"] == -1:
        out.append("Drought: dry season, little rain is normal now." if E else "খরা: শুষ্ক মৌসুম, এখন বৃষ্টি কম হওয়া স্বাভাবিক।")
    else:
        s = (f"{ICON[d['level']]} Drought: {L[d['level']]} (chance {d['chance_pct']}%)" if E else
             f"{ICON[d['level']]} খরা: {L[d['level']]} (সম্ভাবনা {bn(d['chance_pct'])}%)")
        if d.get("tiny_need"):
            s += (f". Only {d['rain_needed_mm']} mm of rain is missing; little rain is normal at this time of year, "
                  "so the shortage is small" if E else
                  f"। ঘাটতি মাত্র {bn(d['rain_needed_mm'])} মিমি; এ সময় বৃষ্টি কম হওয়াই স্বাভাবিক, তাই ঘাটতি ছোট")
        out.append(s + ("." if E else "।"))
    x = h["heat"]
    s = (f"{ICON[x['level']]} Heat: {L[x['level']]} (chance of 36 °C or more: {x['chance_36_pct']}%)" if E else
         f"{ICON[x['level']]} তাপপ্রবাহ: {L[x['level']]} (৩৬°সে বা বেশি হওয়ার সম্ভাবনা {bn(x['chance_36_pct'])}%)")
    if "hottest_day_c" in x:
        lo, hi = x["hottest_day_c"]
        s += f". Hottest day expected {lo}-{hi} °C" if E else f"। সর্বোচ্চ তাপমাত্রা {bn(lo)}-{bn(hi)}°সে হতে পারে"
    out.append(s + ("." if E else "।"))
    c = h["compound"]
    if c["level"] >= 1:
        out.append(f"{ICON[c['level']]} Drought and heat together: {L[c['level']]} (chance {c['chance_pct']}%)." if E else
                   f"{ICON[c['level']]} খরা ও তাপপ্রবাহ একসাথে: {L[c['level']]} (সম্ভাবনা {bn(c['chance_pct'])}%)।")
    ch = f["crop_heat"]
    if ch and ch["level"] >= 1:
        if E:
            word = "likely" if ch["level"] == 2 else "possible"
            out.append(f"🌾 Crop heat limit: {ch['limit_c']} °C or more is {word} (chance {ch['chance_pct']}%). {ch['effect_en']}")
        else:
            word = "হওয়ার সম্ভাবনা বেশি" if ch["level"] == 2 else "হতে পারে"
            out.append(f"🌾 ফসলের তাপসীমা: {bn(ch['limit_c'])}°সে বা বেশি তাপমাত্রা {word} (সম্ভাবনা {bn(ch['chance_pct'])}%)। "
                       f"{ch['effect_bn']}")
    if f["advice"]:
        out.append("What to do:" if E else "করণীয়:")
        out += [f"- {a['en'] if E else a['bn']}" for a in f["advice"]]
    why = f["why_en"] if E else f["why_bn"]
    if why:
        out.append(("Why: " if E else "কারণ: ") + " ".join(why))
    out.append(f["hedge_en"] if E else f["hedge_bn"])
    return "\n".join(out)


# ----------------------------------------------------------------------
# Data: forecasts of the main model + EWS levels
# ----------------------------------------------------------------------
def load_forecasts(results_root: Path, split: str, run: str = "moderntcn_fusion2_hs", mode: str = "single_split") -> pd.DataFrame:
    if split == "live":                      # scripts/forecast_now.py: levels already included
        f = results_root / "live" / "predictions_live.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: run scripts/forecast_now.py first")
        return pd.read_csv(f, parse_dates=["issue_date"]).sort_values(["district", "issue_date"]).reset_index(drop=True)
    p = pd.read_csv(results_root / run / mode / "predictions.csv", parse_dates=["issue_date"])
    p = p[p.split == split]
    lv = pd.read_csv(results_root / "ews" / split / "bulletins.csv", parse_dates=["issue_date"],
                     usecols=["district", "issue_date", "drought_level", "heat_level", "compound_level"])
    d = p.merge(lv, on=["district", "issue_date"], how="inner")
    if d.empty:
        raise SystemExit("No rows after joining predictions.csv with ews bulletins.csv: run scripts/ews.py first.")
    return d.sort_values(["district", "issue_date"]).reset_index(drop=True)
