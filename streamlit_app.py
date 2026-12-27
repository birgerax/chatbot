"""Bostadsstatistik – omstrukturerad version.

Krav (requirements.txt): streamlit, pandas, plotly, requests, beautifulsoup4,
eurostat, xlsxwriter.  Kan tas bort: numpy, pyxlsb, groq, matplotlib, prettytable.
"""
import base64
import hashlib
import html
import inspect
import json
import math
import re
import time
import uuid
from datetime import datetime, timezone
from datetime import timedelta


def _sista_soendag(year, month):
    d = datetime(year, month, 31 if month in (3, 10) else 30)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def svensk_tid(ts):
    """Unix-tid som svensk lokal tid. Räknas för hand (UTC+1, sommartid UTC+2 mellan sista söndagen i mars och
    oktober kl. 01 UTC) så att det fungerar även när servern går på UTC och saknar tidszonsdata."""
    utc = datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)
    start = _sista_soendag(utc.year, 3).replace(hour=1)
    end = _sista_soendag(utc.year, 10).replace(hour=1)
    return utc + timedelta(hours=2 if start <= utc < end else 1)


from io import BytesIO, StringIO
from pathlib import Path

import eurostat
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup

st.set_page_config(page_title="Statistik", page_icon="📊", layout="wide")

# ───────────────────────── Konstanter ─────────────────────────
TIMEOUT = 30
CHART_WIDTH = 650  # standardvärden; kan ändras med reglagen i sidopanelen
CHART_PLOT_H = 300
CHART_FONT = 12
CHART_TITLE_X = 60  # rubrikens avstånd från vänsterkanten (ritytan börjar på 70 px)
CHART_TITLE_GAP = 16  # avstånd i px mellan rubrikblockets nederkant och ritytan
PERIODS = {"Standard": None, "Senaste 3 åren": 3, "Senaste 5 åren": 5, "Senaste 10 åren": 10,
           "Senaste 20 åren": 20, "Allt": 0}
EXPORT = []  # diagram som visats i den här körningen (till Excel-exporten)
UPP_UPP = "Uppräknat (SCB:s genomsnittliga eftersläpning)"
UPP_EJ = "Ej uppräknat (som i databasen)"
LEGEND_AUTO, LEGEND_BELOW, LEGEND_RIGHT = "Automatiskt", "Under diagrammet", "Till höger"
LEGEND_MAX_BELOW = 3  # automatiskt läge: legend under diagrammet endast för så här få serier
MONTHS = ["jan", "feb", "mar", "apr", "maj", "jun", "jul", "aug", "sep", "okt", "nov", "dec"]
PALETTE = ["rgb(8,48,107)", "rgb(204,0,0)", "rgb(0,128,0)", "rgb(255,165,0)",
           "#004B84", "#E87502", "rgb(128,0,128)", "rgb(0,128,128)"]
EU_COLORS = ["#0051BA", "#FDB813", "rgb(250,80,80)", "rgb(200,75,10)", "rgb(20,200,220)"]
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PLOT_CONFIG = {"displaylogo": False,
               "toImageButtonOptions": {"format": "png", "filename": "figur", "scale": 2}}

SCB_API = "https://api.scb.se/OV0104/v1/doris/sv/ssd/START/"
# SCB:s nya API (PxWebApi v2). Det gamla (v1) upphör vid årsskiftet 2026/2027. Tabellerna identifieras nu med
# ett TAB-id (kolumnen "Matris" på tabellens sida i Statistikdatabasen). Sidorna använder fortfarande de gamla
# v1-adresserna som nycklar; _px_download översätter dem hit.
SCB_V2 = "https://statistikdatabasen.scb.se/api/v2"
SCB_TABLES = {
    "BO0104T04": "TAB824", "HushallT31": "TAB1268", "HushallT22": "TAB1540", "FPIBOM2015": "TAB4410",
    "BKIMAM": "TAB6274", "LagenhetNyKv16": "TAB4572", "LagenhetOmbNKv": "TAB4830",
    "LghReHustypAr": "TAB2538", "LghReHtypUfAr": "TAB4193", "NR0103ENS2010T17Kv": "TAB4146",
    "NR0103ENS2010T18Kv": "TAB4147", "PrisPerAreorFH02": "TAB1626", "KPIFastAmed": "TAB4352",
    "BefUtvKon1749": "TAB4365",
}
SCB_DB = "https://www.statistikdatabasen.scb.se/pxweb/sv/ssd/START__"
KI_API = "https://statistik.konj.se/PxWeb/api/v1/sv/KonjBar/"


# ───────────────────────── Datahämtning ─────────────────────────
def px(code, values=None, filter=None):
    """Bygger en variabelselektion för PxWeb-API:er (SCB, KI).
    px("Tid") = alla perioder, px("Hustyp", ["FLERBO"]) = utvalda värden."""
    if filter:
        sel = {"filter": filter, "values": list(values or [])}
    elif values is None:
        sel = {"filter": "all", "values": ["*"]}
    else:
        sel = {"filter": "item", "values": list(values)}
    return {"code": code, "selection": sel}


def _scb_call(method, url, **kw):
    """GET/POST mot SCB v2 med omförsök vid 429 (gränsen är 30 anrop per 10 s och IP-adress)."""
    for attempt in range(4):
        r = method(url, timeout=TIMEOUT, **kw)
        if r.status_code != 429:
            return r
        time.sleep(2 + 2 * attempt)
    return r


def scb_table_id(url):
    """v1-adress → v2-tabell-id, eller None om adressen inte är en känd SCB-tabell."""
    if "api.scb.se/OV0104" not in url:
        return None
    return SCB_TABLES.get(url.rstrip("/").split("/")[-1])


def _v2_codes(dim):
    idx = dim["category"]["index"]
    return list(idx) if isinstance(idx, list) else [c for c, _ in sorted(idx.items(), key=lambda kv: kv[1])]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def v2_meta(tab):
    """Tabellens variabler hos SCB v2: koder, texter och om variabeln får elimineras."""
    r = _scb_call(requests.get, f"{SCB_V2}/tables/{tab}/metadata", params={"lang": "sv"})
    if not r.ok:
        raise requests.HTTPError(f"{r.status_code} {r.reason} – {r.text.strip()[:200]}", response=r)
    js = json.loads(r.content.decode("utf-8-sig"))
    variables = {}
    for vid in js["id"]:
        d = js["dimension"][vid]
        labels = d["category"].get("label", {})
        variables[vid] = dict(values=[(c, labels.get(c, c)) for c in _v2_codes(d)],
                              elimination=bool(d.get("extension", {}).get("elimination", False)))
    role = js.get("role") or {}
    return dict(ids=list(js["id"]), vars=variables, time=(role.get("time") or [None])[0],
                metric=(role.get("metric") or [None])[0])


def _v2_selection(selections):
    """v1-urval → v2-urval. 'vs:Namn' (v1-värdemängd) blir kodlistan 'vs_Namn'."""
    out = []
    for sel in selections:
        f = sel["selection"]
        flt, vals = f["filter"], list(f.get("values") or [])
        item = {"variableCode": sel["code"]}
        if flt == "all":
            item["valueCodes"] = vals or ["*"]
        elif flt.startswith("vs:"):
            item["codelist"] = "vs_" + flt[3:]
            item["valueCodes"] = vals or ["*"]
        else:
            if not vals:
                continue
            item["valueCodes"] = vals
        out.append(item)
    return out


def _jsonstat_to_df(js, names=None):
    """JSON-stat 2 → DataFrame i samma form som v1-hämtningen gav: dimensioner som kolumner (tid sist),
    mått som kolumner (ett mått heter 'value', flera heter sin kod och 'value' är det första)."""
    ids = list(js["id"])
    dims = js["dimension"]
    role = js.get("role") or {}
    metric = (role.get("metric") or [None])[0] or ("ContentsCode" if "ContentsCode" in ids else None)
    time = (role.get("time") or [None])[0] or ("Tid" if "Tid" in ids else None)
    cats = [_v2_codes(dims[d]) for d in ids]
    n = int(np.prod([len(c) for c in cats])) if cats else 0
    raw = js["value"]
    if isinstance(raw, dict):
        arr = np.full(n, np.nan)
        for k, v in raw.items():
            arr[int(k)] = np.nan if v is None else pd.to_numeric(v, errors="coerce")
    else:
        arr = pd.to_numeric(pd.Series(raw), errors="coerce").to_numpy(dtype=float)
    if len(arr) != n:
        raise ValueError(f"JSON-stat: {len(arr)} värden men {n} celler enligt dimensionerna")
    df = pd.DataFrame({"value": arr}, index=pd.MultiIndex.from_product(cats, names=ids)).reset_index()
    others = [d for d in ids if d != metric]
    if time in others:  # v1 hade tiden sist; sidorna förlitar sig på det
        others = [d for d in others if d != time] + [time]
    if names is not None and len(names) != len(others):
        raise ValueError(f"förväntade {len(names)} dimensioner {tuple(names)}, SCB v2 gav {others}")
    if metric:
        codes = _v2_codes(dims[metric])
        wide = df.pivot(index=others, columns=metric, values="value").reindex(columns=codes).reset_index()
        wide.columns.name = None
        if len(codes) == 1:
            wide = wide.rename(columns={codes[0]: "value"})
        else:
            wide["value"] = wide[codes[0]]
    else:
        wide = df[others + ["value"]]
    if names is not None:
        wide = wide.rename(columns=dict(zip(others, names)))
    return wide


def _px_download_v2(tab, selections, names=None):
    meta = v2_meta(tab)
    sel = _v2_selection(selections)
    have = {s["variableCode"] for s in sel}
    for vid in meta["ids"]:  # variabler som inte får elimineras måste anges (mått och tid)
        if vid not in have and not meta["vars"][vid]["elimination"]:
            sel.append({"variableCode": vid, "valueCodes": ["*"]})

    def post(selection):
        return _scb_call(requests.post, f"{SCB_V2}/tables/{tab}/data",
                         params={"lang": "sv", "outputFormat": "json-stat2"}, json={"selection": selection})
    r = post(sel)
    if r.status_code in (400, 404) and any("codelist" in s for s in sel):  # kodlistans id kan skilja: prova utan
        r = post([{k: v for k, v in s.items() if k != "codelist"} for s in sel])
    if not r.ok:
        raise requests.HTTPError(f"{r.status_code} {r.reason} – {r.text.strip()[:200]}", response=r)
    js = json.loads(r.content.decode("utf-8-sig"))
    df = _jsonstat_to_df(js, names)
    df.attrs["scb_uppdaterad"] = str(js.get("updated") or "")[:10]  # när SCB senast uppdaterade tabellen
    return df


@st.cache_data(ttl=6 * 3600, show_spinner="Hämtar data …")
def _px_download(url, selections, names=None):
    """SCB-tabeller hämtas från det nya API:et (v2); det gamla (v1) används bara som reserv så länge det finns."""
    tab = scb_table_id(url)
    if not tab:
        df = _px_download_v1(url, selections, names)
    else:
        try:
            df = _px_download_v2(tab, selections, names)
        except Exception as e2:
            try:
                df = _px_download_v1(url, selections, names)
            except Exception as e1:
                raise requests.HTTPError(f"SCB v2: {e2} | v1: {e1}") from e1
    df.attrs["hamtad"] = time.time()  # när appen hämtade data (cachen gäller i upp till 6 timmar)
    return df


def _px_post(url, selections):
    return requests.post(url, json={"query": selections, "response": {"format": "json"}}, timeout=TIMEOUT)


def _px_download_v1(url, selections, names=None):
    """Hämtar en PxWeb-tabell som DataFrame i långt format.
    Dimensionerna blir kolumner (byt namn med `names`), mätvärdet heter 'value'
    om tabellen har ett enda innehållsmått. '..' blir NaN."""
    r = _px_post(url, selections)
    if r.status_code == 400:  # ofta: tabellen har fått en obligatorisk variabel som anropet saknar
        completed = px_complete(url, selections)
        if completed != selections:
            r = _px_post(url, completed)
    if not r.ok:  # ta med serverns eget felmeddelande (SCB/KI förklarar ofta vad som saknas)
        raise requests.HTTPError(f"{r.status_code} {r.reason} – {r.text.strip()[:200]}", response=r)
    js = json.loads(r.content.decode("utf-8-sig"))
    cols = js["columns"]
    dims = [c["code"] for c in cols if c["type"] != "c"]
    contents = [c["code"] for c in cols if c["type"] == "c"]
    if names:
        dims = list(names)
    rows = [list(e["key"]) + list(e["values"]) for e in js["data"]]
    df = pd.DataFrame(rows, columns=dims + contents)
    for c in contents:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if len(contents) == 1:
        df = df.rename(columns={contents[0]: "value"})
    elif contents:
        df["value"] = df[contents[0]]  # första måttet, som values[0] i originalet
    return df


# ── Reservdata: den senast lyckade hämtningen sparas på disk och används om källan inte svarar.
SNAP_DIR = Path("data_cache")  # lägg data_cache/ i .gitignore


def _snap_file(kind, *key):
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return SNAP_DIR / f"{kind}_{h}.pkl"


def snapshot_save(path, df):
    try:
        if not path.exists() or time.time() - path.stat().st_mtime > 3600:  # högst en gång per timme
            SNAP_DIR.mkdir(exist_ok=True)
            df.to_pickle(path)
    except OSError:
        pass


def snapshot_load(path, label, error):
    """Läser sparad kopia (om någon finns) och noterar att sidan visar gammal data."""
    try:
        df = pd.read_pickle(path)
        saved = path.stat().st_mtime
    except Exception:
        return None
    st.session_state.setdefault("stale", {})[label] = (saved, str(error)[:150])
    return df


def px_fetch(url, selections, names=None):
    """Hämtar en PxWeb-tabell (cachad). Svarar källan inte används den senast sparade kopian."""
    path = _snap_file("px", url, selections, names)
    try:
        df = _px_download(url, selections, names)
    except requests.RequestException as e:
        old = snapshot_load(path, url.rstrip("/").split("/")[-1], e)
        if old is None:
            raise
        return old
    snapshot_save(path, df)
    st.session_state.setdefault("fetched", []).append(
        (url.rstrip("/").split("/")[-1], df.attrs.get("hamtad"), df.attrs.get("scb_uppdaterad")))
    return df


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def px_meta(url):
    """Variabler i en PxWeb-tabell: {variabelkod: [(värdekod, värdetext), ...]} (GET)."""
    tab = scb_table_id(url)
    if tab:
        return {v: d["values"] for v, d in v2_meta(tab)["vars"].items()}
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    js = json.loads(r.content.decode("utf-8-sig"))
    return {v["code"]: list(zip(v["values"], v.get("valueTexts", v["values"]))) for v in js["variables"]}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def px_required(url):
    """Variabler som MÅSTE anges i anropet (de som inte får elimineras)."""
    tab = scb_table_id(url)
    if tab:
        return [v for v, d in v2_meta(tab)["vars"].items() if not d["elimination"]]
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    js = json.loads(r.content.decode("utf-8-sig"))
    return [v["code"] for v in js["variables"] if not v.get("elimination", False)]


def px_complete(url, selections):
    """Lägger till obligatoriska variabler som saknas i anropet (med alla värden)."""
    try:
        required = px_required(url)
    except (requests.RequestException, KeyError, ValueError, TypeError):
        return selections
    have = {sel["code"] for sel in selections}
    return list(selections) + [px(code) for code in required if code not in have]


def px_filter(url, selections):
    """Tar bort efterfrågade värden som inte längre finns i tabellen och returnerar
    (selektioner, borttagna värden). PxWeb svarar annars 404 på hela anropet."""
    try:
        meta = px_meta(url)
    except (requests.RequestException, KeyError, ValueError, TypeError):
        return selections, []
    out, dropped = [], []
    for sel in selections:
        f = sel["selection"]
        if f["filter"] == "item" and sel["code"] in meta:
            valid = {v for v, _ in meta[sel["code"]]}
            keep = [v for v in f["values"] if v in valid]
            dropped += [v for v in f["values"] if v not in keep]
            sel = {**sel, "selection": {**f, "values": keep}}
        out.append(sel)
    return out, dropped


def px_find(url, var, wanted):
    """Hittar rätt värdekoder genom att matcha på värdetexten (regex) i stället för fasta koder.
    wanted = {etikett: regex}; returnerar ({kod: tabellens egen text}, alla (kod, text))."""
    values = px_meta(url)[var]
    found = {}
    for pattern in wanted.values():
        hit = next(((v, t) for v, t in values if re.search(pattern, t)), None)
        if hit:
            found[hit[0]] = hit[1]
    return found, values


@st.cache_data(ttl=24 * 3600, show_spinner="Hämtar data från Eurostat …")
def _eurostat_download(code, filters, geos=("SE", "EU27_2020", "DK", "NO", "FI")):
    """Eurostat-tabell → DataFrame med perioder som index och länder som kolumner."""
    df = eurostat.get_data_df(code, filter_pars=filters)
    geo_col = next(c for c in df.columns if str(c).startswith("geo"))
    df = df.rename(columns={geo_col: "geo"})
    df = df[df["geo"].isin(geos)].drop_duplicates(subset="geo")  # första raden per land, som i originalet
    periods = [c for c in df.columns if isinstance(c, str) and c[:4].isdigit()]
    long = df.melt(id_vars="geo", value_vars=periods, var_name="period", value_name="value")
    wide = long.pivot(index="period", columns="geo", values="value").sort_index()
    wide = wide.rename(columns={"EU27_2020": "EU"})
    order = [g for g in ("SE", "EU", "DK", "NO", "FI") if g in wide.columns]
    return wide[order].dropna(how="all")


def eurostat_wide(code, filters):
    """Eurostat-tabell (cachad) med reservdata om Eurostat inte svarar."""
    path = _snap_file("eu", code, filters)
    try:
        wide = _eurostat_download(code, filters)
    except Exception as e:  # eurostat-paketet kastar många olika fel
        old = snapshot_load(path, code, e)
        if old is None:
            raise
        return old
    snapshot_save(path, wide)
    return wide


# ── Reala/nominella bostadspriser (BIS). BIS publicerar serierna i sin datatjänst; FRED speglar dem.
BIS_API = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_SPP/1.0/Q.{areas}.{kind}.628"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
BIS_LAND = {"SE": "Sverige", "NO": "Norge", "DK": "Danmark", "FI": "Finland", "DE": "Tyskland",
            "NL": "Nederländerna", "GB": "Storbritannien", "FR": "Frankrike", "US": "USA"}
BIS_SOURCE = "National sources, BIS Residential Property Price database"
BIS_URL = "http://www.bis.org/statistics/pp.htm"
WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (statistik-app)"}


def _quarter_label(x):
    """'2026-Q2' behålls; datum som '2026-04-01' blir '2026-Q2'."""
    x = str(x).strip()
    if re.fullmatch(r"\d{4}-Q[1-4]", x):
        return x
    d = pd.to_datetime(x)
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def _bis_download(areas, kind):
    r = requests.get(BIS_API.format(areas="+".join(areas), kind=kind), params={"format": "csv", "startPeriod": "1990-Q1"},
                     headers=WEB_HEADERS, timeout=TIMEOUT)
    if not r.ok:
        raise requests.HTTPError(f"{r.status_code} {r.reason} – {r.text.strip()[:150]}", response=r)
    df = pd.read_csv(StringIO(r.text))
    up = {c.upper(): c for c in df.columns}
    area = up.get("REF_AREA") or next(c for c in df.columns if "area" in c.lower())
    tp = up.get("TIME_PERIOD") or next(c for c in df.columns if "period" in c.lower())
    val = up.get("OBS_VALUE") or next(c for c in df.columns if "value" in c.lower())
    df["_a"] = df[area].astype(str).str.split(":").str[0].str.strip()  # 'SE' eller 'SE: Sweden'
    df["_t"] = df[tp].map(_quarter_label)
    wide = df.pivot_table(index="_t", columns="_a", values=val, aggfunc="first").sort_index()
    wide.columns.name, wide.index.name = None, None
    return wide


def _fred_download(areas, kind):
    ids = [f"Q{a}{kind}628BIS" for a in areas]
    r = requests.get(FRED_CSV, params={"id": ",".join(ids), "cosd": "1990-01-01"}, headers=WEB_HEADERS, timeout=TIMEOUT)
    if not r.ok:
        raise requests.HTTPError(f"{r.status_code} {r.reason}", response=r)
    df = pd.read_csv(StringIO(r.text), na_values=".")
    date_col = df.columns[0]
    wide = df.set_index(date_col)[[i for i in ids if i in df.columns]]
    wide.columns = [areas[ids.index(i)] for i in wide.columns]
    wide.index = [_quarter_label(d) for d in wide.index]
    return wide.dropna(how="all").sort_index()


@st.cache_data(ttl=12 * 3600, show_spinner="Hämtar bostadspriser …")
def _real_prices_download(areas, kind="R"):
    """Index 2010 = 100 per land. BIS först, FRED som reserv. Returnerar DataFrame med .attrs['source']."""
    errors = []
    for name, fn in (("BIS", _bis_download), ("FRED", _fred_download)):
        try:
            w = fn(list(areas), kind)
            w = w[[a for a in areas if a in w.columns]].dropna(how="all")
            if w.empty:
                raise ValueError("inga av de efterfrågade länderna fanns i svaret")
            w.attrs["source"] = name
            return w
        except Exception as e:
            errors.append(f"{name}: {str(e)[:110]}")
    raise requests.HTTPError("; ".join(errors))


def real_prices(areas, kind="R"):
    """kind: 'R' = reala (KPI-deflaterade), 'N' = nominella. Reservdata om båda källorna ligger nere."""
    areas = tuple(areas)
    path = _snap_file("bis", areas, kind)
    try:
        w = _real_prices_download(areas, kind)
    except requests.RequestException as e:
        old = snapshot_load(path, f"BIS {kind}", e)
        if old is None:
            raise
        return old
    snapshot_save(path, w)
    return w


def rebase_year(wide, year):
    """Index där genomsnittet av årets kvartal = 100."""
    rows = [str(p).startswith(str(year)) for p in wide.index]
    if not any(rows):
        raise ValueError(f"basåret {year} finns inte i serien")
    return wide / wide[rows].mean() * 100


# ───────────────────────── Beräkningar ─────────────────────────
def rebase(wide, base_period):
    """Index där basperioden = 100."""
    return wide / wide.loc[base_period] * 100


def shares(wide):
    """Andel (%) av radsumman."""
    return wide.div(wide.sum(axis=1), axis=0) * 100


def yoy(wide, periods=12):
    """Årlig procentuell förändring (12 för månadsdata, 4 för kvartal)."""
    return wide.pct_change(periods=periods) * 100


# ───────────────────────── Presentation ─────────────────────────
def pretty(p):
    """'2021M05' → 'maj-2021', '2021K1' / '2021-Q1' → 'Q1-2021'."""
    p = str(p)
    m = re.fullmatch(r"(\d{4})M(\d{2})", p)
    if m:
        return f"{MONTHS[int(m[2]) - 1]}-{m[1]}"
    m = re.fullmatch(r"(\d{4})-?[KQ](\d)", p)
    if m:
        return f"Q{m[2]}-{m[1]}"
    return p


def period_to_date(p):
    """'2021M05' → 2021-05-01, '2021K3'/'2021-Q3' → 2021-07-01, '2021' → 2021-01-01. Annars None."""
    p = str(p)
    if m := re.fullmatch(r"(\d{4})M(\d{2})", p):
        return datetime(int(m[1]), int(m[2]), 1)
    if m := re.fullmatch(r"(\d{4})-?[KQ]([1-4])", p):
        return datetime(int(m[1]), 3 * (int(m[2]) - 1) + 1, 1)
    if m := re.fullmatch(r"(\d{4})", p):
        return datetime(int(m[1]), 1, 1)
    return None


def time_axis(periods, labels, max_ticks=8):
    """x-värden och axelinställningar. Tidsaxel med årtal exakt vid 1 januari (lika långt mellan
    alla årtal, ingen etikett för ett påbörjat år); faller tillbaka på kategoriaxel för andra index."""
    dates = [period_to_date(p) for p in periods]
    if all(d is not None for d in dates) and len(dates) > 1:
        first_jan = dates[0].year + (0 if dates[0].month == 1 else 1)
        n_years = dates[-1].year - first_jan + 1
        if n_years >= 1:
            step = max(1, math.ceil(n_years / max_ticks))
            return dates, dict(type="date", range=[dates[0], dates[-1]], tick0=f"{first_jan}-01-01",
                               dtick=f"M{12 * step}", tickformat="%Y")
    tickvals, ticktext = year_ticks(labels, periods, max_ticks)
    return labels, dict(tickvals=tickvals, ticktext=ticktext)


def is_year_start(p):
    """Första perioden på året: 2021M01, 2021K1, 2021-Q1 eller ett årtal."""
    return bool(re.fullmatch(r"\d{4}(M01|K1|-Q1)?", str(p)))


def year_ticks(labels, periods, max_ticks=8):
    """Ticks vid årsskiften, jämnt glesade (alla ligger lika långt från varandra).
    Faller tillbaka på första perioden per år om serien har färre än två årsskiften."""
    items = [(lab, str(p)[:4]) for lab, p in zip(labels, periods) if is_year_start(p)]
    if len(items) < 2:
        firsts = {}
        for lab, p in zip(labels, periods):
            firsts.setdefault(str(p)[:4], lab)
        items = [(lab, y) for y, lab in firsts.items()]
    items = items[:: max(1, math.ceil(len(items) / max_ticks))]
    return [lab for lab, _ in items], [y for _, y in items]


def sv(x, d=1):
    """Svensk talformatering: 1 234,5"""
    return f"{x:,.{d}f}".replace(",", "\u00a0").replace(".", ",")


def to_excel(df):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="xlsxwriter") as w:
        df.to_excel(w, index=False, sheet_name="Data")
    return out.getvalue()


def download_buttons(fig, df, key):
    c1, c2, _ = st.columns(3)
    c1.download_button("📈 Hämta figur",
                       fig.to_html(include_plotlyjs="cdn", config=PLOT_CONFIG).encode("utf-8"),
                       file_name="figur.html", mime="text/html", key=f"dl_fig_{key}")
    c2.download_button("📥 Hämta data", to_excel(df), file_name="data.xlsx",
                       mime=XLSX_MIME, key=f"dl_xls_{key}")


try:  # nyare Streamlit: width="content"; äldre: use_container_width=False
    _HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
except (TypeError, ValueError):
    _HAS_WIDTH = False


def plot(fig, key):
    """Visa figuren i sin egen bredd (fig.layout.width) i stället för att sträcka ut den."""
    if _HAS_WIDTH:
        st.plotly_chart(fig, config=PLOT_CONFIG, width="content", key=f"plot_{key}")
    else:
        st.plotly_chart(fig, config=PLOT_CONFIG, use_container_width=False, key=f"plot_{key}")


def show_fig(fig, df, key, note=None, badge=None):
    """Visa en figur och erbjud nedladdning av figur och data.
    badge: kort markering ovanför diagrammet (t.ex. att sista punkten är en uppskattning).
    Långa förklaringar kortas till första meningen; hela texten ligger i en hopfälld ruta."""
    if badge:
        st.markdown(f":orange[**{badge}**]")
    plot(fig, key)
    if note:
        first, sep, rest = note.partition(". ")
        if len(note) > 260 and sep:
            st.caption(f"ℹ️ {first}.")
            with st.expander("Så räknas det / mer om siffrorna"):
                st.write(note)
        else:
            st.caption(f"ℹ️ {note}")
    download_buttons(fig, df, key)


# Förklaringar som visas under diagrammen. Första träffen (regex mot "titel underrubrik") gäller,
# så specifika mönster står före allmänna. Texterna beskriver vad siffrorna är; se källan för exakta definitioner.
DEFINITIONS = [
    (r"rullande årstal", "Rullande årstal = summan av de fyra senaste kvartalen, beräknad på de ej uppräknade kvartalsvärdena (databasens värden)."),
    (r"(Påbörjade|Färdigställda) bostäder per kvartal", "Antal lägenheter i nybyggda hus per kvartal, ej uppräknat för bortfall. "
        "Ombyggnad ingår inte. Senaste kvartalet är kraftigt underskattat (SCB: 20–60 procent för påbörjade, ungefär 2 procent efter ett år; "
        "färdigställda i samma storleksordning). Uppräknade värden publiceras separat av SCB."),
    (r"per år och upplåtelseform", "Färdigställda lägenheter per år efter upplåtelseform (hyresrätt, bostadsrätt, äganderätt)."),
    (r"färdigställda bostäder per år", "Antal färdigställda lägenheter per år (SCB). Andelen beräknas på summan av flerbostadshus och småhus."),
    (r"Nettoförändring", "Nettoförändring av antalet lägenheter genom ombyggnad av flerbostadshus per kvartal (tillkommande minus försvinnande lägenheter)."),
    (r"lägenheter efter upplåtelseform", "Lägenhetsbeståndet efter upplåtelseform (SCB). Andelarna beräknas på summan av hyresrätt, bostadsrätt och äganderätt; lägenheter med uppgift saknas ingår inte."),
    (r"lägenheter efter hustyp", "Lägenhetsbeståndet efter hustyp (SCB). Andelarna beräknas på samtliga lägenheter, inklusive de där upplåtelseform saknas."),
    (r"Andel personer efter", "Antal personer per boendeform i procent av totalen för alla boendeformer (SCB, beräknat i appen)."),
    (r"Andel hushåll efter", "Andel hushåll per boendeform. Tabellen anger redan andelar; hustyp är summor av delposterna (SCB)."),
    (r"byggnadsmaterial", "Prisutveckling per byggnadsmaterial för flerbostadshus (SCB). Basperiod enligt underrubriken."),
    (r"Byggkostnadsindex för", "Byggkostnadsindex (BKI) för bostäder, SCB. Basperiod enligt underrubriken; årlig förändring beräknas mot samma månad året innan."),
    (r"Investeringar inom bygg", "Bruttoinvesteringar i fast kapital enligt nationalräkenskaperna (SCB), Mnkr, säsongsrensade. Prisbasen (fasta eller löpande priser) anges i underrubriken."),
    (r"Konfidensindikatorn", "Konfidensindikatorerna är standardiserade till medelvärde 100 och standardavvikelse 10 (KI). Branschredovisningen i KI:s databas ändrades i november 2026."),
    (r"Främsta hinder", "Andel av företagen som anger respektive faktor som främsta hinder (KI:s företagsbarometer, ej säsongsrensat)."),
    (r"Hushållets ekonomi", "Hushållens bedömning enligt KI:s hushållsbarometer, nettotal, säsongsrensat."),
    (r"säsongsrensat", "KI:s företagsbarometer för byggverksamhet, nettotal, säsongsrensat."),
    (r"Kvm beviljade bygglov", "Årlig procentuell förändring av golvytan i beviljade bygglov för bostäder, ej säsongsrensat (Eurostat)."),
    (r"nominella och reala", "Nominella och reala bostadspriser för Sverige från samma källa (BIS). Reala priser är deflaterade med KPI; "
        "skillnaden mellan linjerna visar alltså prisutvecklingen i allmänhet. Index, basår enligt underrubriken."),
    (r"Reala bostadspriser", "Bostadsprisindex deflaterat med respektive lands KPI (BIS). Täckningen varierar: enligt FRED:s beskrivning av BIS-serierna "
        "avser Sverige både nya och befintliga bostäder, medan USA och Nederländerna bara avser befintliga. Index, basår enligt underrubriken."),
    (r"Bostadsprisindex", "Eurostats bostadsprisindex, totalt. Basår enligt underrubriken."),
    (r"Byggkostnadsindex, nya bostadshus", "Eurostats byggkostnadsindex för nya bostadshus. Basår eller förändring enligt underrubriken."),
    (r"boendeutgifter över 40", "Andel av befolkningen i hushåll där boendeutgifterna överstiger 40 % av disponibel inkomst (Eurostat, årsdata)."),
    (r"Boendekostnadens andel", "Boendekostnadernas andel av hushållens disponibla inkomst (Eurostat, årsdata)."),
    (r"trångbodda", "Andel av befolkningen som bor i trångbodda hushåll enligt Eurostats definition (årsdata)."),
    (r"av BNP", "Bruttoinvesteringar i procent av BNP (Eurostat, årsdata)."),
    (r"produktionspris per lägenhetsarea", "Index där första gemensamma år = 100. KPI avser fastställda årsmedeltal (basår 1980) och uppdateras inte efter 2025."),
]


def definition_for(text):
    return next((d for pat, d in DEFINITIONS if re.search(pat, text, re.IGNORECASE)), None)


# ───────────────────────── Uppräkning av påbörjade/färdigställda ─────────────────────────
# SCB:s databas innehåller ej uppräknade siffror. I översiktstabellen räknar SCB upp INNEVARANDE ÅRS hittills
# rapporterade kvartal med den genomsnittliga eftersläpningen för motsvarande period de senaste åren. Faktorn
# ändras från publicering till publicering (och skiljer mellan påbörjade och färdigställda), så den läses i första
# hand från SCB:s sida. Misslyckas det används värdena nedan (uppdatera dem när SCB publicerar nytt).
SCB_OVERSIKT_URL = ("https://www.scb.se/hitta-statistik/statistik-efter-amne/boende-bebyggelse-och-mark/"
                    "byggande-och-ombyggnad/bygglov-nybyggnad-och-ombyggnad/pong/tabell-och-diagram/nybyggnad/"
                    "nybyggnad-av-bostader-oversiktstabell-preliminara-siffror/")
UPPRAKNING_MANUELL = dict(ar=2026, kvartal_fran=1, kvartal_till=3, paborjade=6.0, fardigstallda=16.0,
                          scb_paborjade=20200, scb_fardigstallda=20350,
                          kalla="manuellt inlagda värden från SCB:s översiktstabell (publicerad 2026-11-23)")


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def hamta_uppraekning():
    """Uppräkningsfaktorer (procent) och SCB:s egna uppräknade totaler, helst direkt från SCB:s sida."""
    info = dict(UPPRAKNING_MANUELL, automatisk=False)
    try:
        r = requests.get(SCB_OVERSIKT_URL, timeout=TIMEOUT)
        r.raise_for_status()
        text = BeautifulSoup(r.text, "html.parser").get_text("\n")
        pct = re.search(r"uppräknade med\s+(\d+(?:[.,]\d+)?)\s+procent för påbörjade lägenheter och\s+"
                        r"(\d+(?:[.,]\d+)?)\s+procent för färdigställda", text)
        kv = re.search(r"Kvartal\s*(\d)\s*[-–]\s*(\d)", text)
        yr = re.search(r"\b(20\d\d)\*", text)
        if not (pct and kv and yr):
            raise ValueError("SCB:s sida har ändrat format")
        toks = [t.strip().replace("\u00a0", " ") for t in text.split("\n") if t.strip()]
        tot = [int(re.sub(r"\D", "", toks[i + 1])) for i, t in enumerate(toks[:-1])
               if re.fullmatch(r"20\d\d\*", t) and re.fullmatch(r"[\d ]+", toks[i + 1])]
        info.update(ar=int(yr[1]), kvartal_fran=int(kv[1]), kvartal_till=int(kv[2]),
                    paborjade=float(pct[1].replace(",", ".")), fardigstallda=float(pct[2].replace(",", ".")),
                    scb_paborjade=tot[0] if len(tot) > 0 else None,
                    scb_fardigstallda=tot[1] if len(tot) > 1 else None,
                    kalla="SCB:s översiktstabell (lästes automatiskt)", automatisk=True)
    except (requests.RequestException, ValueError, TypeError) as e:
        info["fel"] = str(e)[:150]
    return info


def uppraekning_for(q_index):
    """Faktorn gäller bara om den avser samma år och sista kvartal som senaste data. Annars (None, orsak)."""
    info = hamta_uppraekning()
    last = max(q_index)
    year, qn = int(last[:4]), int(last[-1])
    if info["ar"] != year or info["kvartal_till"] != qn:
        return None, (f"ingen giltig uppräkning: SCB:s faktor gäller {info['ar']} kvartal {info['kvartal_fran']}–"
                      f"{info['kvartal_till']}, men senaste data är {pretty(last)}")
    return info, None


def rullande_uppraknad(q, typ):
    """q: kvartalsvärden (kolumner Flerbostadshus, Småhus). Returnerar (rullande ej uppräknat, rullande med
    uppräknad sista punkt eller None, info, orsak). Faktorn läggs på årets hittills rapporterade kvartal
    (som SCB gör) och används bara på sista punkten; tidigare punkter är ej uppräknade."""
    rolling = q.rolling(4).sum().dropna()
    rolling["Totalt"] = rolling[["Flerbostadshus", "Småhus"]].sum(axis=1)
    info, why = uppraekning_for(list(q.index))
    if info is None:
        return rolling, None, None, why
    year = max(q.index)[:4]
    ytd = q[[t.startswith(year) and int(t[-1]) <= info["kvartal_till"] for t in q.index]].sum()
    ytd["Totalt"] = ytd[["Flerbostadshus", "Småhus"]].sum()
    adj = rolling.copy()
    adj.iloc[-1] = rolling.iloc[-1] + ytd[adj.columns] * info[typ] / 100
    return rolling, adj, info, None


def uppraekning_text(rolling, adj, info, typ):
    """Förklaring som visas under diagram och kort när sista punkten är uppräknad."""
    p = info[typ]
    return (f"Rullande årstal = summan av de fyra senaste kvartalen. Sista punkten är uppräknad med {p:g} % "
            f"(SCB:s genomsnittliga eftersläpning för {info['ar']} kvartal {info['kvartal_fran']}–{info['kvartal_till']}) "
            f"och motsvarar {sv(rolling['Totalt'].iloc[-1], 0)} ej uppräknat mot {sv(adj['Totalt'].iloc[-1], 0)} uppräknat. "
            f"Uppräkningen avser årets rapporterade kvartal sammantaget; det senaste kvartalet ensamt är underskattat "
            f"betydligt mer (SCB: 20–60 % för påbörjade). Tidigare punkter är ej uppräknade (de är därför något underskattade, mindre ju äldre de är). Faktorn är en uppskattning "
            f"och kan avvika från utfallet. Källa för procenttalet: {info['kalla']}."
            + ("" if info.get("automatisk") else " OBS: värdet är inlagt manuellt i koden och kan vara inaktuellt."))


def ytd_metrics(wide, typ):
    """Nyckeltal för påbörjade/färdigställda: årets hittills rapporterade kvartal mot samma kvartal året innan.
    Eftersläpningen gäller årets alla rapporterade kvartal, inte bara det sista, och SCB:s faktor avser summan.
    Därför jämförs summan (uppräknad om valt och möjligt) i stället för ett enskilt kvartal."""
    last = wide.index[-1]
    year, qn = int(last[:4]), int(last[-1])

    def ytd(y):
        idx = [t for t in wide.index if t.startswith(str(y)) and int(t[-1]) <= qn]
        return wide.loc[idx].sum() if len(idx) == qn else None

    cur, prev = ytd(year), ytd(year - 1)
    if cur is None or prev is None:
        metrics(wide, decimals=0, preliminary_last=True)
        return
    info, why = uppraekning_for(list(wide.index))
    adjusted = info is not None and ui("uppraekning", UPP_UPP) == UPP_UPP
    if adjusted:
        cur = cur * (1 + info[typ] / 100)
    per = f"Q1–Q{qn}"
    st.subheader("Senaste utfall", divider=True)
    st.markdown(":orange[**Preliminärt – årets siffror är ännu ofullständiga**]")
    if adjusted:
        st.caption(f"Visar {per} {year} uppräknat med {info[typ]:g} % (SCB:s faktor, gäller summan av årets rapporterade "
                   f"kvartal) mot {per} {year - 1}. Eftersläpningen finns i alla årets rapporterade kvartal, mest i det "
                   "senaste, så enskilda kvartal jämförs inte. Uppräkningen är en uppskattning.")
    else:
        reason = why or "ej uppräknat valt i sidopanelen"
        st.caption(f"Visar {per} {year} mot {per} {year - 1}, ej uppräknat ({reason}). Årets siffror är underskattade "
                   f"på grund av eftersläpning, så förändringen blir lägre än den verkliga. Tolka med försiktighet.")
    cols = st.columns(2)
    for c, col in zip(cols, ["Flerbostadshus", "Småhus"]):
        c.metric(f"{col} ({per} {year}{', uppräknat' if adjusted else ''})", sv(cur[col], 0),
                 f"{sv((cur[col] / prev[col] - 1) * 100)} %")
        c.caption(f"{per} {year - 1}: {sv(prev[col], 0)} · senaste kvartalet {pretty(last)} ensamt: "
                  f"{sv(wide[col].iloc[-1], 0)} (ofullständigt)")


def ui(name, default):
    """Värde från reglagen i sidopanelen (utseende)."""
    return st.session_state.get(name, default)


def apply_period(wide, window=None):
    """Begränsar diagrammets period enligt valet i sidopanelen. 'Standard' = sidans eget fönster
    (window = antal senaste perioder, eller allt om None)."""
    choice = ui("chart_period", "Standard")
    years = PERIODS.get(choice)
    if choice == "Standard":
        return wide.tail(window) if window else wide
    if not years:  # "Allt"
        return wide
    dates = [period_to_date(p) for p in wide.index]
    if not dates or any(d is None for d in dates):
        return wide
    last = max(dates)
    cutoff = datetime(last.year - years, last.month, 1)
    return wide[[d >= cutoff for d in dates]]


def export_workbook():
    """Alla diagram som visats på sidan: ett blad per diagram + ett blad med källor och förklaringar."""
    names, used = [], set()
    for e in EXPORT:
        base = re.sub(r"[\[\]:*?/\\]", "", f"{e['title']} {e['subtitle'] or ''}").strip()[:25] or "Data"
        name, n = base, 2
        while name.lower() in used:
            name, n = f"{base[:22]}_{n}", n + 1
        used.add(name.lower())
        names.append(name)
    info = pd.DataFrame(
        [(n, e["title"], e["subtitle"] or "", e["source"], e["url"], e["note"] or "") for n, e in zip(names, EXPORT)],
        columns=["Blad", "Rubrik", "Underrubrik", "Källa", "Länk till källan", "Förklaring"])
    info["Hämtad"] = f"{datetime.now():%Y-%m-%d %H:%M}"
    out = BytesIO()
    with pd.ExcelWriter(out, engine="xlsxwriter") as w:
        info.to_excel(w, index=False, sheet_name="Källor och förklaringar")
        w.sheets["Källor och förklaringar"].set_column(0, 6, 30)
        for n, e in zip(names, EXPORT):
            e["df"].to_excel(w, index=False, sheet_name=n)
    return out.getvalue()


def line_chart(wide, title, source, source_url, subtitle=None, colors=None, width=None,
               y_title=None, y_range=None, y_suffix=None, dashed=("Total", "Totalt"), key=None, note=None, window=None,
               estimate_last=None):
    """EN funktion för alla linjediagram. `wide`: index = period, kolumner = serier."""
    width = width or ui("chart_width", CHART_WIDTH)
    fs = ui("chart_font", CHART_FONT)
    wide = wide.dropna(how="all")
    full = wide
    wide = apply_period(wide, window)
    if isinstance(y_range, str):  # "index" / "auto": räknas på det som visas
        y_range = auto_range(wide, index=(y_range == "index"))
    periods = list(wide.index)
    labels = [pretty(p) for p in periods]
    colors = colors or PALETTE
    subtitle = f"Senaste utfall: {labels[-1]}" if subtitle is None else subtitle
    key = key or hashlib.md5(f"{title}|{subtitle}|{list(wide.columns)}".encode()).hexdigest()[:10]

    xs, xticks = time_axis(periods, labels)
    fig = go.Figure()
    for i, col in enumerate(wide.columns):
        color = colors[i % len(colors)]
        line = dict(color=color, width=2.6, dash="dash" if col in dashed else "solid")
        hover = f"Tidpunkt: %{{customdata}}<br>{col}: %{{y:,.1f}}<extra></extra>"
        if estimate_last and len(xs) >= 2:
            # Sista punkten är en uppskattning: sista sträckan streckad och en ofylld markör
            fig.add_trace(go.Scatter(x=xs[:-1], y=wide[col].iloc[:-1], name=str(col), mode="lines",
                                     customdata=labels[:-1], line=line, hovertemplate=hover))
            fig.add_trace(go.Scatter(x=xs[-2:], y=wide[col].iloc[-2:], mode="lines", showlegend=False,
                                     hoverinfo="skip", line=dict(color=color, width=2.6, dash="dot")))
            fig.add_trace(go.Scatter(x=[xs[-1]], y=[wide[col].iloc[-1]], mode="markers", showlegend=False,
                                     customdata=[f"{labels[-1]} ({estimate_last})"], hovertemplate=hover,
                                     marker=dict(color="white", size=9, line=dict(color=color, width=2))))
        else:
            fig.add_trace(go.Scatter(x=xs, y=wide[col], name=str(col), mode="lines", customdata=labels,
                                     line=line, hovertemplate=hover))

    # Legend. Plotly lägger posterna i liggande legend ofta på en rad var, så höjden räknas med
    # värsta fallet (en rad per serie). Därför hamnar legender med många serier automatiskt till höger,
    # där listan inte tar någon höjd. Källraden är förankrad vid figurens nederkant.
    n_series = len(wide.columns)
    mode = ui("chart_legend", LEGEND_AUTO)
    below = mode == LEGEND_BELOW or (mode == LEGEND_AUTO and n_series <= LEGEND_MAX_BELOW)
    rows = n_series if below else 0
    row_h = fs * 1.9 + 4
    top, plot_h, left = 110, ui("chart_height", CHART_PLOT_H), 70  # left = ritytans vänstermarginal i px
    bottom = int(60 + row_h * rows + 40)
    longest = max(len(str(c)) for c in wide.columns)
    right = 40 if below else int(min(420, 60 + 0.6 * fs * longest))  # plats för legenden till höger
    width = width + (right - 40)           # ritytan behåller samma bredd oavsett legendens läge
    legend_y = 45 / plot_h
    source_y = (bottom - 10) / plot_h      # källraden ligger alltid 10 px från figurens nederkant
    legend = (dict(orientation="h", x=0, y=-legend_y, xanchor="left", yanchor="top", font=dict(size=fs))
              if below else dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top",
                                 font=dict(size=fs)))
    axis = dict(showline=True, linewidth=1, linecolor="black", mirror=True)
    fig.update_layout(
        width=width, height=top + plot_h + bottom, font=dict(size=fs),
        plot_bgcolor="white", margin=dict(t=top, b=bottom, r=right, l=left),
        xaxis=dict(**axis, **xticks, tickangle=0,
                   ticks="outside", ticklen=5, tickcolor="#646464"),
        yaxis=dict(**axis, gridcolor="lightgray", title=y_title, range=y_range,
                   ticksuffix=y_suffix),
        legend=legend,
        annotations=[
            # Rubrik + underrubrik som textruta: samma mekanism som källraden (x=0 = ritytans vänsterkant),
            # förskjuten i pixlar med xshift så att läget går att ställa in exakt.
            dict(xref="paper", yref="paper", x=0, xshift=ui("chart_title_x", CHART_TITLE_X) - left,
                 y=1 + ui("chart_title_gap", CHART_TITLE_GAP) / plot_h, xanchor="left", yanchor="bottom", align="left", showarrow=False,
                 font=dict(size=18),
                 text=f'<b>{title}</b><br><span style="font-size:14px;color:#444">{subtitle}</span>'),
            dict(xref="paper", yref="paper", x=0, y=-source_y, xanchor="left",
                 yanchor="bottom", showarrow=False, font=dict(size=12),
                 text=f'Källa: <a href="{source_url}">{source}</a>')])
    note = note or definition_for(f"{title} {subtitle}")
    export_df = wide.rename_axis("Period").reset_index()
    if estimate_last:
        export_df["Uppräknad punkt"] = [""] * (len(export_df) - 1) + [estimate_last]
    EXPORT.append(dict(title=title, subtitle=subtitle, source=source, url=source_url, note=note, df=export_df))
    show_fig(fig, export_df, key, note=note,
             badge=f"Uppskattning: {estimate_last}" if estimate_last else None)
    return fig


def auto_range(wide, index=False):
    """Y-axelns intervall som i originalet: index → [min-3, max+5 %], annars från 0 (eller lägre)."""
    vals = wide.stack()
    lo, hi = vals.min(), vals.max()
    margin = (hi - lo) * 0.05
    return [lo - 3, hi + margin] if index else [min(0, lo), hi + margin]


def metrics(wide, cols=None, pct=True, decimals=1, preliminary_last=False):
    """Senaste värde och förändring mot föregående period.
    preliminary_last=True (kvartalsdata med eftersläpning, t.ex. påbörjade): sista kvartalet är ofullständigt och
    jämförs inte. Nyckeltalet visar i stället senaste kompletta kvartalet mot samma kvartal året innan."""
    cols = cols or list(wide.columns)
    st.subheader("Senaste utfall", divider=True)
    if preliminary_last:
        st.markdown(":orange[**Preliminärt senaste kvartal**]")
        st.caption(f"Senaste kvartalet ({pretty(wide.index[-1])}) är ofullständigt på grund av eftersläpning i "
                   f"rapporteringen och jämförs därför inte. Förändringen gäller {pretty(wide.index[-2])} mot samma "
                   f"kvartal året innan ({pretty(wide.index[-6]) if len(wide) >= 6 else 'saknas'}). "
                   "Värdena är ej uppräknade, och även det kvartalet kan vara något underskattat.")
    for ui, col in zip(st.columns(max(len(cols), 1)), cols):
        s = wide[col].dropna()
        if preliminary_last:
            if len(s) < 6:
                continue
            last, prev = s.iloc[-2], s.iloc[-6]
            ui.metric(f"{col} ({pretty(s.index[-2])})", sv(last, decimals), f"{sv((last / prev - 1) * 100)} %")
            ui.caption(f"Preliminärt {pretty(s.index[-1])}: {sv(s.iloc[-1], decimals)} (ofullständigt)")
            continue
        if len(s) < 2:
            continue
        last, prev = s.iloc[-1], s.iloc[-2]
        delta = f"{sv((last / prev - 1) * 100)} %" if pct else sv(last - prev)
        ui.metric(col, sv(last, decimals), delta)


# ───────────────────────── Sida: Datum ─────────────────────────
PUBLICATIONS = {
    "Bygglov, nybyggnad och ombyggnad": "https://www.scb.se/hitta-statistik/statistik-efter-amne/boende-bebyggelse-och-mark/byggande-och-ombyggnad/bygglov-nybyggnad-och-ombyggnad/",
    "Finansmarknadsstatistik": "https://www.scb.se/hitta-statistik/statistik-efter-amne/finansmarknad/finansmarknadsstatistik/finansmarknadsstatistik/",
    "Byggkostnadsindex": "https://www.scb.se/hitta-statistik/statistik-efter-amne/priser-och-ekonomiska-tendenser/priser/byggkostnadsindex-bki/",
    "Konkurser": "https://www.scb.se/hitta-statistik/statistik-efter-amne/naringsverksamhet-och-utrikeshandel/foretagens-demografi/konkurser-och-offentliga-ackord/",
    "Nationalräkenskaper (bl.a. bostadsinvesteringar)": "https://www.scb.se/hitta-statistik/statistik-efter-amne/nationalrakenskaper/nationalrakenskaper/nationalrakenskaper-kvartals-och-arsberakningar/",
    # "Prisindex i producent- och importled": "https://www.scb.se/.../prisindex-i-producent-och-importled-ppi/",
}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def next_publication(url):
    """Nästa publiceringsdatum, eller None om sidan ändrats/inte kan hämtas."""
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        el = BeautifulSoup(r.text, "html.parser").select_one(
            "div.topIntro a.link-icon-calendar span")
        m = re.search(r"\d{4}-\d{2}-\d{2}", el.get_text()) if el else None
        return datetime.strptime(m.group(), "%Y-%m-%d").date() if m else None
    except (requests.RequestException, ValueError):
        return None


def ics_href(name, d):
    day = d.strftime("%Y%m%d")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//SCB Stats//SV", "BEGIN:VEVENT",
             f"UID:{uuid.uuid5(uuid.NAMESPACE_URL, name + day)}@scb-stats",
             f"DTSTAMP:{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
             f"SUMMARY:{name}", f"DTSTART:{day}T080000", f"DTEND:{day}T090000",
             f"DESCRIPTION:SCB publicerar ny statistik: {name}",
             "END:VEVENT", "END:VCALENDAR"]
    b64 = base64.b64encode(("\r\n".join(lines) + "\r\n").encode("utf-8")).decode()
    return f"data:text/calendar;base64,{b64}"


def page_dates():
    found = {n: next_publication(u) for n, u in PUBLICATIONS.items()}
    rows = ""
    for name, d in sorted(found.items(), key=lambda kv: (kv[1] is None, kv[1])):
        fname = re.sub(r"\W+", "_", name) + ".ics"
        cell = (f'<a href="{ics_href(name, d)}" download="{fname}">{d:%Y-%m-%d}</a>'
                if d else "Kunde inte hämtas")
        rows += f"<tr><td>{html.escape(name)}</td><td>{cell}</td></tr>"
    table = f"""
    <style>
      table {{ border-collapse: collapse; width: 100%; max-width: 900px; font: 15px sans-serif; }}
      th {{ background: #f0f2f6; text-align: left; }}
      th, td {{ padding: 9px 14px; border: 1px solid #ddd; }}
      tr:nth-child(even) {{ background: #f9f9f9; }}
      a {{ color: #0068c9; text-decoration: none; }}
    </style>
    <table><thead><tr><th>Kategori</th><th>Nästa publicering</th></tr></thead>
    <tbody>{rows}</tbody></table>"""
    st.subheader("Statistikuppdateringar sorterat efter datum 📆")
    components.html(table, height=60 + len(found) * 45)
    if any(d is None for d in found.values()):
        st.warning("Minst ett datum kunde inte läsas – SCB kan ha ändrat sidan.")


# ───────────────────────── Sida: Bostadsbestånd ─────────────────────────
HUS_COLOR = {"SMÅHUS": "rgb(8,48,107)", "FLERBOST": "rgb(204,0,0)",
             "ÖVRHUS": "rgb(0,128,0)", "SPEC": "rgb(255,165,0)"}
HUS_NAME = {"SMÅHUS": "Småhus", "FLERBOST": "Flerbostadshus", "ÖVRHUS": "Övriga hus", "SPEC": "Specialbostäder"}
UPPL_NAME = {"1": "hyresrätt", "2": "bostadsrätt", "3": "äganderätt", "ÖVRIGT": "uppgift saknas"}
UPPL_SHADE = {"1": 1.0, "2": 0.75, "3": 0.5, "ÖVRIGT": 0.3}  # samma färg per hustyp, nyans per upplåtelseform


def bestand_detalj(raw, src):
    """Staplade diagram (antal och andel) och cirkeldiagram för senaste år: hustyp × upplåtelseform."""
    w = raw.pivot_table(index="Tid", columns=["Hustyp", "Upplatelseform"], values="value", aggfunc="sum")
    cols = [(h, t) for h in HUS_COLOR for t in UPPL_NAME if (h, t) in w.columns]
    w = w[cols]
    label = lambda h, t: f"{HUS_NAME[h]}, {UPPL_NAME[t]}"
    for pct in (False, True):
        data = w.div(w.sum(axis=1), axis=0) * 100 if pct else w
        fig = go.Figure()
        for h, t in cols:
            fig.add_trace(go.Bar(x=list(data.index), y=data[(h, t)], name=label(h, t),
                                 marker_color=HUS_COLOR[h], opacity=UPPL_SHADE[t]))
        fig.update_layout(
            barmode="stack", template="plotly_white", width=800, height=500,
            title="Andel lägenheter efter hustyp och upplåtelseform" if pct
                  else "Antal lägenheter efter hustyp och upplåtelseform",
            xaxis_title="År", yaxis_title="Andel (%)" if pct else "Antal lägenheter",
            legend_title="Hustyp och upplåtelseform",
            annotations=[dict(xref="paper", yref="paper", x=0, y=-0.2, showarrow=False, xanchor="left",
                              text=f'Källa: <a href="{src}">SCB</a>' + (" och egna beräkningar" if pct else ""))])
        flat = data.copy()
        flat.columns = [label(h, t) for h, t in cols]
        show_fig(fig, flat.rename_axis("År").reset_index(), f"bestand_stack_{pct}")

    last = w.index[-1]
    pie = go.Figure(go.Pie(labels=[label(h, t) for h, t in cols], values=[w.loc[last, c] for c in cols],
                           marker=dict(colors=[HUS_COLOR[h] for h, _ in cols], line=dict(color="white", width=2)),
                           hole=0.3))
    pie.update_layout(title=f"Andel lägenheter efter hustyp och upplåtelseform, år {last}",
                      template="plotly_white", width=800, height=500)
    plot(pie, "bestand_pie")


def page_bestand():
    url = SCB_API + "BO/BO0104/BO0104D/BO0104T04"
    src = SCB_DB + "BO__BO0104__BO0104D/BO0104T04/"
    raw = px_fetch(url, [px("Region", ["00"], "vs:RegionRiket99"),
                         px("Hustyp", ["SMÅHUS", "FLERBOST", "ÖVRHUS", "SPEC"]),
                         px("Upplatelseform", ["1", "2", "3", "ÖVRIGT"])],
                   names=("Region", "Hustyp", "Upplatelseform", "Tid"))

    uppl = {"1": "Hyresrätt", "2": "Bostadsrätt", "3": "Äganderätt"}
    hus = {"FLERBOST": "Flerbostadshus", "SMÅHUS": "Småhus",
           "ÖVRHUS": "Övriga hus", "SPEC": "Specialbostäder"}

    # pivot_table ersätter sum_yearly_values och alla values_* -listor
    by_uppl = (raw[raw["Upplatelseform"].isin(uppl)]
               .pivot_table(index="Tid", columns="Upplatelseform", values="value", aggfunc="sum")
               .rename(columns=uppl)[list(uppl.values())])
    by_hus = (raw.pivot_table(index="Tid", columns="Hustyp", values="value", aggfunc="sum")
              .rename(columns=hus)[list(hus.values())])

    line_chart(by_uppl, "Antal lägenheter efter upplåtelseform och år",
               "SCB och egna beräkningar", src, subtitle="")
    line_chart(shares(by_uppl), "Andel lägenheter efter upplåtelseform och år",
               "SCB och egna beräkningar", src, subtitle="", y_title="Procent")
    line_chart(by_hus, "Antal lägenheter efter hustyp och år",
               "SCB och egna beräkningar", src, subtitle="")
    # OBS: andelarna för hustyp inkluderar 'ÖVRIGT' i nämnaren, som i originalet.
    line_chart(shares(by_hus), "Andel lägenheter efter hustyp och år",
               "SCB och egna beräkningar", src, subtitle="", y_title="Procent")
    bestand_detalj(raw, src)


# ───────────────────────── Sida: Hushållens boende ─────────────────────────
BOENDE = {"SMAG": "Småhus, äganderätt", "SMBO": "Småhus, bostadsrätt", "SMHY0": "Småhus, hyresrätt",
          "FBBO": "Flerbostadshus, bostadsrätt", "FBHY0": "Flerbostadshus, hyresrätt",
          "SPBO": "Specialbostad", "OB": "Övrigt boende"}
BOENDE_COLORS = ["rgb(8,48,107)", "rgb(204,0,0)", "rgb(0,128,0)", "rgb(255,165,0)",
                 "rgb(0,0,255)", "rgb(204,170,0)", "rgb(128,0,128)", "rgb(255,105,180)"]  # gult mörkare än originalet (läsbarhet)
HUSTYP_COLORS = ["rgb(8,48,107)", "rgb(204,0,0)", "rgb(0,128,0)", "rgb(255,165,0)", "rgb(255,105,180)"]


def boende_charts(wide, missing, what, src):
    """wide: Tid × boendeform (andelar i %). Ett diagram per boendeform och ett per hustyp."""
    detail = wide[[*BOENDE, missing]].rename(columns={**BOENDE, missing: "Uppgift saknas"})
    groups = {"Småhus": ["SMAG", "SMBO", "SMHY0"], "Flerbostadshus": ["FBBO", "FBHY0"],
              "Specialbostad": ["SPBO"], "Övrigt boende": ["OB"], "Uppgift saknas": [missing]}
    # min_count: summan blir NaN om någon del saknas (originalet hoppade tyst över '..')
    by_type = pd.DataFrame({k: wide[v].sum(axis=1, min_count=len(v)) for k, v in groups.items()})
    for df, title, colors in ((detail, f"Andel {what} efter boendeform, riket", BOENDE_COLORS),
                              (by_type, f"Andel {what} efter hustyp, riket", HUSTYP_COLORS)):
        line_chart(df, title, "SCB och egna beräkningar", src, subtitle="", colors=colors, y_title="Procent", y_range="auto")


def page_boende():
    what = st.radio("Visa andel:", ["personer", "hushåll"], horizontal=True)
    if what == "personer":
        raw = px_fetch(SCB_API + "HE/HE0111/HE0111A/HushallT31",
                       [px("Region", ["00"], "vs:RegionRiket99"),
                        px("Boendeform", [*BOENDE, "ÖVRIGT", "TOT"]),
                        px("Alder", ["total"]), px("Kon", ["4"])],
                       names=("Region", "Boende", "Alder", "Kon", "Tid"))
        counts = raw.pivot(index="Tid", columns="Boende", values="value")
        # Antal personer → andel av totalen (TOT). NaN i stället för 0 när totalen saknas.
        wide = counts.drop(columns="TOT").div(counts["TOT"].where(counts["TOT"] != 0), axis=0) * 100
        boende_charts(wide, "ÖVRIGT", "personer", SCB_DB + "HE__HE0111__HE0111A/HushallT31/")
    else:
        raw = px_fetch(SCB_API + "HE/HE0111/HE0111A/HushallT22",
                       [px("Region", ["00"], "vs:RegionRiket99"), px("Hushallstyp", ["SAMTLH"]),
                        px("Boendeform", [*BOENDE, "OVR", "TOT"]), px("ContentsCode", ["HE0111EE"])],
                       names=("Region", "Hushallstyp", "Boende", "Tid"))
        # Tabellen anger redan andelar (%); används direkt, som i originalet.
        wide = raw.pivot(index="Tid", columns="Boende", values="value").drop(columns="TOT")
        boende_charts(wide, "OVR", "hushåll", SCB_DB + "HE__HE0111__HE0111A/HushallT22/")


# ───────────────────────── Sida: BKI ─────────────────────────
def page_bki():
    st.info("SCB: byggkostnadsindexets tabeller (basår 2015 resp. 1968) uppdateras inte efter 2027. Från januari 2028 "
            "publiceras BKI kvartalsvis med basår 2025 = 100, och då bara inklusive löneglidning. "
            "Serierna i den här appen behöver därför ersättas när de nya tabellerna finns.", icon="ℹ️")
    url = SCB_API + "PR/PR0502/PR0502A/FPIBOM2015"
    src = SCB_DB + "PR__PR0502__PR0502A/FPIBOM2015/"
    base = "2021M01"
    raw = px_fetch(url, [px("Kostnadsslag", ["TOTAL", "MATERIAL", "BYGGKOST", "TRANS"])],
                   names=("Typ", "Kostnad", "Tid"))

    types = {"FLERBO": "Flerbostadshus", "GRUPPSMÅ": "Gruppbyggda småhus"}
    total = (raw[raw["Kostnad"] == "TOTAL"].pivot(index="Tid", columns="Typ", values="value")
             [list(types)].rename(columns=types))

    # Originalet kapade 72 rader; här börjar visningen vid basperioden (kontrollera att det stämmer).
    idx = rebase(total, base).loc[base:]
    line_chart(idx, "Byggkostnadsindex för bostäder exkl. löneglidning och moms",
               "SCB och egna beräkningar", src, subtitle="Index, januari 2021 = 100", y_range=[97, idx.max().max() * 1.03])
    metrics(idx)
    line_chart(yoy(total).loc[base:], "Byggkostnadsindex för bostäder exkl. löneglidning och moms",
               "SCB och egna beräkningar", src, subtitle="Årlig procentuell förändring")

    # Ett val i stället för två nästan identiska kodblock. (Originalet hämtade
    # 'Transport' från FLERBO även i småhusdiagrammet – det felet försvinner här.)
    choice = st.selectbox("Delkomponenter för:", list(types.values()))
    code = next(k for k, v in types.items() if v == choice)
    parts = {"TOTAL": "Total", "MATERIAL": "Material", "BYGGKOST": "Byggherrekostnad", "TRANS": "Transport"}
    comp = (raw[raw["Typ"] == code].pivot(index="Tid", columns="Kostnad", values="value")
            [list(parts)].rename(columns=parts))
    line_chart(rebase(comp, base).loc[base:], f"Byggkostnadsindex för {choice.lower()}",
               "SCB och egna beräkningar", src, subtitle="Index, januari 2021 = 100")
    line_chart(yoy(comp).loc[base:], f"Byggkostnadsindex för {choice.lower()}",
               "SCB och egna beräkningar", src, subtitle="Årlig procentuell förändring")

    # ── Flerbostadshus efter byggnadsmaterial (BKIMAM, index 1968 = 100)
    st.subheader("Flerbostadshus efter byggnadsmaterial", divider=True)
    mat_names = {"TRA": "Trävaror", "BET": "Betong", "SNICK": "Snickerier", "JOS": "Järn- och stålvaror",
                 "DARM": "Armeringsstål", "VIT": "Vita varor", "GOLV": "Golvmaterial",
                 "MAL": "Material för målning", "OVR": "Övrigt byggmaterial",
                 "BTOT": "Byggmästerivaror total", "VS": "VVS-material", "EL": "El-material"}
    m = px_fetch(SCB_API + "PR/PR0502/PR0502A/BKIMAM", [], names=("Material", "Tid"))
    mat = m.pivot(index="Tid", columns="Material", values="value").rename(columns=mat_names)
    msrc = SCB_DB + "PR__PR0502__PR0502A/BKIMAM/"
    # Originalet visade från rad 72 (iloc[72:]); behållet här – kontrollera att det är avsett.
    shown = mat.iloc[72:]
    line_chart(shown, "Byggkostnadsindex för flerbostadshus efter byggnadsmaterial", "SCB", msrc,
               subtitle="Index, 1968 = 100", y_range=[97, auto_range(shown)[1]])
    line_chart(yoy(mat).iloc[72:], "Byggkostnadsindex för flerbostadshus efter byggnadsmaterial",
               "SCB och egna beräkningar", msrc, subtitle="Årlig procentuell förändring")


# ───────────────────────── Sida: Ny- och ombyggnad ─────────────────────────
UPPL = {"1": "Hyresrätt", "2": "Bostadsrätt", "3": "Äganderätt"}


def bygge_fardiga_ar():
    """Färdigställda bostäder per år, andelar och upplåtelseform."""
    reg = px("Region", ["00"], "vs:RegionRiket99")
    hus = px("Hustyp", ["FLERBO", "SMÅHUS"])
    src = SCB_DB + "BO__BO0101__BO0101A/LghReHustypAr/"
    raw = px_fetch(SCB_API + "BO/BO0101/BO0101A/LghReHustypAr", [reg, hus, px("ContentsCode", ["BO0101A5"])],
                   names=("Region", "Hustyp", "Tid"))
    w = (raw.pivot(index="Tid", columns="Hustyp", values="value")
         .rename(columns={"FLERBO": "Flerbostadshus", "SMÅHUS": "Småhus"}).tail(61))
    st.subheader("Per år", divider=True)
    line_chart(w, "Färdigställda bostäder per år", "SCB", src)
    line_chart(shares(w), "Andel färdigställda bostäder per år och hustyp", "SCB och egna beräkningar",
               src, y_title="Procent")

    src2 = SCB_DB + "BO__BO0101__BO0101A/LghReHtypUfAr/"
    raw = px_fetch(SCB_API + "BO/BO0101/BO0101A/LghReHtypUfAr",
                   [reg, hus, px("Upplatelseform", list(UPPL))], names=("Region", "Hustyp", "Uppl", "Tid"))
    for code, name in (("FLERBO", "flerbostadshus"), ("SMÅHUS", "småhus")):
        u = (raw[raw["Hustyp"] == code].pivot(index="Tid", columns="Uppl", values="value")
             [list(UPPL)].rename(columns=UPPL).tail(61))
        line_chart(u, f"Färdigställda {name} per år och upplåtelseform", "SCB", src2,
                   colors=PALETTE[:3])


def bygge_ombyggnad():
    """Nettoförändring av lägenheter genom ombyggnad av flerbostadshus."""
    src = SCB_DB + "BO__BO0101__BO0101B/LagenhetOmbNKv/"
    for code, what in (("000001O2", "påbörjad"), ("000001O1", "färdigställd")):
        raw = px_fetch(SCB_API + "BO/BO0101/BO0101B/LagenhetOmbNKv",
                       [px("Region", ["00"], "vs:RegionRiket99"), px("ContentsCode", [code])],
                       names=("Region", "Tid"))
        w = raw.set_index("Tid")[["value"]].rename(columns={"value": "Ombyggnad"}).sort_index()
        line_chart(w, f"Nettoförändring: {what} ombyggnad av flerbostadshus", "SCB", src)


def page_bygge():
    kinds = {"Påbörjade": "BO0101A4", "Färdigställda": "BO0101A3"}
    kind = st.selectbox("Välj ett alternativ:", ["Påbörjade", "Färdigställda", "Ombyggnad"])
    if kind == "Ombyggnad":
        bygge_ombyggnad()
        return
    url = SCB_API + "BO/BO0101/BO0101C/LagenhetNyKv16"
    src = SCB_DB + "BO__BO0101__BO0101C/LagenhetNyKv16/"
    raw = px_fetch(url, [px("Region", ["00"], "vs:RegionRiket99"),
                         px("Hustyp", ["FLERBO", "SMÅHUS"]),
                         px("ContentsCode", [kinds[kind]])],
                   names=("Region", "Hustyp", "Tid"))
    wide = (raw.pivot(index="Tid", columns="Hustyp", values="value")
            .rename(columns={"FLERBO": "Flerbostadshus", "SMÅHUS": "Småhus"}))

    line_chart(wide, f"{kind} bostäder per kvartal (ej uppräknat)", "SCB", src)
    typ = "paborjade" if kind == "Påbörjade" else "fardigstallda"
    ytd_metrics(wide, typ)
    rolling, adj, info, why = rullande_uppraknad(wide, typ)
    title_r = f"{kind} bostäder (rullande årstal)"
    if adj is not None and ui("uppraekning", UPP_UPP) == UPP_UPP:
        line_chart(adj, title_r, "SCB och egna beräkningar", src, estimate_last=f"uppräknat med {info[typ]:g} %",
                   subtitle=f"Sista punkten uppräknad med {info[typ]:g} % · senaste utfall: {pretty(adj.index[-1])}",
                   note=uppraekning_text(rolling, adj, info, typ))
        if not info.get("automatisk"):
            st.warning("Uppräkningsfaktorn kunde inte läsas från SCB:s sida just nu. Appen använder i stället värden som "
                       f"lagts in manuellt i koden ({info['kalla']}). Kontrollera mot SCB:s översiktstabell att de fortfarande "
                       "gäller innan siffran används.")
    else:
        reason = why or "ej uppräknat valt i sidopanelen"
        line_chart(rolling, title_r, "SCB och egna beräkningar", src, subtitle=f"Ej uppräknat · senaste utfall: {pretty(rolling.index[-1])}",
                   note=f"Rullande årstal = summan av de fyra senaste kvartalen, ej uppräknat ({reason}). "
                        "Det senaste kvartalet är kraftigt underskattat enligt SCB.")

    if kind == "Färdigställda":
        bygge_fardiga_ar()
    else:
        st.subheader("Uppräknade värden", divider=True)
        base = "https://www.scb.se/hitta-statistik/statistik-efter-amne/boende-bebyggelse-och-mark/byggande-och-ombyggnad/bygglov-nybyggnad-och-ombyggnad/pong/tabell-och-diagram/nybyggnad/"
        st.markdown(f"- [Påbörjade nybyggda bostadslägenheter]({base}paborjade-nybyggda-bostadslagenheter/)\n"
                    f"- [Nybyggnad av bostäder, översiktstabell (preliminära siffror)]"
                    f"({base}nybyggnad-av-bostader-oversiktstabell-preliminara-siffror/)")


# ───────────────────────── Sida: Eurostat ─────────────────────────
# En rad per diagram i stället för ett kodblock per diagram. `start` ersätter
# de tidigare positionsindexen [28:], [20:], [44:], som flyttar sig när nya
# kvartal publiceras. Kontrollera att startperioderna motsvarar de gamla.
EB = "https://ec.europa.eu/eurostat/databrowser/view/"
G1, G2, G3 = "Bygglov, priser och kostnader", "Boendeutgifter och trångboddhet", "Investeringar"
EUROSTAT_CHARTS = [
    dict(group=G1, title="Kvm beviljade bygglov för bostäder (golvyta)", code="sts_cobp_q",
         filters={"startPeriod": "2008-Q3", "indic_bt": "BPRM_SQM", "cpa2_1": "CPA_F41001",
                  "s_adj": "NSA", "unit": "PCH_SM"},
         start="2015-Q3", subtitle="Årlig procentuell förändring", url=EB + "STS_COBP_Q/default/table"),
    dict(group=G1, title="Bostadsprisindex, total", code="prc_hpi_q",
         filters={"startPeriod": "2008-Q3", "purchase": "TOTAL", "unit": "I15_Q"},
         start="2015-Q3", subtitle="Index 2015=100", url=EB + "PRC_HPI_Q/default/table"),
    dict(group=G1, title="Byggkostnadsindex, nya bostadshus", code="sts_copi_q",
         filters={"startPeriod": "2011-Q1", "indic_bt": "COST", "unit": "I15"},
         start="2016-Q1", subtitle="Index 2015=100", url=EB + "STS_COPI_Q/default/table"),
    dict(group=G1, title="Byggkostnadsindex, nya bostadshus", code="sts_copi_q",
         filters={"startPeriod": "2011-Q1", "indic_bt": "COST", "unit": "PCH_SM"},
         start="2016-Q1", subtitle="Årlig procentuell förändring", url=EB + "STS_COPI_Q/default/table"),
    dict(group=G1, title="Byggkostnadsindex, nya bostadshus", code="sts_copi_q",
         filters={"startPeriod": "2011-Q1", "indic_bt": "COST", "unit": "I21"},
         start="2022-Q1", subtitle="Index 2021=100", url=EB + "STS_COPI_Q/default/table"),

    dict(group=G2, title="Hushåll med boendeutgifter över 40% av disponibel inkomst", code="ilc_lvho07d",
         filters={"startPeriod": "2010", "deg_urb": "DEG1"}, start="2010", subtitle="I städer",
         y_title="Procent",
         url=EB + "ILC_LVHO07D__custom_7140801/bookmark/table?lang=en&bookmarkId=411e17fd-9b03-4729-8ad9-ea4844481e08"),
    dict(group=G2, title="Hushåll med boendeutgifter över 40% av disponibel inkomst", code="ilc_lvho07a",
         filters={"age": "TOTAL", "sex": "T", "incgrp": "TOTAL", "rskpovth": "TOTAL"},
         start="2010", subtitle="Hela befolkningen", y_title="Procent",
         url=EB + "ILC_LVHO07A__custom_12778359/default/table?lang=en"),
    dict(group=G2, title="Hushåll med boendeutgifter över 40% av disponibel inkomst", code="ilc_lvho07a",
         filters={"age": "TOTAL", "sex": "T", "incgrp": "TOTAL", "rskpovth": "B_60"},
         start="2010", subtitle="I riskzonen för fattigdom", y_title="Procent",
         url=EB + "ILC_LVHO07A__custom_12778359/default/table?lang=en"),
    dict(group=G2, title="Boendekostnadens andel av hushållens disponibla inkomst", code="ilc_mded01",
         filters={"startPeriod": "2010", "deg_urb": "DEG1", "hhtyp": "TOTAL", "incgrp": "TOTAL",
                  "hhcomp": "TOTAL", "rskpovth": "TOTAL"},
         start="2010", subtitle="Hela befolkningen", y_title="Procent",
         url=EB + "ILC_MDED01__custom_7140904/bookmark/table?lang=en&bookmarkId=659e8061-cde5-4ddb-b633-7cff3c16b7bd"),
    dict(group=G2, title="Boendekostnadens andel av hushållens disponibla inkomst", code="ilc_mded01",
         filters={"startPeriod": "2010", "deg_urb": "DEG1", "hhtyp": "TOTAL", "incgrp": "B_MD60",
                  "hhcomp": "TOTAL", "rskpovth": "B_60"},
         start="2010", subtitle="I riskzonen för fattigdom", y_title="Procent",
         url=EB + "ILC_MDED01__custom_7140904/bookmark/table?lang=en&bookmarkId=659e8061-cde5-4ddb-b633-7cff3c16b7bd"),
    dict(group=G2, title="Andel av befolkningen i trångbodda hushåll", code="ilc_lvho05a",
         filters={"startPeriod": "2010", "age": "TOTAL", "incgrp": "TOTAL", "sex": "T", "rskpovth": "TOTAL"},
         start="2010", subtitle="Hela befolkningen", y_title="Procent",
         url=EB + "ILC_LVHO05A__custom_7141011/bookmark/table?lang=en&bookmarkId=ac6efb37-3f2f-4b65-9cd6-88e05c335bc1"),
    dict(group=G2, title="Andel av befolkningen i trångbodda hushåll", code="ilc_lvho05a",
         filters={"startPeriod": "2010", "age": "TOTAL", "incgrp": "B_MD60", "sex": "T", "rskpovth": "B_60"},
         start="2010", subtitle="I riskzonen för fattigdom", y_title="Procent",
         url=EB + "ilc_lvho05a/default/table?lang=en"),

    dict(group=G3, title="Andel bostadsinvesteringar av BNP", code="nama_10_an6",
         filters={"freq": "A", "unit": "PC_GDP", "asset10": "N111G"},
         start="2008", subtitle="Bruttoinvesteringar", y_suffix=" %",
         url=EB + "nama_10_an6__custom_12695327/bookmark/table?lang=en&bookmarkId=58012838-134a-4845-8e0b-0444203bc9a0"),
    dict(group=G3, title="Andel bygginvesteringar av BNP", code="nama_10_an6",
         filters={"freq": "A", "unit": "PC_GDP", "asset10": "N11KG"},
         start="2008", subtitle="Bruttoinvesteringar", y_suffix=" %",
         url=EB + "nama_10_an6__custom_12695327/bookmark/table?lang=en&bookmarkId=58012838-134a-4845-8e0b-0444203bc9a0"),
]


def page_eurostat():
    group = st.radio("Visa:", [G1, G2, G3], horizontal=True)  # renderar bara vald grupp
    for c in (c for c in EUROSTAT_CHARTS if c["group"] == group):
        try:
            wide = eurostat_wide(c["code"], c["filters"]).loc[c["start"]:]
        except Exception as e:  # ett trasigt dataset ska inte stoppa resten av sidan
            st.warning(f"Kunde inte hämta {c['code']}: {e}")
            continue
        line_chart(wide, c["title"], "Eurostat", c["url"], subtitle=c["subtitle"], colors=EU_COLORS, y_title=c.get("y_title"), y_suffix=c.get("y_suffix"))


# ───────────────────────── Sida: KI (Konjunkturbarometern) ─────────────────────────
# BBOA (Husbyggande och anläggningsarbeten, SNI 41–42) togs bort av KI i nov 2026.
KI_GROUPS = {"BBYG": "Byggindustri (SNI 41-43)", "B41000": "Husbyggande (SNI 41)",
             "B42000": "Anläggningsverksamhet (SNI 42)",
             "B43000": "Specialiserad byggverksamhet (SNI 43)", "BTOT": "Totala näringslivet"}
KI_COLORS = ["#A2B1B3", "#2BB2F7", "#509D00", "#004B84", "#E87502"]  # i samma ordning som KI_GROUPS
KI_COLORS_2 = ["#0072B2", "#FFC20A", "#DC4405", "#009E73", "#9850D5", "#F79F1F"]
KI_WEB = "https://statistik.konj.se/PxWeb/pxweb/sv/KonjBar/KonjBar__"
KI_SRC = "Konjunkturinstitutet"


def ki_series(df, col, mapping, start="2010M05", n=None):
    """Pivotera och välj/byt namn på serier. n: behåll bara de senaste n perioderna (annars alla)."""
    wide = df.pivot(index="Tid", columns=col, values="value")
    wide = wide[[c for c in mapping if c in wide.columns]].rename(columns=mapping)
    wide = wide.loc[start:]
    return wide.tail(n) if n else wide


def ki_foretag(fragor, serie):
    """Företagsbarometern (månad). Dimensionsordningen följer originalets key[0..3]."""
    return px_fetch(KI_API + "ftgmanad/Barboam.px",
                    [px("Fråga", fragor), px("Serie", [serie])],
                    names=("Grupp", "Fraga", "Serie", "Tid"))


KI_WANTED = {  # regex mot KI:s egna värdetexter; ordningen styr färgerna
    "bygg": r"^Bygg(verksamhet|industri).*41-43", "hus": r"\(SNI 41\)$",
    "anlaggning": r"\(SNI 42\)$", "special": r"\(SNI 43\)$", "totalt": r"^Totala näringslivet"}


def ki_konfidens():
    url = KI_API + "indikatorer/Indikatorm.px"
    found, values = px_find(url, "Indikator", KI_WANTED)
    if not found:
        st.error("Hittade inga av de efterfrågade serierna i KI:s tabell. Tillgängliga serier:")
        st.dataframe(pd.DataFrame(values, columns=["Kod", "Namn"]))
        return
    missing = len(KI_WANTED) - len(found)
    if missing:
        st.caption(f"{missing} av {len(KI_WANTED)} efterfrågade serier hittades inte och visas inte.")
    raw = px_fetch(url, [px("Indikator", list(found))], names=("Indikator", "Tid"))
    w = ki_series(raw, "Indikator", found)
    line_chart(w, "Konfidensindikatorn", KI_SRC, KI_WEB + "indikatorer/Indikatorm.px/",
               subtitle="Index medelvärde = 100", colors=KI_COLORS, window=61,
               y_range="index")
    metrics(w, list(w.columns)[1:4], pct=False)  # delbranscherna (hus, anläggning, special)


def ki_byggandet():
    titles = {"101": "Byggandet, utfall (säsongsrensat)",
              "201": "Byggandet, förväntningar (säsongsrensat)",
              "104": "Orderstock, nulägesomdöme (säsongsrensat)",
              "204": "Anställningsplaner (säsongsrensat)",
              "102": "Anbudspriser, utfall (säsongsrensat)"}
    five = {k: v for k, v in KI_GROUPS.items() if k != "BTOT"}
    raw = ki_foretag(list(titles), "S")  # en hämtning för alla fem diagram
    for q, title in titles.items():
        w = ki_series(raw[raw["Fraga"] == q], "Grupp", five)
        line_chart(w, title, KI_SRC, KI_WEB + "ftgmanad/Barboam.px/", colors=KI_COLORS, y_range="index", window=61)


def ki_hinder():
    hinder = {"1082": "Efterfrågan", "1083": "Material och/eller utrustning",
              "1084": "Arbetskraft", "1086": "Finansiella restriktioner", "1087": "Annat"}
    groups = {"BBYG": "byggande (hela byggindustrin)", "B41000": "husbyggande (SNI 41)",
              "B42000": "anläggningsverksamhet (SNI 42)"}
    raw = ki_foretag(list(hinder), "O")
    choice = st.selectbox("Bransch:", list(groups), format_func=groups.get)  # ersätter tre kodblock
    w = ki_series(raw[raw["Grupp"] == choice], "Fraga", hinder, start="2022M01")
    line_chart(w, f"Främsta hinder för {groups[choice]}", KI_SRC, KI_WEB + "ftgmanad/Barboam.px/",
               colors=KI_COLORS_2, y_range="auto")


def ki_hushall():
    titles = {"Q010": "Hushållets ekonomi nu jämfört med 12 månader sedan",
              "Q020": "Hushållets ekonomi om 12 månader"}
    groups = {"100": "Alla hushåll", "701": "Hyresrätt", "702": "Bostadsrätt", "703": "Småhus"}
    raw = px_fetch(KI_API + "hushall/hushall.px",
                   [px("Fråga", list(titles)), px("Serie", ["S"]), px("Grupp", list(groups))],
                   names=("Fraga", "Serie", "Grupp", "Tid"))
    for q, title in titles.items():
        d = raw[raw["Fraga"] == q]
        for codes, suffix in ((["100"], ""), (["701", "702", "703"], " (bostadstyp)")):
            w = ki_series(d, "Grupp", {c: groups[c] for c in codes}, start="0")
            if suffix == "":
                w.columns = [q]  # en enda serie, som i originalet
            line_chart(w, title + suffix, KI_SRC, KI_WEB + "hushall/hushall.px/",
                       subtitle=None, colors=KI_COLORS_2, y_range="auto", window=61)


def page_ki():
    sections = {"Konfidensindikatorn": ki_konfidens, "Byggandet": ki_byggandet,
                "Främsta hinder": ki_hinder, "Hushållens ekonomi": ki_hushall}
    choice = st.radio("Visa:", list(sections), horizontal=True)  # renderar bara det som visas
    sections[choice]()


# ───────────────────────── Sida: Investeringar ─────────────────────────
def page_invest():
    types = {"111": "Bostadsinvesteringar", "112": "Övriga byggnader och anläggningar"}
    basis = st.radio("Prisbas:", ["Fasta priser", "Löpande priser"], horizontal=True)
    if basis == "Fasta priser":
        table, sel = "NR0103ENS2010T17Kv", [px("Typ", list(types)), px("ContentsCode", ["0000000H"]), px("Tid")]
    else:
        table, sel = "NR0103ENS2010T18Kv", [px("Typ", list(types)), px("Tid")]
    raw = px_fetch(SCB_API + "NR/NR0103/NR0103B/" + table, sel, names=("Typ", "Tid"))
    # px("Tid") hämtar alla kvartal, så den fasta listan "1993K1 … 2026K1" behövs inte längre.
    w = (raw.pivot(index="Tid", columns="Typ", values="value")[list(types)]
         .rename(columns=types))
    line_chart(w, "Investeringar inom bygg och anläggning", "SCB",
               SCB_DB + f"NR__NR0103__NR0103B/{table}/", y_range="auto", window=61,
               subtitle=f"Mnkr, säsongsrensade {basis.lower()}, "
                        f"senaste utfall: {pretty(w.index[-1])}")
    metrics(w, decimals=0)


# ───────────────────────── Sida: Bostadspriser (reala, BIS) ─────────────────────────
def page_bostadspriser():
    st.subheader("Reala bostadspriser, internationellt", divider=True)
    valda = st.multiselect("Länder", list(BIS_LAND), default=["SE", "NO", "DK", "FI"], format_func=BIS_LAND.get)
    bas = st.selectbox("Basår (= 100)", [2010, 2015, 2020], index=1,
                       help="BIS publicerar index med 2010 = 100. Jämförelsen blir tydligare om alla länder startar på samma nivå ett år.")
    if not valda:
        st.info("Välj minst ett land.")
        return
    w = real_prices(valda, "R")
    saknas = [BIS_LAND[a] for a in valda if a not in w.columns]
    if saknas:
        st.warning("Hittade ingen serie för: " + ", ".join(saknas))
    k = w.attrs.get("source", "BIS")  # läses före omräkningen (attrs följer inte alltid med)
    w = rebase_year(w, bas).rename(columns=BIS_LAND)
    line_chart(w, "Reala bostadspriser", BIS_SOURCE, BIS_URL, window=60, y_range="auto", key="reala_priser",
               subtitle=f"Index, {bas} = 100 · deflaterat med KPI · senaste utfall: {pretty(w.index[-1])}")
    st.subheader("Senaste utfall", divider=True)
    cols = st.columns(min(len(w.columns), 4))
    for i, c in enumerate(w.columns):
        s_ = w[c].dropna()
        if len(s_) > 4:
            cols[i % len(cols)].metric(c, sv(s_.iloc[-1], 1), _plus((s_.iloc[-1] / s_.iloc[-5] - 1) * 100), delta_color="off",
                                       help="Förändring mot samma kvartal året innan (reala priser).")
    st.caption(f"Hämtat från {k}. Förändringen avser samma kvartal året innan. BIS publicerar med ungefär två kvartals fördröjning.")

    st.subheader("Sverige: nominella och reala priser", divider=True)
    nom, real = real_prices(["SE"], "N"), real_prices(["SE"], "R")
    both = pd.DataFrame({"Nominella": nom["SE"], "Reala (KPI-deflaterade)": real["SE"]}).dropna()
    line_chart(rebase_year(both, bas), "Sverige: nominella och reala bostadspriser", BIS_SOURCE, BIS_URL, window=60,
               key="nom_real_se", subtitle=f"Index, {bas} = 100 · samma källa (BIS) · senaste utfall: {pretty(both.index[-1])}")


# ───────────────────────── Sida: BP ─────────────────────────
def to_year(q):
    """Kvartalsserie → årssumma + antal kvartal per år."""
    y = q.index.str[:4]
    return q.groupby(y).sum(min_count=1), q.groupby(y).size()


KPI_TAB = "TAB6792"  # Ombasade serier för fastställda KPI-tal, månad (bekräftad i Statistikdatabasen)


@st.cache_data(ttl=6 * 3600, show_spinner="Hämtar KPI från SCB …")
def kpi_arsmedel():
    """KPI-årsmedeltal (1980=100) från SCB:s ombasade serie, som fortsätter efter basårsbytet 2026
    (2020=100 ombasat till 1980=100). Bara år med alla tolv månader tas med."""
    meta = v2_meta(KPI_TAB)
    tid = meta["time"]
    mv = meta["metric"] or next((v for v in meta["ids"] if re.search(r"(?i)inneh|contents", v)), None)
    if not (tid and mv):
        raise ValueError(f"oväntade variabler i tabell {KPI_TAB}: {meta['ids']}")
    c = [c for c, t in meta["vars"][mv]["values"] if re.search(r"2020=100 ombasat till 1980=100", t)]
    if not c:
        raise ValueError("hittade inte serien '2020=100 ombasat till 1980=100'")
    raw = _px_download_v2(KPI_TAB, [px(mv, [c[0]])], None)
    m = raw.set_index(tid)["value"].dropna().sort_index()
    g = m.groupby(m.index.str[:4])
    out = g.mean()[g.count() == 12]
    out.name = "KPI"
    return out


def page_bp():
    st.header("BP-underlag")
    scb = lambda t: SCB_DB + t

    # ── Produktionspris per lägenhetsarea mot KPI, index (första gemensamma året = 100)
    codes = {"000003I4": "Markpris/lägenhetsarea, kr", "000003I2": "Byggnadspris/lägenhetsarea, kr",
             "000003I6": "Totalt produktionspris/lägenhetsarea, kr"}
    p = px_fetch(SCB_API + "BO/BO0201/BO0201A/PrisPerAreorFH02",
                 [px("Region", ["00"]), px("BruttoNetto", ["2"]),
                  px("ContentsCode", list(codes)), px("Tid")],
                 names=("Region", "BruttoNetto", "Tid"))
    prices = p.set_index("Tid")[list(codes)].rename(columns=codes).sort_index().loc["2000":]
    try:
        kpi = kpi_arsmedel().loc["2000":]
    except (requests.RequestException, ValueError, KeyError) as e:  # KPI ska inte stoppa resten av sidan (tabell 3.3 behöver den inte)
        st.warning(f"KPI kunde inte hämtas, så indexdiagrammet visar bara produktionspriserna. ({e})")
        kpi = pd.Series(dtype=float, name="KPI")
    both = prices.join(kpi, how="left") if not kpi.empty else prices
    idx = both / both.dropna().iloc[0] * 100  # gemensam basperiod för alla serier
    idx.index.name = "År"
    line_chart(idx, "Index för produktionspris per lägenhetsarea, nybyggda flerbostadshus",
               "SCB och egna beräkningar", scb("BO__BO0201__BO0201A/PrisPerAreorFH02/"),
               subtitle=f"Index, {idx.dropna().index[0]} = 100", key="bp_index")
    st.write(idx.round(1))

    # ── Tabell 3.3
    st.subheader("Tabell 3.3 Påbörjade bostäder och befolkningsökning")
    started = px_fetch(SCB_API + "BO/BO0101/BO0101C/LagenhetNyKv16",
                       [px("Region", ["00"], "vs:RegionRiket99"), px("Hustyp", ["FLERBO", "SMÅHUS"]),
                        px("ContentsCode", ["BO0101A4"]), px("Tid")], names=("Region", "Hustyp", "Tid"))
    q = (started.pivot(index="Tid", columns="Hustyp", values="value")
         .rename(columns={"FLERBO": "Flerbostadshus", "SMÅHUS": "Småhus"}).loc["2000K1":])
    reb = px_fetch(SCB_API + "BO/BO0101/BO0101B/LagenhetOmbNKv",
                   [px("Region", ["00"], "vs:RegionRiket99"), px("ContentsCode", ["000001O2"])],
                   names=("Region", "Tid"))
    qo = reb.set_index("Tid")[["value"]].rename(columns={"value": "Ombyggnad"}).sort_index()
    pop = (px_fetch(SCB_API + "BE/BE0101/BE0101G/BefUtvKon1749",
                    [px("Kon", ["1+2"]), px("ContentsCode", ["000000LV"])], names=("Kon", "Tid"))
           .set_index("Tid")["value"].sort_index())

    new, n_new = to_year(q)
    reb_y, n_reb = to_year(qo)
    t = new[["Flerbostadshus", "Småhus"]].round(-2)           # avrunda delposterna först → tabellen summerar
    t["Total nybyggnad"] = t.sum(axis=1, min_count=2)
    t["Ombyggnad"] = reb_y["Ombyggnad"].round(-2)
    t["Totalt påbörjade bostäder"] = t["Total nybyggnad"] + t["Ombyggnad"]
    t["Befolkningsutveckling"] = pop.diff().round(-2)         # förändring av folkmängd mot föregående år
    t = t.loc[t.index >= "2000"]

    # Årssummor av kvartal är bara jämförbara för hela år – markera ofullständiga med *
    short = set(n_new[n_new < 4].index) | set(n_reb[n_reb < 4].index)
    t.index = [y + "*" if y in short else y for y in t.index]
    table = t.T.rename_axis(None).round(0).astype("Int64")
    st.dataframe(table)
    if short:
        st.caption("* Ofullständigt år (färre än fyra kvartal): årssumman är inte jämförbar med övriga år.")
    st.download_button("📥 Hämta tabell", to_excel(table.rename_axis("").reset_index()),
                       file_name="tabell_3_3.xlsx", mime=XLSX_MIME, key="dl_bp_tabell")


# ───────────────────────── Sida: Översikt (nyckeltal) ─────────────────────────
def _plus(x, d=1, unit=" %"):
    return f"{'+' if x > 0 else ''}{sv(x, d)}{unit}"


def _nybyggnad(code):
    raw = px_fetch(SCB_API + "BO/BO0101/BO0101C/LagenhetNyKv16",
                   [px("Region", ["00"], "vs:RegionRiket99"), px("Hustyp", ["FLERBO", "SMÅHUS"]),
                    px("ContentsCode", [code])], names=("Region", "Hustyp", "Tid"))
    q = (raw.pivot(index="Tid", columns="Hustyp", values="value")
         .rename(columns={"FLERBO": "Flerbostadshus", "SMÅHUS": "Småhus"}))
    typ = "paborjade" if code == "BO0101A4" else "fardigstallda"
    rolling, adj, info, why = rullande_uppraknad(q, typ)
    r = rolling["Totalt"]
    if adj is not None and ui("uppraekning", UPP_UPP) == UPP_UPP:
        last = adj["Totalt"].iloc[-1]
        period = f"fyra kvartal t.o.m. {pretty(r.index[-1])}, uppräknat {info[typ]:g} %"
        help_ = (f"Summa av de fyra senaste kvartalen (lägenheter i nybyggda hus). Sista kvartalen är uppräknade med "
                 f"{info[typ]:g} % enligt SCB:s genomsnittliga eftersläpning; ej uppräknat är summan {sv(r.iloc[-1], 0)}. "
                 "Förändringen avser samma period året innan (ej uppräknad).")
    else:
        last = r.iloc[-1]
        period = f"fyra kvartal t.o.m. {pretty(r.index[-1])}, ej uppräknat"
        help_ = (f"Summa av de fyra senaste kvartalen (ej uppräknat{'; ' + why if why else ''}). "
                 "Det senaste kvartalet är underskattat enligt SCB. Förändringen avser samma period året innan.")
    return dict(value=sv(last, 0), delta=_plus((last / r.iloc[-5] - 1) * 100), period=period, source="SCB", help=help_)


def _card_bki():
    raw = px_fetch(SCB_API + "PR/PR0502/PR0502A/FPIBOM2015", [px("Kostnadsslag", ["TOTAL"])],
                   names=("Typ", "Kostnad", "Tid"))
    s_ = raw[(raw["Typ"] == "FLERBO") & (raw["Kostnad"] == "TOTAL")].set_index("Tid")["value"].sort_index().dropna()
    idx = s_ / s_.loc["2021M01"] * 100
    return dict(value=sv(idx.iloc[-1], 1), delta=_plus((s_.iloc[-1] / s_.iloc[-13] - 1) * 100),
                period=f"{pretty(s_.index[-1])}, index jan 2021 = 100", source="SCB",
                help="Byggkostnadsindex för flerbostadshus exkl. löneglidning och moms. "
                     "Förändringen avser samma månad året innan.")


def _card_invest():
    raw = px_fetch(SCB_API + "NR/NR0103/NR0103B/NR0103ENS2010T17Kv",
                   [px("Typ", ["111"]), px("ContentsCode", ["0000000H"]), px("Tid")], names=("Typ", "Tid"))
    s_ = raw.set_index("Tid")["value"].sort_index().dropna()
    return dict(value=sv(s_.iloc[-1], 0), delta=_plus((s_.iloc[-1] / s_.iloc[-5] - 1) * 100),
                period=f"{pretty(s_.index[-1])}, Mnkr, säsongsrensade fasta priser", source="SCB",
                help="Bostadsinvesteringar. Förändringen avser samma kvartal året innan.")


def _card_ki():
    url = KI_API + "indikatorer/Indikatorm.px"
    found, _ = px_find(url, "Indikator", {"hus": KI_WANTED["hus"]})
    if not found:
        raise ValueError("serien hittades inte")
    code = next(iter(found))
    raw = px_fetch(url, [px("Indikator", [code])], names=("Indikator", "Tid"))
    s_ = raw.set_index("Tid")["value"].sort_index().dropna()
    return dict(value=sv(s_.iloc[-1], 1), delta=_plus(s_.iloc[-1] - s_.iloc[-13], 1, " p"),
                period=f"{pretty(s_.index[-1])}, medelvärde = 100", source="Konjunkturinstitutet",
                help=f"{found[code]}. Förändringen avser indexpoäng mot samma månad året innan.")


def _card_bostadspris():
    f = next(c for c in EUROSTAT_CHARTS if c["code"] == "prc_hpi_q")["filters"]
    s_ = eurostat_wide("prc_hpi_q", f)["SE"].dropna()
    return dict(value=sv(s_.iloc[-1], 1), delta=_plus((s_.iloc[-1] / s_.iloc[-5] - 1) * 100),
                period=f"{pretty(s_.index[-1])}, index 2015 = 100", source="Eurostat",
                help="Bostadsprisindex för Sverige. Förändringen avser samma kvartal året innan.")


def _card_real():
    w = real_prices(["SE"], "R")["SE"].dropna()
    return dict(value=sv(w.iloc[-1], 1), delta=_plus((w.iloc[-1] / w.iloc[-5] - 1) * 100),
                period=f"{pretty(w.index[-1])}, index 2010 = 100, KPI-deflaterat", source="BIS",
                help="Reala bostadspriser för Sverige (nya och befintliga bostäder). Förändringen avser samma kvartal året innan.")


def page_oversikt():
    st.subheader("Senaste utfall", divider=True)
    cards = [("Påbörjade bostäder", lambda: _nybyggnad("BO0101A4")),
             ("Färdigställda bostäder", lambda: _nybyggnad("BO0101A3")),
             ("Byggkostnadsindex, flerbostadshus", _card_bki),
             ("Bostadsinvesteringar", _card_invest),
             ("Konfidensindikatorn, husbyggande", _card_ki),
             ("Bostadsprisindex, Sverige", _card_bostadspris),
             ("Reala bostadspriser, Sverige", _card_real)]
    cols = st.columns(3)
    for i, (label, fn) in enumerate(cards):
        col = cols[i % 3]
        with col:
            try:
                r = fn()
            except Exception as e:  # ett kort som inte kan hämtas ska inte stoppa de andra
                st.metric(label, "–", help=f"Kunde inte hämtas: {str(e)[:200]}")
                st.caption("Kunde inte hämtas just nu")
                continue
            st.metric(label, r["value"], r["delta"], delta_color="off", help=r["help"])
            st.caption(f"{r['period']} · {r['source']}")
        if i % 3 == 2:
            cols = st.columns(3)
    st.caption("Förändringen avser samma period året innan (konfidensindikatorn: indexpoäng). "
               "Pilen är avsiktligt neutral: en ökning är inte i sig bra eller dålig.")


# ───────────────────────── Sida: Datakontroll ─────────────────────────
def _latest(df, col="Tid"):
    s = df.dropna(subset=["value"])[col] if col in df and "value" in df else []
    return str(max(s)) if len(s) else None


def check_px(url, selections, names, expect=None):
    """Samma anrop som sidan gör. Vid fel visas vilka efterfrågade värden som inte längre finns."""
    tab = scb_table_id(url)
    try:  # SCB: testa det nya API:et direkt, annars döljer reserven (v1) att v2 inte fungerar
        df = _px_download_v2(tab, selections, names) if tab else _px_download(url, selections, names)
    except Exception as e:
        _, dropped = px_filter(url, selections)
        raise RuntimeError(f"{e}" + (f" – saknade värden: {', '.join(dropped)}" if dropped else ""))
    if df.empty:
        raise ValueError("Tomt svar")
    issues = []
    for col, vals in (expect or {}).items():
        missing = sorted(set(vals) - set(df[col].unique()))
        if missing:
            issues.append(f"saknas i {col}: {', '.join(missing)}")
    return dict(rows=len(df), latest=_latest(df), issues=issues)


def check_ki_indikator():
    url = KI_API + "indikatorer/Indikatorm.px"
    found, values = px_find(url, "Indikator", KI_WANTED)
    if not found:
        raise ValueError("inga av de efterfrågade serierna hittades via namn")
    df = _px_download(url, [px("Indikator", list(found))], ("Indikator", "Tid"))
    miss = len(KI_WANTED) - len(found)
    return dict(rows=len(df), latest=_latest(df),
                issues=[f"{miss} av {len(KI_WANTED)} serier hittades inte via namn"] if miss else [])


def check_ki_foretag(fragor, serie, grupper):
    df = _px_download(KI_API + "ftgmanad/Barboam.px", [px("Fråga", fragor), px("Serie", [serie])],
                      ("Grupp", "Fraga", "Serie", "Tid"))
    issues = []
    for col, want, label in (("Grupp", grupper, "grupper"), ("Fraga", fragor, "frågor")):
        miss = sorted(set(want) - set(df[col].unique()))
        if miss:
            issues.append(f"saknade {label}: {', '.join(miss)}")
    return dict(rows=len(df), latest=_latest(df), issues=issues)


def check_eurostat(c):
    wide = _eurostat_download(c["code"], c["filters"]).loc[c["start"]:].dropna(how="all")
    if wide.empty:
        raise ValueError("inga rader efter startperioden")
    miss = [g_ for g_ in ("SE", "EU", "DK", "NO", "FI") if g_ not in wide.columns or wide[g_].isna().all()]
    return dict(rows=len(wide), latest=str(wide.index.max()),
                issues=[f"saknar data för: {', '.join(miss)}"] if miss else [])


def check_uppraekning():
    """Läser SCB:s uppräkningsfaktorer och jämför vår uppräknade summa för årets kvartal med SCB:s egen tabell."""
    info = hamta_uppraekning()
    issues = []
    if info.get("fel"):
        issues.append(f"kunde inte läsa SCB:s sida ({info['fel']}); använder manuellt inlagda värden")
    reg, hus = px("Region", ["00"], "vs:RegionRiket99"), px("Hustyp", ["FLERBO", "SMÅHUS"])
    raw = _px_download_v2(SCB_TABLES["LagenhetNyKv16"], [reg, hus, px("ContentsCode", ["BO0101A4", "BO0101A3"])],
                          ("Region", "Hustyp", "Tid"))
    latest = max(raw["Tid"])
    if int(latest[:4]) != info["ar"] or int(latest[-1]) != info["kvartal_till"]:
        issues.append(f"SCB:s faktor gäller {info['ar']} kvartal {info['kvartal_fran']}–{info['kvartal_till']}, "
                      f"senaste data är {pretty(latest)}")
    else:
        for typ, code in (("paborjade", "BO0101A4"), ("fardigstallda", "BO0101A3")):
            q = raw.pivot(index="Tid", columns="Hustyp", values=code).sum(axis=1)
            ytd = q[[t.startswith(str(info["ar"])) and int(t[-1]) <= info["kvartal_till"] for t in q.index]].sum()
            ours, theirs = ytd * (1 + info[typ] / 100), info.get("scb_" + typ)
            if theirs and abs(ours - theirs) > 100:  # SCB avrundar till 50-tal
                issues.append(f"{typ}: vår uppräknade summa {sv(ours, 0)} avviker från SCB:s {sv(theirs, 0)}")
    return dict(rows=len(raw), latest=latest, issues=issues)


def check_bis():
    """BIS först och FRED som reserv: visar vilken väg som fungerar och om länderna finns."""
    areas = ("SE", "NO", "DK", "FI")
    w = _real_prices_download(areas, "R")
    issues = []
    if w.attrs.get("source") != "BIS":
        issues.append("BIS svarade inte – FRED användes (CSV-adressen är inte officiellt dokumenterad)")
    miss = [a for a in areas if a not in w.columns]
    if miss:
        issues.append("saknar: " + ", ".join(miss))
    return dict(rows=int(w.size), latest=str(w.index.max()), issues=issues)


def check_bygglov():
    q = bygglov_kvartal()
    if q.empty:
        raise ValueError("Tomt svar")
    return dict(rows=int(q.size), latest=str(q.index.max()), issues=[])


def check_bolan():
    issues, rows, latest = [], 0, ""
    for a in ("nya", "utest"):
        w = bolaneranta(a)
        rows += int(w.size)
        latest = max(latest, str(w.index.max()))
        miss = [n for n in BOLAN_BIND if n not in w.columns]
        if miss:
            issues.append(f"{a}: saknar " + ", ".join(miss))
    return dict(rows=rows, latest=latest, issues=issues)


def check_hyror():
    a, b = hyres_serie(HYRA_TAB), hyres_serie(HYRESF_TAB)
    if a.empty or b.empty:
        raise ValueError("Tomt svar")
    return dict(rows=len(a) + len(b), latest=str(max(a.index.max(), b.index.max())), issues=[])


def check_hushall():
    a = hyres_serie(HUSHALL_TAB, r"(?i)^antal hushåll")
    if a.dropna().empty:
        raise ValueError("Tomt svar")
    return dict(rows=len(a), latest=str(a.dropna().index.max()), issues=[])


def check_kpi():
    k = kpi_arsmedel()
    if k.empty:
        raise ValueError("Tomt svar")
    return dict(rows=len(k), latest=str(k.index.max()), issues=[])


def check_fastighetspriser():
    a = hyres_serie(FASTPI_TAB)
    b = hyres_serie(BRF_TAB, r"(?i)medelpris")
    if a.empty or b.empty:
        raise ValueError("Tomt svar")
    return dict(rows=len(a) + len(b), latest=str(a.index.max()), issues=[])


def check_riksbank():
    idag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    issues, rows, latest = [], 0, ""
    for code, name in RIKSBANK_SERIES.items():
        try:
            sr = riksbank_serie(code, idag)
            rows += len(sr)
            latest = max(latest, str(sr.index.max()))
        except Exception as e:
            issues.append(f"{name}: {str(e)[:100]}")
    if rows == 0:
        raise ValueError("; ".join(issues) or "inga serier")
    return dict(rows=rows, latest=latest, issues=issues)


def build_checks():
    reg = px("Region", ["00"], "vs:RegionRiket99")
    boende = ["SMAG", "SMBO", "SMHY0", "FBBO", "FBHY0", "SPBO", "OB"]
    tid = lambda *n: n + ("Tid",)
    px_check = lambda url, sel, names, expect=None: (lambda: check_px(url, sel, names, expect))
    c = [
        ("SCB", "Bostadsbestånd (BO0104T04)", px_check(SCB_API + "BO/BO0104/BO0104D/BO0104T04",
            [reg, px("Hustyp", ["SMÅHUS", "FLERBOST", "ÖVRHUS", "SPEC"]),
             px("Upplatelseform", ["1", "2", "3", "ÖVRIGT"])], tid("Region", "Hustyp", "Upplatelseform"))),
        ("SCB", "Hushållens boende, personer (HushallT31)", px_check(SCB_API + "HE/HE0111/HE0111A/HushallT31",
            [reg, px("Boendeform", [*boende, "ÖVRIGT", "TOT"]), px("Alder", ["total"]), px("Kon", ["4"])],
            tid("Region", "Boende", "Alder", "Kon"))),
        ("SCB", "Hushållens boende, hushåll (HushallT22)", px_check(SCB_API + "HE/HE0111/HE0111A/HushallT22",
            [reg, px("Hushallstyp", ["SAMTLH"]), px("Boendeform", [*boende, "OVR", "TOT"]),
             px("ContentsCode", ["HE0111EE"])], tid("Region", "Hushallstyp", "Boende"))),
        ("SCB", "Byggkostnadsindex (FPIBOM2015)", px_check(SCB_API + "PR/PR0502/PR0502A/FPIBOM2015",
            [px("Kostnadsslag", ["TOTAL", "MATERIAL", "BYGGKOST", "TRANS"])], ("Typ", "Kostnad", "Tid"),
            {"Typ": ["FLERBO", "GRUPPSMÅ"]})),
        ("SCB", "BKI byggnadsmaterial (BKIMAM)", px_check(SCB_API + "PR/PR0502/PR0502A/BKIMAM", [],
            ("Material", "Tid"))),
        ("SCB", "Påbörjade/färdigställda per kvartal (LagenhetNyKv16)",
            px_check(SCB_API + "BO/BO0101/BO0101C/LagenhetNyKv16",
                     [reg, px("Hustyp", ["FLERBO", "SMÅHUS"]), px("ContentsCode", ["BO0101A4", "BO0101A3"])],
                     tid("Region", "Hustyp"))),
        ("SCB", "Ombyggnad (LagenhetOmbNKv)", px_check(SCB_API + "BO/BO0101/BO0101B/LagenhetOmbNKv",
            [reg, px("ContentsCode", ["000001O2", "000001O1"])], tid("Region"))),
        ("SCB", "Färdigställda per år (LghReHustypAr)", px_check(SCB_API + "BO/BO0101/BO0101A/LghReHustypAr",
            [reg, px("Hustyp", ["FLERBO", "SMÅHUS"]), px("ContentsCode", ["BO0101A5"])],
            tid("Region", "Hustyp"))),
        ("SCB", "Färdigställda per upplåtelseform (LghReHtypUfAr)",
            px_check(SCB_API + "BO/BO0101/BO0101A/LghReHtypUfAr",
                     [reg, px("Hustyp", ["FLERBO", "SMÅHUS"]), px("Upplatelseform", ["1", "2", "3"])],
                     tid("Region", "Hustyp", "Uppl"))),
        ("SCB", "Investeringar, fasta priser (NR0103…T17Kv)", px_check(SCB_API + "NR/NR0103/NR0103B/NR0103ENS2010T17Kv",
            [px("Typ", ["111", "112"]), px("ContentsCode", ["0000000H"]), px("Tid")], ("Typ", "Tid"))),
        ("SCB", "Investeringar, löpande priser (NR0103…T18Kv)", px_check(SCB_API + "NR/NR0103/NR0103B/NR0103ENS2010T18Kv",
            [px("Typ", ["111", "112"]), px("Tid")], ("Typ", "Tid"))),
        ("SCB", "Produktionspris per lägenhetsarea (PrisPerAreorFH02)",
            px_check(SCB_API + "BO/BO0201/BO0201A/PrisPerAreorFH02",
                     [px("Region", ["00"]), px("BruttoNetto", ["2"]),
                      px("ContentsCode", ["000003I4", "000003I2", "000003I6"]), px("Tid")],
                     ("Region", "BruttoNetto", "Tid"))),
        ("SCB", "KPI, fastställda tal, ombasat till 1980=100 (TAB6792)", check_kpi),
        ("SCB", "Antal hushåll (TAB4374)", check_hushall),
        ("SCB", "Folkmängd (BefUtvKon1749)", px_check(SCB_API + "BE/BE0101/BE0101G/BefUtvKon1749",
            [px("Kon", ["1+2"]), px("ContentsCode", ["000000LV"])], ("Kon", "Tid"))),
        ("SCB", "Uppräkning av påbörjade/färdigställda (SCB:s översiktstabell)", check_uppraekning),
        ("BIS", "Reala bostadspriser, SE/NO/DK/FI (BIS, reserv FRED)", check_bis),
        ("SCB", "Bygglov för nybyggnad (tabellen hittas via SCB:s sökning)", check_bygglov),
        ("Riksbanken", "Styrränta och statsobligationer", check_riksbank),
        ("SCB", "Bolåneräntor till hushåll (TAB5783)", check_bolan),
        ("SCB", "Hyror och hyresförändring (TAB6259, TAB6051)", check_hyror),
        ("SCB", "Fastighetspriser: småhusindex och bostadsrätter (TAB1150, TAB1151)", check_fastighetspriser),
        ("KI", "Konfidensindikatorn (matchning på namn)", check_ki_indikator),
        ("KI", "Byggandet (Barboam, frågor 101/201/104/204/102)",
            lambda: check_ki_foretag(["101", "201", "104", "204", "102"], "S",
                                     ["BBYG", "B41000", "B42000", "B43000"])),
        ("KI", "Främsta hinder (Barboam, frågor 1082–1087)",
            lambda: check_ki_foretag(["1082", "1083", "1084", "1086", "1087"], "O",
                                     ["BBYG", "B41000", "B42000"])),
        ("KI", "Hushållens ekonomi (hushall.px)", px_check(KI_API + "hushall/hushall.px",
            [px("Fråga", ["Q010", "Q020"]), px("Serie", ["S"]), px("Grupp", ["100", "701", "702", "703"])],
            ("Fraga", "Serie", "Grupp", "Tid"), {"Grupp": ["100", "701", "702", "703"]})),
    ]
    for ch in EUROSTAT_CHARTS:
        c.append(("Eurostat", f"{ch['title']} – {ch['subtitle']} ({ch['code']})", lambda ch=ch: check_eurostat(ch)))
    return c


def page_kontroll():
    st.warning("SCB:s gamla API (v1) upphör vid årsskiftet 2026/2027. SCB-raderna nedan testar därför det nya "
               "API:et (v2) direkt, och ❌ betyder att appen inte skulle fungera efter årsskiftet.")
    st.write("Provar varje hämtning appen gör mot källorna och visar om den fungerar, om efterfrågade "
             "serier saknas och vilken den senaste perioden är. Kontrollen hämtar färsk data (cachen töms).")
    if st.button("Kör kontroll"):
        st.cache_data.clear()
        checks, rows = build_checks(), []
        bar = st.progress(0.0, text="Startar …")
        for i, (src_, name, fn) in enumerate(checks):
            bar.progress(i / len(checks), text=f"{name}")
            t0 = time.time()
            try:
                r = fn()
                status = "⚠️ Kontrollera" if r["issues"] else "✅ OK"
                rows.append((src_, name, status, r["latest"] or "–", r["rows"], "; ".join(r["issues"])))
            except Exception as e:
                rows.append((src_, name, "❌ Fel", "–", 0, str(e)[:300]))
        bar.empty()
        st.session_state["check_result"] = (datetime.now(), pd.DataFrame(
            rows, columns=["Källa", "Hämtning", "Status", "Senaste period", "Rader", "Kommentar"]))
    if "check_result" not in st.session_state:
        return
    when, df = st.session_state["check_result"]
    ok, warn, err = (df["Status"].str.contains(t).sum() for t in ("OK", "Kontrollera", "Fel"))
    st.subheader(f"Resultat {when:%Y-%m-%d %H:%M}")
    c1, c2, c3 = st.columns(3)
    c1.metric("OK", ok)
    c2.metric("Att kontrollera", warn)
    c3.metric("Fel", err)
    st.dataframe(df, hide_index=True)
    st.download_button("📥 Hämta resultatet", to_excel(df), file_name="datakontroll.xlsx",
                       mime=XLSX_MIME, key="dl_kontroll")


# ───────────────────────── Sida: Bygglov ─────────────────────────
# Bygglov kommer före påbörjade bostäder och visar vart byggandet är på väg. SCB:s tabell (v1-namn LghHustypKv)
# hittas via SCB:s sökning i det nya API:et, eftersom TAB-id:t inte är verifierat. Känner du till id:t kan du
# skriva in det här (kolumnen "Matris" på tabellens sida i Statistikdatabasen), t.ex. BYGGLOV_TAB = "TAB1234".
BYGGLOV_TAB = "TAB2534"  # bekräftat på tabellens sida i Statistikdatabasen
BYGGLOV_LABEL = r"Bygglov för nybyggnad, antal lägenheter i bostadshus och fritidshus efter region och hustyp.*Kvartal"
BYGGLOV_URL = "https://www.statistikdatabasen.scb.se/pxweb/sv/ssd/START__BO__BO0101__BO0101G/"


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def v2_find_table(label_regex, query):
    """Hittar en SCB-tabell (TAB-id) via SCB:s sökning på tabellens namn."""
    r = _scb_call(requests.get, f"{SCB_V2}/tables", params={"lang": "sv", "query": query, "pageSize": 100})
    if not r.ok:
        raise requests.HTTPError(f"{r.status_code} {r.reason} – {r.text.strip()[:200]}", response=r)
    tables = r.json().get("tables", [])
    for t in tables:
        if re.search(label_regex, t.get("label", "")):
            return t["id"]
    raise ValueError(f"hittade ingen SCB-tabell som matchar sökningen '{query}' ({len(tables)} träffar)")


def _v2_var(meta, wanted):
    """Variabelns id i en v2-tabell, oavsett hur den stavas (t.ex. Region, Hustyp)."""
    return next((v for v in meta["ids"] if wanted.lower() in v.lower()), None)


@st.cache_data(ttl=6 * 3600, show_spinner="Hämtar bygglov från SCB …")
def bygglov_kvartal():
    """Bygglov för nybyggnad: antal lägenheter per kvartal, riket, flerbostadshus och småhus."""
    tab = BYGGLOV_TAB or v2_find_table(BYGGLOV_LABEL, "Bygglov för nybyggnad antal lägenheter")
    meta = v2_meta(tab)
    reg, hus, tid = _v2_var(meta, "region"), _v2_var(meta, "hustyp"), meta["time"]
    if not (reg and hus and tid):
        raise ValueError(f"oväntade variabler i tabell {tab}: {meta['ids']}")
    names = {}
    for code, text in meta["vars"][hus]["values"]:
        if re.search(r"(?i)^småhus", text):
            names[code] = "Småhus"
        elif re.search(r"(?i)flerbostad|specialbostäder", text):  # flerbostadshus exkl. specialbostäder + specialbostäder
            names[code] = "Flerbostadshus"
    if set(names.values()) != {"Flerbostadshus", "Småhus"}:
        raise ValueError(f"hittade inte både flerbostadshus och småhus i tabell {tab}")
    sels = [px(reg, ["00"], "vs:RegionRiket99"), px(hus, list(names))]
    metric = meta["metric"]
    if metric:
        cands = [(c, t) for c, t in meta["vars"][metric]["values"] if re.search(r"(?i)lägenhet", t)
                 and not re.search(r"(?i)bruttoarea|antal bygglov", t)]
        vals = meta["vars"][metric]["values"]
        if cands:
            pick = cands[0][0]
        elif len(vals) == 1:  # tabellen har ett enda mått (antal lägenheter)
            pick = vals[0][0]
        else:
            raise ValueError(f"hittade inget mått för antal lägenheter i tabell {tab}; finns: "
                             + "; ".join(f"{c}={t}" for c, t in vals))
        sels.append(px(metric, [pick]))
    raw = _px_download_v2(tab, sels, None)
    raw["serie"] = raw[hus].map(names)
    w = raw.pivot_table(index=tid, columns="serie", values="value", aggfunc="sum").sort_index()
    return w[["Flerbostadshus", "Småhus"]]


def page_bygglov():
    st.subheader("Bygglov för nybyggnad av bostäder", divider=True)
    try:
        q = bygglov_kvartal()
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Kunde inte hämta bygglov från SCB: {e}")
        st.caption("Kör Datakontroll för mer information. Du kan också skriva in tabellens TAB-id i koden (BYGGLOV_TAB).")
        return
    line_chart(q, "Bygglov för nybyggnad, lägenheter per kvartal (ej uppräknat)", "SCB", BYGGLOV_URL, window=40,
               note="Antal lägenheter i nybyggnadsprojekt som fått bygglov, per kvartal. Fritidshus ingår inte. "
                    "Bygglov ges före byggstart och är därför en indikator på kommande påbörjade bostäder, men inte alla "
                    "bygglov leder till bygge, och tidpunkten varierar. De senaste kvartalen kan vara ofullständiga "
                    "på grund av eftersläpning i rapporteringen. SCB anger i tabellens fotnot att de senaste fyra kvartalens "
                    "siffror är underskattade, mest det senaste kvartalet. Flerbostadshus inkluderar specialbostäder.")
    roll = q.rolling(4).sum().dropna()
    roll["Totalt"] = roll.sum(axis=1)

    # Jämförelse med påbörjade och färdigställda (samma tabell som sidan Ny- och ombyggnad)
    raw = px_fetch(SCB_API + "BO/BO0101/BO0101C/LagenhetNyKv16",
                   [px("Region", ["00"], "vs:RegionRiket99"), px("Hustyp", ["FLERBO", "SMÅHUS"]),
                    px("ContentsCode", ["BO0101A4", "BO0101A3"])], names=("Region", "Hustyp", "Tid"))
    pab = raw.pivot(index="Tid", columns="Hustyp", values="BO0101A4").sum(axis=1).rolling(4).sum()
    fard = raw.pivot(index="Tid", columns="Hustyp", values="BO0101A3").sum(axis=1).rolling(4).sum()
    comp = pd.DataFrame({"Bygglov": roll["Totalt"], "Påbörjade": pab, "Färdigställda": fard}).dropna()
    line_chart(comp, "Bygglov, påbörjade och färdigställda lägenheter (rullande årstal)", "SCB och egna beräkningar",
               BYGGLOV_URL, window=60, key="bygglov_jmf",
               subtitle=f"Summa av fyra kvartal, ej uppräknat · senaste utfall: {pretty(comp.index[-1])}",
               note="Rullande årstal = summan av de fyra senaste kvartalen. Serierna är ej uppräknade för eftersläpning, så "
                    "den sista delen av alla tre är underskattad. Bygglov, påbörjade och färdigställda avser olika "
                    "steg i processen och följer inte varandra kvartal för kvartal.")
    st.subheader("Senaste utfall (rullande årstal)", divider=True)
    st.markdown(":orange[**Preliminärt – senaste kvartalen är ofullständiga**]")
    cols = st.columns(3)
    for c, col in zip(cols, comp.columns):
        s_ = comp[col]
        if len(s_) > 4:
            c.metric(f"{col} ({pretty(s_.index[-1])})", sv(s_.iloc[-1], 0), f"{sv((s_.iloc[-1] / s_.iloc[-5] - 1) * 100)} %",
                     delta_color="off", help="Förändring mot samma tidpunkt året innan, ej uppräknade värden.")
    st.caption("Förändringen jämför det senaste rullande årstalet med samma tidpunkt året innan. Eftersom de senaste "
               "kvartalen är underskattade blir förändringen lägre än den verkliga. Uppräknade värden för påbörjade och "
               "färdigställda finns på sidan Ny- och ombyggnad.")


# ───────────────────────── Sida: Räntor ─────────────────────────
RIKSBANK_API = "https://api.riksbank.se/swea/v1/Observations"
RIKSBANK_URL = "https://www.riksbank.se/sv/statistik/rantor-och-valutakurser/"
RIKSBANK_SERIES = {"SECBREPOEFF": "Styrränta", "SEGVB2YC": "Statsobligation 2 år", "SEGVB10YC": "Statsobligation 10 år"}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def riksbank_serie(series, idag):
    """Daglig serie från Riksbankens öppna API (ingen nyckel; max 5 anrop/minut och 1 000/dygn per IP).
    Returnerar månadens sista observation. `idag` finns bara för att cachen ska förnyas dagligen."""
    r = None
    for attempt in range(3):
        r = requests.get(f"{RIKSBANK_API}/{series}/2000-01-01/{idag}", timeout=TIMEOUT)
        if r.status_code != 429:
            break
        time.sleep(15 * (attempt + 1))
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        raise ValueError(f"tomt svar för {series}")
    df["date"] = pd.to_datetime(df["date"])
    sr = df.set_index("date")["value"].astype(float).sort_index().resample("MS").last().dropna()
    sr.index = [f"{d.year}M{d.month:02d}" for d in sr.index]
    return sr


def page_rantor():
    rantor_bolan()
    st.subheader("Styrränta och statsobligationsräntor", divider=True)
    idag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out, fel = {}, []
    for code, name in RIKSBANK_SERIES.items():
        try:
            out[name] = riksbank_serie(code, idag)
        except (requests.RequestException, ValueError) as e:
            fel.append(f"{name}: {str(e)[:120]}")
    if fel:
        st.warning("Kunde inte hämta alla serier från Riksbanken (högst 5 anrop per minut tillåts utan nyckel; "
                   "vänta en minut och ladda om): " + "; ".join(fel))
    if not out:
        return
    w = pd.DataFrame(out)
    line_chart(w, "Styrränta och statsobligationsräntor", "Sveriges Riksbank", RIKSBANK_URL, window=120, y_suffix=" %",
               subtitle=f"Procent, månadens sista observation · senaste utfall: {pretty(w.index[-1])}",
               note="Riksbankens styrränta och räntan på svenska statsobligationer (2 och 10 år), månadens sista "
                    "observation. Styrräntan påverkar rörliga bolåneräntor, och långa räntor påverkar finansierings-"
                    "kostnader för byggande och fastigheter. Bolåneräntor till hushåll ingår inte här.")
    st.subheader("Senaste utfall", divider=True)
    cols = st.columns(len(w.columns))
    for c, col in zip(cols, w.columns):
        s_ = w[col].dropna()
        if len(s_) > 12:
            c.metric(f"{col} ({pretty(s_.index[-1])})", f"{sv(s_.iloc[-1], 2)} %",
                     f"{sv(s_.iloc[-1] - s_.iloc[-13], 2)} procentenheter", delta_color="off",
                     help="Förändring mot samma månad året innan.")
    st.caption("Förändringen avser samma månad året innan.")


# ───────────────────────── Bolåneräntor (SCB/Riksbanken) ─────────────────────────
BOLAN_TAB = "TAB5783"  # Bolåneräntor till hushåll fördelat på räntebindningstid, månad (bekräftat i Statistikdatabasen)
BOLAN_URL = "https://www.statistikdatabasen.scb.se/pxweb/sv/ssd/START__FM__FM5001__FM5001C/RantaT04N/"
BOLAN_BIND = {"Samtliga bolån": r"Samtliga lån", "Rörligt (till och med 3 mån)": r"månader \(rörligt\)",
              "3 mån–1 år": r"Över 3 månader.{1,3}1 år", "1–5 år": r"Över ett till fem år", "Över 5 år": r"Över fem år"}


def _roller(meta):
    """Gissar vilken variabel som är vad i bolånetabellen utifrån värdenas texter (koderna är inte verifierade)."""
    roller = {}
    for v in meta["ids"]:
        texter = " | ".join(t for _, t in meta["vars"][v]["values"][:60])
        if re.search(r"Samtliga lån", texter):
            roller[v] = "bind"
        elif re.search(r"(?i)utestående", texter):
            roller[v] = "avtal"
        elif re.search(r"(?i)monetära", texter):
            roller[v] = "ref"
        elif re.search(r"(?i)hushåll", texter):
            roller[v] = "motpart"
    return roller


@st.cache_data(ttl=6 * 3600, show_spinner="Hämtar bolåneräntor från SCB …")
def bolaneranta(avtal):
    """Bolåneräntor till hushåll per räntebindningstid, månad. avtal: 'nya' (nya och omförhandlade) eller 'utest'."""
    meta = v2_meta(BOLAN_TAB)
    roller = _roller(meta)
    inv = {r: v for v, r in roller.items()}
    if set(inv) != {"bind", "avtal", "ref", "motpart"} or not meta["time"]:
        raise ValueError(f"oväntade variabler i tabell {BOLAN_TAB}: {meta['ids']}")
    val = lambda k: meta["vars"][inv[k]]["values"]
    av = [c for c, t in val("avtal") if re.search(r"(?i)nya" if avtal == "nya" else r"(?i)utestående", t)]
    if not av:
        raise ValueError("hittade inte vald avtalstyp")
    ref = min((c for c, _ in val("ref")), key=len)  # den sammanlagda sektorn (kortast kod)
    codes = {}
    for namn, rx in BOLAN_BIND.items():
        hit = next((c for c, t in val("bind") if re.search(rx, t)), None)
        if hit:
            codes[hit] = namn
    if not codes:
        raise ValueError("hittade inga räntebindningstider")
    sels = [px(inv["ref"], [ref]), px(inv["motpart"], [val("motpart")[0][0]]), px(inv["avtal"], av[:1]),
            px(inv["bind"], list(codes))]
    raw = _px_download_v2(BOLAN_TAB, sels, None)
    raw["serie"] = raw[inv["bind"]].map(codes)
    w = raw.pivot_table(index=meta["time"], columns="serie", values="value", aggfunc="mean").sort_index()
    return w[[n for n in BOLAN_BIND if n in w.columns]]


def rantor_bolan():
    st.subheader("Bolåneräntor till hushåll", divider=True)
    val = st.radio("Avtal:", ["Nya och omförhandlade avtal", "Utestående avtal"], horizontal=True,
                   help="Nya och omförhandlade avtal visar ränteläget just nu. Utestående avtal är hela lånestocken och "
                        "följer med efter.")
    try:
        w = bolaneranta("nya" if val.startswith("Nya") else "utest")
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Kunde inte hämta bolåneräntor från SCB: {e}")
        st.caption("Kör Datakontroll för mer information.")
        return
    try:  # styrräntan som referens (Riksbanken; kan misslyckas om anropsgränsen är nådd)
        w = w.join(riksbank_serie("SECBREPOEFF", datetime.now(timezone.utc).strftime("%Y-%m-%d")).rename("Styrränta"))
    except (requests.RequestException, ValueError):
        pass
    line_chart(w, "Bolåneräntor till hushåll", "SCB (statistikansvarig: Riksbanken) och Riksbanken", BOLAN_URL, window=120,
               y_suffix=" %", dashed=("Styrränta",), key="bolan",
               subtitle=f"Procent, genomsnittsränta vid månadens slut · {val.lower()} · senaste utfall: {pretty(w.index[-1])}",
               note="Genomsnittsränta vid månadens slut på hushållens bolån, efter räntebindningstid. Tabellen är inte "
                    "officiell statistik enligt SCB:s tabellbeskrivning och statistikansvarig myndighet är Riksbanken. "
                    "Från januari 2019 ingår bostadskreditinstitut och alternativa investeringsfonder tillsammans med "
                    "monetära finansinstitut. SCB har reviderat räntor för nya avtal januari 2022–april 2024. "
                    "Styrräntan (streckad) är Riksbankens, månadens sista observation.")
    cols = st.columns(min(len(w.columns), 4))
    for i, col in enumerate(w.columns):
        s_ = w[col].dropna()
        if len(s_) > 12:
            cols[i % len(cols)].metric(f"{col} ({pretty(s_.index[-1])})", f"{sv(s_.iloc[-1], 2)} %",
                                       f"{sv(s_.iloc[-1] - s_.iloc[-13], 2)} procentenheter", delta_color="off",
                                       help="Förändring mot samma månad året innan.")
    st.caption("Förändringen avser samma månad året innan.")


# ───────────────────────── Sida: Hyror ─────────────────────────
HYRA_TAB, HYRESF_TAB = "TAB6259", "TAB6051"  # bekräftade i Statistikdatabasen (BO0406G)
HYRA_URL = "https://www.statistikdatabasen.scb.se/pxweb/sv/ssd/START__BO__BO0406__BO0406G/"


@st.cache_data(ttl=6 * 3600, show_spinner="Hämtar hyror från SCB …")
def hyres_serie(tab, matt=None):
    """Serie för riket ur en SCB-tabell med en enda tidsvariabel. matt: regex för önskat mått, annars första
    måttet som inte är felmarginal."""
    meta = v2_meta(tab)
    reg, tid = _v2_var(meta, "region"), meta["time"]
    mv = meta["metric"] or next((v for v in meta["ids"] if re.search(r"(?i)inneh|contents", v)), None)
    if not tid:
        raise ValueError(f"hittade ingen tidsvariabel i tabell {tab}")
    sels = []
    if mv:
        c = [c for c, t in meta["vars"][mv]["values"]
             if (re.search(matt, t) if matt else not re.search(r"(?i)felmarginal", t))]
        if not c:
            raise ValueError(f"hittade inget mått i tabell {tab}: "
                             + "; ".join(f"{c}={t}" for c, t in meta["vars"][mv]["values"]))
        sels.append(px(mv, [c[0]]))
    if reg:
        riket = next((c for c, t in meta["vars"][reg]["values"] if c == "00" or re.fullmatch(r"(?i)riket", t.strip())), None)
        if riket:
            sels.append(px(reg, [riket]))
    raw = _px_download_v2(tab, sels, None)
    return raw.set_index(tid)["value"].sort_index()


def page_hyror():
    st.subheader("Hyror i bostadslägenheter (hyresrätt)", divider=True)
    try:
        hyra, forandring = hyres_serie(HYRA_TAB), hyres_serie(HYRESF_TAB)
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Kunde inte hämta hyror från SCB: {e}")
        st.caption("Kör Datakontroll för mer information.")
        return
    line_chart(pd.DataFrame({"Årshyra per kvm": hyra}), "Genomsnittlig årshyra per kvadratmeter", "SCB", HYRA_URL,
               window=40, y_suffix=" kr",
               subtitle=f"Kronor per kvm och år, riket · senaste utfall: {pretty(hyra.dropna().index[-1])}",
               note="Genomsnittlig årshyra per kvm i hyresrätter, inklusive uppvärmning och vatten men exklusive "
                    "hushållsel och garage-/bilplats. Löpande priser, ej inflationsjusterat. Urvalsundersökning med "
                    "felmarginal (95-procentigt konfidensintervall); SCB:s tabell visar den. Värde saknas för 2015.")
    line_chart(pd.DataFrame({"Hyresförändring": forandring}), "Hyresförändring i hyreslägenheter", "SCB", HYRA_URL,
               window=40, y_suffix=" %", key="hyresforandring",
               subtitle=f"Procent, riket · senaste utfall: {pretty(forandring.dropna().index[-1])}",
               note="Genomsnittlig hyresförändring mellan åren. Mätningen har ändrats över tid: 1969–1980 december till "
                    "december, 1981–2007 januari till januari, 2008–2015 ny hyra respektive år, och från 2016 skillnaden "
                    "mellan månadshyran i december året före och den nya hyran. Värde saknas för 1981. Lägenheter med "
                    "större ombyggnad ingår inte.")
    st.subheader("Senaste utfall", divider=True)
    c1, c2 = st.columns(2)
    h = hyra.dropna()
    if len(h) > 1:
        c1.metric(f"Årshyra per kvm ({pretty(h.index[-1])})", f"{sv(h.iloc[-1], 0)} kr",
                  f"{sv((h.iloc[-1] / h.iloc[-2] - 1) * 100)} %", delta_color="off", help="Förändring mot föregående år.")
    f = forandring.dropna()
    if len(f):
        c2.metric(f"Hyresförändring ({pretty(f.index[-1])})", f"{sv(f.iloc[-1], 1)} %", delta_color="off")
    st.caption("Hyresförändringen kan avvika något från förändringen i genomsnittlig hyra, eftersom de mäts på olika sätt. "
               "Hyror för nyproduktion redovisas i en separat SCB-undersökning (Avgifter/hyror för nybyggda lägenheter).")


# ───────────────────────── Sida: Fastighetspriser ─────────────────────────
FASTPI_TAB, BRF_TAB = "TAB1150", "TAB1151"  # bekräftade i Statistikdatabasen (BO0501A resp. BO0501C)
FASTPRIS_URL = "https://www.statistikdatabasen.scb.se/pxweb/sv/ssd/START__BO__BO0501/"


def page_fastighetspriser():
    st.subheader("Småhuspriser (SCB:s fastighetsprisindex)", divider=True)
    try:
        idx = hyres_serie(FASTPI_TAB).dropna()
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Kunde inte hämta fastighetsprisindex från SCB: {e}")
        st.caption("Kör Datakontroll för mer information.")
        return
    w = pd.DataFrame({"Permanenta småhus": idx})
    line_chart(w, "Fastighetsprisindex för permanenta småhus", "SCB", FASTPRIS_URL + "BO0501A/", window=80,
               subtitle=f"Index, 1981 = 100, riket · senaste utfall: {pretty(w.index[-1])}",
               note="SCB:s officiella fastighetsprisindex för permanenta småhus på riksnivå, löpande priser (ej "
                    "inflationsjusterat). Priserna redovisas efter tidpunkten på köpebrevet, det vill säga när köparen "
                    "blir ny formell ägare. Uppgifterna från 2026 är preliminära. Reala priser jämfört med andra länder "
                    "finns på sidan Bostadspriser.")
    line_chart(yoy(w, 4).dropna(), "Fastighetsprisindex för permanenta småhus, årlig förändring", "SCB och egna beräkningar",
               FASTPRIS_URL + "BO0501A/", window=80, y_suffix=" %", key="fastpi_yoy",
               subtitle="Procent, jämfört med samma kvartal året innan")
    st.markdown(":orange[**Preliminärt – uppgifterna från 2026 kan revideras**]")
    c1, c2 = st.columns(2)
    if len(idx) > 4:
        c1.metric(f"Index ({pretty(idx.index[-1])})", sv(idx.iloc[-1], 0),
                  f"{sv((idx.iloc[-1] / idx.iloc[-2] - 1) * 100)} % mot föregående kvartal", delta_color="off")
        c2.metric("Förändring mot samma kvartal året innan", f"{sv((idx.iloc[-1] / idx.iloc[-5] - 1) * 100)} %",
                  delta_color="off")

    st.subheader("Bostadsrätter: försäljningspriser", divider=True)
    try:
        brf = pd.DataFrame({"Medelpris": hyres_serie(BRF_TAB, r"(?i)medelpris"),
                            "Medianpris": hyres_serie(BRF_TAB, r"(?i)medianpris")}).dropna(how="all")
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Kunde inte hämta bostadsrättspriser från SCB: {e}")
        return
    line_chart(brf, "Försäljningspriser för bostadsrätter", "SCB", FASTPRIS_URL + "BO0501C/", window=30, y_suffix=" tkr",
               subtitle=f"Tusentals kronor, riket, per år · senaste utfall: {pretty(brf.index[-1])}",
               note="Medel- och medianpris för sålda bostadsrätter (begagnatmarknaden, hela lägenheter som sålts av "
                    "fysiska personer, upp till 20 miljoner kronor). Nyproduktion ingår inte. SCB varnar i tabellens "
                    "fotnot för att det är vanskligt att dra slutsatser om prisutvecklingen av medel- eller medianpris, "
                    "eftersom måtten inte tar hänsyn till storlek, läge eller andra faktorer. Tabellen är inte officiell "
                    "statistik, och senaste årets uppgifter är preliminära.")
    b = brf["Medelpris"].dropna()
    if len(b) > 1:
        st.metric(f"Medelpris, bostadsrätt ({pretty(b.index[-1])})", f"{sv(b.iloc[-1], 0)} tkr",
                  f"{sv((b.iloc[-1] / b.iloc[-2] - 1) * 100)} % mot föregående år", delta_color="off")
    st.caption("Priserna är i löpande priser. Eftersom SCB avråder från att tolka prisutveckling direkt ur medelpriset "
               "bör förändringen läsas som en beskrivning av genomsnittet av sålda bostadsrätter, inte som prisutveckling "
               "för en jämförbar bostad.")


# ───────────────────────── Sida: Hushåll ─────────────────────────
HUSHALL_TAB = "TAB4374"  # Antal personer och hushåll ... efter region, år (BE0101S, bekräftad i Statistikdatabasen)
HUSHALL_URL = "https://www.statistikdatabasen.scb.se/pxweb/sv/ssd/START__BE__BE0101__BE0101S/HushallT09/"


def page_hushall():
    st.subheader("Hushåll och bostäder", divider=True)
    try:
        hh = hyres_serie(HUSHALL_TAB, r"(?i)^antal hushåll").dropna()
        pph = hyres_serie(HUSHALL_TAB, r"(?i)personer per hushåll").dropna()
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Kunde inte hämta hushållsstatistik från SCB: {e}")
        st.caption("Kör Datakontroll för mer information.")
        return
    line_chart(pd.DataFrame({"Antal hushåll": hh}), "Antal hushåll i Sverige", "SCB", HUSHALL_URL,
               subtitle=f"Antal, 31 december, riket · senaste utfall: {pretty(hh.index[-1])}", y_range="auto",
               note="Antal hushåll vid årets slut, registerbaserat (personer folkbokförda i samma lägenhet). Personer som "
                    "inte är folkbokförda på en fysisk fastighet ingår inte. Från 2025 har SCB infört en liten slumpmässig "
                    "osäkerhet i uppgifterna av sekretesskäl.")
    line_chart(pd.DataFrame({"Personer per hushåll": pph}), "Genomsnittligt antal personer per hushåll", "SCB", HUSHALL_URL,
               key="hushall_storlek", y_range="auto",
               subtitle=f"Antal personer, riket · senaste utfall: {pretty(pph.index[-1])}")

    # Ökning av antal hushåll mot färdigställda lägenheter (båda per år)
    reg = px("Region", ["00"], "vs:RegionRiket99")
    raw = px_fetch(SCB_API + "BO/BO0101/BO0101A/LghReHustypAr",
                   [reg, px("Hustyp", ["FLERBO", "SMÅHUS"]), px("ContentsCode", ["BO0101A5"])],
                   names=("Region", "Hustyp", "Tid"))
    fard = raw.pivot(index="Tid", columns="Hustyp", values="value").sum(axis=1, min_count=1)
    comp = pd.DataFrame({"Ökning av antal hushåll": hh.diff(), "Färdigställda lägenheter i nybyggda hus": fard}).dropna()
    line_chart(comp, "Ökning av antal hushåll och färdigställda lägenheter per år", "SCB och egna beräkningar", HUSHALL_URL,
               key="hushall_jmf", subtitle=f"Antal, per år, riket · senaste utfall: {pretty(comp.index[-1])}",
               note="Ökningen av antal hushåll är skillnaden mellan två årsskiften. Färdigställda lägenheter avser nybyggda "
                    "hus under året och är en bruttosiffra: rivningar, ombyggnad och fritidsboende ingår inte i jämförelsen, "
                    "och hushållsbildningen påverkas också av hur stora hushållen är. Serierna är därför inte direkt "
                    "jämförbara och visar inte ett bostadsunderskott eller överskott.")
    st.subheader("Senaste utfall", divider=True)
    c1, c2, c3 = st.columns(3)
    if len(hh) > 1:
        c1.metric(f"Antal hushåll ({pretty(hh.index[-1])})", sv(hh.iloc[-1], 0), f"{sv(hh.iloc[-1] - hh.iloc[-2], 0)} mot föregående år",
                  delta_color="off")
    if len(pph) > 1:
        c2.metric(f"Personer per hushåll ({pretty(pph.index[-1])})", sv(pph.iloc[-1], 2),
                  f"{sv(pph.iloc[-1] - pph.iloc[-2], 2)} mot föregående år", delta_color="off")
    if not comp.empty:
        c3.metric(f"Färdigställda lägenheter ({pretty(comp.index[-1])})", sv(comp.iloc[-1, 1], 0), delta_color="off")


# ───────────────────────── Huvudprogram ─────────────────────────
# Obs: st.tabs kör koden i ALLA flikar vid varje interaktion. Med en radioknapp
# körs bara vald sida, vilket gör appen betydligt snabbare.
PAGES = {
    "Översikt": page_oversikt,
    "Datum": page_dates,
    "Bostadsbestånd": page_bestand,
    "Hushållens boende": page_boende,
    "BKI": page_bki,
    "KI": page_ki,
    "Investeringar": page_invest,
    "Ny- och ombyggnad": page_bygge,
    "Bygglov": page_bygglov,
    "Hushåll": page_hushall,
    "Eurostat": page_eurostat,
    "Bostadspriser": page_bostadspriser,
    "Fastighetspriser": page_fastighetspriser,
    "Räntor": page_rantor,
    "Hyror": page_hyror,
    "BP": page_bp,
    "Datakontroll": page_kontroll,
}

with st.sidebar:
    st.header("Visa")
    st.selectbox("Period för diagrammen", list(PERIODS), key="chart_period",
                 help="Standard = sidans egna fönster (oftast de senaste 5 åren för månadsdata).")
    st.radio("Påbörjade och färdigställda", [UPP_UPP, UPP_EJ], key="uppraekning",
             help="SCB:s databas innehåller ej uppräknade siffror. Uppräknat använder SCB:s genomsnittliga "
                  "eftersläpning för innevarande år på sista punkten i rullande årstal.")
    st.header("Utseende")
    st.slider("Diagrambredd (px)", 500, 1400, CHART_WIDTH, 50, key="chart_width")
    st.slider("Diagramhöjd (px)", 250, 700, CHART_PLOT_H, 10, key="chart_height")
    st.slider("Textstorlek", 10, 20, CHART_FONT, 1, key="chart_font")
    st.slider("Rubrikens läge från vänster (px)", 0, 120, CHART_TITLE_X, 5, key="chart_title_x")
    st.slider("Avstånd rubrik–diagram (px)", 0, 60, CHART_TITLE_GAP, 2, key="chart_title_gap")
    st.radio("Legend", [LEGEND_AUTO, LEGEND_BELOW, LEGEND_RIGHT], key="chart_legend")

st.title("Statistik 📊")
GROUPS = {
    "Översikt": ["Översikt"],
    "Bostadsbyggande": ["Ny- och ombyggnad", "Bygglov", "Hushåll", "Bostadsbestånd", "Hushållens boende", "Investeringar"],
    "Priser och kostnader": ["Bostadspriser", "Fastighetspriser", "Räntor", "Hyror", "BKI", "BP"],
    "Konjunktur och internationellt": ["KI", "Eurostat"],
    "Verktyg": ["Datum", "Datakontroll"],
}
assert sorted(p for v in GROUPS.values() for p in v) == sorted(PAGES), "Sidorna måste finnas i exakt en grupp"
group = st.radio("Område", list(GROUPS), horizontal=True, label_visibility="collapsed", key="grupp")
if len(GROUPS[group]) > 1:
    page = st.radio("Sida", GROUPS[group], horizontal=True, label_visibility="collapsed", key=f"sida_{group}")
else:
    page = GROUPS[group][0]
st.session_state["fetched"] = []  # fylls på av hämtningar (för "Senast uppdaterat")
st.session_state["stale"] = {}   # fylls på av hämtningar som föll tillbaka på sparad data
banner = st.empty()
try:
    PAGES[page]()
except requests.RequestException as e:
    st.error(f"Kunde inte hämta data just nu: {e}")
    resp = getattr(e, "response", None)
    if resp is not None:
        st.caption("Serverns svar (kan visa vad som är fel i anropet):")
        st.code(resp.text[:600] or "(tomt svar)")
finally:
    fetched = st.session_state.get("fetched") or []
    if fetched:
        times = [t for _, t, _ in fetched if t]
        upd = sorted({u for _, _, u in fetched if u})
        txt = "**Senast uppdaterat:** "
        if upd:
            txt += f"SCB:s tabeller på sidan uppdaterades {upd[0]}" + (f"–{upd[-1]}" if upd[-1] != upd[0] else "") + ". "
        if times:
            txt += (f"Appen hämtade data {svensk_tid(min(times)):%Y-%m-%d %H:%M}"
                    " (data sparas i appen i upp till 6 timmar).")
        st.caption(txt)
    if EXPORT:
        st.divider()
        st.download_button("📥 Hämta alla diagram på sidan (Excel)", export_workbook(),
                           file_name="statistik_sidan.xlsx", mime=XLSX_MIME, key="dl_alla")
        st.caption("Ett blad per diagram, plus ett blad med källor och förklaringar. Visar den period som är vald i sidopanelen.")
    if st.session_state.get("stale"):
        lines = [f"- {k}: sparad {svensk_tid(t):%Y-%m-%d %H:%M}" for k, (t, _) in
                 st.session_state["stale"].items()]
        banner.warning("Källan svarar inte just nu. Den här sidan visar **sparad data** från senaste "
                       "lyckade hämtning:\n" + "\n".join(lines))
