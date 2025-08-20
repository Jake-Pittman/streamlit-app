# app.py
# Streamlit app: upload a PDF lab report → parse HUMAN labels → map to NHANES → score foods
# Run:
#   streamlit run /Users/jake.pittman/Desktop/nutri_recommender/app.py

import io, json, re, time, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
import joblib

from utils_foods import load_foods_clean  # must return deduped foods with 'category' & 'desc'
import os, shutil, re

# ================================= Paths =================================
ROOT      = Path("/Users/jake.pittman/Desktop/nutri_recommender")
PROC      = ROOT / "data" / "processed"
MODELDIR  = ROOT / "models" / "FinalModel"

META_PATH   = MODELDIR / "meta.json"
SCALER_PATH = MODELDIR / "X_scaler.joblib"

# ================================= UI ====================================
st.set_page_config(page_title="Food Recommender (Labs → Foods)", layout="wide")

st.title("🩺 → 🥗 Labs → Food Recommender")
st.caption("Upload a lab PDF. We parse human-readable markers, map to NHANES codes, and score foods using your FinalModel with labs-aware weighting and junk filtering.")

with st.sidebar:
    st.subheader("User info")
    age    = st.number_input("Age", min_value=1, max_value=120, value=38, step=1)
    sex    = st.selectbox("Sex", ["Male","Female","Other/Prefer not to say"], index=0)
    weight = st.number_input("Weight (lbs)", min_value=50, max_value=600, value=185, step=1)
    height = st.number_input("Height (inches)", min_value=48, max_value=84, value=72, step=1)
    strict_mode = st.checkbox("Strict Whole-Food Mode", value=True, help="Allow only whole-food families (seafood, organ meats, eggs, leafy greens, legumes, nuts/seeds, plain dairy, whole grains, fresh fruit).")


    st.markdown("---")
    top_k       = st.slider("Top foods to show", min_value=10, max_value=100, value=50, step=5)
    batch_size  = st.select_slider("Scoring batch size", options=[64,128,256,384,512,768,1024], value=512)

    st.markdown("---")
    st.checkbox("Show parser debug", key="debug_parser", value=False)

# ====================== HUMAN <-> NHANES mapping ========================
HUMAN_TO_NHANES = {
    # Metabolic
    "fasting_glucose": "LBXSGL",
    "cholesterol_total": "LBXSCH",
    "hdl": "LBDHDL",
    "ldl": "LBDLDL",
    "triglycerides": "LBXSTR",
    "uric_acid": "LBXSUA",
    # Renal / Electrolytes
    "creatinine": "LBXSCR",
    "bun": "LBXSBU",
    "calcium": "LBXSCA",
    "sodium": "LBXSNA",
    "potassium": "LBXSKSI",
    "chloride": "LBXCLSI",
    # NOTE: your notebook RANGES used LBXSAPSI as CO2 (22–29). Keep mapping stable to your model.
    "alk_phos": "LBXSAPSI",
    # Liver
    "ast": "LBXAST",
    "alt": "LBXALT",
    "albumin": "LBXSAL",
    "total_protein": "LBXTP",
    "total_bilirubin": "LBXTB",
    # Hematology
    "hemoglobin": "LBXHGB",
    "hematocrit": "LBXHCT",
    "rbc": "LBXRBCSI",
    "mcv": "LBXMCVSI",
    "mch": "LBXMCHSI",
    "mchc": "LBXMCHCSI",
    "rdw": "LBXRDW",
    # Optional
    "vitamin_d_25oh": "LBXVIDMS",
    "ferritin": "LBXFER",
}
NHANES_TO_HUMAN = {v: k for k, v in HUMAN_TO_NHANES.items()}

# Model aliases for VitD / Ferritin
VITD_CANDIDATES     = ["LBXVIDMS","LBXVID","LBXVIDLC","VIDMS","VID","LBDVIDMS"]
FERRITIN_CANDIDATES = ["LBXFER","LBDFERSI","LBDFERS","FER","FERN"]

# ============================== Parser ==================================
# 1) Primary: line-start label matcher (handles 'LabelLearn more about this' portals)
LABEL_STARTS = {
    # Metabolic
    "glucose": "fasting_glucose",
    "cholesterol": "cholesterol_total",
    "hdl": "hdl",
    "ldl - calculated": "ldl",
    "triglycerides": "triglycerides",
    "uric acid": "uric_acid",
    # Renal / Electrolytes
    "creatinine": "creatinine",
    "bun": "bun",
    "calcium": "calcium",
    "sodium": "sodium",
    "potassium": "potassium",
    "chloride": "chloride",
    "alkphos": "alk_phos",
    "alkaline phosphatase": "alk_phos",
    # Liver
    "ast": "ast",
    "alt": "alt",
    "albumin": "albumin",
    "protein, total": "total_protein",
    "total protein": "total_protein",
    "bili total": "total_bilirubin",
    "bilirubin, total": "total_bilirubin",
    # Hematology
    "rbc": "rbc",
    "hgb": "hemoglobin",
    "hemoglobin": "hemoglobin",
    "hct": "hematocrit",
    "hematocrit": "hematocrit",
    "mcv": "mcv",
    "mch": "mch",
    "mchc": "mchc",
    "rdw": "rdw",
    # Optional
    "vitamin d 25-oh total": "vitamin_d_25oh",
    "25-oh vitamin d": "vitamin_d_25oh",
}

# 2) Fallback synonyms (for non-portal PDFs)
HUMAN_PATTERNS = {
    "fasting_glucose": [r"\bfast(?:ing)?\s*glucose\b", r"\bserum\s*glucose\b", r"\bglucose\b", r"^glucose"],
    "cholesterol_total": [r"\btotal\s*chol(?:esterol)?\b", r"\bcholesterol\s*total\b", r"\bcholesterol\b(?!.*hdl)(?!.*ldl)", r"^cholesterol"],
    "hdl": [r"\bhdl\b", r"\bhigh[-\s]*density\s*lipoprotein\b", r"^hdl"],
    "ldl": [r"\bldl\b", r"\bldl\s*[-–]\s*calc(?:ulated)?\b", r"\blow[-\s]*density\s*lipoprotein\b", r"^ldl"],
    "triglycerides": [r"\btriglycerides?\b", r"\btriacylglycerol(?:s)?\b", r"\btrigs?\b", r"^triglycerides"],
    "uric_acid": [r"\buric\s*acid\b", r"\burate\b", r"^uric\s*acid"],
    "creatinine": [r"\bcreatinine\b", r"\bcreat\b", r"^creatinine"],
    "bun": [r"\bbun\b", r"\burea\s*nitrogen\b", r"^bun"],
    "calcium": [r"\bcalcium\b", r"\bca\b", r"^calcium"],
    "sodium": [r"\bsodium\b", r"\bna\b", r"^sodium"],
    "potassium": [r"\bpotassium\b", r"\bk\b", r"^potassium"],
    "chloride": [r"\bchloride\b", r"\bcl\b", r"^chloride"],
    "alk_phos": [r"\balk(?:aline)?\s*phos(?:pha?tase)?\b", r"\balkphos\b", r"\balp\b", r"^alkaline\s*phosphatase", r"^alkphos"],
    "ast": [r"\bast\b", r"\baspartate\s*aminotransferase\b", r"^ast"],
    "alt": [r"\balt\b", r"\balanine\s*aminotransferase\b", r"^alt"],
    "albumin": [r"\balbumin\b", r"^albumin"],
    "total_protein": [r"\bprotein,\s*total\b", r"\btotal\s*protein\b", r"^protein,\s*total", r"^total\s*protein"],
    "total_bilirubin": [r"\bbilirubin,\s*total\b", r"\btotal\s*bilirubin\b", r"\bbili\s*total\b", r"^bilirubin", r"^bili\s*total"],
    "hemoglobin": [r"\bhemoglobin\b", r"\bhgb\b", r"^hgb", r"^hemoglobin"],
    "hematocrit": [r"\bhematocrit\b", r"\bhct\b", r"^hct", r"^hematocrit"],
    "rbc": [r"\brbc\b", r"^rbc"],
    "mcv": [r"\bmcv\b", r"^mcv"],
    "mch": [r"\bmch\b", r"^mch"],
    "mchc": [r"\bmchc\b", r"^mchc"],
    "rdw": [r"\brdw\b", r"^rdw"],
    "vitamin_d_25oh": [r"\b25\s*oh\s*vit(?:amin)?\s*d\b", r"\b25\(oh\)d\b", r"\bvit(?:amin)?\s*d[, ]*\s*25[- ]?oh\b", r"^vitamin\s*d\s*25[- ]?oh", r"^25[- ]?oh\s*vit"],
    "ferritin": [r"\bferritin\b", r"^ferritin"],
}

# Unit / number patterns & helpers
NEG_CONTEXT = re.compile(r"(reference|ref\.?|range|interval|normal|note|date|dob|collected|reported|verified)", re.I)
NUM = r"(-?\d{1,4}(?:[.,]\d{1,3})?)"
NUM_UNIT = re.compile(
    rf"{NUM}\s*(%|fl|pg|g/dl|gm/dl|mg/dl|mmol/l|meq/l|u/l|iu/l|miu/l|mciu/ml|ng/ml|ng/dl|ug/l|µg/l|mcg/l|mg/l|g/l|m/ul|x10\^6/ul|10\^12/l)?",
    re.I
)
COUNT_WORD = re.compile(rf"{NUM}\s*(million|thousand)\s*/\s*u?l", re.I)

def _norm_text(t: str) -> str:
    if not t:
        return ""
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("\u00A0"," ").replace("\u00AD","")  # nbsp, soft hyphen
    t = t.replace("·",".").replace("µ", "u")         # normalize micro
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)          # de-hyphenate
    t = re.sub(r"[ \t]+", " ", t)
    return t

def _clean_num(s: str) -> float | None:
    if not s: return None
    s = re.sub(r"[<>≈~]", "", s.strip()).replace(",", "").replace("·", ".")
    try: return float(s)
    except: return None

def _contains_dateish(line: str) -> bool:
    if re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", line): return True
    if re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\b", line): return True
    if "date" in line: return True
    return False

def _is_cruft(line: str) -> bool:
    if not line: return True
    if "learn more about this" in line: return True
    if "http" in line or "www." in line: return True
    if re.search(r"\b\d+\s*/\s*\d+\b", line): return True  # page x/y
    if "my portal" in line or "patient portal" in line: return True
    if "vital signs" in line: return True
    return False

def _extract_text(pdf_bytes: bytes) -> str:
    text = ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [(p.extract_text() or "") for p in reader.pages]
        text = "\n".join(pages)
    except Exception:
        text = ""
    return _norm_text(text)

# --------- Deterministic "label-start" extractor (first pass) ----------
def _grab_after_label(lines_lc: list[str], label_start: str, allow_count_words=False, lookahead=5) -> float | None:
    lab = label_start.lower()
    for i, ln in enumerate(lines_lc):
        if ln.startswith(lab):
            # scan next lines (skip cruft / dates)
            for j in range(1, lookahead+1):
                if i+j >= len(lines_lc): break
                raw = lines_lc[i+j]
                if _is_cruft(raw) or _contains_dateish(raw):  # skip
                    continue
                if allow_count_words:
                    mcw = COUNT_WORD.search(raw)
                    if mcw:
                        return _clean_num(mcw.group(1))
                m = NUM_UNIT.search(raw)
                if m:
                    return _clean_num(m.group(1))
                # last fallback: any plausible number
                m2 = re.search(r"-?\d{1,4}(?:[.,]\d{1,3})?", raw)
                if m2:
                    val = _clean_num(m2.group(0))
                    if val is not None:
                        return val
            return None
    return None

# --------- Robust strict/lenient fallback (second pass) ---------------
def _score_candidate(val: float, unit: str, allowed_units: list[str], rng: tuple[float,float], dist: int) -> float:
    sc = 0.0
    if unit and (unit.lower() in [u.lower() for u in allowed_units]): sc += 10
    if rng[0] <= val <= rng[1]: sc += 5
    sc += -0.01 * dist
    return sc

# Physiologic ranges & unit hints keyed by HUMAN names
UNIT_HINTS_HUMAN = {
    "fasting_glucose": {"units": ["mg/dl","mmol/l"], "range": (40, 400)},
    "cholesterol_total": {"units": ["mg/dl","mmol/l"], "range": (70, 400)},
    "hdl": {"units": ["mg/dl","mmol/l"], "range": (10, 120)},
    "ldl": {"units": ["mg/dl","mmol/l"], "range": (10, 300)},
    "triglycerides": {"units": ["mg/dl","mmol/l"], "range": (20, 800)},
    "uric_acid": {"units": ["mg/dl","umol/l"], "range": (1, 20)},
    "creatinine": {"units": ["mg/dl","umol/l"], "range": (0.3, 15)},
    "bun": {"units": ["mg/dl","mmol/l"], "range": (2, 80)},
    "calcium": {"units": ["mg/dl","mmol/l"], "range": (6, 14)},
    "sodium": {"units": ["mmol/l","meq/l"], "range": (120, 170)},
    "potassium": {"units": ["mmol/l","meq/l"], "range": (2.0, 7.0)},
    "chloride": {"units": ["mmol/l","meq/l"], "range": (80, 125)},
    "alk_phos": {"units": ["u/l","iu/l","miu/l"], "range": (20, 800)},
    "ast": {"units": ["u/l","iu/l","miu/l"], "range": (5, 500)},
    "alt": {"units": ["u/l","iu/l","miu/l"], "range": (5, 500)},
    "albumin": {"units": ["g/dl","gm/dl"], "range": (2.0, 6.5)},
    "total_protein": {"units": ["g/dl","gm/dl"], "range": (4.0, 9.5)},
    "total_bilirubin": {"units": ["mg/dl","umol/l"], "range": (0.1, 25)},
    "hemoglobin": {"units": ["g/dl","gm/dl"], "range": (5, 22)},
    "hematocrit": {"units": ["%"], "range": (15, 70)},
    "rbc": {"units": ["m/ul","x10^6/ul","10^12/l","million/ul"], "range": (2.0, 7.5)},
    "mcv": {"units": ["fl"], "range": (60, 120)},
    "mch": {"units": ["pg"], "range": (15, 40)},
    "mchc": {"units": ["g/dl","gm/dl"], "range": (25, 40)},
    "rdw": {"units": ["%"], "range": (8, 30)},
    "vitamin_d_25oh": {"units": ["ng/ml","nmol/l"], "range": (5, 150)},
    "ferritin": {"units": ["ng/ml","ug/l","mcg/l"], "range": (5, 1500)},
}

def _strict_value(text_lc: str, synonyms: list[str], units: list[str], rng: tuple[float,float]) -> float | None:
    best, best_score = None, -1e9
    for syn in synonyms:
        pat = re.compile(syn, re.I)
        for m in pat.finditer(text_lc):
            start = m.end()
            ahead = text_lc[start:start+240]
            for c in NUM_UNIT.finditer(ahead):
                span_start = start + c.start()
                span_end   = start + c.end()
                line_start = text_lc.rfind("\n", 0, span_start) + 1
                line_end   = text_lc.find("\n", span_end); line_end = len(text_lc) if line_end == -1 else line_end
                line_ctx = text_lc[line_start:line_end]
                if NEG_CONTEXT.search(line_ctx) and c.start() > 50:
                    continue
                val  = _clean_num(c.group(1)); unit = (c.group(2) or "").lower()
                if val is None: continue
                sc = _score_candidate(val, unit, units, rng, c.start())
                if (unit or (rng[0] <= val <= rng[1])) and sc > best_score:
                    best, best_score = val, sc

            # Before label (same line)
            line_start2 = text_lc.rfind("\n", 0, start) + 1
            same_line = text_lc[line_start2:text_lc.find("\n", start) if text_lc.find("\n", start) != -1 else len(text_lc)]
            for c in NUM_UNIT.finditer(same_line):
                val  = _clean_num(c.group(1)); unit = (c.group(2) or "").lower()
                if val is None: continue
                dist = max(1, start - (line_start2 + c.start()))
                sc = _score_candidate(val, unit, units, rng, dist)
                if (unit or (rng[0] <= val <= rng[1])) and sc > best_score:
                    best, best_score = val, sc
    return best

def _lenient_value(lines_lc: list[str], synonyms: list[str], rng: tuple[float,float]) -> float | None:
    syn_re = re.compile("|".join(synonyms), re.I) if synonyms else None
    num_re = re.compile(r"-?\d{1,4}(?:[.,]\d{1,3})?")
    n = len(lines_lc)

    def good_line(i):
        if i < 0 or i >= n: return False
        ln = lines_lc[i]
        if not ln: return False
        if _is_cruft(ln): return False
        return True

    for i, ln in enumerate(lines_lc):
        if not syn_re or not syn_re.search(ln):
            continue

        # same line
        for m in NUM_UNIT.finditer(ln):
            val = _clean_num(m.group(1)); unit = (m.group(2) or "").lower()
            if val is not None and (unit or (rng[0] <= val <= rng[1])): return val
        if not _contains_dateish(ln):
            for m in num_re.finditer(ln):
                val = _clean_num(m.group(0))
                if val is not None and rng[0] <= val <= rng[1]: return val

        # next 1–2 lines
        for j in (i+1, i+2):
            if not good_line(j): continue
            if _contains_dateish(lines_lc[j]): continue
            mcw = COUNT_WORD.search(lines_lc[j])
            if mcw:
                v_ct = _clean_num(mcw.group(1))
                if v_ct is not None and rng[0] <= v_ct <= rng[1]: return v_ct
            for m in NUM_UNIT.finditer(lines_lc[j]):
                val = _clean_num(m.group(1)); unit = (m.group(2) or "").lower()
                if val is not None and (unit or (rng[0] <= val <= rng[1])): return val
            for m in num_re.finditer(lines_lc[j]):
                val = _clean_num(m.group(0))
                if val is not None and rng[0] <= val <= rng[1]: return val

        # sometimes the value is above the label row
        if good_line(i-1) and not _contains_dateish(lines_lc[i-1]):
            for m in NUM_UNIT.finditer(lines_lc[i-1]):
                val = _clean_num(m.group(1)); unit = (c.group(2) or "").lower() if (c:=m) else ""
                if val is not None and (unit or (rng[0] <= val <= rng[1])): return val

    return None
    
def _configure_tesseract():
    """Set pytesseract binary path if needed (mac brew path by default)."""
    try:
        import pytesseract
        cmd = shutil.which("tesseract") or os.getenv("TESSERACT_CMD") or "/opt/homebrew/bin/tesseract"
        pytesseract.pytesseract.tesseract_cmd = cmd
    except Exception:
        pass  # if pytesseract isn't installed, we’ll just skip OCR

def _extract_text_pypdf2(pdf_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [(p.extract_text() or "") for p in reader.pages]
        return "\n".join(pages)
    except Exception:
        return ""

def _extract_text(pdf_bytes: bytes) -> str:
    """
    1) Try text layer (PyPDF2).
    2) If too little text, OCR with pdf2image+pytesseract and return OCR’d text.
    """
    raw = _extract_text_pypdf2(pdf_bytes)
    raw_norm = _norm_text(raw)
    # If we got enough non-whitespace characters, use it
    if len(re.sub(r"\s+", "", raw_norm)) >= 200:
        return raw_norm

    # --- OCR fallback ---
    ocr_used = False
    try:
        from pdf2image import convert_from_bytes
        import pytesseract
        _configure_tesseract()
        # Render pages to images at decent DPI for OCR
        images = convert_from_bytes(pdf_bytes, dpi=300, fmt="png")
        ocr_pages = []
        for img in images:
            gray = img.convert("L")  # grayscale
            # Tesseract default works well; PSM 6 assumes a block of text
            txt = pytesseract.image_to_string(gray, lang="eng", config="--oem 1 --psm 6")
            ocr_pages.append(txt or "")
        ocr_text = _norm_text("\n".join(ocr_pages))
        if len(re.sub(r"\s+", "", ocr_text)) >= 50:
            ocr_used = True
            return ocr_text
    except Exception as e:
        # silently fall through; we’ll warn below if nothing usable
        pass

    # If still nothing usable, return whatever we had (likely empty)
    if not raw_norm.strip():
        st.warning("This PDF appears to have no extractable text. If it’s a scan, install Tesseract & Poppler (see instructions) or OCR the file with `ocrmypdf` before uploading.")
    else:
        st.caption("Used limited text from PDF text layer (OCR not available).")
    if ocr_used:
        st.caption("OCR fallback used to extract text from scanned PDF.")
    return raw_norm


def parse_pdf_to_human(pdf_bytes: bytes) -> pd.DataFrame:
    """
    Parse the PDF against HUMAN names first, return one-row DF keyed by HUMAN names.
    Strategy:
      1) Line-start extractor for known label forms (portal-safe).
      2) Fill any remaining with strict+lenient regex approach.
    """
    text = _extract_text(pdf_bytes)
    if st.session_state.get("debug_parser", False):
        with st.expander("Raw text preview (first 2000 chars)"):
            st.code(text[:2000] + ("..." if len(text) > 2000 else ""), language="text")

    if not text or len(text) < 50:
        st.warning("This PDF appears to have no extractable text (likely scanned). Use OCR or export a text-based PDF.")
        return pd.DataFrame([{k: np.nan for k in HUMAN_TO_NHANES.keys()}])

    text_lc = text.lower().replace("\r", "\n")
    # Trim obvious portal cruft
    text_lc = text_lc.replace("learn more about this", " ")
    text_lc = re.sub(r"\s{2,}", " ", text_lc)
    lines_lc = [ln.strip() for ln in re.split(r"\n+", text_lc) if ln.strip()]

    # Pass 1: line-start labels
    result = {k: np.nan for k in HUMAN_TO_NHANES.keys()}
    for label, human_key in LABEL_STARTS.items():
        allow_count = (human_key == "rbc")
        val = _grab_after_label(lines_lc, label, allow_count_words=allow_count, lookahead=5)
        if val is not None:
            result[human_key] = float(val)

    # Pass 2: strict/lenient for anything still missing
    for human_key, syns in HUMAN_PATTERNS.items():
        if pd.notna(result.get(human_key, np.nan)):
            continue
        hint = UNIT_HINTS_HUMAN.get(human_key, {"units": [], "range": (-1e9, 1e9)})
        val = _strict_value(text_lc, syns, hint["units"], hint["range"])
        if val is None:
            val = _lenient_value(lines_lc, syns, hint["range"])
        if val is not None:
            result[human_key] = float(val)

    # Diagnostics (optional)
    if st.session_state.get("debug_parser", False):
        diag = [{"marker": k, "value": result[k], "present": pd.notna(result[k])} for k in result]
        st.write("**Parser diagnostics (human markers)**")
        st.dataframe(pd.DataFrame(diag), use_container_width=True)

        TOKENS = ["glucose","hdl","ldl","trig","triglycerides","creatinine","bun","sodium","potassium",
                  "chloride","ast","alt","albumin","protein","bilirubin","vitamin","ferritin",
                  "hemoglobin","hgb","hematocrit","hct","mcv","mch","mchc","rdw"]
        previews = [{"line#": i, "line": ln[:220]}
                    for i, ln in enumerate(lines_lc) if any(t in ln for t in TOKENS)][:25]
        with st.expander("Lines containing common tokens (first 25)"):
            st.dataframe(pd.DataFrame(previews), use_container_width=True)

    return pd.DataFrame([result])

def human_to_nhanes_row(df_human: pd.DataFrame) -> pd.DataFrame:
    out = {code: np.nan for code in HUMAN_TO_NHANES.values()}
    if df_human is None or df_human.empty:
        return pd.DataFrame([out])
    row = df_human.iloc[0]
    for human_key, code in HUMAN_TO_NHANES.items():
        out[code] = row.get(human_key, np.nan)
    return pd.DataFrame([out])

def _remap_for_model_from_nhanes(nhanes_df: pd.DataFrame, present_targets: list[str]) -> pd.DataFrame:
    base = nhanes_df.iloc[0] if (nhanes_df is not None and not nhanes_df.empty) else pd.Series()
    vitd_val = base.get("LBXVIDMS", np.nan)
    ferr_val = base.get("LBXFER",   np.nan)

    out = {}
    for t in present_targets:
        if t in base.index:
            out[t] = base.get(t, np.nan); continue
        if t in VITD_CANDIDATES:
            out[t] = vitd_val; continue
        if t in FERRITIN_CANDIDATES:
            out[t] = ferr_val; continue
        out[t] = np.nan
    return pd.DataFrame([out])

# ======================= Hard blocklists & filters ======================
# ======================= Hard blocklists & filters (v3) ======================
# ======================= Hard blocklists & filters (v4) ======================
import unicodedata

def _normalize_series(s: pd.Series) -> pd.Series:
    if s is None:
        return pd.Series([], dtype=str)
    s = s.astype(str)
    s = s.fillna("")
    # Unicode → ASCII-ish, compress whitespace, lowercase
    s = s.map(lambda x: unicodedata.normalize("NFKC", x))
    s = s.str.replace("\u00A0", " ", regex=False)   # nbsp
    s = s.str.replace("\u00AD", "", regex=False)    # soft hyphen
    s = s.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    return s

# Alcohol (same as before)
ALCOHOL_PAT = re.compile(
    r"\b("
    r"beer|ale|lager|stout|ipa|cider|mead|malt\s+beverage|alcoholic\s+malt\s+beverage|"
    r"wine|red\s+wine|white\s+wine|ros[eé]|champagne|prosecco|port|sherry|vermouth|sangria|"
    r"vodka|whiskey|whisky|bourbon|rye|rum|tequila|mezcal|gin|brandy|cognac|liqueur|schnapps|"
    r"jaeger|jäger|jager|jagerbomb|jägerbomb|alexander|"
    r"cocktail|mixed\s*drink|martini|manhattan|negroni|old\s*fashioned|margarita|paloma|mojito|"
    r"daiquiri|gimlet|cosmopolitan|cosmo|mule|moscow\s*mule|spritz|aperol\s*spritz|"
    r"long\s*island\s*iced\s*tea|white\s*russian|black\s*russian|kamikaze|orange\s*blossom|"
    r"tom\s*collins|whiskey\s*sour|amaretto\s*sour|pi[nñ]a\s*colada|mai\s*tai|mint\s*julep"
    r")\b", re.I,
)

# Brand-heavy cereals & candy
BRAND_JUNK = re.compile(
    r"\b("
    r"cheerios|honey\s+nut\s+cheerios|multigrain\s+cheerios|frosted\s+cheerios|berry\s+burst\s+cheerios|"
    r"kix|honey\s+kix|berry\s+berry\s+kix|lucky\s+charms|wheaties|life(\b|[^a-z])|alpha[-\s]*bits|quisp|"
    r"crispix|king\s+vitaman|frosty\s*o'?s|oh'?s(\b|[^a-z])|cracklin'?[-\s]*oat[-\s]*bran|basic\s*4|"
    r"chex(\b|[^a-z])|rice\s+chex|corn\s+chex|wheat\s+chex|chex\s+cinnamon|corn\s+pops|golden\s+crisp|"
    r"fruity\s+pebbles|cocoa\s+pebbles|cocoa\s+krispies|fiber\s*one(\s+caramel\s+delight|\s+honey\s+clusters)?|"
    r"fruit\s*&\s*fibre|fruit\s+and\s+fibre|product\s+19|nature'?s\s+path|optimum|post\b|kellogg'?s|general\s+mills|quaker\b|malt[-\s]*o[-\s]*meal|"
    r"skittles|butterfinger|baby\s+ruth|reese'?s\s+pieces"
    r")\b", re.I,
)

# Infant/baby products
INFANT_PAT = re.compile(
    r"\b("
    r"infant\s*formula|formula\b|enfamil|pediatric|toddler|baby\s*food|"
    r"baby\b.*(puffs|snack|finger\s*food)|puff[s]?\b.*baby"
    r")\b", re.I,
)

# Pure fats & fat-heavy spreads/oils & whipped creams
FATS_PAT = re.compile(
    r"\b("
    r"butter|ghee|clarified\s*butter|butter[-\s]*oil\s*blend|butter[-\s]*margarine\s*blend|"
    r"shortening|lard|animal\s*fat|drippings|table\s*fat|"
    r"coconut\s*oil|coconut\s*cream|whipped\s*cream\b|cream,\s*light,\s*whipped|cream\s+substitute"
    r")\b", re.I,
)

# Dry/powdered dairy (e.g., milk, dry)
DRY_DAIRY_PAT = re.compile(
    r"\b(milk|cream|yogurt|kefir|buttermilk)\b.*\b(dry|powder(?:ed)?)\b", re.I,
)

# Breaded/coated items
COATED_FRIED_PAT = re.compile(
    r"\b(coated|breaded|battered)\b.*\b(baked|broiled|fried)\b", re.I,
)

# Dried fruit sweets (extended list)
DRIED_FRUIT_SWEETS = re.compile(
    r"\b("
    r"(papaya|persimmon|pineapple|banana|apple|peach|apricot|mango|cherry|cranberr(?:y|ies)|"
    r"raisin[s]?|date[s]?|fig[s]?|pear[s]?|plum[s]?|prune[s]?|blueberr(?:y|ies)|coconut)"
    r")\b.*\b(dried|dehydrated|sweetened|candied)\b", re.I,
)

# Soft drinks, mixes, desserts, sauces/condiments, crackers/pretzels, sweeteners, gelatin/cough drops
UPF_PAT = re.compile(
    r"\b("
    # beverages / energy / sodas
    r"energy\s*drink|energy\s*juice\s*drink|juice\s*drink|beverage\b|ocean\s*spray|cran[-\s]*energy|sobe|mona\s*vie|monavie|vitamin\s*water|"
    r"gatorade|powerade|monster|red\s*bull|rockstar|prime\s*hydration|5[-\s]?hour\s*energy|"
    r"soft\s*drink|soda|cola|diet\s*(soda|cola|soft\s*drink)|zero[-\s]*sugar\s*(soda|cola|soft\s*drink)|sugar[-\s]*free\s*(soda|cola|soft\s*drink)|"
    r"soft\s*drink[, ]*fruit[-\s]*flavor(?:ed)?[, ]*caffeine\s*contain(?:ing)?[, ]*sugar[-\s]*free|"

    # bars / powders / mixes
    r"energy\s*bar|protein\s*bar|meal\s*bar|nutrition(al)?\s*(drink|shake)\s*mix|powder|mix|concentrate|instant\s*(coffee|tea)?|"
    r"clif\s*bar|quest\s*bar|rxbar|kind\s*bar|powerbar|carnation\s+instant\s+breakfast|herbalife|slim\s*fast|slimfast|breakfast\s*bar|snack\s*bar|"

    # desserts/sweets/pastry
    r"beignet|cruller|baked\s*alaska|cake|cupcake|cookie|doughnut|donut|pastry|eclair|cream\s*puff|strudel|fritter|tart|pie|cobbler|"
    r"ice\s*cream|gelato|sundae|frozen\s*yogurt|pudding|custard|tembleque|haupia|harina\s+de\s+maiz\s+con\s+coco|cornmeal\s+coconut\s+dessert|"
    r"fudge|toffee|brittle|praline[s]?|candy\b|confection|"
    r"sprinkles|syrup|maple\s*syrup|molasses|agave|blue\s*agave|honey\b|"
    r"jam|jelly|preserve|marmalade|guava\s*paste|fruit\s*sauce|fruit\s*dessert|"

    # sauces/dips/condiments/gravies/toppings/dressings
    r"sauce|relish|topping|dip\b|dressing|gravy|barbecue\s*sauce|ketchup|catsup|chutney|"

    # crackers/pretzels
    r"cracker|graham|pretzel|"

    # pickles & canned fruit w/ “drained”
    r"pickle|pickles|canned.*drained|frozen.*drained|"

    # baby snacks & cough drops & gelatin
    r"baby\s*food|fruit\s*flavored\s*snack|gelatin|cough\s*drops"
    r")\b", re.I,
)

# Specific soft drink string you flagged
SPECIFIC_SOFT_DRINK = re.compile(
    r"\bsoft\s*drink[, ]*fruit[-\s]*flavor(?:ed)?[, ]*caffeine\s*contain(?:ing)?[, ]*sugar[-\s]*free\b",
    re.I,
)

# Category allow/deny (coarse)
ALLOW_CAT = re.compile(
    r"\b("
    r"protein|meat|seafood|fish|shellfish|poultry|egg|"
    r"vegetable|greens|legume|bean|pulse|mushroom|"
    r"nut|seed|whole\s*grain|grain\b(?!.*(cereal|snack))|"
    r"fruit\b(?!.*(dried|sweetened|candied))|"
    r"dairy\b(?!.*(frozen|sweetened|dessert))|cheese\b(?!.*(sauce|spread))"
    r")\b", re.I,
)
DENY_CAT = re.compile(
    r"\b("
    r"dessert|sweet|candy|cereal|snack|beverage|drink|powder|mix|"
    r"ice\s*cream|yogurt.*frozen|pudding|pastry|sauce|condiment|"
    r"oil|fat|spread|baby|infant|formula"
    r")\b", re.I,
)

def _choose_text_column(df: pd.DataFrame) -> pd.Series:
    for col in ["desc", "description", "name", "food", "canonical"]:
        if col in df.columns:
            return df[col]
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    return df[obj_cols[0]] if obj_cols else pd.Series([""] * len(df))

def _allowed_by_category(row) -> bool:
    cat = str(row.get("category", ""))
    if cat and DENY_CAT.search(cat.lower()):
        return False
    if cat and ALLOW_CAT.search(cat.lower()):
        return True
    # No strong category signal → defer to text patterns
    d = str(row.get("desc", row.get("description", "")))
    dn = unicodedata.normalize("NFKC", d).replace("\u00A0"," ").lower()
    if (ALCOHOL_PAT.search(dn) or UPF_PAT.search(dn) or BRAND_JUNK.search(dn) or
        INFANT_PAT.search(dn) or FATS_PAT.search(dn) or DRIED_FRUIT_SWEETS.search(dn) or
        DRY_DAIRY_PAT.search(dn) or COATED_FRIED_PAT.search(dn) or
        SPECIFIC_SOFT_DRINK.search(dn)):
        return False
    return True

def drop_blocked(df: pd.DataFrame, report_key: str = None) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    # Normalize text + category before matching
    text_raw = _choose_text_column(df)
    text = _normalize_series(text_raw)
    cat  = _normalize_series(df["category"]) if "category" in df.columns else pd.Series([""] * len(df))

    bad = (
        text.str.contains(ALCOHOL_PAT, na=False)
        | text.str.contains(UPF_PAT, na=False)
        | text.str.contains(BRAND_JUNK, na=False)
        | text.str.contains(INFANT_PAT, na=False)
        | text.str.contains(FATS_PAT, na=False)
        | text.str.contains(DRIED_FRUIT_SWEETS, na=False)
        | text.str.contains(DRY_DAIRY_PAT, na=False)
        | text.str.contains(COATED_FRIED_PAT, na=False)
        | text.str.contains(SPECIFIC_SOFT_DRINK, na=False)
    )
    if len(cat) == len(text):
        bad = bad | cat.str.contains(r"alcohol", na=False)

    kept = df.loc[~bad].copy()

    # Category pass (secondary guardrail)
    if "category" in kept.columns and len(kept):
        kept = kept.loc[kept.apply(_allowed_by_category, axis=1)].copy()

    if report_key is not None:
        removed = df.loc[~df.index.isin(kept.index), [*(["category"] if "category" in df.columns else []), text_raw.name]].copy()
        st.caption(f"{report_key}: removed {len(removed)} blocked items")
        if len(removed) > 0:
            with st.expander(f"Show sample removed items from {report_key}"):
                st.dataframe(removed.head(40), use_container_width=True)

    return kept
# =======================================================================
# -------- Strict Whole-Food Mode (optional clamp) --------
WHOLE_FOOD_ALLOW = re.compile(
    r"\b("
    # seafood & organ meats
    r"salmon|sardine|herring|mackerel|trout|anchovy|cod|halibut|porgy|mullet|octopus|squid|"
    r"oyster|mussel|clam|shrimp|scallop|liver|chicken\s+liver|beef\s+liver|heart|"
    # eggs & plain dairy
    r"egg\b|eggs\b|yogurt\b(?!.*(frozen|sweet|vanilla|chocolate))|kefir\b(?!.*(sweet|vanilla|chocolate))|cottage\s+cheese\b(?!.*(sauce|spread))|"
    # leafy greens & vegetables
    r"spinach|kale|collards?|mustard\s+greens|turnip\s+greens|dandelion\s+greens|broccoli|broccoli\s+raab|chinese\s+broccoli|bok\s+choy|"
    r"chard|beet\s+greens|arugula|lettuce|brussels|cauliflower|mushroom|shiitake|oyster\s+mushroom|portobello|enoki|"
    # legumes
    r"lentil|chickpea|garbanzo|black\s+bean|kidney\s+bean|pinto|navy\s+bean|soybean|edamame|tofu|tempeh|"
    # nuts & seeds
    r"almond|walnut|pecan|pistachio|hazelnut|cashew|peanut|sunflower\s+seed|pumpkin\s+seed|sesame\s+seed|chia|flax|hemp|"
    # whole grains
    r"steel[-\s]*cut\s*oats|oat\s+groats?|oats\b|brown\s+rice|wild\s+rice|quinoa|buckwheat|millet|barley|amaranth|sorghum|teff|"
    # fresh, unsweetened fruit (not canned/dried)
    r"blueberr(?:y|ies)|strawberr(?:y|ies)|raspberr(?:y|ies)|blackberr(?:y|ies)|apple\b(?!.*(dried|canned))|pear\b(?!.*(dried|canned))|"
    r"orange\b(?!.*(canned|frozen|drained))|grapefruit|clementine\b(?!.*(canned|frozen|drained))|tangerine\b(?!.*(canned|frozen|drained))|banana\b(?!.*(chips|dried))|"
    r"avocado|tomato\b(?!.*(sauce|ketchup))|pepper\b(?!.*(sauce))|cucumber|carrot|zucchini"
    r")\b", re.I,
)

def apply_strict_whole_foods(df: pd.DataFrame, report_key: str = None) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    text = _normalize_series(_choose_text_column(df))
    keep = text.str.contains(WHOLE_FOOD_ALLOW, na=False)
    kept = df.loc[keep].copy()
    if report_key is not None:
        st.caption(f"{report_key}: strict mode kept {len(kept)}/{len(df)} items")
        if len(kept) < len(df):
            with st.expander(f"Show a few removed by strict mode"):
                removed = df.loc[~keep, [*(["category"] if "category" in df.columns else []), _choose_text_column(df).name]].copy()
                st.dataframe(removed.head(40), use_container_width=True)
    return kept

# =======================================================================


# ===================== Ranges, Model Loading, Scoring ====================

RANGES = {
    "LBXSGL": (70, 99),
    "LBXSCH": (100, 199),
    "LBDHDL": (40, 90),
    "LBDLDL": (0, 100),
    "LBXSTR": (0, 150),
    "LBXSUA": (3.5, 7.2),
    "LBXSCR": (0.6, 1.3),
    "LBXSBU": (7, 20),
    "LBXSCA": (8.6, 10.2),
    "LBXSNA": (135, 145),
    "LBXSKSI": (3.5, 5.1),
    "LBXCLSI": (98, 107),
    "LBXSAPSI": (22, 29),   # NOTE: kept to match your notebook configuration
    "LBXAST": (0, 40),
    "LBXALT": (0, 44),
    "LBXSAL": (3.4, 5.4),
    "LBXTP": (6.0, 8.3),
    "LBXTB": (0.1, 1.2),
    "LBXHGB": (13.5, 17.5),
    "LBXHCT": (38.8, 50.0),
    "LBXRBCSI": (4.5, 5.9),
    "LBXMCVSI": (80, 100),
    "LBXMCHSI": (27, 33),
    "LBXMCHCSI": (32, 36),
    "LBXRDW": (11.5, 14.5),
    "LBXVIDMS": (30, 60),
    "LBXFER": (30, 300),
}

def _target_weights_from_user(y_user: np.ndarray, present_targets: list[str]) -> np.ndarray:
    """
    Weight markers by how far the user's value is from the healthy band.
    Inside range -> weight 1. Outside -> 1 + beta * normalized distance.
    """
    beta = 3.0  # prioritize out-of-range markers
    w = np.ones(len(present_targets), dtype=float)
    for k, t in enumerate(present_targets):
        lo, hi = RANGES.get(t, (None, None))
        if lo is None or hi is None:
            continue
        y = float(y_user[k])
        span = max(hi - lo, 1e-6)
        if y < lo:
            w[k] = 1.0 + beta * (lo - y) / span
        elif y > hi:
            w[k] = 1.0 + beta * (y - hi) / span
        else:
            w[k] = 1.0
    # normalize so total weight ≈ #targets
    w *= (len(present_targets) / max(w.sum(), 1e-6))
    return w

def reward_from_ranges_weighted(y_pred: np.ndarray,
                                target_list: list[str],
                                weights: np.ndarray) -> np.ndarray:
    """
    Like the original reward but each target has a weight.
    """
    n = y_pred.shape[0]
    total = np.zeros(n, dtype=float)
    wsum = max(weights.sum(), 1e-6)
    for k, t in enumerate(target_list):
        lo, hi = RANGES.get(t, (None, None))
        if lo is None or hi is None:
            continue
        yp = y_pred[:, k]
        inside = (yp >= lo) & (yp <= hi)
        score = np.where(inside, 1.0, 0.0)
        span = max(hi - lo, 1e-6)
        dist = np.where(yp < lo, (lo - yp)/span, np.where(yp > hi, (yp - hi)/span, 0.0))
        score -= dist
        total += weights[k] * score
    return total / wsum

@st.cache_data(show_spinner=False)
def _load_meta_scaler_models():
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    scaler = joblib.load(SCALER_PATH)
    present_targets = [t for t in meta.get("targets_present", [])]
    nutrient_cols   = meta.get("nutrient_cols", [])
    return meta, scaler, present_targets, nutrient_cols

def _load_models_dict(present_targets: list[str]) -> dict[str, object]:
    models = {}
    for t in present_targets:
        p = MODELDIR / f"lgbm_{t}.joblib"
        if p.exists():
            models[t] = joblib.load(p)
    return models

BASELINE_NUTR_FROM_LABS = PROC / "PREDICTED_NUTRIENTS_FROM_JAKE_LABS.parquet"

def _load_baseline_vec(nutrient_cols: list[str]) -> np.ndarray:
    if BASELINE_NUTR_FROM_LABS.exists():
        base_n = pd.read_parquet(BASELINE_NUTR_FROM_LABS)
        vec = np.zeros((1, len(nutrient_cols)), dtype=float)
        for i, c in enumerate(nutrient_cols):
            if c in base_n.columns:
                try: vec[0, i] = float(base_n.iloc[0][c])
                except Exception: vec[0, i] = 0.0
        st.caption(f"Baseline nutrients: loaded from {BASELINE_NUTR_FROM_LABS.name}")
        return vec
    st.caption("Baseline nutrients: file not found → using zeros (directional only)")
    return np.zeros((1, len(nutrient_cols)), dtype=float)

def _build_food_matrix(foods: pd.DataFrame, nutrient_cols: list[str]) -> np.ndarray:
    X = np.zeros((len(foods), len(nutrient_cols)), dtype=float)
    for j, c in enumerate(nutrient_cols):
        if c in foods.columns:
            X[:, j] = pd.to_numeric(foods[c], errors="coerce").fillna(0.0).to_numpy()
    return X

def _canon_desc(s: str) -> str:
    t = re.sub(r"\s+", " ", str(s)).strip().lower()
    t = re.sub(r",?\s*ns as to.*$", "", t)
    t = re.sub(r"\s*\(.*?\)$", "", t)
    # Normalize common beverage qualifiers so they dedupe better even if any slip through
    t = re.sub(r"\b(iced|hot|nonfat|flavored|decaf(?:feinated)?|regular|with.*|and.*)$", "", t).strip()
    return t

def _root_key(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*\(.*?\)", "", s)
    # collapse brands/qualifiers to families
    if re.search(r"\b(coffee|espresso|latte|cappuccino|mocha|macchiato|americano|cafe|café)\b", s):
        return "coffee"
    if re.search(r"\b(tea|matcha|chai|mate)\b", s):
        return "tea"
    if re.search(
        r"\b("
        r"cereal|flakes|bran|muesli|crisp(y)?\s*rice|corn\s*bursts|corn\s*flakes|"
        r"special\s*k|product\s*19|cap'?n\s*crunch|crunch\s*berries|"
        r"total(\s|\b)|malt[-\s]*o[-\s]*meal|quaker(\s|\b)"
        r")\b", s):
        return "cereal"
    if re.search(r"\b(bar|energy\s*bar|protein\s*bar|meal\s*bar|powerbar|clif|quest|rxbar|kind)\b", s):
        return "bar"
    if re.search(r"\b(energy\s*drink|juice\s*drink|ocean\s*spray|cran[-\s]*energy|sobe|monavie|beverage)\b", s):
        return "upf_beverage"
    if re.search(r"\b(meatless|meat\s*substitute|vegetarian\b.*(fillet|patty|burger)|imitation|fish\s*stick)\b", s):
        return "imitation_meat"
    if re.search(r"\b(gravy)\b", s):
        return "gravy/sauce"
    return s.split(",")[0].strip()

# ---------- Nutrient penalty (sugar/sat-fat penalty, fiber bonus) ----------
def _guess_col(cols, *needles):
    need = [n.lower() for n in needles]
    for c in cols:
        cl = c.lower()
        if all(n in cl for n in need):
            return c
    return None

def nutrient_penalty_vector(foods: pd.DataFrame) -> np.ndarray:
    """
    Per-food penalty: +added sugar, +total sugar, +sat fat, minus fiber.
    Stronger weights to prevent desserts/UPFs from bubbling up.
    """
    cols = list(foods.columns)

    def _guess_col(cols, *needles):
        need = [n.lower() for n in needles]
        for c in cols:
            cl = c.lower()
            if all(n in cl for n in need):
                return c
        return None

    add_sugar = _guess_col(cols, "add", "sugar") or _guess_col(cols, "nutr", "add", "sugar")
    tot_sugar = _guess_col(cols, "total", "sugar") or _guess_col(cols, "nutr", "sugar")
    sat_fat   = _guess_col(cols, "sat", "fat") or _guess_col(cols, "fa", "sat")
    fiber     = _guess_col(cols, "fiber") or _guess_col(cols, "dfib")

    def _col(c):
        if c and c in foods.columns:
            return pd.to_numeric(foods[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return np.zeros(len(foods), dtype=float)

    add_sug = _col(add_sugar)
    sug     = _col(tot_sugar)
    sat     = _col(sat_fat)
    fib     = _col(fiber)

    # Heavier penalty (per 100g):
    # 25g added sugar → 3.0 penalty; 20g total sugar → 1.6; 10g sat fat → 0.8; 10g fiber → -0.3 bonus
    penalty = 0.12 * np.maximum(add_sug, 0) + 0.08 * np.maximum(sug, 0) + 0.08 * np.maximum(sat, 0) - 0.03 * np.maximum(fib, 0)
    return penalty


# ---------- Labs-aware scoring (dynamic to PDF) ----------
def _vector_from_labs(labs_df: pd.DataFrame,
                      present_targets: list[str],
                      base_pred: np.ndarray) -> np.ndarray:
    """
    Build vector y_user aligned to model targets; fall back to base_pred when missing.
    """
    y = np.zeros(len(present_targets), dtype=float)
    row = labs_df.iloc[0] if (labs_df is not None and not labs_df.empty) else pd.Series()
    for k, t in enumerate(present_targets):
        v = row.get(t, np.nan)
        y[k] = float(v) if pd.notna(v) else float(base_pred[0, k])
    return y

def score_foods_dynamic_to_labs(foods: pd.DataFrame,
                                scaler,
                                models: dict[str, object],
                                present_targets: list[str],
                                nutrient_cols: list[str],
                                labs_aligned_df: pd.DataFrame,   # DF keyed exactly by present_targets
                                batch_size: int,
                                top_k: int) -> pd.DataFrame:
    if foods is None or foods.empty:
        return foods

    # Build matrices
    X_food = _build_food_matrix(foods, nutrient_cols)
    base_vec = _load_baseline_vec(nutrient_cols)

    # Base prediction (1 x T)
    base_scaled = scaler.transform(base_vec)
    base_pred = np.column_stack([models[t].predict(base_scaled) for t in present_targets])

    # User labs vector + weights
    y_user = _vector_from_labs(labs_aligned_df, present_targets, base_pred)  # (T,)
    weights = _target_weights_from_user(y_user, present_targets)              # (T,)
    r_user  = reward_from_ranges_weighted(y_user.reshape(1, -1), present_targets, weights)[0]

    # Nutrient penalties (per food)
    penal = nutrient_penalty_vector(foods)

    # Batch: marginal effects then apply to user labs
    n = len(foods)
    scores = np.zeros(n, dtype=float)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        add_scaled = scaler.transform(base_vec + X_food[start:end])
        add_pred   = np.column_stack([models[t].predict(add_scaled) for t in present_targets])

        delta = add_pred - base_pred                      # (batch, T)
        y_new = y_user.reshape(1, -1) + delta             # (batch, T)
        r_new = reward_from_ranges_weighted(y_new, present_targets, weights)  # (batch,)
        scores[start:end] = r_new - r_user - penal[start:end]                 # subtract penalties

    F = foods.copy()
    F["_score"] = scores
    # existing dedupe helpers
    if "desc" in F.columns:
        F["_canon"] = F["desc"].astype(str).map(_canon_desc)
        F["_root"]  = F["desc"].astype(str).map(_root_key)
    else:
        first_text = next((c for c in F.columns if F[c].dtype == "object"), F.columns[0])
        F["_canon"] = F[first_text].astype(str).map(_canon_desc)
        F["_root"]  = F[first_text].astype(str).map(_root_key)

    # two-stage dedupe
    F1 = (F.sort_values("_score", ascending=False)
            .groupby("_canon", as_index=False)
            .head(1))
    F2 = (F1.sort_values("_score", ascending=False)
            .groupby("_root", as_index=False)
            .head(1)
            .sort_values("_score", ascending=False)
            .reset_index(drop=True))

    return F2.head(top_k)

# ================================= App Flow ==============================
tab_pdf, = st.tabs(["📄 Upload Lab PDF"])

with tab_pdf:
    st.subheader("Step 1 · Upload your lab PDF")
    up = st.file_uploader("PDF file", type=["pdf"])
    if up is not None:
        pdf_bytes = up.read()
        st.success("PDF received. Parsing…")

        # Parse HUMAN names first (line-start + robust fallbacks)
        human_df = parse_pdf_to_human(pdf_bytes)
        st.write("**Parsed labs (human-readable keys):**")
        st.dataframe(human_df, use_container_width=True)

        # Map to NHANES-coded row (for transparency)
        nhanes_df = human_to_nhanes_row(human_df)
        st.write("**Mapped to NHANES codes (for inspection):**")
        st.dataframe(nhanes_df, use_container_width=True)

        # Load model metadata
        meta, scaler, present_targets, nutrient_cols = _load_meta_scaler_models()

        # Align labs to exactly the model's present_targets (order & aliasing)
        labs_df = _remap_for_model_from_nhanes(nhanes_df, present_targets)
        found = int(labs_df.notna().sum(axis=1).iloc[0]); needed = len(labs_df.columns)
        st.info(f"Parsed {found} of {needed} model targets from this PDF.")

        # Foods (load and pre-filter)
        st.subheader("Step 2 · Score foods (labs-aware, weighted)")
        foods = load_foods_clean()
        st.caption(f"Foods loaded: {len(foods)}")

        # HARD BLOCKLIST BEFORE SCORING
        foods = drop_blocked(foods, report_key="Pre-score filter")

        # Load models
        with st.spinner("Loading models…"):
            models = _load_models_dict(present_targets)
        loaded = len(models)
        missing_models = [t for t in present_targets if t not in models]
        st.caption(f"Models loaded: {loaded}/{len(present_targets)}")
        if missing_models:
            with st.expander("Models missing (not found on disk)"):
                st.code("\n".join(missing_models), language="text")

# ---------- Score (labs-aware + weights + sugar penalty) ----------
        with st.spinner("Scoring foods (marginal lab deltas applied to your labs)…"):
            t0 = time.time()

            # 1) Score a big pool so we can backfill after filters
            POOL = min(max(top_k * 8, top_k + 200), 3000)  # cap keeps UI snappy
            pool_all = score_foods_dynamic_to_labs(
                foods=foods,
                scaler=scaler,
                models=models,
                present_targets=present_targets,
                nutrient_cols=nutrient_cols,
                labs_aligned_df=labs_df,   # the “Labs aligned to model targets” DF
                batch_size=batch_size,
                top_k=POOL                  # important: large pool here
            )
            dt = time.time() - t0

        # ---------- HARD BLOCKLIST AFTER SCORING (belt-and-suspenders) ----------
        post_pool = drop_blocked(pool_all, report_key="Post-score filter")
        if strict_mode:
            post_pool = apply_strict_whole_foods(post_pool, report_key="Post-score strict")

        # Final cut to requested top_k
        recs = post_pool.sort_values("_score", ascending=False).head(top_k)

        # If still short, automatically expand the pool once and try again
        if len(recs) < top_k:
            # Only try once; double the pool and cap by total available foods
            MORE_POOL = min(max(POOL * 2, top_k * 15, top_k + 1000), len(foods))
            if MORE_POOL > POOL:
                with st.spinner(f"Backfilling recommendations (expanding pool to {MORE_POOL})…"):
                    pool_all_more = score_foods_dynamic_to_labs(
                        foods=foods,
                        scaler=scaler,
                        models=models,
                        present_targets=present_targets,
                        nutrient_cols=nutrient_cols,
                        labs_aligned_df=labs_df,
                        batch_size=batch_size,
                        top_k=MORE_POOL
                    )
                    post_more = drop_blocked(pool_all_more, report_key="Post-score filter (2nd pass)")
                    if strict_mode:
                        post_more = apply_strict_whole_foods(post_more, report_key="Post-score strict (2nd pass)")
                    recs = post_more.sort_values("_score", ascending=False).head(top_k)

        # Guardrail if filters are too strict
        if recs.empty:
            st.warning("No foods left after filters. Consider loosening filters or disabling Strict Whole-Food Mode.")
            st.stop()

        st.success(f"Done in {dt:.1f}s")
        st.write("**Top foods (deduped; labs-aware scoring):**")
        show_cols = [c for c in ["category", "desc", "_score"] if c in recs.columns]
        st.dataframe(recs[show_cols].style.format({"_score": "{:.6f}"}), use_container_width=True)

        # Download
        out_path = PROC / "APP_RECS_TOP.csv"
        recs.rename(columns={"_score":"score"}).to_csv(out_path, index=False)
        st.download_button(
            "Download CSV",
            data=recs.to_csv(index=False).encode("utf-8"),
            file_name="food_recommendations.csv",
            mime="text/csv"
        )

        # Quick diagnostic for dynamics
        try:
            # reconstruct y_user & weights for display
            base_vec = _load_baseline_vec(nutrient_cols)
            base_scaled = scaler.transform(base_vec)
            base_pred = np.column_stack([models[t].predict(base_scaled) for t in present_targets])
            y_user = _vector_from_labs(labs_df, present_targets, base_pred)
            weights = _target_weights_from_user(y_user, present_targets)
            st.caption(f"Markers used: {np.sum(~np.isnan(labs_df.iloc[0].values))}/{len(present_targets)} "
                       f"| mean weight={weights.mean():.2f} | max weight={weights.max():.2f}")
        except Exception:
            pass

        st.caption("Note: image-only PDFs need OCR. Parser is robust to portal glue text and page footers.")

