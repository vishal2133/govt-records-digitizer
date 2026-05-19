import os
import io
import json
import base64
import pandas as pd
import time
from openai import OpenAI
from PIL import Image
from rapidfuzz import fuzz
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, field

# ============================================================
# ✏️  ONLY EDIT THIS SECTION
# ============================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")                       # ← paste your OpenAI key here

IMAGE_FOLDER   = r"VOL-1\400040_1_400"          # ← images folder (Windows path)
OUTPUT_FILE    = "birth_records_output.xlsx"    # ← output Excel file name
BATCH_SIZE     = 5                              # ← 5 for testing, 102 for full run

# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class Config:
    OPENAI_API_KEY: str          = OPENAI_API_KEY
    IMAGE_FOLDER: str            = IMAGE_FOLDER
    OUTPUT_FILE: str             = OUTPUT_FILE
    BATCH_SIZE: int              = BATCH_SIZE
    CROPS_FOLDER: str            = "name_crops"   # auto-created folder for cropped images

    VISION_MODEL: str            = "gpt-4o"
    TEXT_MODEL: str              = "gpt-4o-mini"

    MAX_RETRIES: int             = 3
    RETRY_DELAY: float           = 2.0

    MATCH_NAME_THRESHOLD: int    = 85
    MATCH_FATHER_THRESHOLD: int  = 80
    MATCH_PLACE_THRESHOLD: int   = 75

    SKIP_IMAGES: List[str]       = field(default_factory=lambda: [
        "IMG-1.jpeg",
        "IMG-52.jpeg",
    ])

    # Only non-name fields are transliterated (names become images)
    TRANSLITERATE_FIELDS: List[str] = field(default_factory=lambda: [
        "father_occupation", "father_nationality", "father_religion",
        "mother_occupation", "mother_nationality", "mother_religion",
        "place_of_birth", "permanent_address", "permanent_address_mother",
        "attended_by", "remarks"
    ])

CONFIG = Config()

# ============================================================
# COLUMN MAP
# childs_name / father_name / mother_name → embedded images
# all other columns → normal text
# ============================================================

EXCEL_COLUMNS = {
    "sno":                      "S.No.",
    "registration_date":        "Registration Date",
    "birth_date":               "Birth Date",
    "sex":                      "Sex",
    "childs_name":              "Child's Name",           # ← image
    "place_of_birth":           "Place of Birth",
    "permanent_address":        "Permanent Address",
    "father_name":              "Father's Name",          # ← image
    "father_literacy":          "Father's Literacy",
    "father_occupation":        "Father's Occupation",
    "father_nationality":       "Father's Nationality",
    "father_religion":          "Father's Religion",
    "mother_name":              "Mother's Name",          # ← image
    "mother_literacy":          "Mother's Literacy",
    "mother_occupation":        "Mother's Occupation",
    "mother_nationality":       "Mother's Nationality",
    "mother_religion":          "Mother's Religion",
    "age_of_mother":            "Age of Mother (Marriage)",
    "total_living_children":    "Total Living Children",
    "stillborn":                "Stillborn",
    "order_of_birth":           "Order of Birth",
    "type_of_attention":        "Type of Attention at Delivery",
    "attended_by":              "Attendant Name",
    "registration_no":          "Registration No.",
    "permanent_address_mother": "Permanent Address (Mother)",
    "remarks":                  "Remarks",
}

# These 3 will have images instead of text in Excel
NAME_IMAGE_FIELDS = ["childs_name", "father_name", "mother_name"]

# ============================================================
# STATS
# ============================================================

@dataclass
class PipelineStats:
    total_images: int               = 0
    successful_extractions: int     = 0
    failed_extractions: int         = 0
    skipped_images: int             = 0
    total_records_extracted: int    = 0
    total_transliterations: int     = 0
    transliteration_cache_hits: int = 0
    unique_texts_transliterated: int= 0
    duplicate_groups: int           = 0
    api_calls: int                  = 0
    name_crops_saved: int           = 0
    errors: List[Dict]              = field(default_factory=list)

    def log_error(self, image_file: str, error_msg: str):
        self.errors.append({
            "image": image_file,
            "error": error_msg,
            "timestamp": datetime.now().isoformat()
        })

STATS = PipelineStats()

# ============================================================
# OPENAI CLIENT
# ============================================================

client = OpenAI(api_key=CONFIG.OPENAI_API_KEY)

# ============================================================
# HELPERS
# ============================================================

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def clean_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "")
    return text.strip()

def call_vision(image_path: str, prompt: str, retry: int = 0) -> str:
    try:
        STATS.api_calls += 1
        b64 = encode_image(image_path)
        res = client.chat.completions.create(
            model=CONFIG.VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                        "detail": "high"
                    }}
                ]
            }],
            temperature=0,
            max_tokens=3000
        )
        return res.choices[0].message.content
    except Exception as e:
        if retry < CONFIG.MAX_RETRIES:
            wait = CONFIG.RETRY_DELAY * (2 ** retry)
            print(f"  ⚠️  Retrying in {wait}s ({str(e)[:50]})")
            time.sleep(wait)
            return call_vision(image_path, prompt, retry + 1)
        print(f"  ❌ Vision failed: {str(e)[:80]}")
        return ""

def call_text(prompt: str, retry: int = 0) -> str:
    try:
        STATS.api_calls += 1
        res = client.chat.completions.create(
            model=CONFIG.TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=1500
        )
        return res.choices[0].message.content
    except Exception as e:
        if retry < CONFIG.MAX_RETRIES:
            time.sleep(CONFIG.RETRY_DELAY * (2 ** retry))
            return call_text(prompt, retry + 1)
        return ""

def natural_sort_key(fname: str):
    import re
    parts = re.split(r'(\d+)', fname)
    return [int(p) if p.isdigit() else p.lower() for p in parts]

# ============================================================
# OCCUPATION NORMALIZER
# Maps Hindi occupation terms → standardized English output
# Add more mappings here if new terms appear in the dataset
# ============================================================

OCCUPATION_MAP = {
    # Jobless / Unemployed
    "shunya":   "Unemployed",
    "शून्य":    "Unemployed",
    "sunya":    "Unemployed",
    "soonya":   "Unemployed",
    "0":        "Unemployed",

    # Service / Job
    "naukri":   "Service",
    "नौकरी":   "Service",
    "naukar":   "Service",
    "job":      "Service",
    "service":  "Service",
    "sarkari":  "Service",      # government job variant

    # Labour / Worker
    "shramik":  "Labour",
    "श्रमिक":  "Labour",
    "shramk":   "Labour",
    "mazdoor":  "Labour",
    "मजदूर":   "Labour",
    "labour":   "Labour",
    "labor":    "Labour",
    "worker":   "Labour",
}

def normalize_occupation(value: str) -> str:
    """
    Converts Hindi or transliterated occupation terms to
    standardized English: Unemployed / Service / Labour.
    Falls back to the original value if no match found.
    """
    if not value:
        return value
    key = str(value).strip().lower()
    return OCCUPATION_MAP.get(key, value)   # return mapped or original

def apply_occupation_normalization(records: List[Dict]) -> List[Dict]:
    """Apply occupation normalization to father and mother occupation fields."""
    for rec in records:
        for field_name in ("father_occupation", "mother_occupation"):
            val = rec.get(field_name)
            if val:
                rec[field_name] = normalize_occupation(str(val))
    return records

# ============================================================
# EXTRACTION PROMPT
# Returns text fields + bounding boxes (as % of image) for name cells
# ============================================================

EXTRACTION_PROMPT = """You are an expert digitization AI for Indian government birth registers from 1991.

This image is a two-page handwritten Hindi birth register spread (जन्म पंजिका).

YOUR TASKS:
1. Extract every birth record row visible on this page.
2. Translate all Hindi text to English.
3. For the 3 name fields (child, father, mother) ALSO return bounding box coordinates
   as percentages of the FULL image width and height (values between 0.0 and 1.0).

Return ONLY a valid JSON array — one object per birth record. No markdown, no explanation.

Each object must have:
{
  "sno": "serial number",
  "registration_date": "registration date",
  "birth_date": "date of birth (DD.MM.YY format)",
  "sex": "Male or Female",

  "childs_name": "child's name as readable text (best effort)",
  "childs_name_bbox": [x1, y1, x2, y2],

  "place_of_birth": "place of birth in English",
  "permanent_address": "permanent address in English",

  "father_name": "father's name as readable text (best effort)",
  "father_name_bbox": [x1, y1, x2, y2],

  "father_literacy": "e.g. Literate / Illiterate / Primary / Secondary / Graduate",
  "father_occupation": "occupation in English",
  "father_nationality": "e.g. Indian",
  "father_religion": "e.g. Hindu / Muslim / Christian / Sikh",

  "mother_name": "mother's name as readable text (best effort)",
  "mother_name_bbox": [x1, y1, x2, y2],

  "mother_literacy": "e.g. Literate / Illiterate / Primary / Secondary",
  "mother_occupation": "e.g. Housewife / Labour / Service",
  "mother_nationality": "e.g. Indian",
  "mother_religion": "e.g. Hindu / Muslim / Christian / Sikh",
  "age_of_mother": "number",
  "total_living_children": "number",
  "stillborn": "number of stillborn children",
  "order_of_birth": "birth order number",
  "type_of_attention": "e.g. Hospital / Home / Clinic",
  "attended_by": "attendant name or title in English",
  "registration_no": "official registration number",
  "permanent_address_mother": "mother's address if different",
  "remarks": "any remarks in English"
}

BOUNDING BOX RULES:
- [x1, y1, x2, y2] are floats from 0.0 to 1.0 (% of full image size)
- x1,y1 = top-left corner of the name cell
- x2,y2 = bottom-right corner of the name cell
- Add a small margin around the handwriting so letters at edges are not cut off
- If you cannot locate the exact cell → use null for that bbox

GENERAL RULES:
- Return [] if this is a cover / index / blank page
- Do NOT guess missing values → null
- Return ONLY the raw JSON array
"""

# ============================================================
# PHASE 1: EXTRACT TEXT + BOUNDING BOXES
# ============================================================

def extract_from_image(image_path: str) -> List[Dict]:
    fname = os.path.basename(image_path)

    if fname in CONFIG.SKIP_IMAGES:
        STATS.skipped_images += 1
        return []

    file_size_kb = os.path.getsize(image_path) / 1024
    if file_size_kb < 700:
        print(f"  ⏭️  Skipping {fname} ({file_size_kb:.0f} KB — likely blank/cover)")
        STATS.skipped_images += 1
        return []

    raw = call_vision(image_path, EXTRACTION_PROMPT)
    if not raw:
        STATS.failed_extractions += 1
        STATS.log_error(fname, "Empty API response")
        return []

    try:
        data = json.loads(clean_json(raw))
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise ValueError("Not a list")

        STATS.successful_extractions += 1
        STATS.total_records_extracted += len(data)
        return data

    except (json.JSONDecodeError, ValueError) as e:
        STATS.failed_extractions += 1
        STATS.log_error(fname, f"JSON parse: {str(e)[:60]}")
        print(f"  ❌ Parse error: {str(e)[:60]}")
        with open(f"debug_{fname}.txt", "w", encoding="utf-8") as dbg:
            dbg.write(raw)
        return []

# ============================================================
# PHASE 2: CROP NAME IMAGES USING BOUNDING BOXES
# ============================================================

def crop_name_images(image_path: str, records: List[Dict]) -> List[Dict]:
    """
    Uses the bounding boxes returned by GPT-4o to physically crop
    the name handwriting regions from the source image.
    Saves each crop as a JPEG and stores its path in the record dict.
    """
    fname_base = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(CONFIG.CROPS_FOLDER, exist_ok=True)

    try:
        full_img = Image.open(image_path)
        img_w, img_h = full_img.size
    except Exception as e:
        print(f"  ⚠️  Cannot open image for cropping: {e}")
        return records

    for idx, rec in enumerate(records):
        sno = rec.get("sno", idx + 1)

        for field_name in NAME_IMAGE_FIELDS:
            bbox_key  = f"{field_name}_bbox"
            bbox      = rec.get(bbox_key)
            crop_path = None

            if bbox and isinstance(bbox, list) and len(bbox) == 4:
                try:
                    x1_pct, y1_pct, x2_pct, y2_pct = [float(v) for v in bbox]

                    # Convert % → pixels
                    left   = int(x1_pct * img_w)
                    top    = int(y1_pct * img_h)
                    right  = int(x2_pct * img_w)
                    bottom = int(y2_pct * img_h)

                    # Clamp to image bounds
                    left   = max(0,     min(left,   img_w - 1))
                    top    = max(0,     min(top,    img_h - 1))
                    right  = max(left + 5, min(right,  img_w))
                    bottom = max(top  + 5, min(bottom, img_h))

                    # Add small padding so letters at edges aren't clipped
                    PAD    = 8
                    left   = max(0,     left   - PAD)
                    top    = max(0,     top    - PAD)
                    right  = min(img_w, right  + PAD)
                    bottom = min(img_h, bottom + PAD)

                    cropped = full_img.crop((left, top, right, bottom))

                    # Scale up small crops so text is legible in Excel
                    MIN_HEIGHT = 60
                    if cropped.height < MIN_HEIGHT:
                        scale   = MIN_HEIGHT / cropped.height
                        cropped = cropped.resize(
                            (int(cropped.width * scale), int(cropped.height * scale)),
                            Image.LANCZOS
                        )

                    crop_fname = f"{fname_base}_sno{sno}_{field_name}.jpg"
                    crop_path  = os.path.join(CONFIG.CROPS_FOLDER, crop_fname)
                    cropped.save(crop_path, "JPEG", quality=95)
                    STATS.name_crops_saved += 1

                except Exception as e:
                    print(f"    ⚠️  Crop failed [{field_name} sno={sno}]: {e}")

            # Store crop path (None if failed / bbox missing)
            rec[f"{field_name}_crop"] = crop_path

    return records

# ============================================================
# TRANSLITERATION CACHE (for non-name fields)
# ============================================================

class TransliterationCache:
    def __init__(self):
        self.cache: Dict[str, str] = {}
        self.pending: set = set()

    def get(self, text: str) -> Optional[str]:
        if text in self.cache:
            STATS.transliteration_cache_hits += 1
            return self.cache[text]
        return None

    def set(self, text: str, result: str):
        self.cache[text] = result

    def add_pending(self, text: str):
        if text and str(text).strip() and text not in self.cache:
            self.pending.add(str(text).strip())

    def get_pending(self) -> List[str]:
        return list(self.pending)

    def clear_pending(self):
        self.pending.clear()

CACHE = TransliterationCache()

def batch_transliterate(texts: List[str]) -> Dict[str, str]:
    if not texts:
        return {}

    results, uncached = {}, []
    for text in texts:
        cached = CACHE.get(text)
        if cached:
            results[text] = cached
        else:
            uncached.append(text)

    if not uncached:
        return results

    print(f"  🔄 Transliterating {len(uncached)} texts...")

    for i in range(0, len(uncached), 10):
        batch    = uncached[i:i + 10]
        numbered = "\n".join(f"{j+1}. {t}" for j, t in enumerate(batch))
        prompt   = f"""Transliterate these Hindi words into English/Roman script (don't translate meaning).
Example: राम → Ram, कल्याणपुरी → Kalyanpuri, सेवा → Seva
Return ONLY converted lines in same order, one per line, no numbering.

{numbered}"""

        raw = call_text(prompt)
        if not raw:
            for t in batch:
                results[t] = t
            continue

        lines = [l.strip() for l in raw.strip().split("\n") if l.strip()]
        for original, translit in zip(batch, lines):
            translit = translit.lstrip("0123456789.) ")
            CACHE.set(original, translit)
            results[original] = translit
            STATS.total_transliterations += 1

        STATS.unique_texts_transliterated += len(batch)

    return results

# ============================================================
# PROCESS ALL IMAGES
# ============================================================

def process_folder() -> List[Dict]:
    folder = CONFIG.IMAGE_FOLDER
    exts   = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    all_files   = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]
    image_files = sorted(all_files, key=natural_sort_key)[:CONFIG.BATCH_SIZE]
    STATS.total_images = len(image_files)

    print(f"📂 Folder  : {folder}")
    print(f"📊 Images  : {len(image_files)}  (batch = {CONFIG.BATCH_SIZE})\n")

    all_records: List[Dict] = []

    for idx, fname in enumerate(image_files, 1):
        path    = os.path.join(folder, fname)
        size_kb = os.path.getsize(path) / 1024
        print(f"[{idx:>3}/{len(image_files)}] 📷 {fname} ({size_kb:.0f} KB)...", end=" ", flush=True)

        # Step A — extract text + bounding boxes via GPT-4o Vision
        records = extract_from_image(path)

        if records:
            # Step B — crop name cell regions from the original image
            records = crop_name_images(path, records)

            for rec in records:
                if isinstance(rec, dict):
                    # Queue non-name fields for transliteration
                    for f in CONFIG.TRANSLITERATE_FIELDS:
                        val = rec.get(f)
                        if val and str(val).strip() not in ("", "null", "None"):
                            CACHE.add_pending(str(val))
                    rec["_source_file"] = fname
                    all_records.append(rec)

        crops_this = sum(1 for r in records if r.get("childs_name_crop")) if records else 0
        print(f"✓ {len(records)} record(s) | {crops_this} crops" if records else "⏭️  skipped")

    print(f"\n✅ Done — {len(all_records)} records | {STATS.name_crops_saved} name crops saved\n")

    # Transliterate non-name fields
    pending = CACHE.get_pending()
    if pending:
        print(f"🌐 Transliterating {len(pending)} unique texts...")
        batch_transliterate(pending)
        CACHE.clear_pending()

    print("🔤 Applying transliterations...")
    for rec in all_records:
        for f in CONFIG.TRANSLITERATE_FIELDS:
            val = rec.get(f)
            if val:
                rec[f] = CACHE.get(str(val)) or val

    # Normalize occupation fields using the fixed mapping
    print("💼 Normalizing occupation fields (Shunya/Naukri/Shramik → English)...")
    all_records = apply_occupation_normalization(all_records)

    return all_records

# ============================================================
# DUPLICATE DETECTION
# ============================================================

def norm(text) -> str:
    return str(text).lower().strip() if text else ""

def records_match(r1: Dict, r2: Dict) -> bool:
    n1, n2   = norm(r1.get("childs_name")), norm(r2.get("childs_name"))
    d1, d2   = norm(r1.get("father_name")), norm(r2.get("father_name"))
    dob1     = r1.get("birth_date")
    dob2     = r2.get("birth_date")
    p1, p2   = norm(r1.get("place_of_birth")), norm(r2.get("place_of_birth"))

    name_ok  = fuzz.token_sort_ratio(n1, n2)  > CONFIG.MATCH_NAME_THRESHOLD
    dad_ok   = fuzz.token_sort_ratio(d1, d2)  > CONFIG.MATCH_FATHER_THRESHOLD
    place_ok = fuzz.token_sort_ratio(p1, p2)  > CONFIG.MATCH_PLACE_THRESHOLD

    if name_ok and dad_ok and dob1 == dob2:            return True
    if name_ok and dad_ok and not (dob1 and dob2):     return True
    if name_ok and place_ok and not (d1 and d2):       return True
    return False

def link_records(records: List[Dict]) -> List[Dict]:
    print(f"\n🔗 Deduplication — {len(records)} records...")
    linked, used = [], set()

    for i, r1 in enumerate(records):
        if i in used:
            continue
        group = [r1]
        used.add(i)
        for j in range(i + 1, len(records)):
            if j not in used and records_match(r1, records[j]):
                group.append(records[j])
                used.add(j)

        all_keys = list(EXCEL_COLUMNS.keys()) + \
                   [f"{f}_crop" for f in NAME_IMAGE_FIELDS] + ["_source_file"]
        merged = {}
        for key in all_keys:
            for rec in group:
                val = rec.get(key)
                if val is not None and str(val).strip() not in ("", "null", "None"):
                    merged[key] = val
                    break
            else:
                merged[key] = None

        merged["_source_file"] = ", ".join(sorted({g["_source_file"] for g in group}))
        linked.append(merged)
        if len(group) > 1:
            STATS.duplicate_groups += len(group) - 1

    print(f"✅ {len(records)} → {len(linked)} unique  |  Dupes: {STATS.duplicate_groups}")
    return linked

# ============================================================
# EXCEL EXPORT WITH EMBEDDED NAME IMAGES
# ============================================================

def save_to_excel(data: List[Dict]):
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.utils import get_column_letter

    filename   = CONFIG.OUTPUT_FILE
    col_keys   = list(EXCEL_COLUMNS.keys())
    col_headers= list(EXCEL_COLUMNS.values())

    print(f"\n💾 Building Excel → {filename}  ({len(data)} records)")

    wb = Workbook()
    ws = wb.active
    ws.title = "Birth Records"

    # Styles
    hdr_fill = PatternFill("solid", start_color="1F4E79", end_color="1F4E79")
    hdr_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    thin     = Side(border_style="thin", color="BFBFBF")
    border   = Border(left=thin, right=thin, top=thin, bottom=thin)
    alt_fill = PatternFill("solid", start_color="EBF3FB", end_color="EBF3FB")

    # Header row
    for col_idx, header in enumerate(col_headers, 1):
        cell           = ws.cell(row=1, column=col_idx, value=header)
        cell.fill      = hdr_fill
        cell.font      = hdr_font
        cell.border    = border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 35

    # Map name fields → Excel column letters (for image anchoring)
    name_col_letters = {}
    for field_name in NAME_IMAGE_FIELDS:
        if field_name in col_keys:
            name_col_letters[field_name] = get_column_letter(col_keys.index(field_name) + 1)

    IMAGE_ROW_H = 58    # row height (pixels) when an image is embedded

    # Data rows
    for row_idx, rec in enumerate(data, 2):
        has_image = False
        row_fill  = alt_fill if row_idx % 2 == 0 else None

        # Write text cells
        for col_idx, field_name in enumerate(col_keys, 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font      = Font(name="Arial", size=9)
            cell.border    = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if row_fill:
                cell.fill = row_fill

            if field_name in NAME_IMAGE_FIELDS:
                cell.value = None   # image goes here — leave cell empty
            else:
                val = rec.get(field_name)
                cell.value = val if val not in (None, "null", "None") else None

        # Embed name images
        for field_name in NAME_IMAGE_FIELDS:
            crop_path = rec.get(f"{field_name}_crop")
            if crop_path and os.path.exists(crop_path):
                try:
                    col_letter = name_col_letters.get(field_name)
                    if col_letter:
                        img = XLImage(crop_path)

                        # Scale to fit inside the cell nicely
                        MAX_W = 160
                        MAX_H = IMAGE_ROW_H - 8
                        ratio  = min(MAX_W / img.width, MAX_H / img.height)
                        img.width  = int(img.width  * ratio)
                        img.height = int(img.height * ratio)

                        img.anchor = f"{col_letter}{row_idx}"
                        ws.add_image(img)
                        has_image = True
                except Exception as e:
                    # Fallback to text if embedding fails
                    col_idx_fb = col_keys.index(field_name) + 1
                    ws.cell(row=row_idx, column=col_idx_fb,
                            value=rec.get(field_name, ""))
                    print(f"    ⚠️  Embed failed [{field_name} row {row_idx}]: {e}")

        if has_image:
            ws.row_dimensions[row_idx].height = IMAGE_ROW_H

    # Column widths
    for col_idx, field_name in enumerate(col_keys, 1):
        col_letter = get_column_letter(col_idx)
        if field_name in NAME_IMAGE_FIELDS:
            ws.column_dimensions[col_letter].width = 24
        else:
            max_len = len(col_headers[col_idx - 1])
            for rec in data:
                val = rec.get(field_name)
                if val:
                    max_len = max(max_len, len(str(val)))
            ws.column_dimensions[col_letter].width = min(max_len + 3, 38)

    ws.freeze_panes = "A2"

    try:
        wb.save(filename)
        print(f"✅ Saved : {filename}")
        print(f"   Records         : {len(data)}")
        print(f"   Name crops      : {STATS.name_crops_saved} images embedded")
        print(f"   Crops folder    : ./{CONFIG.CROPS_FOLDER}/")
    except Exception as e:
        print(f"❌ Excel save failed: {e}")
        # CSV fallback
        rows = [{col: rec.get(key) for key, col in EXCEL_COLUMNS.items()} for rec in data]
        pd.DataFrame(rows).to_csv(filename.replace(".xlsx", ".csv"), index=False)
        print(f"   Saved as CSV instead.")

# ============================================================
# SUMMARY
# ============================================================

def print_summary():
    print("\n" + "=" * 55)
    print("📊  PIPELINE SUMMARY")
    print("=" * 55)
    print(f"  Images processed    : {STATS.successful_extractions}/{STATS.total_images}")
    print(f"  Images skipped      : {STATS.skipped_images}")
    print(f"  Failed extractions  : {STATS.failed_extractions}")
    print(f"  Records extracted   : {STATS.total_records_extracted}")
    print(f"  After dedup         : {STATS.total_records_extracted - STATS.duplicate_groups}")
    print(f"  Name crops saved    : {STATS.name_crops_saved}")
    print(f"  Transliterations    : {STATS.total_transliterations}")
    print(f"  Total API calls     : {STATS.api_calls}")
    if STATS.errors:
        print(f"\n  ⚠️  Errors ({len(STATS.errors)}):")
        for e in STATS.errors[:5]:
            print(f"     {e['image']}: {e['error'][:55]}")
    print("=" * 55)

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    print("🚀  Birth Records OCR  |  GPT-4o  |  Name columns → embedded images")
    print("=" * 55)
    print(f"  Folder  : {CONFIG.IMAGE_FOLDER}")
    print(f"  Output  : {CONFIG.OUTPUT_FILE}")
    print(f"  Batch   : {CONFIG.BATCH_SIZE} images")
    print(f"  Crops   : ./{CONFIG.CROPS_FOLDER}/")
    print("=" * 55 + "\n")

    records = process_folder()

    if not records:
        print("❌ No records found. Check folder path and API key.")
    else:
        linked = link_records(records)
        save_to_excel(linked)

    print_summary()
    print("\n✨ Done!")