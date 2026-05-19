import io
import os
import re
import json
import base64
import tempfile
import pandas as pd
import time
from collections import Counter
from openai import OpenAI
from rapidfuzz import fuzz, process as fuzz_process
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

# ============================================================
# ✏️  ONLY EDIT THIS SECTION
# ============================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")      # ← set via environment variable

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

    VISION_MODEL: str            = "gpt-4o"
    TEXT_MODEL: str              = "gpt-4o-mini"

    # Name reading: how many augmented crops to send per name cell (1=off, 3=recommended)
    NAME_VOTE_PASSES: int        = 3
    # Zoom factor applied to cropped name cell before sending to GPT-4o
    NAME_ZOOM_SCALE: int         = 5

    MAX_RETRIES: int             = 3
    RETRY_DELAY: float           = 2.0

    MATCH_NAME_THRESHOLD: int    = 85
    MATCH_FATHER_THRESHOLD: int  = 80
    MATCH_PLACE_THRESHOLD: int   = 75

    SKIP_IMAGES: List[str]       = field(default_factory=lambda: [
        "IMG-1.jpeg",
        "IMG-52.jpeg",
    ])

    # All fields including names are now transliterated to text
    TRANSLITERATE_FIELDS: List[str] = field(default_factory=lambda: [
        "childs_name", "father_name", "mother_name",
        "father_occupation", "father_nationality", "father_religion",
        "mother_occupation", "mother_nationality", "mother_religion",
        "place_of_birth", "permanent_address", "permanent_address_mother",
        "attended_by", "remarks"
    ])

CONFIG = Config()

# ============================================================
# COLUMN MAP — all plain text, no image columns
# ============================================================

EXCEL_COLUMNS = {
    "sno":                      "S.No.",
    "registration_date":        "Registration Date",
    "birth_date":               "Birth Date",
    "sex":                      "Sex",
    "childs_name":              "Child's Name",
    "place_of_birth":           "Place of Birth",
    "permanent_address":        "Permanent Address",
    "father_name":              "Father's Name",
    "father_literacy":          "Father's Literacy",
    "father_occupation":        "Father's Occupation",
    "father_nationality":       "Father's Nationality",
    "father_religion":          "Father's Religion",
    "mother_name":              "Mother's Name",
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
# Shunya → Unemployed | Naukri → Service | Shramik → Labour
# Add more entries here if new terms appear in the dataset
# ============================================================

OCCUPATION_MAP = {
    # Unemployed / Jobless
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
    "sarkari":  "Service",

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
    if not value:
        return value
    return OCCUPATION_MAP.get(str(value).strip().lower(), value)

def apply_occupation_normalization(records: List[Dict]) -> List[Dict]:
    for rec in records:
        for field_name in ("father_occupation", "mother_occupation"):
            val = rec.get(field_name)
            if val:
                rec[field_name] = normalize_occupation(str(val))
    return records

# ============================================================
# EXTRACTION PROMPT — plain text output for all fields
# ============================================================

# ============================================================
# PASS 1 PROMPT — extracts all fields + bounding boxes for name cells
# ============================================================

PASS1_PROMPT = """You are an expert digitization AI for Indian government birth registers from 1991.

This image is ONE HALF of a two-page handwritten Hindi birth register spread (जन्म पंजिका).
The left half contains columns 1–17: S.No., dates, child name, place, address, father info.
The right half contains columns 18–31: mother info, statistics, registration number, remarks.

YOUR TASKS:
1. Extract every birth record row visible in this half-page.
2. Translate ALL Hindi text to English. For names, transliterate to Roman script (best effort).
3. For every name cell (child, father, mother) return a tight bounding box [x1,y1,x2,y2]
   as fractions of THIS image's width and height (0.0–1.0).
4. Return ONLY a valid JSON array — one object per record. No markdown, no explanation.

Each object must include all fields you can see. Fields from the other half will be null:
{
  "sno": "serial number",
  "registration_date": "DD.MM.YY",
  "birth_date": "DD.MM.YY",
  "sex": "Male or Female",
  "childs_name": "child name in Roman script",
  "childs_name_bbox": [x1, y1, x2, y2],
  "place_of_birth": "in English",
  "permanent_address": "in English",
  "father_name": "father name in Roman script",
  "father_name_bbox": [x1, y1, x2, y2],
  "father_literacy": "Literate or Illiterate",
  "father_occupation": "as written",
  "father_nationality": "Indian",
  "father_religion": "Hindu / Muslim / Christian / Sikh",
  "mother_name": "mother name in Roman script",
  "mother_name_bbox": [x1, y1, x2, y2],
  "mother_literacy": "Literate or Illiterate",
  "mother_occupation": "as written",
  "mother_nationality": "Indian",
  "mother_religion": "Hindu / Muslim / Christian / Sikh",
  "age_of_mother": "number",
  "total_living_children": "number",
  "stillborn": "number",
  "order_of_birth": "number",
  "type_of_attention": "Hospital / Home / Clinic",
  "attended_by": "in English",
  "registration_no": "registration number",
  "permanent_address_mother": "if different from father",
  "remarks": "in English"
}

BBOX RULES:
- [x1,y1,x2,y2] are floats 0.0–1.0 relative to THIS half-image
- Make bbox slightly generous so handwriting edges are not clipped
- null if you cannot locate the cell

GENERAL RULES:
- Return [] for blank or index pages
- Use null for missing/illegible values (do NOT guess)
- Return ONLY the raw JSON array
"""

# ============================================================
# PASS 2 PROMPT — reads a single zoomed/enhanced name crop
# ============================================================

PASS2_PROMPT = """This is a zoomed-in, high-contrast crop of ONE handwritten name cell
from a 1991 Indian government birth register (जन्म पंजिका) in Hindi/Devanagari.

The name is a common Indian name (e.g. Ram Kumar, Sunita Devi, Rajesh, Priya, etc.).
Read every letter of the Devanagari handwriting carefully.

Rules:
- Return ONLY the transliterated English name — no JSON, no explanation
- Example outputs: "Ramesh Kumar", "Sunita", "Priya Devi", "Suresh Lal"
- If truly illegible after your best effort → return: ILLEGIBLE
"""

# ============================================================
# HINDI NAME DICTIONARY (500+ common Indian first/last names)
# Used for post-processing fuzzy correction of OCR output
# ============================================================

HINDI_NAMES = [
    # Common male first names
    "Ram","Shyam","Mohan","Sohan","Ramesh","Suresh","Mahesh","Dinesh","Naresh",
    "Rakesh","Rajesh","Mukesh","Ganesh","Umesh","Yogesh","Hitesh","Ritesh",
    "Vijay","Sanjay","Ajay","Uday","Manoj","Anil","Sunil","Kapil","Sahil",
    "Rahul","Rohit","Mohit","Sumit","Amit","Lalit","Shailendra","Virendra",
    "Narendra","Devendra","Rajendra","Surendra","Mahendra","Bhupendra",
    "Arvind","Govind","Pramod","Vinod","Pravin","Navin","Ashwin","Ashok",
    "Alok","Vivek","Deepak","Dipak","Ranjit","Brijesh","Girish","Harish",
    "Manish","Satish","Santosh","Ramchandra","Shivcharan","Omprakash",
    "Jagdish","Ramdas","Sitaram","Ramlal","Shivlal","Bansilal","Chunilal",
    "Babulal","Amarlal","Manohar","Madanlal","Shankarlal","Bhagchand",
    "Prakash","Subhash","Ramkumar","Rajkumar","Amar","Akbar","Hari",
    "Shiv","Bharat","Chandra","Surya","Ravi","Kiran","Pawan","Sawan",
    "Dharam","Dharamvir","Balram","Baldev","Ramdev","Jagdev","Premdev",
    "Satpal","Rampal","Ompal","Dayaram","Shriram","Anand","Prasad",
    "Ajit","Amit","Sumit","Punit","Ranjit","Surjit","Harjit",
    # Common female first names
    "Sunita","Savita","Kavita","Anita","Binita","Vinita","Mamta","Shanta",
    "Kanta","Pushpa","Kamla","Vimla","Nirmla","Bimla","Urmila","Sharmila",
    "Leela","Sheela","Meena","Reena","Seema","Neema","Geeta","Sita",
    "Gita","Rita","Nita","Lata","Priya","Rekha","Usha","Asha","Disha",
    "Nisha","Misha","Pooja","Puja","Ritu","Preeti","Priti","Jyoti",
    "Shweta","Sweeta","Sarita","Smita","Amita","Lalita","Namita","Sumita",
    "Suman","Raman","Kiran","Poonam","Kusum","Shyama","Radha","Durga",
    "Devi","Rani","Kumari","Bai","Wati","Devi","Maya","Saroj","Sushma",
    "Pushpa","Parvati","Saraswati","Lakshmi","Santoshi","Bhagwati",
    "Chameli","Champa","Meenakshi","Shobha","Sobha","Rukmini",
    # Common surnames / last names
    "Kumar","Kumari","Singh","Sharma","Verma","Gupta","Yadav","Prasad",
    "Mishra","Tiwari","Pandey","Shukla","Dwivedi","Trivedi","Chaturvedi",
    "Jha","Sinha","Das","Das","Chauhan","Rajput","Thakur","Rana","Rawat",
    "Negi","Bisht","Joshi","Pant","Bhandari","Pathak","Upadhyay",
    "Srivastava","Srivastva","Agarwal","Agrawal","Bansal","Garg","Mittal",
    "Goyal","Jain","Saxena","Mehta","Patel","Shah","Lal","Kaur",
    "Devi","Bai","Wati","Rani","Devi",
    # Common suffixes
    "Lal","Ram","Das","Nath","Dass","Chand","Pal","Mal","Bhan",
]

def correct_name_fuzzy(name: str, threshold: int = 80) -> str:
    """
    Post-corrects a single extracted name token against the Hindi name dictionary.
    Only corrects tokens that are close enough (above threshold) to a known name.
    Leaves tokens untouched if no close match is found.
    """
    if not name or len(name) < 3:
        return name
    tokens = name.split()
    corrected = []
    for token in tokens:
        if len(token) < 3:
            corrected.append(token)
            continue
        match = fuzz_process.extractOne(token, HINDI_NAMES, scorer=fuzz.ratio)
        if match and match[1] >= threshold:
            corrected.append(match[0])
        else:
            corrected.append(token)
    return " ".join(corrected)

def correct_all_names(records: List[Dict]) -> List[Dict]:
    """Apply fuzzy name correction to all 3 name fields in every record."""
    for rec in records:
        for field_name in ("childs_name", "father_name", "mother_name"):
            val = rec.get(field_name)
            if val and val not in ("ILLEGIBLE", "null", "None"):
                rec[field_name] = correct_name_fuzzy(str(val))
    return records

# ============================================================
# PAGE SPLITTER — splits two-page spread into L and R halves
# Each half has 2× the effective resolution for name cells
# ============================================================

def split_pages(image_path: str) -> Tuple[str, str]:
    """
    The register images are two-page spreads photographed together.
    Split down the middle to give GPT-4o a higher-resolution view
    of each half page. Saves temp files and returns their paths.
    """
    from PIL import Image as PILImage
    img  = PILImage.open(image_path)
    w, h = img.size
    mid  = w // 2

    left_img  = img.crop((0,   0, mid, h))
    right_img = img.crop((mid, 0, w,   h))

    tmp_dir  = tempfile.gettempdir()
    base     = os.path.splitext(os.path.basename(image_path))[0]
    left_path  = os.path.join(tmp_dir, f"{base}_LEFT.jpg")
    right_path = os.path.join(tmp_dir, f"{base}_RIGHT.jpg")

    left_img.save(left_path,  "JPEG", quality=95)
    right_img.save(right_path, "JPEG", quality=95)
    return left_path, right_path

# ============================================================
# IMAGE ZOOM & ENHANCE HELPER (with augmentation variants)
# ============================================================

def zoom_and_enhance(image_path: str, bbox: list,
                     zoom_scale: int = 5,
                     contrast: float = 2.0,
                     sharpness: float = 2.5,
                     angle: float = 0.0) -> Optional[str]:
    """
    Crops the bbox region, upscales, enhances, and optionally rotates.
    Returns base64 JPEG string ready to send to GPT-4o.
    angle: small rotation in degrees to create augmented variants.
    """
    try:
        from PIL import Image as PILImage, ImageEnhance

        img  = PILImage.open(image_path)
        w, h = img.size
        x1, y1, x2, y2 = [float(v) for v in bbox]

        PAD    = 12
        left   = max(0, int(x1 * w) - PAD)
        top    = max(0, int(y1 * h) - PAD)
        right  = min(w, int(x2 * w) + PAD)
        bottom = min(h, int(y2 * h) + PAD)

        if right - left < 20:  right  = min(w, left + 80)
        if bottom - top < 15:  bottom = min(h, top  + 50)

        crop = img.crop((left, top, right, bottom))

        # Upscale
        crop = crop.resize((crop.width * zoom_scale, crop.height * zoom_scale),
                           PILImage.LANCZOS)

        # Optional slight rotation for augmentation
        if angle != 0.0:
            crop = crop.rotate(angle, expand=True,
                               fillcolor=(255, 255, 255) if crop.mode == "RGB" else 255)

        # Enhance
        crop = ImageEnhance.Contrast(crop).enhance(contrast)
        crop = ImageEnhance.Sharpness(crop).enhance(sharpness)
        crop = crop.convert("L")  # grayscale removes paper yellowing

        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode()

    except Exception as e:
        print(f"    ⚠️  Zoom failed: {e}")
        return None

def read_zoomed_name(b64_crop: str) -> str:
    """Send a zoomed crop to GPT-4o and get back just the name text."""
    try:
        STATS.api_calls += 1
        res = client.chat.completions.create(
            model=CONFIG.VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text",      "text": PASS2_PROMPT},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_crop}",
                        "detail": "high"
                    }}
                ]
            }],
            temperature=0,
            max_tokens=60
        )
        result = res.choices[0].message.content.strip()
        # Strip any accidental punctuation/numbering GPT adds
        result = re.sub(r'^[\d\s\.\-\)]+', '', result).strip()
        return result if result else "ILLEGIBLE"
    except Exception as e:
        print(f"    ⚠️  Pass 2 read failed: {e}")
        return ""

def vote_on_name(candidates: List[str]) -> str:
    """
    Given N name readings, pick the best by:
    1. Exact majority vote first.
    2. If no majority, fuzzy-cluster and pick the centroid of the largest cluster.
    """
    real = [c for c in candidates if c and c != "ILLEGIBLE"]
    if not real:
        return "ILLEGIBLE"
    if len(real) == 1:
        return real[0]

    # Exact majority
    counts = Counter(real)
    top, top_n = counts.most_common(1)[0]
    if top_n > 1:
        return top

    # Fuzzy cluster: group names within edit distance 80
    clusters: List[List[str]] = []
    used = set()
    for i, a in enumerate(real):
        if i in used:
            continue
        cluster = [a]
        used.add(i)
        for j, b in enumerate(real):
            if j not in used and fuzz.ratio(a.lower(), b.lower()) >= 80:
                cluster.append(b)
                used.add(j)
        clusters.append(cluster)

    # Pick centroid (shortest string) of largest cluster
    best_cluster = max(clusters, key=len)
    return min(best_cluster, key=len)

def read_name_with_voting(image_path: str, bbox: list,
                          n_passes: int = 3) -> str:
    """
    Generate n_passes augmented crops of the same name cell,
    send each to GPT-4o, then vote to pick the best answer.
    Augmentation variants: base, slight contrast boost, small angle rotation.
    """
    AUGMENTS = [
        {"contrast": 2.0, "sharpness": 2.5, "angle":  0.0},
        {"contrast": 2.5, "sharpness": 3.0, "angle":  3.0},
        {"contrast": 1.8, "sharpness": 2.0, "angle": -3.0},
        {"contrast": 3.0, "sharpness": 2.5, "angle":  0.0},
        {"contrast": 2.0, "sharpness": 3.5, "angle":  5.0},
    ]
    candidates = []
    for aug in AUGMENTS[:n_passes]:
        b64 = zoom_and_enhance(image_path, bbox,
                               zoom_scale=CONFIG.NAME_ZOOM_SCALE,
                               **aug)
        if b64:
            result = read_zoomed_name(b64)
            if result:
                candidates.append(result)
    return vote_on_name(candidates)

# ============================================================
# TWO-PASS EXTRACTION
# Pass 1: full page → all fields + bounding boxes for names
# Pass 2: zoom each name bbox → re-read at high resolution
# ============================================================

NAME_BBOX_FIELDS = [
    ("childs_name",  "childs_name_bbox"),
    ("father_name",  "father_name_bbox"),
    ("mother_name",  "mother_name_bbox"),
]

def _extract_half(half_path: str, original_fname: str) -> List[Dict]:
    """Run Pass 1 + Pass 2 on a single half-page image."""
    raw = call_vision(half_path, PASS1_PROMPT)
    if not raw:
        return []

    try:
        data = json.loads(clean_json(raw))
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise ValueError("Not a list")
    except (json.JSONDecodeError, ValueError) as e:
        print(f"  ❌ Parse error ({original_fname}): {str(e)[:60]}")
        with open(f"debug_{original_fname}.txt", "w", encoding="utf-8") as dbg:
            dbg.write(raw)
        return []

    if not data:
        return []

    n_passes = CONFIG.NAME_VOTE_PASSES
    half_label = os.path.basename(half_path)
    print(f"\n    🔍 Pass 2 — {n_passes}-pass voting ({len(data)} records, {half_label})...")

    for rec in data:
        for name_field, bbox_field in NAME_BBOX_FIELDS:
            bbox = rec.get(bbox_field)
            rec.pop(bbox_field, None)
            if not bbox or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            voted = read_name_with_voting(half_path, bbox, n_passes=n_passes)
            if voted and voted != "ILLEGIBLE":
                rec[name_field] = voted
            elif voted == "ILLEGIBLE":
                rec[name_field] = rec.get(name_field) or "ILLEGIBLE"

    return data


def _merge_halves(left: List[Dict], right: List[Dict]) -> List[Dict]:
    """
    Left half has columns 1-17 (dates, child/father info).
    Right half has columns 18-31 (mother info, stats, registration no).
    Merge by sno; fall back to positional if sno is absent.
    """
    if not right:
        return left
    if not left:
        return right

    right_by_sno: Dict[str, Dict] = {}
    for rec in right:
        sno = str(rec.get("sno", "")).strip()
        if sno:
            right_by_sno[sno] = rec

    merged, matched = [], set()
    for lrec in left:
        sno = str(lrec.get("sno", "")).strip()
        rrec = right_by_sno.get(sno)
        if rrec:
            combined = {**rrec, **{k: v for k, v in lrec.items()
                                   if v not in (None, "", "null", "None")}}
            merged.append(combined)
            matched.add(sno)
        else:
            merged.append(lrec)

    for rrec in right:
        if str(rrec.get("sno", "")).strip() not in matched:
            merged.append(rrec)

    return merged


def extract_from_image(image_path: str) -> List[Dict]:
    fname = os.path.basename(image_path)

    if fname in CONFIG.SKIP_IMAGES:
        STATS.skipped_images += 1
        return []

    file_size_kb = os.path.getsize(image_path) / 1024
    if file_size_kb < 700:
        print(f"  ⏭️  Skipping {fname} ({file_size_kb:.0f} KB — blank/cover)")
        STATS.skipped_images += 1
        return []

    # Split the two-page spread → LEFT (cols 1-17) + RIGHT (cols 18-31)
    try:
        left_path, right_path = split_pages(image_path)
        print(f"  ✂️  Split → L/R", end=" ", flush=True)
    except Exception as e:
        print(f"  ⚠️  Page split failed ({e}), processing full image")
        left_path, right_path = image_path, None

    left_records  = _extract_half(left_path,  fname)
    right_records = _extract_half(right_path, fname) if right_path else []

    all_records = _merge_halves(left_records, right_records)

    STATS.successful_extractions += 1
    STATS.total_records_extracted += len(all_records)
    return all_records


# ============================================================
# TRANSLITERATION CACHE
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
        prompt   = f"""Transliterate these Hindi words/names into English/Roman script.
Do not translate the meaning — only convert the script.
Example: राम → Ram, कल्याणपुरी → Kalyanpuri, प्रिया → Priya
Return ONLY the converted lines in the same order, one per line, no numbering.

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

        records = extract_from_image(path)

        for rec in records:
            if isinstance(rec, dict):
                for f in CONFIG.TRANSLITERATE_FIELDS:
                    val = rec.get(f)
                    if val and str(val).strip() not in ("", "null", "None"):
                        CACHE.add_pending(str(val))
                rec["_source_file"] = fname
                all_records.append(rec)

        print(f"✓ {len(records)} record(s)" if records else "⏭️  skipped")

    print(f"\n✅ Extraction done — {len(all_records)} total records\n")

    # Transliterate all text fields including names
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

    # Fuzzy-correct extracted names against Hindi name dictionary
    print("📖 Applying Hindi name dictionary correction...")
    all_records = correct_all_names(all_records)

    # Normalize occupation fields: Shunya → Unemployed, Naukri → Service, Shramik → Labour
    print("💼 Normalizing occupation fields...")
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

        merged = {}
        for key in list(EXCEL_COLUMNS.keys()) + ["_source_file"]:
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
# EXCEL EXPORT — all plain text cells
# ============================================================

def save_to_excel(data: List[Dict]):
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    filename    = CONFIG.OUTPUT_FILE
    col_keys    = list(EXCEL_COLUMNS.keys())
    col_headers = list(EXCEL_COLUMNS.values())

    print(f"\n💾 Building Excel → {filename}  ({len(data)} records)")

    wb = Workbook()
    ws = wb.active
    ws.title = "Birth Records"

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

    # Data rows — all plain text
    for row_idx, rec in enumerate(data, 2):
        row_fill = alt_fill if row_idx % 2 == 0 else None

        for col_idx, field_name in enumerate(col_keys, 1):
            val  = rec.get(field_name)
            cell = ws.cell(
                row=row_idx,
                column=col_idx,
                value=val if val not in (None, "null", "None") else None
            )
            cell.font      = Font(name="Arial", size=9)
            cell.border    = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if row_fill:
                cell.fill = row_fill

    # Auto column widths
    for col_idx, field_name in enumerate(col_keys, 1):
        col_letter = get_column_letter(col_idx)
        max_len    = len(col_headers[col_idx - 1])
        for rec in data:
            val = rec.get(field_name)
            if val:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max_len + 3, 38)

    ws.freeze_panes = "A2"

    try:
        wb.save(filename)
        print(f"✅ Saved : {filename}  ({len(data)} records, {len(col_keys)} columns)")
    except Exception as e:
        csv_name = filename.replace(".xlsx", ".csv")
        print(f"⚠️  Excel save failed: {e} — saving as CSV")
        rows = [{col: rec.get(key) for key, col in EXCEL_COLUMNS.items()} for rec in data]
        pd.DataFrame(rows).to_csv(csv_name, index=False)
        print(f"✅ Saved as CSV: {csv_name}")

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
    print("🚀  Birth Records OCR  |  GPT-4o  |  Hindi → English text")
    print("=" * 55)
    print(f"  Folder  : {CONFIG.IMAGE_FOLDER}")
    print(f"  Output  : {CONFIG.OUTPUT_FILE}")
    print(f"  Batch   : {CONFIG.BATCH_SIZE} images")
    print("=" * 55 + "\n")

    records = process_folder()

    if not records:
        print("❌ No records found. Check folder path and API key.")
    else:
        linked = link_records(records)
        save_to_excel(linked)

    print_summary()
    print("\n✨ Done!")
