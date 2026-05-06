#!/usr/bin/env python3
"""
Document Intelligence POC v2.0
- Smart Segmented Chunking (Beginning + Middle + End)
- Classification, Summarization, Metadata Extraction
- Supports: Digital PDF, Scanned PDF, Mixed Language (Arabic + English)
- Runs locally on MacBook 8GB RAM
"""

import sys
import os
import json
import re
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from llama_cpp import Llama

# ═══════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════

pytesseract.pytesseract.tesseract_cmd = "/opt/anaconda3/envs/sysTools/bin/tesseract"

MODEL_PATH = "./models/qwen2-1_5b-instruct-q4_k_m.gguf"
# Larger model: "./models/qwen2-7b-instruct-q4_k_m.gguf"

MAX_CONTEXT        = 8192
MAX_OUTPUT_TOKENS  = 1024
SCAN_THRESHOLD     = 30
OCR_DPI            = 200
POPPLER_PATH       = "/opt/anaconda3/envs/sysTools/bin"
TESSERACT_PATH     = "/opt/anaconda3/envs/sysTools/bin/tesseract"

# ── Chunking Configuration ──
CLASSIFY_PAGES     = 3       # First N pages for classification
METADATA_PAGES     = 2       # First N pages for metadata

# Hybrid summarization chunking
SMALL_DOC_THRESHOLD        = 5     # ≤ this → Tier 1: full text
MEDIUM_DOC_THRESHOLD       = 20    # ≤ this → Tier 2: 3 middle samples
SUMMARY_ANCHOR_BEGIN_CHARS = 3000  # Char budget: first 2 anchor pages
SUMMARY_ANCHOR_END_CHARS   = 1500  # Char budget: last anchor page
SUMMARY_SAMPLE_CHARS       = 1200  # Char budget per sampled middle page
SUMMARY_MAX_SAMPLES        = 5     # Max pages sampled from middle (Tier 3)


# ═══════════════════════════════════════════════
# STAGE 0 — PAGE ANALYZER (Digital vs Scanned)
# ═══════════════════════════════════════════════

def analyze_page(page):
    """Determine if a page is digital or scanned."""
    text = page.get_text("text").strip()
    char_count = len(text)
    image_list = page.get_images(full=True)

    if char_count > SCAN_THRESHOLD:
        return "digital", text
    elif image_list:
        return "scanned", ""
    else:
        return "scanned", ""


def analyze_pdf(pdf_path):
    """Analyze all pages and classify each as digital or scanned."""
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        page_type, text = analyze_page(page)
        pages.append({
            "page_num": i + 1,
            "type": page_type,
            "text": text
        })

    doc.close()

    digital_count = sum(1 for p in pages if p["type"] == "digital")
    scanned_count = sum(1 for p in pages if p["type"] == "scanned")
    total = len(pages)

    print(f"\n📄 Page Analysis: {total} pages total")
    print(f"   ├── Digital: {digital_count} pages")
    print(f"   └── Scanned: {scanned_count} pages")

    return pages


# ═══════════════════════════════════════════════
# STAGE 1 — OCR & TEXT EXTRACTION
# ═══════════════════════════════════════════════

def ocr_scanned_pages(pdf_path, scanned_page_nums):
    """Run OCR on scanned pages only."""
    if not scanned_page_nums:
        return {}

    print(f"\n🔍 Running OCR on {len(scanned_page_nums)} scanned pages...")

    results = {}

    for page_num in scanned_page_nums:
        images = convert_from_path(
            pdf_path,
            first_page=page_num,
            last_page=page_num,
            dpi=OCR_DPI,
            poppler_path=POPPLER_PATH
        )

        if images:
            text = pytesseract.image_to_string(
                images[0],
                lang="ara+eng",
                config="--psm 6"
            )
            results[page_num] = text.strip()
            print(f"   ├── Page {page_num}: {len(text.strip())} chars extracted")

    return results


def extract_all_text(pdf_path):
    """Full extraction: analyze → route → extract/OCR."""
    pages = analyze_pdf(pdf_path)

    scanned_page_nums = [
        p["page_num"] for p in pages if p["type"] == "scanned"
    ]

    ocr_results = ocr_scanned_pages(pdf_path, scanned_page_nums)

    # ── Store text PER PAGE (not merged) ──       # ← UPDATED
    page_texts = []
    for p in pages:
        if p["type"] == "digital":
            page_texts.append(p["text"])
        else:
            ocr_text = ocr_results.get(p["page_num"], "")
            page_texts.append(ocr_text)

    full_text = "\n\n".join(page_texts)
    print(f"\n✅ Total extracted text: {len(full_text)} characters")

    return full_text, page_texts, pages                # ← UPDATED (returns page_texts)


# ═══════════════════════════════════════════════
# STAGE 2 — TEXT NORMALIZATION
# ═══════════════════════════════════════════════

def normalize_text(text):
    """Clean and normalize extracted text for Arabic + English."""

    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    # Arabic normalization
    text = re.sub(r'[أإآٱ]', 'ا', text)

    # Remove zero-width characters
    text = text.replace('\u200b', '')
    text = text.replace('\u200c', '')
    text = text.replace('\u200d', '')
    text = text.replace('\ufeff', '')

    # Remove non-printable (keep Arabic + Latin + punctuation)
    text = re.sub(r'[^\u0000-\u007F\u0600-\u06FF\u0750-\u077F'
                  r'\uFB50-\uFDFF\uFE70-\uFEFF\s\.\,\;\:\!\?'
                  r'\(\)\[\]\{\}\-\—\'\"\d]', '', text)

    # Common OCR fixes
    text = text.replace('|', 'l')
    text = re.sub(r'(?<=[a-zA-Z])0(?=[a-zA-Z])', 'o', text)

    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(line for line in lines if line)

    return text


def normalize_page_texts(page_texts):                  # ← NEW
    """Normalize each page individually, return list."""
    return [normalize_text(pt) for pt in page_texts]


# ═══════════════════════════════════════════════
# STAGE 3 — LANGUAGE DETECTION
# ═══════════════════════════════════════════════

def detect_language(text):
    """Simple heuristic language detection."""
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    latin_chars = len(re.findall(r'[a-zA-Z]', text))
    total = arabic_chars + latin_chars

    if total == 0:
        return "unknown", 0, 0

    arabic_ratio = arabic_chars / total
    latin_ratio = latin_chars / total

    if arabic_ratio > 0.85:
        category = "Category 2 (Arabic)"
    elif latin_ratio > 0.85:
        category = "Category 1 (English)"
    else:
        category = "Category 3 (Mixed Arabic+English)"

    print(f"\n🌐 Language: {category}")
    print(f"   ├── Arabic: {arabic_ratio:.1%}")
    print(f"   └── English: {latin_ratio:.1%}")

    return category, arabic_ratio, latin_ratio


# ═══════════════════════════════════════════════
# STAGE 4 — SMART SEGMENTED CHUNKING               ← ENTIRELY NEW
# ═══════════════════════════════════════════════

def get_pages_text(page_texts, start_page, end_page):
    """Join text from a range of pages (0-indexed)."""
    selected = page_texts[start_page:end_page]
    return "\n\n".join(selected)


def chunk_for_classification(page_texts):
    """Return first N pages for classification."""
    n = min(CLASSIFY_PAGES, len(page_texts))
    text = get_pages_text(page_texts, 0, n)
    # Also grab last page for closing context
    if len(page_texts) > n:
        text += "\n\n[LAST PAGE]\n\n" + page_texts[-1]
    print(f"   📌 Classification input: first {n} pages + last page "
          f"({len(text)} chars)")
    return text


def chunk_for_metadata(page_texts):
    """Return first N pages for metadata extraction."""
    n = min(METADATA_PAGES, len(page_texts))
    text = get_pages_text(page_texts, 0, n)
    print(f"   📌 Metadata input: first {n} pages ({len(text)} chars)")
    return text


def chunk_for_summary(page_texts):
    """
    Hybrid 3-tier chunking for summarization.

    Tier 1 — Small (≤5 pages) : full document text, no sampling
    Tier 2 — Medium (6-20 pages): fixed anchors + 3 uniform middle samples
    Tier 3 — Large  (>20 pages) : fixed anchors + 5 uniform middle samples

    Anchors = first 2 pages + last page (always included regardless of size)
    Samples = pages picked at equal intervals across the middle section

    Layout:
    ┌───────────────────────────────────────────────────────────┐
    │ ANCHOR BEGIN  │ pages 1-2          │ always, 3000 chars   │
    │ SAMPLED MID   │ N pages at equal   │ 1200 chars each      │
    │               │ intervals          │                      │
    │ ANCHOR END    │ last page          │ always, 1500 chars   │
    └───────────────────────────────────────────────────────────┘
    """
    total_pages = len(page_texts)

    # ── Tier 1: Small document — full text ──
    if total_pages <= SMALL_DOC_THRESHOLD:
        full = "\n\n".join(page_texts)
        max_chars = SUMMARY_ANCHOR_BEGIN_CHARS + SUMMARY_ANCHOR_END_CHARS + SUMMARY_SAMPLE_CHARS * SUMMARY_MAX_SAMPLES
        if len(full) > max_chars:
            full = full[:max_chars]
        print(f"   📌 Summary input: Tier 1 (full doc) — "
              f"{total_pages} pages, {len(full)} chars")
        return full

    # ── Tier 2 / 3: Hybrid — Fixed Anchors + Uniform Sampling ──
    tier = 2 if total_pages <= MEDIUM_DOC_THRESHOLD else 3
    n_samples = 3 if tier == 2 else SUMMARY_MAX_SAMPLES

    # Fixed anchor pages (always included)
    anchor_begin = page_texts[:2]
    anchor_end_page = page_texts[-1]
    middle_pages = page_texts[2:-1]          # Everything between anchors

    # Uniform interval sampling from middle
    if len(middle_pages) == 0:
        sampled_pages = []
        sampled_nums = []
    elif len(middle_pages) <= n_samples:
        sampled_pages = middle_pages
        sampled_nums = list(range(3, total_pages))  # 1-indexed
    else:
        step = (len(middle_pages) - 1) / (n_samples - 1)
        indices = sorted(set(round(i * step) for i in range(n_samples)))
        sampled_pages = [middle_pages[i] for i in indices]
        sampled_nums = [3 + i for i in indices]      # 1-indexed page numbers

    # Apply char budgets
    begin_text  = "\n\n".join(anchor_begin)[:SUMMARY_ANCHOR_BEGIN_CHARS]
    end_text    = anchor_end_page[:SUMMARY_ANCHOR_END_CHARS]
    sample_chunks = [p[:SUMMARY_SAMPLE_CHARS] for p in sampled_pages]
    middle_text = "\n\n---\n\n".join(sample_chunks)

    # Assemble with labels
    if sampled_nums:
        page_list = ", ".join(str(p) for p in sampled_nums)
        mid_label = f"SAMPLED MIDDLE — Pages {page_list} (uniform intervals)"
    else:
        mid_label = "MIDDLE — no middle pages"

    assembled = (
        f"[ANCHOR BEGIN — Pages 1-2]\n{begin_text}\n\n"
        f"[{mid_label}]\n{middle_text}\n\n"
        f"[ANCHOR END — Page {total_pages}]\n{end_text}"
    )

    total_chars = len(assembled)
    print(f"   📌 Summary input: Tier {tier} hybrid — "
          f"{total_pages} pages → {total_chars} chars")
    print(f"      ├── Anchor begin : pages 1-2 ({len(begin_text)} chars)")
    if sampled_nums:
        print(f"      ├── Sampled middle: pages {page_list} "
              f"({len(middle_text)} chars, {len(sampled_nums)} samples)")
    print(f"      └── Anchor end   : page {total_pages} ({len(end_text)} chars)")

    return assembled


# ═══════════════════════════════════════════════
# STAGE 5 — LOAD LLM
# ═══════════════════════════════════════════════

def load_model():
    """Load Qwen2 GGUF model with llama.cpp."""
    print(f"\n⚙️  Loading model: {MODEL_PATH}")
    print("   (This may take 30-60 seconds on first load...)")

    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=MAX_CONTEXT,
        n_threads=4,
        n_gpu_layers=0,     # 0 = CPU only (set 35 for Apple Silicon)
        verbose=False
    )

    print("   ✅ Model loaded successfully")
    return llm


def query_llm(llm, system_prompt, user_prompt):
    """Send a prompt to the model and return the response."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=MAX_OUTPUT_TOKENS,
        temperature=0.3,
        top_p=0.9,
        repeat_penalty=1.1
    )

    return response["choices"][0]["message"]["content"]


def parse_json_response(response_text):                # ← NEW
    """Safely extract JSON from LLM response."""
    try:
        json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except json.JSONDecodeError:
        pass

    # Try finding nested JSON (for metadata with arrays)
    try:
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except json.JSONDecodeError:
        pass

    return {"raw_response": response_text}


# ═══════════════════════════════════════════════
# STAGE 6 — CLASSIFICATION (uses first pages)       ← UPDATED
# ═══════════════════════════════════════════════

def classify_document(llm, page_texts, language_category):
    """Classify the document using first pages + last page."""
    print("\n🏷️  Running classification...")

    doc_text = chunk_for_classification(page_texts)    # ← UPDATED

    system_prompt = """You are a document classification expert fluent in 
Arabic and English. Classify the document into exactly ONE category.
Respond ONLY in this JSON format, nothing else:
{"category": "<category_name>", "confidence": <0.0-1.0>, "reasoning": "<one sentence>"}

Possible categories:
- Legal/Contract
- Financial/Accounting
- Technical/Engineering
- HR/Administrative
- Government/Regulatory
- Medical/Healthcare
- Academic/Research
- Correspondence/Letter
- Report/Analysis
- Policy/Procedure
- Other"""

    user_prompt = f"""Classify this document. Language: {language_category}

DOCUMENT TEXT:
{doc_text}"""

    result = query_llm(llm, system_prompt, user_prompt)
    return parse_json_response(result)                 # ← UPDATED


# ═══════════════════════════════════════════════
# STAGE 7 — SUMMARIZATION (uses 3-segment chunks)   ← UPDATED
# ═══════════════════════════════════════════════

def summarize_document(llm, page_texts, language_category):
    """Generate summary using segmented sampling across full document."""
    print("\n📝 Running summarization...")

    doc_text = chunk_for_summary(page_texts)

    is_arabic = "Arabic" in language_category and "English" not in language_category
    is_english = "English" in language_category and "Arabic" not in language_category

    if is_arabic:
        lang_rule = "IMPORTANT: You MUST write the entire summary in Arabic only. Do NOT use English at all."
        lang_reminder = "اكتب الملخص باللغة العربية فقط. لا تستخدم الإنجليزية إطلاقاً."
    elif is_english:
        lang_rule = "Write the summary in English only."
        lang_reminder = "Write in English only."
    else:
        lang_rule = "Write the summary in both Arabic and English."
        lang_reminder = "Use both Arabic and English."

    system_prompt = f"""{lang_rule}

You are a document summarization expert. You will receive text sampled from the BEGINNING, MIDDLE, and END of a document. Use all three segments to build a comprehensive summary.

Rules:
- {lang_rule}
- Summary should be 150-300 words.
- Cover key points from ALL three segments (beginning, middle, end).
- Include: main topic, key arguments, findings, and conclusions.
- Be factual — do not add information not in the document."""

    user_prompt = f"""LANGUAGE INSTRUCTION: {lang_reminder}

Summarize this document using all three segments below.

{doc_text}

Reminder: {lang_reminder}"""

    summary = query_llm(llm, system_prompt, user_prompt)
    return summary


# ═══════════════════════════════════════════════
# STAGE 8 — METADATA EXTRACTION (uses first pages)  ← UPDATED
# ═══════════════════════════════════════════════

def extract_pdf_metadata(pdf_path):
    """Extract embedded PDF metadata."""
    doc = fitz.open(pdf_path)
    meta = doc.metadata
    doc.close()
    return {
        "pdf_title": meta.get("title", ""),
        "pdf_author": meta.get("author", ""),
        "pdf_subject": meta.get("subject", ""),
        "pdf_creator": meta.get("creator", ""),
        "pdf_creation_date": meta.get("creationDate", ""),
        "pdf_modification_date": meta.get("modDate", ""),
    }


def extract_metadata_llm(llm, page_texts, language_category, pdf_meta=None):
    """Use LLM to extract metadata from first pages, merged with PDF metadata."""
    print("\n🔍 Running metadata extraction...")

    header_text = chunk_for_metadata(page_texts)

    # Pre-fill known fields from embedded PDF metadata
    pre_filled = {
        "title": pdf_meta.get("pdf_title", "") if pdf_meta else "",
        "author": pdf_meta.get("pdf_author", "") if pdf_meta else "",
        "organization": "",
        "date": "",
        "date_hijri": "",
        "topic": "",
        "document_type": "",
        "reference_number": "",
        "key_entities": []
    }

    # Ask LLM only for fields not already known from PDF metadata
    system_prompt = """You are a metadata extraction expert fluent in Arabic and English.
Read the document text and fill in ONLY these three fields as a JSON object:
{
  "topic": "<main topic of the document in 5-10 words, in the document language>",
  "document_type": "<one of: report, research, letter, contract, memo, policy, other>",
  "key_entities": ["<person, organization, or place name>", "<another entity>"]
}
Return ONLY the JSON object. No explanation. No extra text."""

    user_prompt = f"""Document language: {language_category}

DOCUMENT TEXT:
{header_text}"""

    result = query_llm(llm, system_prompt, user_prompt)
    llm_parsed = parse_json_response(result)

    # Merge LLM output into pre-filled fields
    if isinstance(llm_parsed, dict) and "raw_response" not in llm_parsed:
        pre_filled["topic"] = llm_parsed.get("topic", "")
        pre_filled["document_type"] = llm_parsed.get("document_type", "")
        pre_filled["key_entities"] = llm_parsed.get("key_entities", [])

    return pre_filled


# ═══════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════

def process_document(pdf_path):
    """Full document processing pipeline."""

    print("=" * 60)
    print("  DOCUMENT INTELLIGENCE POC v2.0")
    print("  Smart Segmented Chunking")
    print("  Arabic + English · Classify · Summarize · Metadata")
    print("=" * 60)

    # Validate input
    if not os.path.exists(pdf_path):
        print(f"\n❌ File not found: {pdf_path}")
        sys.exit(1)

    file_size = os.path.getsize(pdf_path) / (1024 * 1024)
    print(f"\n📁 File: {os.path.basename(pdf_path)} ({file_size:.1f} MB)")

    # ── STAGE 0+1: Analyze & Extract ──
    full_text, page_texts, pages = extract_all_text(pdf_path)  # ← UPDATED

    if not full_text.strip():
        print("\n❌ No text could be extracted from this PDF.")
        sys.exit(1)

    # ── STAGE 2: Normalize per page ──            # ← UPDATED
    print("\n🧹 Normalizing text...")
    page_texts = normalize_page_texts(page_texts)
    clean_full_text = "\n\n".join(page_texts)
    print(f"   ✅ Cleaned: {len(clean_full_text)} chars across "
          f"{len(page_texts)} pages")

    # ── STAGE 3: Language Detection ──
    language_category, ar_ratio, en_ratio = detect_language(clean_full_text)

    # ── Chunking Preview ──
    n_pages = len(page_texts)
    print(f"\n✂️  Chunking Strategy (Hybrid):")
    print(f"   Total pages: {n_pages}")
    if n_pages <= SMALL_DOC_THRESHOLD:
        print(f"   Tier 1 — FULL DOCUMENT (≤{SMALL_DOC_THRESHOLD} pages, no sampling)")
    elif n_pages <= MEDIUM_DOC_THRESHOLD:
        print(f"   Tier 2 — HYBRID (anchors + 3 uniform middle samples)")
        print(f"   ├── Anchor begin : pages 1-2 (always included)")
        print(f"   ├── Sampled middle: 3 pages at equal intervals")
        print(f"   └── Anchor end   : page {n_pages} (always included)")
    else:
        print(f"   Tier 3 — HYBRID (anchors + {SUMMARY_MAX_SAMPLES} uniform middle samples)")
        print(f"   ├── Anchor begin : pages 1-2 (always included)")
        print(f"   ├── Sampled middle: {SUMMARY_MAX_SAMPLES} pages at equal intervals")
        print(f"   └── Anchor end   : page {n_pages} (always included)")

    # ── STAGE 4: Load Model ──
    llm = load_model()

    # ── STAGE 5: Classification ──                # ← UPDATED
    classification = classify_document(llm, page_texts, language_category)

    # ── STAGE 6: Summarization ──                 # ← UPDATED
    summary = summarize_document(llm, page_texts, language_category)

    # ── STAGE 7: Metadata ──                      # ← UPDATED
    pdf_meta = extract_pdf_metadata(pdf_path)
    llm_meta = extract_metadata_llm(llm, page_texts, language_category, pdf_meta)

    # ═══════════════════════════════════════════
    # FINAL OUTPUT
    # ═══════════════════════════════════════════

    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)

    digital = sum(1 for p in pages if p['type'] == 'digital')
    scanned = sum(1 for p in pages if p['type'] == 'scanned')

    print(f"\n📁 FILE: {os.path.basename(pdf_path)}")
    print(f"   Pages: {len(pages)} (Digital: {digital}, Scanned: {scanned})")

    print(f"\n🌐 LANGUAGE: {language_category}")
    print(f"   Arabic: {ar_ratio:.1%} | English: {en_ratio:.1%}")

    print(f"\n✂️  CHUNKING:")                          # ← NEW
    print(f"   Classification: first {min(CLASSIFY_PAGES, len(page_texts))} "
          f"pages + last page")
    print(f"   Summarization:  3 segments (begin + middle + end)")
    print(f"   Metadata:       first {min(METADATA_PAGES, len(page_texts))} "
          f"pages")

    print(f"\n🏷️  CLASSIFICATION:")
    print(f"   Category:   {classification.get('category', 'N/A')}")
    print(f"   Confidence: {classification.get('confidence', 'N/A')}")
    print(f"   Reasoning:  {classification.get('reasoning', 'N/A')}")

    print(f"\n📝 SUMMARY:")
    print(f"   {summary}")

    print(f"\n🔍 METADATA (from PDF):")
    for k, v in pdf_meta.items():
        if v:
            print(f"   {k}: {v}")

    print(f"\n🔍 METADATA (from LLM):")
    if isinstance(llm_meta, dict):
        for k, v in llm_meta.items():
            if v and k != "raw_response":
                display = json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                print(f"   {k}: {display}")

    # ── Save JSON output ──
    output = {
        "file": os.path.basename(pdf_path),
        "pages": {
            "total": len(pages),
            "digital": digital,
            "scanned": scanned
        },
        "chunking": {
            "strategy": "hybrid (anchors + uniform sampling)",
            "tier": 1 if len(page_texts) <= SMALL_DOC_THRESHOLD else (2 if len(page_texts) <= MEDIUM_DOC_THRESHOLD else 3),
            "classification_pages": min(CLASSIFY_PAGES, len(page_texts)),
            "metadata_pages": min(METADATA_PAGES, len(page_texts)),
            "summary_anchor_begin_chars": SUMMARY_ANCHOR_BEGIN_CHARS,
            "summary_anchor_end_chars": SUMMARY_ANCHOR_END_CHARS,
            "summary_sample_chars_per_page": SUMMARY_SAMPLE_CHARS,
            "summary_middle_samples": 0 if len(page_texts) <= SMALL_DOC_THRESHOLD else (3 if len(page_texts) <= MEDIUM_DOC_THRESHOLD else SUMMARY_MAX_SAMPLES)
        },
        "language": {
            "category": language_category,
            "arabic_ratio": round(ar_ratio, 3),
            "english_ratio": round(en_ratio, 3)
        },
        "classification": classification,
        "summary": summary,
        "metadata_pdf": pdf_meta,
        "metadata_llm": llm_meta
    }

    output_path = os.path.splitext(pdf_path)[0] + "_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n💾 Results saved to: {output_path}")
    print("=" * 60)

    return output


# ═══════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════

INPUT_FOLDER = "./input"


def find_input_pdf():
    """Auto-detect a PDF from the input folder."""
    if not os.path.isdir(INPUT_FOLDER):
        print(f"❌ Input folder not found: {INPUT_FOLDER}")
        sys.exit(1)

    pdfs = [
        os.path.join(INPUT_FOLDER, f)
        for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(".pdf")
    ]

    if not pdfs:
        print(f"❌ No PDF files found in {INPUT_FOLDER}/")
        sys.exit(1)

    if len(pdfs) > 1:
        print(f"⚠️  Multiple PDFs found in {INPUT_FOLDER}/. Using the first:")
        for p in pdfs:
            print(f"   {p}")

    return pdfs[0]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        pdf_path = sys.argv[1]
    else:
        pdf_path = find_input_pdf()
        print(f"📂 Auto-detected input: {pdf_path}")

    process_document(pdf_path)