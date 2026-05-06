## PROJECT OVERVIEW — Document Intelligence POC v2.0

### Project Title
Document Intelligence POC v2.0 — Arabic + English PDF Processing with Local LLM and Smart Segmented Chunking

### Purpose
Build a minimal, working Proof of Concept that takes a PDF file as input and produces three outputs: document classification, document summary, and extracted metadata. The system must handle English, Arabic, and mixed-language documents, including both digital and scanned PDFs. Version 2.0 introduces smart segmented chunking that samples from the beginning, middle, and end of the document instead of truncating from the beginning only. This ensures the LLM has visibility across the full document even within a limited context window. Everything runs locally on a MacBook with 8GB RAM. No cloud services, no internet dependency at runtime.

### What Changed from v1.0 to v2.0
1. Text is now stored per page instead of as one merged string, enabling page-level chunking
2. Normalization runs per page individually instead of on the full merged text
3. Classification uses the first 3 pages plus the last page instead of a flat 3000 character truncation
4. Metadata extraction uses the first 2 pages instead of a flat 2000 character truncation
5. Summarization uses 3-segment sampling (beginning, middle, end) instead of a flat 6000 character truncation from the beginning only
6. Summarization system prompt is updated to instruct the LLM that it will receive three labeled segments
7. JSON output now includes a chunking section documenting the strategy used
8. A reusable JSON parser function replaces duplicated parsing logic
9. Document coverage increased from approximately 8 percent to approximately 50 percent on a 50-page document with zero additional RAM usage or LLM calls

### Scope — What This POC Does
1. Accepts a single PDF file (up to 50 pages) via file path
2. Analyzes each page to determine if it is digital or scanned
3. Extracts text from digital pages directly
4. Runs OCR on scanned pages to extract Arabic and English text
5. Normalizes and cleans the extracted text per page (especially Arabic OCR noise)
6. Detects the document language (English, Arabic, or Mixed)
7. Chunks the document intelligently based on task type: first pages for classification and metadata, 3-segment sampling for summarization
8. Classifies the document into a business category using a local LLM
9. Generates a concise summary covering the full document spread using the same LLM
10. Extracts structured metadata (title, author, date, department, topic) using the same LLM
11. Saves all results including chunking details to a JSON file alongside the original PDF

### Scope — What This POC Does NOT Do
- No RAG (Retrieval Augmented Generation)
- No vector database or embeddings pipeline
- No UI, dashboard, or web interface
- No API server
- No cloud services or external API calls
- No batch processing (one document at a time)
- No full Map-Reduce summarization (uses lightweight segmented sampling instead)
- No LLM-based OCR correction (excluded to save RAM on 8GB machine)

### Target Environment
- Machine: MacBook (Intel or Apple Silicon)
- RAM: 8GB (minimum)
- OS: macOS
- GPU: None required (CPU inference). Apple Silicon Metal GPU optional for 3x to 5x speedup
- Python: 3.10 or higher
- Network: Required only for initial setup (downloading model and libraries). Not required at runtime

### LLM Model
- Model: Qwen2-7B-Instruct (Q4_K_M quantized, GGUF format)
- Size on disk: approximately 4.5GB
- RAM usage: approximately 4.5GB during inference
- Inference engine: llama-cpp-python (CPU-optimized, optional Metal GPU support)
- Context window: 4096 tokens
- Temperature: 0.3 for factual deterministic outputs
- Fallback model: Qwen2-1.5B-Instruct (Q4_K_M quantized) if 8GB RAM is insufficient. This model uses approximately 1.2GB RAM
- The model runs three tasks sequentially: classification, summarization, and metadata extraction
- The model is loaded once and reused for all three tasks

### Input Specification
- File type: PDF only
- Maximum size: 50 pages
- Language: English only, Arabic only, or mixed Arabic and English within the same document
- PDF types supported: digital PDF (text-embedded), scanned PDF (image-only pages), and mixed PDFs (some pages digital, some pages scanned)
- Input method: file path passed as command line argument

### Output Specification
The system produces a single JSON file saved next to the input PDF with the suffix _results.json. The JSON contains the following sections:

**File information:** filename, file size

**Page analysis:** total page count, number of digital pages, number of scanned pages

**Chunking details (new in v2.0):** strategy name, number of pages used for classification, number of pages used for metadata, number of segments used for summarization, characters per segment

**Language detection:** category label (Category 1 English, Category 2 Arabic, Category 3 Mixed), Arabic character ratio, English character ratio

**Classification:** document category (such as Legal/Contract, Financial/Accounting, Technical/Engineering, HR/Administrative, Government/Regulatory, Medical/Healthcare, Academic/Research, Correspondence/Letter, Report/Analysis, Policy/Procedure, Other), confidence score between 0 and 1, and one-sentence reasoning

**Summary:** 150 to 300 word summary written in the same language as the source document. For mixed-language documents, the summary is bilingual. Summary now covers the full document spread (beginning, middle, and end segments) instead of just the first few pages

**Metadata from PDF:** embedded PDF metadata fields including title, author, subject, creator, creation date, modification date

**Metadata from LLM:** extracted fields including document title, author name, organization or department, publication date (Gregorian), publication date (Hijri if found), main topic, document type, reference number, and key entities

### Chunking Strategy — Detailed Explanation

Version 2.0 uses task-specific chunking instead of a single truncation approach. Each downstream task receives only the pages most relevant to it.

**Classification chunking.** Uses the first 3 pages plus the last page of the document. The first 3 pages typically contain the title page, header, and introduction which carry the strongest signal for document type. The last page is included because it often contains signatures, stamps, or closing statements that confirm the document category. If the document has fewer than 3 pages, all pages are used. This approach sends approximately 3000 to 4000 characters to the LLM.

**Metadata chunking.** Uses the first 2 pages only. Title, author name, department, date, and reference numbers almost always appear in the header section of the first or second page. Sending more pages would add noise without improving extraction accuracy. This approach sends approximately 2000 characters to the LLM.

**Summarization chunking.** This is the core improvement in v2.0. Instead of truncating from the beginning (which made 90 percent of the document invisible), the system samples from three segments:

- Beginning segment (first 20 percent of pages): captures the introduction, problem statement, and scope
- Middle segment (center of the middle 60 percent of pages): captures the body, methodology, analysis, or core content
- End segment (last 20 percent of pages): captures conclusions, recommendations, and closing remarks

Each segment contributes approximately 2000 characters, totaling approximately 6000 characters sent to the LLM. The segments are labeled with page ranges so the LLM knows which part of the document each segment comes from. The summarization prompt explicitly instructs the LLM to cover all three segments in its summary.

For documents with 5 or fewer pages, no segmentation is applied. The full document text is used directly (up to 6000 characters).

**Coverage comparison.** On a 50-page document, version 1.0 covered approximately pages 1 through 4 (8 percent of the document). Version 2.0 covers approximately pages 1 through 10, pages 23 through 28, and pages 41 through 50 (50 percent of the document). This improvement uses the same RAM, the same number of LLM calls, and the same processing time.

### Processing Pipeline — Stage by Stage

**Stage 0 — Page Analyzer and Smart Router.**
Opens the PDF with PyMuPDF. For each page, counts the number of text characters and checks for embedded images. If a page has more than 30 characters of extractable text, it is classified as digital. If it has fewer than 30 characters or contains only images, it is classified as scanned. The output is a page-level routing map that tells Stage 1 how to process each page.

**Stage 1 — OCR and Text Extraction.**
Digital pages are processed by PyMuPDF which extracts text directly. Scanned pages are converted to images at 200 DPI using pdf2image and Poppler, then processed by Tesseract OCR with both Arabic (ara) and English (eng) language packs enabled simultaneously. Text is stored per page as an ordered list, not merged into a single string. This per-page storage is what enables the chunking logic in Stage 4.

**Stage 2 — Text Normalization.**
Each page is normalized individually (not as merged text). Normalization includes Arabic Unicode normalization (NFKC), unification of Alef variants (أ إ آ ٱ all become ا), removal of zero-width Unicode characters, removal of non-printable characters while preserving Arabic Unicode ranges, fixing common OCR artifacts (pipe character to lowercase L, zero to letter O in word context), and removing excessive whitespace and blank lines. Processing per page preserves page boundaries needed for chunking.

**Stage 3 — Language Detection.**
Counts Arabic Unicode characters (range 0600 to 06FF) and Latin characters (a-z, A-Z) across the full document text. Calculates the ratio of each. If Arabic exceeds 85 percent, the document is Category 2 (Arabic). If Latin exceeds 85 percent, the document is Category 1 (English). Otherwise, it is Category 3 (Mixed). Runs instantly with no dependencies.

**Stage 4 — Smart Segmented Chunking (new in v2.0).**
Three chunking functions prepare task-specific inputs. chunk_for_classification takes the first 3 pages plus the last page. chunk_for_metadata takes the first 2 pages. chunk_for_summary splits the document into beginning (20 percent), middle (60 percent), and end (20 percent) segments, samples approximately 2000 characters from each, labels them with page ranges, and assembles into a single string. For documents with 5 or fewer pages, the full text is used without segmentation. This stage produces no LLM calls — it only prepares text for Stages 6, 7, and 8.

**Stage 5 — Load LLM.**
Loads the Qwen2-7B Q4 GGUF model into memory using llama-cpp-python. The model is loaded once and reused for all three downstream tasks. Context window is set to 4096 tokens. CPU threads set to 4. GPU layers set to 0 for CPU-only mode, or 35 for Apple Silicon Metal acceleration.

**Stage 6 — Document Classification.**
Receives the chunked text from chunk_for_classification (first 3 pages + last page). Sends to the LLM with a system prompt that defines the classification categories and instructs the model to respond in JSON format with category, confidence, and reasoning fields. A reusable JSON parser handles malformed LLM responses gracefully.

**Stage 7 — Document Summarization.**
Receives the 3-segment chunked text from chunk_for_summary with labeled page ranges. Sends to the LLM with an updated system prompt that instructs it to use all three segments (beginning, middle, end) to build a comprehensive 150 to 300 word summary. The prompt specifies writing in the same language as the source and covering key points from all segments.

**Stage 8 — Metadata Extraction.**
Two-layer approach. Layer 1 extracts embedded PDF metadata using PyMuPDF's metadata API (title, author, creation date, modification date). Layer 2 receives the chunked text from chunk_for_metadata (first 2 pages) and sends to the LLM with a structured extraction prompt requesting title, author, organization, date (Gregorian and Hijri), topic, document type, reference number, and key entities in JSON format. Both layers are merged into the final output.

**Stage 9 — Save Results.**
Combines all outputs (page analysis, chunking details, language detection, classification, summary, PDF metadata, LLM metadata) into a single JSON object. The chunking section is new in v2.0 and documents which strategy was used, how many pages were allocated to each task, and how many characters per segment. Saves to a file with the same name as the input PDF but with _results.json suffix. Prints a formatted summary to the terminal.

### Dependencies — System Level
- Python 3.10 or higher (pre-installed on macOS or install via Homebrew)
- Tesseract OCR 5.x (install via Homebrew: brew install tesseract)
- Tesseract Arabic language pack (install via Homebrew: brew install tesseract-lang)
- Poppler (install via Homebrew: brew install poppler, required by pdf2image)

### Dependencies — Python Libraries
- llama-cpp-python: LLM inference engine, loads GGUF models, runs on CPU or Apple Metal GPU
- PyMuPDF (fitz): PDF text extraction, page analysis, embedded metadata reading
- pytesseract: Python wrapper for Tesseract OCR
- Pillow: Image processing, required by pytesseract
- pdf2image: Converts PDF pages to images for OCR processing
- huggingface-hub: Downloads the GGUF model from HuggingFace

### Setup Instructions

Step 1 — Create project directory and virtual environment
```
mkdir ~/doc-intelligence-poc && cd ~/doc-intelligence-poc
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Step 2 — Install Python dependencies
```
pip install llama-cpp-python PyMuPDF pytesseract Pillow pdf2image huggingface-hub
```

Step 3 — Install system dependencies
```
brew install tesseract
brew install tesseract-lang
brew install poppler
```

Step 4 — Download the model
```
huggingface-cli download Qwen/Qwen2-7B-Instruct-GGUF \
  qwen2-7b-instruct-q4_k_m.gguf \
  --local-dir ./models \
  --local-dir-use-symlinks False
```

Step 5 — Verify Tesseract Arabic support
```
tesseract --list-langs | grep ara
```

Step 6 — Save the poc.py script to the project directory

Step 7 — Run on a PDF
```
python poc.py ./test_document.pdf
```

### Fallback Model Setup (if 8GB RAM is insufficient)
```
huggingface-cli download Qwen/Qwen2-1.5B-Instruct-GGUF \
  qwen2-1_5b-instruct-q4_k_m.gguf \
  --local-dir ./models \
  --local-dir-use-symlinks False
```
Then change MODEL_PATH in poc.py to point to the 1.5B model. Also increase MAX_CONTEXT to 8192 and SUMMARY_SEGMENT_CHARS to 4000 since the smaller model uses less RAM and can handle more text.

### Apple Silicon GPU Acceleration (Optional)
If the MacBook has M1, M2, or M3 chip, reinstall llama-cpp-python with Metal support:
```
CMAKE_ARGS="-DLLAMA_METAL=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```
Then change n_gpu_layers from 0 to 35 in the load_model function. This gives approximately 3x to 5x speedup on inference.

### Project File Structure
```
~/doc-intelligence-poc/
├── venv/                                (Python virtual environment)
├── models/
│   └── qwen2-7b-instruct-q4_k_m.gguf   (4.5 GB model file)
├── poc.py                               (single execution script)
├── test_document.pdf                    (your input PDF for testing)
└── test_document_results.json           (generated output)
```

### Configuration Parameters
- MODEL_PATH: path to the GGUF model file
- MAX_CONTEXT: 4096 tokens (context window size)
- MAX_OUTPUT_TOKENS: 1024 tokens (maximum LLM response length)
- SCAN_THRESHOLD: 30 characters (pages with fewer chars are treated as scanned)
- OCR_DPI: 200 (resolution for converting scanned pages to images)
- CLASSIFY_PAGES: 3 (number of first pages used for classification)
- METADATA_PAGES: 2 (number of first pages used for metadata extraction)
- SUMMARY_SEGMENT_CHARS: 2000 (characters sampled from each of the 3 segments)

### RAM Budget Breakdown for 8GB MacBook
- macOS system overhead: approximately 2.5 to 3GB
- Qwen2-7B Q4 model in memory: approximately 4.5GB
- Python process and per-page text buffers: approximately 0.3GB
- OCR processing peak (per page): approximately 0.2GB
- Total estimated usage: approximately 7.5GB out of 8GB available
- If memory is insufficient, switch to Qwen2-1.5B Q4 which uses only 1.2GB for the model

### Pipeline Flow Diagram
```
PDF Input
  │
  ▼
Stage 0: Page Analyzer (digital vs scanned per page)
  │
  ▼
Stage 1: Text Extraction (PyMuPDF for digital, Tesseract OCR for scanned)
  │        Output: per-page text list
  ▼
Stage 2: Text Normalization (Arabic cleanup, OCR noise removal, per page)
  │
  ▼
Stage 3: Language Detection (Category 1/2/3 via character ratio heuristic)
  │
  ▼
Stage 4: Smart Segmented Chunking ← NEW in v2.0
  │        ├── Classification: first 3 pages + last page
  │        ├── Metadata: first 2 pages
  │        └── Summary: 3 segments (begin 20% + middle 60% + end 20%)
  ▼
Stage 5: Load LLM (Qwen2-7B Q4, loaded once, reused for all tasks)
  │
  ▼
Stage 6: Classification → JSON (category + confidence + reasoning)
  │
  ▼
Stage 7: Summarization → text (150-300 words, covers full doc spread)
  │
  ▼
Stage 8: Metadata Extraction → JSON (title, author, date, entities)
  │
  ▼
Stage 9: Save Results → _results.json
```

### Execution Command
```
python poc.py ./path/to/your/document.pdf
```

### Expected Terminal Output
```
============================================================
  DOCUMENT INTELLIGENCE POC v2.0
  Smart Segmented Chunking
  Arabic + English · Classify · Summarize · Metadata
============================================================

📁 File: test_document.pdf (2.3 MB)

📄 Page Analysis: 45 pages total
   ├── Digital: 42 pages
   └── Scanned: 3 pages

🔍 Running OCR on 3 scanned pages...
   ├── Page 12: 834 chars extracted
   ├── Page 13: 612 chars extracted
   ├── Page 28: 445 chars extracted

✅ Total extracted text: 52341 characters

🧹 Normalizing text...
   ✅ Cleaned: 48291 chars across 45 pages

🌐 Language: Category 3 (Mixed Arabic+English)
   ├── Arabic: 62.3%
   └── English: 37.7%

✂️  Chunking Strategy:
   Total pages: 45
   Mode: 3-SEGMENT SAMPLING
   ├── Beginning: pages 1-9
   ├── Middle:    pages ~21-25
   └── End:       pages 37-45

⚙️  Loading model: ./models/qwen2-7b-instruct-q4_k_m.gguf
   ✅ Model loaded successfully

🏷️  Running classification...
   📌 Classification input: first 3 pages + last page (4312 chars)

📝 Running summarization...
   📌 Summary input: 3 segments across 45 pages (5847 chars)
      ├── Beginning: pages 1-9 (2000 chars)
      ├── Middle:    pages 21-25 (1847 chars)
      └── End:       pages 37-45 (2000 chars)

🔍 Running metadata extraction...
   📌 Metadata input: first 2 pages (1834 chars)

============================================================
  RESULTS
============================================================

📁 FILE: test_document.pdf
   Pages: 45 (Digital: 42, Scanned: 3)

🌐 LANGUAGE: Category 3 (Mixed Arabic+English)
   Arabic: 62.3% | English: 37.7%

✂️  CHUNKING:
   Classification: first 3 pages + last page
   Summarization:  3 segments (begin + middle + end)
   Metadata:       first 2 pages

🏷️  CLASSIFICATION:
   Category:   Government/Regulatory
   Confidence: 0.87
   Reasoning:  Document contains regulatory guidelines...

📝 SUMMARY:
   ...

🔍 METADATA (from PDF):
   ...

🔍 METADATA (from LLM):
   ...

💾 Results saved to: ./test_document_results.json
============================================================
```

### Known Limitations
1. Summarization covers approximately 50 percent of the document via sampling, not 100 percent. Important details in unsampled pages will be missed. This is a deliberate trade-off for single-call inference on 8GB RAM.
2. The middle segment samples from the center of the middle section. If the document has critical content at pages 15 to 20 but the center is page 23, those pages are missed. This is acceptable for a POC.
3. Classification uses only first 3 pages plus last page. For documents where the category signal is in the middle sections, classification may be inaccurate.
4. OCR quality on Arabic scanned documents depends on scan quality and font. Handwritten Arabic is not supported.
5. Tesseract Arabic OCR is decent but not state-of-the-art. For production, Surya OCR or PaddleOCR would be better but they require more RAM.
6. The 7B model may produce occasional JSON parsing errors. The script handles this gracefully by falling back to raw text output via the reusable parse_json_response function.
7. No Hijri date conversion is implemented programmatically. The LLM is asked to extract Hijri dates if it finds them, but no hijri-converter library is used.
8. No confidence-based escalation. All documents are processed by the same model regardless of difficulty.
9. No LLM-based OCR text correction. This was excluded to save RAM and compute on the 8GB machine.
10. Per-page text storage increases memory usage slightly compared to v1.0 but the increase is negligible (text buffers are small relative to model memory).

### Success Criteria for POC
- The script runs end-to-end without crashing on at least 5 test documents
- Digital PDF text extraction works correctly for English and Arabic
- Scanned PDF OCR produces readable text for English and Arabic
- Language detection correctly identifies English, Arabic, and mixed documents
- Chunking strategy correctly selects different page ranges for each task
- Summary covers content from beginning, middle, and end of the document (not just the first pages)
- Classification returns a sensible category with reasoning
- Metadata extraction correctly identifies at least 3 out of 5 fields (title, author, date, topic, document type) when they are present in the document
- Total processing time per document is under 5 minutes on CPU

### Relationship to Production Architecture
This POC validates the core pipeline logic (Stages 0 through 8 from the production architecture v2.0) on a single machine with a single model. The segmented chunking approach is a lightweight substitute for the full Map-Reduce summarization planned for production. The production system will differ in these ways: multiple models routed by language (Jais for Arabic, Mixtral for English), GPU-accelerated inference via vLLM, full hierarchical chunking with Map-Reduce across all chunks, RAG retrieval layer with pgvector and MMR, LLM-based OCR text correction, LangGraph orchestration with conditional routing, Celery async batch processing, confidence-based model escalation, full evaluation benchmarks across GPU tiers, and API/UI layers. The POC proves the pipeline flow and chunking logic work before investing in production infrastructure.