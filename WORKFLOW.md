# AI Content Detector — How It Works

## System Architecture

```
User uploads file (Image / PDF)
         │
         ▼
  ┌─────────────┐
  │  Frontend   │  Expo Web (React Native Web) — localhost:8081
  │  index.tsx  │  Picks file → sends multipart/form-data POST
  └──────┬──────┘
         │ HTTP POST /analyze
         ▼
  ┌─────────────────────────────────────────────────────────┐
  │              FastAPI Backend — localhost:8000            │
  │                                                         │
  │  ┌─────────────────┐      ┌──────────────────────────┐  │
  │  │  Metadata Layer │      │  ML Model Layer          │  │
  │  │  (Instant, ~0ms)│      │  (HF Inference API)      │  │
  │  └────────┬────────┘      └────────────┬─────────────┘  │
  │           │                            │                 │
  │           └────────────┬───────────────┘                 │
  │                        ▼                                 │
  │              Combined Verdict Engine                     │
  │       (weighted blend: 70% model + 30% metadata)        │
  └────────────────────────┬────────────────────────────────┘
                           │ JSON response
                           ▼
                    result.tsx (UI)
```

---

## Step-by-Step Processing Pipeline

### Step 1 — File Upload
- Frontend sends file via `multipart/form-data` POST to `/analyze`
- Max upload size: **25 MB**
- Supported types: PNG, JPEG, WEBP, BMP, TIFF, PDF

---

### Step 2 — Metadata Analysis (runs for all files, ~0–5ms)

#### For Images (`metadata.py`)
Scans three layers of metadata:

| Layer | What it checks | AI Tools Detected |
|-------|---------------|-------------------|
| **PNG text chunks** | Keys like `parameters`, `prompt`, `workflow`, `seed`, `sampler` | Stable Diffusion, ComfyUI, InvokeAI |
| **EXIF Software tag** | Tag 305 — the software that created the file | DALL·E (OpenAI), Midjourney, Firefly, Imagen |
| **exifread library** | Deep EXIF scan for any AI-related tags | All of the above + more |

**Score rules:**
- AI keyword found in any layer → score = **0.95**
- PNG file with no EXIF at all → score = **0.35** (slightly suspicious)
- Everything else → score = **0.0**

#### For PDFs (`pdf_utils.py`)
Reads PDF document metadata fields: `/Producer`, `/Creator`, `/Author`, `/Title`

Scans for keywords: `chatgpt`, `openai`, `gpt-`, `claude`, `anthropic`, `gemini`, `bard`, `midjourney`, `stable diffusion`, `dall`, `canva ai`, `copilot`, `notion ai`, `jasper`, `sudowrite`

**Score rules:**
- AI keyword found → score = **0.85**
- No AI keyword → score = **0.0**

---

### Step 3 — Image Rendering (PDF only, ~100–500ms per page)

- Uses **PyMuPDF (fitz)** to render each PDF page as a PNG image
- Scale: **2.0x matrix** (high resolution for better classification)
- Max pages analyzed: **5** (configurable via `PDF_MAX_PAGES` in `.env`)
- Each rendered page PNG is passed to the ML model individually

---

### Step 4 — ML Model Classification (`classifier.py`)

#### Model Used
| Property | Value |
|----------|-------|
| **Model ID** | `Organika/sdxl-detector` |
| **Hosted at** | Hugging Face Inference API |
| **Model type** | Image Classification (Vision Transformer / CNN) |
| **Trained on** | Real photographs vs SDXL-generated images |
| **Output labels** | `human` (real) / `artificial` (AI) |

#### What the model can and cannot detect

| Can detect ✅ | Cannot detect ❌ |
|--------------|-----------------|
| Stable Diffusion (SDXL) images | AI-written text (ChatGPT, Gemini, etc.) |
| Photorealistic AI portraits | Charts/tables/diagrams made by AI |
| AI landscape/nature images | Non-photorealistic AI art |
| SDXL-based PDF page images | Lightly edited real photos |

#### Image Pre-processing (before sending to model)
1. Decode image bytes → RGB mode (strips alpha channel)
2. Resize: long side capped at **1024px** (LANCZOS resampling)
3. Re-encode as **JPEG, quality=92**
4. Send as raw bytes (`Content-Type: application/octet-stream`)

#### API Call Flow
```
POST https://router.huggingface.co/hf-inference/models/Organika/sdxl-detector
  Headers: Authorization: Bearer <HF_TOKEN>
           Content-Type: application/octet-stream
  Body: raw JPEG bytes

Response: [{"label": "human", "score": 0.9977}, {"label": "artificial", "score": 0.0023}]
```
- On **503** (model cold-starting on HF servers): retries once with `?wait_for_model=true`
- Fallback URL: `https://api-inference.huggingface.co/models/Organika/sdxl-detector`

---

### Step 5 — Combined Verdict Engine (`main.py`)

Combines metadata score + model score using a weighted formula:

```
if metadata_score >= 0.8:
    final_ai_prob = max(model_score, metadata_score)   ← metadata overrides
else:
    final_ai_prob = 0.7 × model_score + 0.3 × metadata_score
```

**Confidence levels:**

| AI Probability | Confidence |
|---------------|------------|
| ≥ 85% or ≤ 15% | **High** |
| ≥ 65% or ≤ 35% | **Medium** |
| 35%–65% | **Low** |

**Final label:**
- ≥ 50% → `AI-generated`
- < 50% → `Likely human / real`

---

## Model Performance

### `Organika/sdxl-detector`

| Metric | Value |
|--------|-------|
| **Reported accuracy** | ~97–99% on SDXL vs real photo benchmarks |
| **Best at** | Photorealistic AI images from SDXL / Stable Diffusion |
| **Weakness** | Non-SDXL generators (DALL·E, Midjourney v6, Flux) — lower accuracy |
| **Input size** | Any resolution (we cap at 1024px) |
| **Input format** | JPEG / PNG / WEBP |
| **Context** | Single image only — no temporal/sequence understanding |

### Classification Time (typical)

| Stage | Time |
|-------|------|
| Metadata scan (image) | ~1–5 ms |
| Metadata scan (PDF) | ~5–20 ms |
| PDF page rendering (per page) | ~100–500 ms |
| HF API call — model warm | ~300–800 ms per image |
| HF API call — model cold (first call) | ~15–30 seconds (HF spinning up) |
| **Total for 1 image** | ~0.5–1 second |
| **Total for PDF (5 pages, warm)** | ~3–8 seconds |
| **Total for PDF (5 pages, cold)** | ~20–35 seconds |

> **Why the first call is slow:** HuggingFace serverless inference puts idle models to sleep. The first request wakes the model (handled automatically by the `wait_for_model=true` retry). Subsequent calls within ~10 minutes are fast.

---

## Configuration (backend/.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_MODEL_ID` | `Organika/sdxl-detector` | HuggingFace model to use |
| `HF_TOKEN` | *(required)* | HF API token — get free at huggingface.co/settings/tokens |
| `PDF_MAX_PAGES` | `5` | Max pages to analyze per PDF |
| `MAX_UPLOAD_MB` | `25` | Max file size |
| `HOST` | `0.0.0.0` | Backend bind address |
| `PORT` | `8000` | Backend port |

---

## Alternative Models (drop-in replacement)

Change `HF_MODEL_ID` in `backend/.env` to switch:

| Model ID | Good for | Notes |
|----------|----------|-------|
| `Organika/sdxl-detector` | SDXL/SD photorealistic images | **Current default** — high accuracy on SDXL |
| `Ateeqq/ai-vs-human-image-detector` | General AI vs real photos | Broader coverage, slightly lower precision |
| `umm-maheshwar/ai-image-detector` | General purpose | Community model |

---

## Data Flow Summary

```
File uploaded
    │
    ├─[image]──► Read EXIF/PNG metadata ──► score_meta (0.0–0.95)
    │             │
    │             ▼
    │            Normalize image (max 1024px JPEG)
    │             │
    │             ▼
    │            HF Inference API call ──► score_model (0.0–1.0)
    │             │
    │             ▼
    │            Blend: 0.7×score_model + 0.3×score_meta
    │             │
    │             ▼
    │            Verdict (AI/Real + confidence)
    │
    └─[pdf]───► Read /Producer /Creator metadata ──► score_meta
                │
                ▼
               Render pages 1–5 as PNG (PyMuPDF, 2x scale)
                │
                ▼
               For each page: normalize + HF API call ──► page scores
                │
                ▼
               Take MAX page AI score ──► score_model
                │
                ▼
               Blend: 0.7×score_model + 0.3×score_meta
                │
                ▼
               Verdict (AI/Real + confidence + per-page breakdown)
```
