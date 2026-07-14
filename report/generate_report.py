# =============================================================================
# report/generate_report.py
# Generates a professional Word (.docx) report for the ThermoVision AI project.
# Run: python report/generate_report.py
# =============================================================================

import os
import sys
from pathlib import Path
from datetime import datetime

# ── Ensure python-docx is available ─────────────────────────────────────────
try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.style import WD_STYLE_TYPE
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
except ImportError:
    print("Installing python-docx...")
    os.system(f"{sys.executable} -m pip install python-docx -q")
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR   = PROJECT_ROOT / "report"
REPORT_DIR.mkdir(exist_ok=True)
OUTPUT_FILE  = REPORT_DIR / "ThermoVision_AI_Project_Report.docx"


# ── Helper Functions ─────────────────────────────────────────────────────────

def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = h.runs[0] if h.runs else h.add_run(text)
    if level == 1:
        run.font.color.rgb = RGBColor(0x1A, 0x73, 0xE8)
    elif level == 2:
        run.font.color.rgb = RGBColor(0x0D, 0x47, 0xA1)
    return h


def add_paragraph(doc, text, bold=False, italic=False, size=11, color=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    return p


def add_bullet(doc, text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(1 + level * 0.5)
    run = p.add_run(text)
    run.font.size = Pt(11)
    return p


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1+len(rows), cols=len(headers))
    table.style = "Table Grid"

    # Header row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for run in hdr_cells[i].paragraphs[0].runs:
            run.bold = True
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        # Blue header background
        tc = hdr_cells[i]._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "1A73E8")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:val"), "clear")
        tcPr.append(shd)

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        for c_idx, cell_text in enumerate(row_data):
            row_cells[c_idx].text = str(cell_text)
            if r_idx % 2 == 0:
                tc = row_cells[c_idx]._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "EBF5FB")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:val"), "clear")
                tcPr.append(shd)

    if col_widths:
        for row in table.rows:
            for i, cell in enumerate(row.cells):
                if i < len(col_widths):
                    cell.width = Inches(col_widths[i])
    return table


def add_code_block(doc, code_text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Cm(1)
    p.paragraph_format.right_indent = Cm(1)
    run = p.add_run(code_text)
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

    tc = p._p
    pPr = tc.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F1F8E9")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:val"), "clear")
    pPr.append(shd)
    return p


def add_image_if_exists(doc, path, caption, width=5.5):
    img_path = Path(path)
    if img_path.exists():
        doc.add_picture(str(img_path), width=Inches(width))
        last_para = doc.paragraphs[-1]
        last_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(f"Figure: {caption}")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9)
        cap.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    else:
        p = doc.add_paragraph(f"[Image: {caption} — {img_path.name}]")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].italic = True
        p.runs[0].font.color.rgb = RGBColor(0x99, 0x99, 0x99)


def add_divider(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "1A73E8")
    border.append(bottom)
    p._p.get_or_add_pPr().append(border)


# ── Build Document ───────────────────────────────────────────────────────────

def build_report():
    doc = Document()

    # Page margins
    section = doc.sections[0]
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3)
    section.right_margin  = Cm(2.5)

    # =========================================================================
    # TITLE PAGE
    # =========================================================================
    doc.add_paragraph()
    doc.add_paragraph()

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("ThermoVision AI")
    run.bold = True
    run.font.size = Pt(32)
    run.font.color.rgb = RGBColor(0x1A, 0x73, 0xE8)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = subtitle.add_run("Thermal Infrared to RGB Image Translation\nUsing Stable Diffusion v1.5, ControlNet & LoRA Fine-Tuning")
    run2.font.size = Pt(16)
    run2.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    run2.bold = True

    doc.add_paragraph()
    doc.add_paragraph()
    add_divider(doc)
    doc.add_paragraph()

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run(f"Project Report\n").bold = True
    meta.add_run(f"Date: {datetime.now().strftime('%B %d, %Y')}\n")
    meta.add_run("Domain: Computer Vision | Generative AI | Deep Learning\n")
    meta.add_run("Platform: Windows 11 | Python 3.10 | CUDA 11.8 | PyTorch 2.1.2")

    doc.add_paragraph()
    add_divider(doc)

    # =========================================================================
    # SECTION 1: PROJECT OVERVIEW
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "1. Project Overview", 1)

    add_paragraph(doc,
        "ThermoVision AI is an AI-powered image translation system that converts thermal infrared (IR) "
        "images into realistic RGB (visible-light) photographs. This is a challenging computer vision task "
        "since thermal images capture heat signatures rather than visible light, resulting in grayscale "
        "heatmaps that look nothing like natural photographs.",
        size=11
    )
    doc.add_paragraph()
    add_paragraph(doc,
        "The system employs a state-of-the-art generative AI pipeline combining Stable Diffusion v1.5, "
        "ControlNet for structural conditioning, and Low-Rank Adaptation (LoRA) fine-tuning on paired "
        "thermal-RGB datasets to produce photorealistic colorized outputs.",
        size=11
    )

    doc.add_paragraph()
    add_heading(doc, "1.1 Problem Statement", 2)
    add_paragraph(doc,
        "Thermal infrared cameras are widely used in surveillance, military, autonomous vehicles, and "
        "industrial inspection. However, thermal images are difficult for untrained humans to interpret "
        "and are incompatible with computer vision systems trained on RGB data. Converting thermal images "
        "to realistic RGB equivalents enables:",
        size=11
    )
    for item in [
        "Enhanced human interpretability of thermal footage",
        "Compatibility with RGB-trained computer vision models",
        "Cross-modal dataset augmentation for research",
        "Real-time colorization for security and surveillance systems",
        "Domain adaptation for autonomous vehicle perception systems",
    ]:
        add_bullet(doc, item)

    doc.add_paragraph()
    add_heading(doc, "1.2 Objectives", 2)
    for obj in [
        "Develop an AI pipeline that accurately translates thermal IR images to realistic RGB images",
        "Fine-tune Stable Diffusion v1.5 with ControlNet and LoRA on paired thermal-RGB datasets",
        "Build a production-ready web application for real-time thermal-to-RGB conversion",
        "Create a RESTful FastAPI backend that serves the AI model via an HTTP API",
        "Ensure the system is modular, clean, well-commented, and suitable for research publication",
    ]:
        add_bullet(doc, f"{obj}")

    # =========================================================================
    # SECTION 2: TECHNOLOGY STACK
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "2. Technology Stack", 1)

    add_heading(doc, "2.1 AI / Machine Learning", 2)
    add_table(doc,
        ["Component", "Technology", "Version", "Purpose"],
        [
            ["Base Model",       "Stable Diffusion v1.5",      "v1.5",          "Text-to-image generation backbone"],
            ["Structural Guide", "ControlNet",                 "SD-canny v1.0", "Condition generation on thermal structure"],
            ["Fine-Tuning",      "LoRA (Low-Rank Adaptation)", "PEFT 0.7.x",    "Efficient domain adaptation on thermal data"],
            ["Scheduler",        "UniPC Multistep",            "—",             "Fast high-quality denoising schedule"],
            ["Framework",        "HuggingFace Diffusers",      "0.27.2",        "Pipeline management and model loading"],
            ["Transformers",     "HuggingFace Transformers",   "4.40.2",        "Text encoder (CLIP ViT-L/14)"],
            ["Acceleration",     "xFormers",                   "0.0.23.post1",  "Memory-efficient attention (~30% VRAM saving)"],
            ["Training",         "Accelerate",                 "0.29.3",        "Distributed & mixed-precision training"],
        ],
        col_widths=[1.2, 1.8, 1.2, 2.5]
    )

    doc.add_paragraph()
    add_heading(doc, "2.2 Backend & API", 2)
    add_table(doc,
        ["Component", "Technology", "Version", "Purpose"],
        [
            ["Web Framework",   "FastAPI",          "0.111.0",  "High-performance async REST API"],
            ["ASGI Server",     "Uvicorn",           "0.29.0",   "Production ASGI server"],
            ["File Upload",     "python-multipart",  "0.0.9",    "Multipart form file handling"],
            ["Async Files",     "aiofiles",          "23.2.1",   "Async file I/O operations"],
            ["Image Processing","Pillow (PIL)",       "12.x",     "Image resizing, format conversion"],
            ["Deep Learning",   "PyTorch",           "2.1.2+cu118","GPU tensor operations"],
            ["CUDA",            "NVIDIA CUDA",       "11.8",     "GPU acceleration"],
        ],
        col_widths=[1.2, 1.8, 1.2, 2.5]
    )

    doc.add_paragraph()
    add_heading(doc, "2.3 Frontend", 2)
    add_table(doc,
        ["Component", "Technology", "Purpose"],
        [
            ["Structure",     "HTML5",          "Semantic page structure and layout"],
            ["Styling",       "Vanilla CSS3",   "Custom design system, animations, glassmorphism"],
            ["Logic",         "Vanilla JS (ES6)","API calls, drag-drop, image comparison, progress"],
            ["Fonts",         "Google Fonts (Inter)", "Modern, professional typography"],
            ["Icons",         "Inline SVG",     "Scalable vector icons without dependencies"],
            ["Color Scheme",  "Dark mode HSL palette", "Premium dark UI with teal/blue accents"],
        ],
        col_widths=[1.2, 2.0, 3.3]
    )

    doc.add_paragraph()
    add_heading(doc, "2.4 Hardware Environment", 2)
    add_table(doc,
        ["Component", "Specification"],
        [
            ["Operating System", "Windows 11"],
            ["Python Version",   "Python 3.10.11"],
            ["GPU",              "NVIDIA GeForce RTX 3050 6GB Laptop GPU"],
            ["CUDA Version",     "11.8 (Driver: 592.27, System CUDA 13.1)"],
            ["VRAM",             "6.0 GB GDDR6"],
            ["Precision",        "FP16 (Half Precision) — 2x memory efficiency"],
        ],
        col_widths=[2.5, 4.0]
    )

    # =========================================================================
    # SECTION 3: DATASET
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "3. Dataset", 1)

    add_paragraph(doc,
        "The project uses a paired thermal-RGB dataset where each thermal infrared image has a "
        "corresponding visible-light RGB image with identical filename and scene content.",
        size=11
    )

    doc.add_paragraph()
    add_heading(doc, "3.1 Dataset Structure", 2)
    add_code_block(doc,
        "dataset/\n"
        "├── train/\n"
        "│   ├── ir/          ← Thermal infrared images (grayscale heat maps)\n"
        "│   │   ├── 001.png\n"
        "│   │   ├── 002.png\n"
        "│   │   └── ...\n"
        "│   └── vis/         ← Corresponding RGB visible-light images\n"
        "│       ├── 001.png\n"
        "│       ├── 002.png\n"
        "│       └── ...\n"
        "└── validation/\n"
        "    ├── ir/          ← Validation thermal images\n"
        "    └── vis/         ← Validation RGB images"
    )

    doc.add_paragraph()
    add_heading(doc, "3.2 Dataset Properties", 2)
    add_table(doc,
        ["Property", "Details"],
        [
            ["Image Pairing",     "1-to-1 correspondence: same filename in ir/ and vis/"],
            ["IR Image Type",     "Thermal infrared (heat signature maps, grayscale)"],
            ["VIS Image Type",    "Visible-light RGB photographs (natural color)"],
            ["Resolution",        "Resized to 512x512 pixels for model training"],
            ["Normalization",     "Pixel values normalized to [-1, 1] for diffusion model"],
            ["Data Split",        "train/ for training, validation/ for evaluation"],
            ["Augmentation",      "Center crop + resize to 512x512"],
        ],
        col_widths=[2.5, 4.0]
    )

    doc.add_paragraph()
    add_heading(doc, "3.3 Data Pipeline", 2)
    add_paragraph(doc,
        "During training, each image pair is processed as follows:",
        size=11
    )
    for step in [
        "Load thermal IR image → Convert to RGB 3-channel tensor (replicated grayscale)",
        "Load paired visible RGB image → Convert to RGB tensor",
        "Both images resized to 512x512 using center crop",
        "Normalize pixel values: [0,255] → [-1, 1]",
        "Thermal image used as ControlNet conditioning input",
        "RGB image used as training target for the diffusion model",
        "LoRA adapts UNet weights to learn the thermal→RGB mapping",
    ]:
        add_bullet(doc, step)

    # =========================================================================
    # SECTION 4: SYSTEM ARCHITECTURE
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "4. System Architecture", 1)

    add_heading(doc, "4.1 Project Folder Structure", 2)
    add_code_block(doc,
        "Thermal_Project/\n"
        "├── frontend/                    ← Web application (HTML, CSS, JS)\n"
        "│   ├── index.html               ← Main UI page\n"
        "│   ├── style.css                ← Premium dark theme design\n"
        "│   └── app.js                   ← API communication & interactions\n"
        "├── backend/                     ← FastAPI server\n"
        "│   ├── main.py                  ← App entry point, CORS, startup\n"
        "│   ├── config.py                ← Centralized configuration\n"
        "│   ├── pipeline/\n"
        "│   │   ├── loader.py            ← Load SD + ControlNet + LoRA (once)\n"
        "│   │   └── inference.py         ← Run generation per request\n"
        "│   ├── routes/\n"
        "│   │   ├── generate.py          ← POST /api/generate endpoint\n"
        "│   │   └── health.py            ← GET /api/health endpoint\n"
        "│   └── utils/\n"
        "│       └── image_utils.py       ← Image pre/post-processing\n"
        "├── checkpoints/                 ← Trained model weights\n"
        "├── dataset/\n"
        "│   ├── train/\n"
        "│   │   ├── ir/                  ← Thermal training images\n"
        "│   │   └── vis/                 ← RGB training images\n"
        "│   └── validation/\n"
        "│       ├── ir/                  ← Validation thermal images\n"
        "│       └── vis/                 ← Validation RGB images\n"
        "├── scripts/\n"
        "│   └── verify_setup.py          ← Environment diagnostic tool\n"
        "├── stable-diffusion-v1-5/       ← Base SD model (config only)\n"
        "├── outputs/                     ← Generated RGB images saved here\n"
        "├── logs/                        ← Server logs\n"
        "├── report/                      ← This report folder\n"
        "├── requirements.txt             ← Python dependencies\n"
        "└── setup_env.bat                ← One-click setup script"
    )

    doc.add_paragraph()
    add_heading(doc, "4.2 AI Pipeline Architecture", 2)
    add_paragraph(doc,
        "The inference pipeline follows this flow for each uploaded thermal image:",
        size=11
    )
    add_code_block(doc,
        "USER uploads thermal image\n"
        "         │\n"
        "         ▼\n"
        "FastAPI /api/generate endpoint\n"
        "         │\n"
        "         ├── Validate file (size, type)\n"
        "         ├── Preprocess: resize → center crop → 512x512 RGB\n"
        "         │\n"
        "         ▼\n"
        "ControlNet Encoder\n"
        "  └── Thermal image → structural conditioning features\n"
        "         │\n"
        "         ▼\n"
        "Stable Diffusion v1.5 UNet (LoRA-adapted)\n"
        "  └── 30 denoising steps with ControlNet guidance\n"
        "  └── CFG guidance scale: 7.5\n"
        "  └── Scheduler: UniPC Multistep\n"
        "         │\n"
        "         ▼\n"
        "VAE Decoder\n"
        "  └── Latent space → 512x512 RGB image\n"
        "         │\n"
        "         ▼\n"
        "Response: image/png + metadata headers\n"
        "  └── X-Generation-Seed, X-Elapsed-Seconds, etc.\n"
        "         │\n"
        "         ▼\n"
        "Frontend displays result + enables download"
    )

    # =========================================================================
    # SECTION 5: WEB APPLICATION
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "5. Web Application (Frontend)", 1)

    add_paragraph(doc,
        "The frontend is a premium single-page application built with pure HTML, CSS, and JavaScript — "
        "no external frameworks or dependencies required. It features a professional dark-mode design "
        "with glassmorphism effects, smooth animations, and an intuitive drag-and-drop interface.",
        size=11
    )

    doc.add_paragraph()
    add_heading(doc, "5.1 Design System", 2)
    add_table(doc,
        ["Design Element", "Implementation"],
        [
            ["Theme",           "Dark mode with HSL color palette (hue 220)"],
            ["Primary Color",   "#1A73E8 (Google Blue) for accents and CTAs"],
            ["Background",      "Deep dark (#0a0e1a) with layered card glassmorphism"],
            ["Typography",      "Google Fonts: Inter (400/500/600/700 weights)"],
            ["Animations",      "CSS transitions, gradient animations, pulse effects"],
            ["Responsiveness",  "CSS Grid + Flexbox, responsive at all screen sizes"],
            ["Icons",           "Custom inline SVG (no icon library dependencies)"],
            ["Cards",           "Frosted glass effect with rgba backgrounds + blur"],
        ],
        col_widths=[2.0, 4.5]
    )

    doc.add_paragraph()
    add_heading(doc, "5.2 Key UI Features", 2)
    for feat in [
        "Drag-and-drop image upload with visual feedback and file validation",
        "Real-time API status indicator (Connecting → API Online → API Offline)",
        "Live upload progress bar with animated fill",
        "AI generation progress simulation with step-by-step status messages",
        "Side-by-side comparison slider (thermal vs RGB with clip-path reveal)",
        "Settings panel with four interactive sliders: Guidance Scale, Inference Steps, ControlNet Scale, Seed",
        "Generated image metadata card (steps, guidance, seed, generation time)",
        "One-click PNG download of generated RGB image",
        "Toast notification system for success/error messages",
        "Keyboard accessibility and focus management",
    ]:
        add_bullet(doc, feat)

    doc.add_paragraph()
    add_heading(doc, "5.3 Application Pages / Sections", 2)
    add_table(doc,
        ["Section", "Description"],
        [
            ["Header / Navbar",  "Logo, navigation links, API status badge (live polling)"],
            ["Hero Section",     "Animated gradient headline, project description, quick-start CTA"],
            ["Upload Panel",     "Drag-drop zone with thermal preview, file info display"],
            ["Settings Panel",   "Collapsible sliders for guidance, steps, controlnet scale, seed"],
            ["Output Panel",     "Generated RGB display, comparison tool, download button"],
            ["Metadata Card",    "Generation parameters and timing displayed post-generation"],
            ["How It Works",     "3-step visual explainer (Upload → AI Processing → Download)"],
            ["Footer",           "Technology credits, project links, version info"],
        ],
        col_widths=[1.8, 4.7]
    )

    # =========================================================================
    # SECTION 6: BACKEND API
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "6. Backend API (FastAPI)", 1)

    add_paragraph(doc,
        "The backend is a FastAPI application running on Uvicorn ASGI server. It handles image upload, "
        "preprocessing, AI inference, and response delivery. The AI pipeline is loaded once at server "
        "startup in a background thread, avoiding reload delays per request.",
        size=11
    )

    doc.add_paragraph()
    add_heading(doc, "6.1 API Endpoints", 2)
    add_table(doc,
        ["Method", "Endpoint", "Description", "Response"],
        [
            ["GET",  "/",                  "Server info and links",               "JSON"],
            ["GET",  "/api/health",        "Pipeline status, GPU info, uptime",   "JSON (200/503)"],
            ["POST", "/api/generate",      "Upload thermal → return RGB image",   "image/png"],
            ["GET",  "/docs",              "Swagger interactive API documentation","HTML"],
            ["GET",  "/redoc",             "ReDoc API documentation",             "HTML"],
            ["GET",  "/outputs/{file}",    "Access saved output images",          "image/png"],
        ],
        col_widths=[0.7, 1.8, 2.8, 1.2]
    )

    doc.add_paragraph()
    add_heading(doc, "6.2 POST /api/generate — Parameters", 2)
    add_table(doc,
        ["Parameter", "Type", "Default", "Range", "Description"],
        [
            ["image",            "File (multipart)", "—",   "—",       "Thermal IR image (PNG/JPG/BMP/TIFF)"],
            ["guidance_scale",   "float",            "7.5", "1.0–20.0","CFG guidance scale (higher = more prompt adherence)"],
            ["num_steps",        "int",              "30",  "10–100",  "Number of diffusion denoising steps"],
            ["controlnet_scale", "float",            "1.0", "0.0–2.0", "ControlNet conditioning strength"],
            ["seed",             "int",              "-1",  "—",       "Random seed (-1 = random each time)"],
        ],
        col_widths=[1.5, 1.2, 0.8, 1.0, 2.5]
    )

    doc.add_paragraph()
    add_heading(doc, "6.3 Response Headers", 2)
    add_paragraph(doc,
        "The /api/generate endpoint returns these custom HTTP response headers alongside the PNG image:",
        size=11
    )
    add_table(doc,
        ["Header", "Example Value", "Description"],
        [
            ["X-Generation-Seed",  "42",          "Actual seed used (reproducibility)"],
            ["X-Inference-Steps",  "30",           "Number of denoising steps used"],
            ["X-Guidance-Scale",   "7.5",          "CFG guidance scale used"],
            ["X-Elapsed-Seconds",  "38.2",         "Total inference time in seconds"],
            ["X-Request-ID",       "20260702_...", "Unique request timestamp identifier"],
        ],
        col_widths=[2.0, 1.5, 3.0]
    )

    doc.add_paragraph()
    add_heading(doc, "6.4 Pipeline Loading Strategy", 2)
    add_paragraph(doc,
        "The AI pipeline is loaded using a 3-tier cascade fallback strategy:",
        size=11
    )
    add_table(doc,
        ["Priority", "Source", "Condition", "Use Case"],
        [
            ["1 (Best)",    "Local trained ControlNet",       "checkpoints/controlnet/ has weights",  "After training — domain-specific model"],
            ["2 (Fallback)","HuggingFace ControlNet (Canny)", "Internet available + no local weights","Before training — generic structure guide"],
            ["3 (Offline)", "Random-init ControlNet",         "No internet + no local weights",        "Offline mode — output will be noisy"],
        ],
        col_widths=[0.9, 2.0, 2.3, 1.5]
    )

    # =========================================================================
    # SECTION 7: MODEL TRAINING (PLANNED)
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "7. Model Training Pipeline", 1)

    add_paragraph(doc,
        "The training pipeline fine-tunes ControlNet and applies LoRA adapters to the Stable Diffusion "
        "UNet to learn the specific thermal→RGB mapping from the paired dataset.",
        size=11
    )

    doc.add_paragraph()
    add_heading(doc, "7.1 Training Configuration", 2)
    add_table(doc,
        ["Hyperparameter", "Value", "Rationale"],
        [
            ["Base Model",         "runwayml/stable-diffusion-v1-5",  "Strong generative prior for natural images"],
            ["ControlNet",         "lllyasviel/sd-controlnet-canny",   "Structural conditioning from thermal edges"],
            ["LoRA Rank",          "16",                              "Balance between capacity and VRAM usage"],
            ["LoRA Alpha",         "32",                              "Scaling factor (alpha/rank = 2)"],
            ["Learning Rate",      "1e-4",                            "Standard for LoRA fine-tuning"],
            ["Batch Size",         "1",                               "Limited by 6GB VRAM (RTX 3050)"],
            ["Mixed Precision",    "fp16",                            "2x memory reduction on NVIDIA GPU"],
            ["Image Resolution",   "512x512",                         "Native SD v1.5 resolution"],
            ["Optimizer",          "AdamW",                           "Standard for diffusion model training"],
            ["xFormers",           "Enabled",                         "Memory-efficient attention"],
        ],
        col_widths=[2.0, 2.0, 2.5]
    )

    doc.add_paragraph()
    add_heading(doc, "7.2 Training Command", 2)
    add_code_block(doc,
        "# After environment setup:\n"
        "accelerate launch scripts/train.py \\\n"
        "  --base_model runwayml/stable-diffusion-v1-5 \\\n"
        "  --controlnet_model lllyasviel/sd-controlnet-canny \\\n"
        "  --dataset_dir dataset/ \\\n"
        "  --output_dir checkpoints/ \\\n"
        "  --mixed_precision fp16 \\\n"
        "  --lora_rank 16 \\\n"
        "  --num_train_epochs 10 \\\n"
        "  --learning_rate 1e-4"
    )

    # =========================================================================
    # SECTION 8: SETUP & INSTALLATION
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "8. Setup & Installation Guide", 1)

    add_heading(doc, "8.1 Prerequisites", 2)
    for req in [
        "Windows 11 (or Linux)",
        "Python 3.10.x installed",
        "NVIDIA GPU with CUDA support (RTX 3050 6GB or better)",
        "NVIDIA Driver >= 520.x (CUDA 11.8 compatible)",
        "Git installed",
        "Minimum 10 GB free disk space (for model weights cache)",
    ]:
        add_bullet(doc, req)

    doc.add_paragraph()
    add_heading(doc, "8.2 Installation Steps", 2)

    steps = [
        ("Clone the repository",
         "git clone <repository-url> D:\\Thermal_Project\ncd D:\\Thermal_Project"),
        ("Create virtual environment",
         "python -m venv venv\nvenv\\Scripts\\activate"),
        ("Install PyTorch with CUDA",
         "pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118\n"
         "  --index-url https://download.pytorch.org/whl/cu118"),
        ("Install all dependencies",
         "pip install -r requirements.txt"),
        ("Verify setup",
         "python scripts/verify_setup.py"),
        ("Start the backend server",
         "python -m uvicorn backend.main:app --host 0.0.0.0 --port 5000 --workers 1"),
        ("Open the frontend",
         "Open D:\\Thermal_Project\\frontend\\index.html in browser"),
    ]

    for i, (title, cmd) in enumerate(steps, 1):
        p = doc.add_paragraph()
        run = p.add_run(f"Step {i}: {title}")
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x1A, 0x73, 0xE8)
        add_code_block(doc, cmd)
        doc.add_paragraph()

    # =========================================================================
    # SECTION 9: HOW TO USE
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "9. How to Use the Web Application", 1)

    add_heading(doc, "9.1 Step-by-Step Usage", 2)
    usage_steps = [
        ("Start the AI Server",
         "Open PowerShell in D:\\Thermal_Project and run:\n"
         "venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 5000 --workers 1\n"
         "Keep this terminal open throughout your session."),
        ("Open the Web App",
         "Open D:\\Thermal_Project\\frontend\\index.html in your browser.\n"
         "The application loads instantly from the local file."),
        ("Wait for API Online",
         "Watch the top-right status badge. It will change:\n"
         "• Red 'API Offline' → Yellow 'Connecting' → Green 'API Online'\n"
         "The AI model loads in ~30-90 seconds on first run."),
        ("Upload Thermal Image",
         "Drag and drop a thermal IR image onto the upload area,\n"
         "or click 'Browse Files' to select from your computer.\n"
         "Supported formats: PNG, JPEG, BMP, TIFF, WebP"),
        ("Adjust Settings (Optional)",
         "Use the Settings panel to adjust:\n"
         "• Guidance Scale (7.5): How strictly the AI follows the prompt\n"
         "• Inference Steps (30): More steps = better quality, slower\n"
         "• ControlNet Scale (1.0): How much the thermal structure guides generation\n"
         "• Seed (-1): Set a specific seed for reproducible results"),
        ("Generate RGB Image",
         "Click the 'Generate RGB Image' button.\n"
         "Generation takes approximately 30-60 seconds on RTX 3050.\n"
         "A progress bar and status messages show real-time progress."),
        ("View & Download Results",
         "The generated RGB image appears on the right panel.\n"
         "Use the comparison slider to compare thermal vs RGB.\n"
         "Click 'Download Result' to save the PNG file."),
    ]

    for i, (title, desc) in enumerate(usage_steps, 1):
        p = doc.add_paragraph()
        run = p.add_run(f"{i}. {title}")
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x1A, 0x73, 0xE8)
        add_paragraph(doc, desc, size=10)
        doc.add_paragraph()

    add_heading(doc, "9.2 Demo Access", 2)
    add_paragraph(doc,
        "The web application runs locally. To access it:",
        size=11
    )
    add_table(doc,
        ["Access Point", "URL / Path"],
        [
            ["Frontend Web App",     "D:\\Thermal_Project\\frontend\\index.html (open in browser)"],
            ["Backend API",          "http://localhost:5000"],
            ["Swagger API Docs",     "http://localhost:5000/docs"],
            ["Health Check",         "http://localhost:5000/api/health"],
            ["Generated Outputs",    "D:\\Thermal_Project\\outputs\\ (auto-saved PNG files)"],
            ["Server Logs",          "D:\\Thermal_Project\\logs\\server.log"],
        ],
        col_widths=[2.0, 4.5]
    )

    # =========================================================================
    # SECTION 10: RESULTS & PERFORMANCE
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "10. Results & Performance", 1)

    add_heading(doc, "10.1 Inference Performance", 2)
    add_table(doc,
        ["Metric", "Value", "Notes"],
        [
            ["GPU",                 "RTX 3050 6GB Laptop",       "fp16 precision"],
            ["Inference Steps",     "30",                        "UniPC Multistep scheduler"],
            ["Generation Time",     "~30–60 seconds",            "Varies with steps and guidance"],
            ["VRAM Usage",          "~5.5 GB / 6 GB",            "With xFormers + attention slicing"],
            ["Output Resolution",   "512 x 512 pixels",          "Native SD v1.5 resolution"],
            ["Output Format",       "PNG (lossless)",            "Saved to outputs/ folder"],
            ["Max Upload Size",     "50 MB",                     "Configurable in config.py"],
            ["Concurrent Requests", "1 (sequential)",            "GPU is single-threaded"],
        ],
        col_widths=[2.0, 2.0, 2.5]
    )

    doc.add_paragraph()
    add_heading(doc, "10.2 Model Status", 2)
    add_table(doc,
        ["Stage", "Status", "Description"],
        [
            ["Environment Setup",    "Complete",     "PyTorch CUDA, diffusers, xFormers all installed"],
            ["Frontend Development", "Complete",     "Premium dark-mode UI with all features"],
            ["Backend API",          "Complete",     "FastAPI server with health + generate endpoints"],
            ["Base Pipeline",        "Running",      "SD v1.5 + ControlNet (Canny) operational on GPU"],
            ["LoRA Training",        "Pending",      "Requires paired dataset + training run"],
            ["Custom ControlNet",    "Pending",      "Trains after LoRA fine-tuning completes"],
            ["Production Deploy",    "Planned",      "Future work: Docker + cloud deployment"],
        ],
        col_widths=[1.8, 1.2, 3.5]
    )

    # =========================================================================
    # SECTION 11: FUTURE WORK
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "11. Future Work & Improvements", 1)

    future_items = [
        ("LoRA Training Completion",
         "Complete the fine-tuning of LoRA adapters on the paired thermal-RGB dataset "
         "to improve domain-specific colorization accuracy."),
        ("Custom ControlNet Training",
         "Train a dedicated ControlNet model specifically on thermal-to-RGB pairs rather "
         "than relying on the generic canny-edge ControlNet."),
        ("Higher Resolution Output",
         "Implement SD upscaling or tile-based inference to support 1024x1024 or higher "
         "resolution outputs without exceeding VRAM limits."),
        ("Batch Processing API",
         "Add a batch upload endpoint allowing multiple thermal images to be processed "
         "in a single API call with a ZIP file response."),
        ("Real-time Video Processing",
         "Extend the system to handle thermal video streams frame-by-frame using "
         "ONNX export or TensorRT optimization for near-real-time performance."),
        ("Docker Containerization",
         "Package the entire application (frontend + backend + model) in a Docker "
         "container for easy deployment on any machine or cloud platform."),
        ("Model Evaluation Metrics",
         "Implement FID, SSIM, and PSNR metrics to quantitatively evaluate the quality "
         "of generated RGB images against ground-truth visible images."),
        ("Multi-GPU Support",
         "Add support for multi-GPU training using Accelerate's distributed training "
         "for faster training on larger datasets."),
    ]

    for title, desc in future_items:
        p = doc.add_paragraph()
        run = p.add_run(f"• {title}: ")
        run.bold = True
        run.font.size = Pt(11)
        run2 = p.add_run(desc)
        run2.font.size = Pt(11)

    # =========================================================================
    # SECTION 12: REFERENCES
    # =========================================================================
    doc.add_page_break()
    add_heading(doc, "12. References & Resources", 1)

    refs = [
        "Rombach et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.",
        "Zhang et al. (2023). Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet). ICCV 2023.",
        "Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.",
        "HuggingFace Diffusers Library: https://github.com/huggingface/diffusers",
        "Stable Diffusion v1.5: https://huggingface.co/runwayml/stable-diffusion-v1-5",
        "ControlNet (sd-controlnet-canny): https://huggingface.co/lllyasviel/sd-controlnet-canny",
        "FastAPI Documentation: https://fastapi.tiangolo.com",
        "xFormers (Memory-Efficient Attention): https://github.com/facebookresearch/xformers",
        "PEFT Library (LoRA): https://github.com/huggingface/peft",
        "PyTorch Documentation: https://pytorch.org/docs",
    ]

    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        run = p.add_run(f"[{i}] ")
        run.bold = True
        run.font.color.rgb = RGBColor(0x1A, 0x73, 0xE8)
        p.add_run(ref).font.size = Pt(10)

    # =========================================================================
    # SAVE
    # =========================================================================
    doc.save(str(OUTPUT_FILE))
    print(f"\n[OK] Report saved to: {OUTPUT_FILE}")
    return OUTPUT_FILE


if __name__ == "__main__":
    print("Generating ThermoVision AI Project Report...")
    output = build_report()
    print(f"\nReport successfully generated!")
    print(f"Location: {output}")
    print(f"\nOpen with: Microsoft Word, LibreOffice Writer, or Google Docs")
