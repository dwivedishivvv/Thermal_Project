"""
ThermoVision AI - Highly Graphical PowerPoint Presentation Generator
Generates a detailed 19-slide PPTX with a clean Light Theme (white/slate),
visual diagrams (shapes, arrows, grids), mockups, and structural charts.
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# ── Color Palette (Light Theme / Slate Accent) ───────────────────────────────
C_BG            = RGBColor(248, 250, 252)   # Slate 50 (Slide Background)
C_CARD_BG       = RGBColor(255, 255, 255)   # White (Card backgrounds)
C_CARD_BORDER   = RGBColor(226, 232, 240)   # Slate 200 (Subtle borders)

C_TEXT_MAIN     = RGBColor(15, 23, 42)      # Slate 900 (High contrast dark grey)
C_TEXT_MUTED    = RGBColor(71, 85, 105)     # Slate 600 (Subtitles/body text)

# Accent Colors (Vibrant but professional)
C_BLUE          = RGBColor(2, 132, 199)     # Sky 600 (Primary accent)
C_ORANGE        = RGBColor(234, 88, 12)     # Orange 600 (Alerts/Warning)
C_PURPLE        = RGBColor(124, 58, 237)    # Violet 600 (LoRA)
C_GREEN         = RGBColor(22, 163, 74)     # Green 600 (Success/Stable Diffusion)
C_YELLOW        = RGBColor(217, 119, 6)     # Amber 600 (Schedulers)
C_RED           = RGBColor(220, 38, 38)     # Red 600 (Errors/Limits)

# Code Block Palette
C_CODE_BG       = RGBColor(241, 245, 249)   # Slate 100
C_CODE_TEXT     = RGBColor(15, 118, 110)    # Teal 700 (Greenish-blue code)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# ── Helper Functions ──────────────────────────────────────────────────────────

def new_slide(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    # Set background color
    f = sl.background.fill
    f.solid()
    f.fore_color.rgb = C_BG
    return sl


def rect(sl, l, t, w, h, bg_color, border_color=None, border_width=1):
    sh = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg_color
    if border_color:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_width)
    else:
        sh.line.fill.background()
    return sh


def rounded_rect(sl, l, t, w, h, bg_color, border_color=None, border_width=1.5):
    sh = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg_color
    if border_color:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_width)
    else:
        sh.line.fill.background()
    return sh


def arrow(sl, l, t, w, h, c):
    sh = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, l, t, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = c
    sh.line.fill.background()
    return sh


def circle(sl, l, t, r, c):
    sh = sl.shapes.add_shape(MSO_SHAPE.OVAL, l, t, r, r)
    sh.fill.solid()
    sh.fill.fore_color.rgb = c
    sh.line.fill.background()
    return sh


def txt(sl, s, l, t, w, h, sz=14, bold=False, c=C_TEXT_MAIN, al=PP_ALIGN.LEFT, fn="Segoe UI"):
    tb = sl.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = al
    r = p.add_run()
    r.text = s
    r.font.size = Pt(sz)
    r.font.bold = bold
    r.font.color.rgb = c
    r.font.name = fn
    return tb


def code_box(sl, code, l, t, w, h, sz=8.5):
    rounded_rect(sl, l, t, w, h, C_CODE_BG, C_CARD_BORDER, border_width=1)
    rect(sl, l, t, w, Pt(3), C_ORANGE)
    tb = sl.shapes.add_textbox(l + Inches(0.12), t + Inches(0.12), w - Inches(0.24), h - Inches(0.2))
    tf = tb.text_frame
    tf.word_wrap = False
    first = True
    for line in code.split("\n"):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        r = p.add_run()
        r.text = line
        r.font.size = Pt(sz)
        r.font.name = "Consolas"
        r.font.color.rgb = C_CODE_TEXT


def hdr(sl, title, sub=None):
    rect(sl, 0, 0, SLIDE_W, Inches(1.38), C_CARD_BG)
    rect(sl, 0, Inches(1.38), SLIDE_W, Pt(3), C_BLUE)
    txt(sl, title, Inches(0.4), Inches(0.08), Inches(12.5), Inches(0.78),
        sz=28, bold=True, c=C_BLUE)
    if sub:
        txt(sl, sub, Inches(0.4), Inches(0.85), Inches(12.5), Inches(0.48),
            sz=13.5, c=C_TEXT_MUTED)


# ── Slide Builders ────────────────────────────────────────────────────────────

def slide_01_cover(prs):
    sl = new_slide(prs)
    # Background decorations (overlapping light tech accent panels)
    rect(sl, Inches(0), Inches(0), SLIDE_W, Pt(5), C_BLUE)
    rect(sl, Inches(0), Inches(7.42), SLIDE_W, Pt(5), C_ORANGE)
    
    # Title container
    rounded_rect(sl, Inches(0.5), Inches(1.5), Inches(12.33), Inches(2.2), C_CARD_BG, C_CARD_BORDER)
    rect(sl, Inches(0.5), Inches(1.5), Inches(12.33), Pt(4), C_BLUE)
    
    txt(sl, "ThermoVision AI 🌡️📸", Inches(0.8), Inches(1.7), Inches(11.7), Inches(1.0),
        sz=54, bold=True, c=C_BLUE, al=PP_ALIGN.CENTER)
    txt(sl, "Thermal Infrared to Photorealistic RGB Image Translation Using Generative AI",
        Inches(0.8), Inches(2.8), Inches(11.7), Inches(0.6), sz=18, c=C_TEXT_MAIN, al=PP_ALIGN.CENTER)
    
    txt(sl, "Stable Diffusion v1.5   •   ControlNet   •   LoRA Adapter   •   FastAPI Backend",
        Inches(0.8), Inches(3.28), Inches(11.7), Inches(0.35), sz=12, c=C_TEXT_MUTED, al=PP_ALIGN.CENTER)
    
    # Large metrics cards
    stats = [
        ("4,146", "Training Pairs", C_BLUE),
        ("108", "Validation Files", C_ORANGE),
        ("1.35 GB", "ControlNet Weight", C_GREEN),
        ("25.9 MB", "LoRA Adapter", C_PURPLE)
    ]
    for i, (num, lbl, c) in enumerate(stats):
        x = Inches(0.5 + i * 3.12)
        rounded_rect(sl, x, Inches(4.0), Inches(2.97), Inches(1.3), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(4.0), Inches(2.97), Pt(4), c)
        txt(sl, num, x, Inches(4.15), Inches(2.97), Inches(0.55), sz=32, bold=True, c=c, al=PP_ALIGN.CENTER)
        txt(sl, lbl, x, Inches(4.78), Inches(2.97), Inches(0.35), sz=11, c=C_TEXT_MUTED, al=PP_ALIGN.CENTER)
        
    # Project presenter info banner
    rounded_rect(sl, Inches(0.5), Inches(5.6), Inches(12.33), Inches(0.8), C_CARD_BG, C_CARD_BORDER)
    txt(sl, "Presented to Project Mentor   |   Full-Stack Pipeline Completed   |   July 2026",
        Inches(0.5), Inches(5.85), Inches(12.33), Inches(0.4), sz=13, c=C_TEXT_MAIN, al=PP_ALIGN.CENTER, bold=True)


def slide_02_overview(prs):
    sl = new_slide(prs)
    hdr(sl, "Project Overview & Problem Statement 🎯", "Bridging the gap between infrared heat signatures and visible-light color distributions")
    
    # Left Box: Problem
    x1, w1 = Inches(0.4), Inches(6.0)
    rounded_rect(sl, x1, Inches(1.6), w1, Inches(3.9), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x1, Inches(1.6), w1, Pt(4), C_RED)
    txt(sl, "THE PHYSICS CHALLENGE ⚠️", x1 + Inches(0.2), Inches(1.75), w1 - Inches(0.4), Inches(0.35), sz=15, bold=True, c=C_RED)
    
    # Graphic flow inside left card
    rect(sl, x1 + Inches(0.5), Inches(2.3), Inches(2.0), Inches(0.6), C_CODE_BG)
    txt(sl, "Thermal IR\n(Heat Signatures)", x1 + Inches(0.5), Inches(2.32), Inches(2.0), Inches(0.58), sz=10, bold=True, al=PP_ALIGN.CENTER)
    
    arrow(sl, x1 + Inches(2.7), Inches(2.45), Inches(0.6), Inches(0.3), C_RED)
    
    rect(sl, x1 + Inches(3.5), Inches(2.3), Inches(2.0), Inches(0.6), C_CODE_BG)
    txt(sl, "Visible RGB\n(Reflected Light)", x1 + Inches(3.5), Inches(2.32), Inches(2.0), Inches(0.58), sz=10, bold=True, al=PP_ALIGN.CENTER)
    
    lines = [
        "• Thermal measures surface radiation; RGB measures color reflectivity.",
        "• High temperature variance does not map to a distinct color space.",
        "• One-to-Many mapping: A silver, red, and blue car can have identical heat maps.",
        "• Physics Limit: ~10-15% of RGB data is physically missing in raw IR data.",
    ]
    for idx, ln in enumerate(lines):
        txt(sl, ln, x1 + Inches(0.2), Inches(3.1) + Inches(idx * 0.55), w1 - Inches(0.4), Inches(0.5), sz=11, c=C_TEXT_MAIN)
        
    # Right Box: Solution
    x2, w2 = Inches(6.8), Inches(6.1)
    rounded_rect(sl, x2, Inches(1.6), w2, Inches(3.9), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x2, Inches(1.6), w2, Pt(4), C_GREEN)
    txt(sl, "AI TRANSLATION PIPELINE 💡", x2 + Inches(0.2), Inches(1.75), w2 - Inches(0.4), Inches(0.35), sz=15, bold=True, c=C_GREEN)
    
    # Graphic flow inside right card
    rect(sl, x2 + Inches(0.3), Inches(2.3), Inches(1.6), Inches(0.6), C_CODE_BG)
    txt(sl, "ControlNet\n(Locks Structure)", x2 + Inches(0.3), Inches(2.32), Inches(1.6), Inches(0.58), sz=9.5, bold=True, al=PP_ALIGN.CENTER)
    
    txt(sl, "+", x2 + Inches(2.0), Inches(2.4), Inches(0.3), Inches(0.4), sz=18, bold=True, al=PP_ALIGN.CENTER)
    
    rect(sl, x2 + Inches(2.4), Inches(2.3), Inches(1.5), Inches(0.6), C_CODE_BG)
    txt(sl, "LoRA\n(Domain Adaptation)", x2 + Inches(2.4), Inches(2.32), Inches(1.5), Inches(0.58), sz=9.5, bold=True, al=PP_ALIGN.CENTER)
    
    arrow(sl, x2 + Inches(4.0), Inches(2.45), Inches(0.4), Inches(0.3), C_GREEN)
    
    rect(sl, x2 + Inches(4.5), Inches(2.3), Inches(1.3), Inches(0.6), C_BLUE)
    txt(sl, "Photorealistic\nRGB", x2 + Inches(4.5), Inches(2.32), Inches(1.3), Inches(0.58), sz=9.5, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    sol_lines = [
        "• Stable Diffusion v1.5 acts as the strong prior for RGB scene synthesis.",
        "• Fully Trainable ControlNet learns IR edges and scene layouts.",
        "• LoRA adapter (r=8) changes text attention to prompt color domains.",
        "• Auto-Best evaluation returns the sharpest generation via Laplacian filter.",
    ]
    for idx, ln in enumerate(sol_lines):
        txt(sl, ln, x2 + Inches(0.2), Inches(3.1) + Inches(idx * 0.55), w2 - Inches(0.4), Inches(0.5), sz=11, c=C_TEXT_MAIN)
        
    # Lower alert bar
    rounded_rect(sl, Inches(0.4), Inches(5.7), Inches(12.5), Inches(1.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, Inches(0.4), Inches(5.7), Pt(4), Inches(1.3), C_BLUE)
    txt(sl, "🎯 STRATEGIC INDUSTRIAL APPLICATIONS & BENEFITS", Inches(0.6), Inches(5.8), Inches(12.1), Inches(0.3), sz=12, bold=True, c=C_BLUE)
    
    apps = [
        ("Night Surveillance 🌙", "Reconstructs nighttime IR footage into color RGB for security."),
        ("Medical Diagnostics 🩺", "Colorizes thermal scans to help clinicians pinpoint blood flow/inflammation."),
        ("Search & Rescue 🚁", "Translates drone thermal signatures into visual RGB to identify victims faster.")
    ]
    for i, (t, d) in enumerate(apps):
        dx = Inches(0.6 + i * 4.1)
        txt(sl, t, dx, Inches(6.15), Inches(3.8), Inches(0.25), sz=11, bold=True, c=C_ORANGE)
        txt(sl, d, dx, Inches(6.42), Inches(3.8), Inches(0.5), sz=10, c=C_TEXT_MUTED)


def slide_03_architecture(prs):
    sl = new_slide(prs)
    hdr(sl, "System Architecture 🏗️", "End-to-End full-stack data flow from client upload to generative AI pipeline execution")
    
    # 3 Architecture Columns
    cols = [
        ("1. FRONTEND SPA 🖥️", "frontend/ (HTML5/CSS3/Vanilla JS)", C_BLUE, [
            "• app.js API service orchestrator",
            "• Interactive Before/After split slider",
            "• Drag-and-drop file interface",
            "• Async status polling (health check)"
        ]),
        ("2. REST BACKEND API ⚙️", "backend/ (FastAPI + Uvicorn)", C_ORANGE, [
            "• main.py ASGI system coordinator",
            "• background pipeline loading thread",
            "• routes/generate.py endpoint handler",
            "• Custom HTTP header injection (seed, elapsed)"
        ]),
        ("3. AI PIPELINE ENGINE 🤖", "AI Model Core (PyTorch + Diffusers)", C_GREEN, [
            "• StableDiffusionControlNetPipeline",
            "• Trainable ControlNet (1.35 GB)",
            "• Low-Rank Adapter (LoRA) weights",
            "• Memory slicers and xFormers attention"
        ])
    ]
    
    for i, (title, tech, c, bullet_points) in enumerate(cols):
        x = Inches(0.4 + i * 4.3)
        rounded_rect(sl, x, Inches(1.7), Inches(3.9), Inches(4.3), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(1.7), Inches(3.9), Pt(5), c)
        
        txt(sl, title, x + Inches(0.2), Inches(1.9), Inches(3.5), Inches(0.35), sz=15, bold=True, c=c)
        txt(sl, tech, x + Inches(0.2), Inches(2.28), Inches(3.5), Inches(0.25), sz=10, c=C_TEXT_MUTED)
        
        rect(sl, x + Inches(0.2), Inches(2.6), Inches(3.5), Pt(1.5), C_CARD_BORDER)
        
        for idx, pt in enumerate(bullet_points):
            txt(sl, pt, x + Inches(0.2), Inches(2.8) + Inches(idx * 0.65), Inches(3.5), Inches(0.55), sz=11, c=C_TEXT_MAIN)
            
        # Draw system flow arrow between boxes
        if i < 2:
            arrow(sl, x + Inches(3.93), Inches(3.7), Inches(0.34), Inches(0.3), C_BLUE)
            
    # Bottom flow summary
    rounded_rect(sl, Inches(0.4), Inches(6.2), Inches(12.5), Inches(0.8), C_CARD_BG, C_CARD_BORDER)
    txt(sl, "Data Stream Flow: Client file -> HTTP POST Multipart -> FastAPI Validator -> PyTorch CUDA GPU Denoising -> VAE Decoder -> Binary PNG HTTP Stream Output",
        Inches(0.5), Inches(6.45), Inches(12.3), Inches(0.35), sz=11.5, bold=True, c=C_TEXT_MUTED, al=PP_ALIGN.CENTER)


def slide_04_stable_diffusion(prs):
    sl = new_slide(prs)
    hdr(sl, "Model 1 - Stable Diffusion v1.5 🧠", "The pre-trained generative base model acting as a strong structural prior for natural scene textures")
    
    # 2x2 Grid of Components
    comps = [
        ("VAE Encoder & Decoder 📦", "AutoencoderKL  |  Frozen Weight", C_BLUE,
         "Maps 512x512 RGB images to a lower-dimensional 64x64 latent space. Generates latents by factor scaling (0.18215) and decodes them back to visible images."),
        ("CLIP Text Encoder 📝", "CLIPTextModel (ViT-L/14)  |  Frozen Weight", C_ORANGE,
         "Processes descriptive color prompts ('a photo of a car') into dense 77x768 token embeddings to control color and object details during synthesis."),
        ("UNet 2D Denoiser 🧮", "UNet2DConditionModel  |  LoRA-injected Modules", C_GREEN,
         "Progressively predicts and eliminates Gaussian noise in the latent space. Structured with ResNet and Transformer blocks tailored for structural conditioning."),
        ("Inference Scheduler ⏱️", "UniPCMultistepScheduler  |  Diffusion ODE Solver", C_YELLOW,
         "Solves reverse diffusion equations. Compresses 1000 step training pathways to 50 fast inference steps, yielding sharp structures without latency.")
    ]
    
    for i, (title, info, c, desc) in enumerate(comps):
        col = i % 2
        row = i // 2
        x = Inches(0.4 + col * 6.35)
        y = Inches(1.6 + row * 2.1)
        
        rounded_rect(sl, x, y, Inches(6.1), Inches(1.9), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, y, Inches(6.1), Pt(4), c)
        
        txt(sl, title, x + Inches(0.2), y + Inches(0.12), Inches(5.7), Inches(0.35), sz=14, bold=True, c=c)
        txt(sl, info, x + Inches(0.2), y + Inches(0.48), Inches(5.7), Inches(0.25), sz=9.5, c=C_TEXT_MUTED)
        txt(sl, desc, x + Inches(0.2), y + Inches(0.8), Inches(5.7), Inches(1.0), sz=10.5, c=C_TEXT_MAIN)
        
    # Flowchart graphic at the bottom
    y_flow = Inches(5.9)
    rounded_rect(sl, Inches(0.4), y_flow, Inches(12.5), Inches(1.1), C_CARD_BG, C_CARD_BORDER)
    txt(sl, "LATENT REVERSE DIFFUSION CYCLE", Inches(0.6), y_flow + Inches(0.08), Inches(12.1), Inches(0.28), sz=11, bold=True, c=C_BLUE)
    
    steps = ["z_T (Pure Noise)", "Denoising ODE Step", "Injected ControlNet Res", "VAE Decoding", "RGB Result"]
    for i, step in enumerate(steps):
        sx = Inches(0.8 + i * 2.4)
        rect(sl, sx, y_flow + Inches(0.45), Inches(1.9), Inches(0.45), C_CODE_BG, C_CARD_BORDER)
        txt(sl, step, sx, y_flow + Inches(0.53), Inches(1.9), Inches(0.3), sz=10, bold=True, al=PP_ALIGN.CENTER)
        if i < 4:
            arrow(sl, sx + Inches(1.95), y_flow + Inches(0.53), Inches(0.4), Inches(0.25), C_BLUE)


def slide_05_controlnet(prs):
    sl = new_slide(prs)
    hdr(sl, "Model 2 - ControlNet 🎛️", "Adding structural spatial conditions to diffusion: forcing pixel-level alignment of scene geometries")
    
    # Left Box: Concept explanation
    x_left = Inches(0.4)
    rounded_rect(sl, x_left, Inches(1.6), Inches(5.8), Inches(5.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x_left, Inches(1.6), Inches(5.8), Pt(4), C_ORANGE)
    txt(sl, "HOW CONTROLNET RETAINS SCENE STRUCTURE 📐", x_left + Inches(0.2), Inches(1.75), Inches(5.4), Inches(0.35), sz=14, bold=True, c=C_ORANGE)
    
    cn_bullets = [
        "• ControlNet creates a trainable duplicate of the pre-trained UNet encoder blocks.",
        "• Duplicate parameters are initialized to zero weights via zero convolutions so they start with zero bias.",
        "• The thermal IR image is processed through a conditioning feature extractor to match latent shapes.",
        "• The extracted features are injected directly into the main UNet decoder layer skip-connections.",
        "• Results: High-level geometry (cars, streets, building edges) is fully preserved without base model drift."
    ]
    for idx, pt in enumerate(cn_bullets):
        txt(sl, pt, x_left + Inches(0.2), Inches(2.3) + Inches(idx * 0.95), Inches(5.4), Inches(0.85), sz=10.5, c=C_TEXT_MAIN)
        
    # Right Column: Config & Code
    x_right = Inches(6.5)
    txt(sl, "CONTROLNET SPECIFICATIONS:", x_right, Inches(1.6), Inches(6.0), Inches(0.3), sz=13, bold=True, c=C_BLUE)
    
    # Specs Table
    specs = [
        ("In Channels", "4", "Aligns directly with Latent UNet size (not 3-ch image space)"),
        ("Block Out Channels", "(320, 640, 1280, 1280)", "UNet structural feature-map resolution scaling"),
        ("Zero Convolutions", "Enabled", "Guarantees base SD training isn't disrupted at step 0"),
        ("Learning Rate", "1e-5", "Slow updates protect high-frequency layout shapes"),
        ("Checkpoint Size", "1.35 GB (.safetensors)", "Dedicated weight file generated from training pairs")
    ]
    for idx, (p, v, d) in enumerate(specs):
        y_sp = Inches(2.05 + idx * 0.42)
        rect(sl, x_right, y_sp, Inches(6.4), Inches(0.38), C_CARD_BG, C_CARD_BORDER)
        txt(sl, p, x_right + Inches(0.15), y_sp + Inches(0.06), Inches(2.0), Inches(0.28), sz=10, bold=True, c=C_BLUE)
        txt(sl, v, x_right + Inches(2.25), y_sp + Inches(0.06), Inches(1.3), Inches(0.28), sz=10, c=C_ORANGE, bold=True)
        txt(sl, d, x_right + Inches(3.65), y_sp + Inches(0.06), Inches(2.7), Inches(0.28), sz=9.5, c=C_TEXT_MUTED)
        
    # Code snippet
    code_ex = (
        "# Injecting ControlNet conditioning outputs into UNet decoder\n"
        "down_block_res, mid_block_res = controlnet(\n"
        "    noisy_latents, timesteps,\n"
        "    encoder_hidden_states=prompt_embeds,\n"
        "    controlnet_cond=thermal_conditioning_image, \n"
        "    return_dict=False\n"
        ")\n"
        "noise_prediction = unet(\n"
        "    noisy_latents, timesteps, prompt_embeds,\n"
        "    down_block_additional_residuals=down_block_res,\n"
        "    mid_block_additional_residual=mid_block_res\n"
        ").sample"
    )
    code_box(sl, code_ex, x_right, Inches(4.3), Inches(6.4), Inches(2.6), sz=8.5)


def slide_06_lora(prs):
    sl = new_slide(prs)
    hdr(sl, "Model 3 - LoRA Fine-Tuning 🚀", "Adapting text attention matrices to match color domain textures: 25.9 MB vs 3.4 GB full weights")
    
    # Left Box: Low-Rank Adaption Matrix Math Graphic
    x_l = Inches(0.4)
    rounded_rect(sl, x_l, Inches(1.6), Inches(6.0), Inches(5.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x_l, Inches(1.6), Inches(6.0), Pt(4), C_PURPLE)
    txt(sl, "LOW-RANK MATRIX DECOMPOSITION 📐", x_l + Inches(0.2), Inches(1.75), Inches(5.6), Inches(0.35), sz=14, bold=True, c=C_PURPLE)
    
    # Let's draw actual matrix shapes (graphical visual)
    # W_frozen (Square: 1.6 x 1.6)
    rect(sl, x_l + Inches(0.3), Inches(2.3), Inches(1.6), Inches(1.6), C_CODE_BG, C_CARD_BORDER, border_width=2)
    txt(sl, "W_frozen\n(d x k)", x_l + Inches(0.3), Inches(2.8), Inches(1.6), Inches(0.8), sz=11, bold=True, al=PP_ALIGN.CENTER)
    
    txt(sl, "+", x_l + Inches(2.0), Inches(2.8), Inches(0.3), Inches(0.5), sz=24, bold=True, al=PP_ALIGN.CENTER)
    
    # A (Tall slim matrix: 0.5 x 1.6)
    rect(sl, x_l + Inches(2.4), Inches(2.3), Inches(0.6), Inches(1.6), C_PURPLE, C_CARD_BORDER)
    txt(sl, "A\n(d x r)", x_l + Inches(2.4), Inches(2.8), Inches(0.6), Inches(0.8), sz=11, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    txt(sl, "x", x_l + Inches(3.1), Inches(2.8), Inches(0.3), Inches(0.5), sz=18, bold=True, al=PP_ALIGN.CENTER)
    
    # B (Flat wide matrix: 1.6 x 0.5)
    rect(sl, x_l + Inches(3.5), Inches(2.85), Inches(1.6), Inches(0.5), C_BLUE, C_CARD_BORDER)
    txt(sl, "B (r x k)", x_l + Inches(3.5), Inches(2.95), Inches(1.6), Inches(0.4), sz=10, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Formula text
    txt(sl, "Weight update: ΔW = B x A   |   Rank r = 8  (Scaling α = 8)", x_l + Inches(0.3), Inches(4.1), Inches(5.4), Inches(0.35), sz=11, bold=True, c=C_TEXT_MAIN)
    
    lora_pts = [
        "• SD v1.5 base layers are frozen; weights aren't updated during training.",
        "• Training targets query/key/value projection matrices in cross-attention.",
        "• Number of updated parameters is cut by 99.6% (3.2M vs 860M parameters).",
        "• Resulting LoRA Adapter files are only 25.9 MB, enabling rapid hot-swaps."
    ]
    for idx, pt in enumerate(lora_pts):
        txt(sl, pt, x_l + Inches(0.2), Inches(4.45) + Inches(idx * 0.55), Inches(5.6), Inches(0.5), sz=10.5, c=C_TEXT_MAIN)
        
    # Right Box: Config and Script
    x_r = Inches(6.6)
    txt(sl, "LORA ADAPTER SCRIPT (train.py):", x_r, Inches(1.6), Inches(6.0), Inches(0.3), sz=13, bold=True, c=C_BLUE)
    
    lora_code = (
        "from peft import LoraConfig, get_peft_model\n"
        "\n"
        "lora_config = LoraConfig(\n"
        "    r=8,                       # Rank reduction index\n"
        "    lora_alpha=8,              # Scaling hyperparameter\n"
        "    init_lora_weights='gaussian',\n"
        "    target_modules=[\n"
        "        'to_k', 'to_q',        # Target key/query projection\n"
        "        'to_v', 'to_out.0'     # Target value/output projection\n"
        "    ]\n"
        ")\n"
        "# Inject trainable adapter parameters into UNet model\n"
        "unet = get_peft_model(unet, lora_config)\n"
        "unet.print_trainable_parameters()\n"
        "# Trainable parameters: 3,211,264 (0.37% of UNet total)"
    )
    code_box(sl, lora_code, x_r, Inches(1.95), Inches(6.3), Inches(3.2), sz=8.5)
    
    # Inference Loader Code
    load_code = (
        "# Load LoRA adapter safely onto SD Pipeline at startup\n"
        "pipeline.load_lora_weights(\n"
        "    str(lora_path), adapter_name='thermal_lora'\n"
        ")\n"
        "pipeline.set_adapters(['thermal_lora'])\n"
        "# Optional fuse: pipeline.unet = pipeline.unet.merge_and_unload()\n"
        "# Fusing adapters eliminates math computation bottlenecks during inference"
    )
    code_box(sl, load_code, x_r, Inches(5.3), Inches(6.3), Inches(1.6), sz=8.5)


def slide_07_training(prs):
    sl = new_slide(prs)
    hdr(sl, "Training Pipeline 🔄", "Step-by-step mathematical operations involved during the joint ControlNet + LoRA forward/backward pass")
    
    # Horizontal workflow graphic
    # 5 steps connected by lines
    steps = [
        ("Step 1 📦", "VAE Encode", "Targets mapped to\n64x64x4 latents"),
        ("Step 2 ⏱️", "Add Noise", "DDPM injects noise\nat random t"),
        ("Step 3 📝", "CLIP Embed", "Tokenizes & encodes\ntext captions"),
        ("Step 4 🎛️", "ControlNet", "Reads IR and generates\nspatial residuals"),
        ("Step 5 🧠", "UNet / Loss", "Predicts noise;\nMin-SNR-5 loss backprop")
    ]
    
    y_offset = Inches(1.8)
    rect(sl, Inches(0.4), y_offset + Inches(0.55), Inches(12.5), Pt(3), C_CARD_BORDER) # horizontal connector line
    
    for i, (num, name, desc) in enumerate(steps):
        x = Inches(0.4 + i * 2.65)
        # Circle badge
        circle(sl, x + Inches(0.7), y_offset, Inches(1.15), C_BLUE if i % 2 == 0 else C_ORANGE)
        txt(sl, str(i+1), x + Inches(0.7), y_offset + Inches(0.35), Inches(1.15), Inches(0.4), sz=20, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
        
        # Step text
        txt(sl, num + " " + name, x, y_offset + Inches(1.3), Inches(2.55), Inches(0.3), sz=12, bold=True, c=C_TEXT_MAIN, al=PP_ALIGN.CENTER)
        txt(sl, desc, x, y_offset + Inches(1.65), Inches(2.55), Inches(0.7), sz=10, c=C_TEXT_MUTED, al=PP_ALIGN.CENTER)
        
    # Additional Loss Formula Highlight
    rounded_rect(sl, Inches(0.4), Inches(4.4), Inches(12.5), Inches(2.5), C_CARD_BG, C_CARD_BORDER)
    rect(sl, Inches(0.4), Inches(4.4), Pt(4), Inches(2.5), C_GREEN)
    
    txt(sl, "MIN-SNR-5 WEIGHTED LOSS STRATEGY 📉", Inches(0.6), Inches(4.55), Inches(11.0), Inches(0.35), sz=13, bold=True, c=C_GREEN)
    
    min_snr_text = (
        "• Problem: In standard training, high noise levels (t near 1000) are given the same weight as fine detail noise levels.\n"
        "• Solution: Apply Min-SNR-5 weighting formula. Clips the effective signal-to-noise ratio: loss_weight = min(SNR(t), 5).\n"
        "• Result: Concentrates training gradients on transition steps, improving texture detail and reducing artifact blurriness.\n"
        "• Optimizer Details: Split updates - ControlNet optimized at LR=1e-5; LoRA adapter at 10x speed (LR=1e-4)."
    )
    txt(sl, min_snr_text, Inches(0.6), Inches(4.95), Inches(12.1), Inches(1.8), sz=11, c=C_TEXT_MAIN)


def slide_08_inference(prs):
    sl = new_slide(prs)
    hdr(sl, "Inference Pipeline ⚡", "End-to-end server sequence transforming uploaded thermal binary images into generated color outputs")
    
    # Steps Flow chart
    steps_inf = [
        ("UPLOAD 📤", "FastAPI receives file", C_BLUE),
        ("VALIDATE 🛡️", "Checks size & parameters", C_ORANGE),
        ("PREPROCESS 🖼️", "Resizes & crops to 512x512", C_PURPLE),
        ("DENOISE 🎛️", "50-step reverse diffusion", C_GREEN),
        ("DECODE 🧩", "VAE transforms to pixels", C_YELLOW),
        ("STREAM 💾", "Outputs binary PNG", C_BLUE)
    ]
    
    for i, (title, desc, c) in enumerate(steps_inf):
        x = Inches(0.4 + i * 2.1)
        rounded_rect(sl, x, Inches(1.8), Inches(1.9), Inches(2.2), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(1.8), Inches(1.9), Pt(4), c)
        
        txt(sl, f"0{i+1}", x + Inches(0.15), Inches(1.95), Inches(1.6), Inches(0.35), sz=14, bold=True, c=C_TEXT_MUTED)
        txt(sl, title, x + Inches(0.15), Inches(2.35), Inches(1.6), Inches(0.3), sz=11.5, bold=True, c=c)
        txt(sl, desc, x + Inches(0.15), Inches(2.7), Inches(1.6), Inches(1.2), sz=10, c=C_TEXT_MAIN)
        
        if i < 5:
            arrow(sl, x + Inches(1.93), Inches(2.75), Inches(0.15), Inches(0.2), C_BLUE)
            
    # Parameter settings panel
    rounded_rect(sl, Inches(0.4), Inches(4.2), Inches(12.5), Inches(2.7), C_CARD_BG, C_CARD_BORDER)
    rect(sl, Inches(0.4), Inches(4.2), Pt(4), Inches(2.7), C_BLUE)
    
    txt(sl, "CORE INFERENCE SETTINGS & BEHAVIOR OPTIONS 🎛️", Inches(0.6), Inches(4.35), Inches(11.0), Inches(0.35), sz=13, bold=True, c=C_BLUE)
    
    in_settings = [
        ("guidance_scale (CFG)", "Default: 7.5", "Determines prompt adhesion strength. Values >10 cause color distortions."),
        ("num_inference_steps", "Default: 50", "Denoising loops. 50 steps matches optimal detail (~36s on RTX 3050)."),
        ("controlnet_scale", "Default: 0.9", "Structure conditioning multiplier. 0.9 retains layout without color clipping."),
        ("auto_best (Sharpness)", "Default: False", "Generates N candidate outputs, returning the one with the highest Laplacian variance.")
    ]
    
    for i, (name, val, desc) in enumerate(in_settings):
        y = Inches(4.8 + i * 0.5)
        txt(sl, "• " + name, Inches(0.6), y, Inches(3.0), Inches(0.35), sz=11, bold=True, c=C_TEXT_MAIN)
        txt(sl, val, Inches(3.8), y, Inches(2.0), Inches(0.35), sz=11, bold=True, c=C_ORANGE)
        txt(sl, desc, Inches(6.0), y, Inches(6.7), Inches(0.35), sz=11, c=C_TEXT_MUTED)


def slide_09_dataset(prs):
    sl = new_slide(prs)
    hdr(sl, "Dataset & Data Preparation 📂", "Formatting and parsing 4,146 paired thermal-RGB assets into tensor feeds")
    
    # Dataset Split Visual Graphic
    rounded_rect(sl, Inches(0.4), Inches(1.7), Inches(12.5), Inches(1.5), C_CARD_BG, C_CARD_BORDER)
    txt(sl, "DATASET SPLIT RATIO (Total Pairs: 4,146 + 108 Validation)", Inches(0.6), Inches(1.85), Inches(12.1), Inches(0.3), sz=12, bold=True, c=C_BLUE)
    
    # Segmented bar: 90% vs 10%
    w_total = Inches(12.1)
    w_train = w_total * 0.9
    w_val = w_total * 0.1
    
    # Train Bar
    rect(sl, Inches(0.6), Inches(2.2), w_train, Inches(0.55), C_BLUE)
    txt(sl, "Train: 90% (4,146 Pairs)", Inches(0.6), Inches(2.32), w_train, Inches(0.4), sz=12, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Val Bar
    rect(sl, Inches(0.6) + w_train, Inches(2.2), w_val, Inches(0.55), C_ORANGE)
    txt(sl, "Val (108)", Inches(0.6) + w_train, Inches(2.2), w_val, Inches(0.4), sz=12, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Class Splits
    classes = [
        ("Cars Category 🚗", "4,038 Train Pairs   |   100 Validation Pairs", "Format: .BMP files (native 512x512 pixel-aligned arrays)"),
        ("Flowers Category 🌸", "108 Train Pairs   |   8 Validation Pairs", "Format: .PNG files (128x128 resolution upscaled 4x to 512x512)")
    ]
    
    for i, (title, num, desc) in enumerate(classes):
        x = Inches(0.4 + i * 6.35)
        rounded_rect(sl, x, Inches(3.4), Inches(6.15), Inches(1.7), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(3.4), Inches(6.15), Pt(4), C_BLUE if i == 0 else C_ORANGE)
        
        txt(sl, title, x + Inches(0.25), Inches(3.55), Inches(5.6), Inches(0.3), sz=14, bold=True, c=C_TEXT_MAIN)
        txt(sl, num, x + Inches(0.25), Inches(3.95), Inches(5.6), Inches(0.3), sz=11, bold=True, c=C_BLUE if i == 0 else C_ORANGE)
        txt(sl, desc, x + Inches(0.25), Inches(4.35), Inches(5.6), Inches(0.6), sz=10.5, c=C_TEXT_MUTED)
        
    # JSON manifest structure snippet
    manifest_ex = (
        "# dataset_manifest.jsonl sample structure\n"
        "{\"conditioning_image\": \"processed/train_cond/car_0021.png\", \"image\": \"processed/train_tgt/car_0021.png\", \"caption\": \"a photo of a car, natural colors, photorealistic\", \"class\": \"Cars\", \"split\": \"train\"}\n"
        "{\"conditioning_image\": \"processed/train_cond/flower_05.png\", \"image\": \"processed/train_tgt/flower_05.png\", \"caption\": \"a photo of a flower, natural colors, photorealistic\", \"class\": \"Flowers\", \"split\": \"train\"}"
    )
    code_box(sl, manifest_ex, Inches(0.4), Inches(5.25), Inches(12.5), Inches(1.9), sz=8.0)


def slide_10_vram(prs):
    sl = new_slide(prs)
    hdr(sl, "VRAM Management & Optimizations 💾", "Techniques used to load and execute massive neural networks inside a 6 GB consumer GPU")
    
    # Left Block: Graphical stacked bar representation of VRAM usage
    x_l, w_l = Inches(0.4), Inches(6.5)
    rounded_rect(sl, x_l, Inches(1.6), w_l, Inches(5.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x_l, Inches(1.6), w_l, Pt(4), C_RED)
    txt(sl, "VRAM ALLOCATION BREAKDOWN (RTX 3050 6GB) 📊", x_l + Inches(0.25), Inches(1.75), w_l - Inches(0.4), Inches(0.35), sz=13, bold=True, c=C_RED)
    
    # 6GB Stacked bar graphic
    y_bar = Inches(2.2)
    h_bar = Inches(0.55)
    w_total_bar = Inches(6.0)  # 6 inches = 6 GB
    
    # Draw segment shapes
    # SD UNet: 3.4GB (3.4 inches)
    rect(sl, x_l + Inches(0.2), y_bar, Inches(3.4), h_bar, C_BLUE)
    txt(sl, "UNet: 3.4G", x_l + Inches(0.2), y_bar + Inches(0.12), Inches(3.4), Inches(0.35), sz=10, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # ControlNet: 1.4GB (1.4 inches)
    rect(sl, x_l + Inches(3.6), y_bar, Inches(1.4), h_bar, C_ORANGE)
    txt(sl, "CN: 1.4G", x_l + Inches(3.6), y_bar + Inches(0.12), Inches(1.4), Inches(0.35), sz=10, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Other weights (CLIP/VAE): 0.7GB (0.7 inches)
    rect(sl, x_l + Inches(5.0), y_bar, Inches(0.7), h_bar, C_GREEN)
    txt(sl, "Core: 0.7G", x_l + Inches(5.0), y_bar + Inches(0.12), Inches(0.7), Inches(0.35), sz=9, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Activations/Overhead: 0.5GB (0.5 inches)
    rect(sl, x_l + Inches(5.7), y_bar, Inches(0.6), h_bar, C_YELLOW)
    txt(sl, "Act: 0.5G", x_l + Inches(5.7), y_bar + Inches(0.12), Inches(0.6), Inches(0.35), sz=9, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Red OOM Alert Line
    rect(sl, x_l + Inches(6.2), y_bar - Inches(0.1), Pt(3.5), h_bar + Inches(0.2), C_RED)
    txt(sl, "OOM LIMIT (6 GB)", x_l + Inches(4.5), y_bar + Inches(0.65), Inches(1.8), Inches(0.25), sz=9, bold=True, c=C_RED, al=PP_ALIGN.RIGHT)
    
    txt(sl, "WITHOUT OPTIMIZATION: Model crashes instantly (requires >9.5 GB baseline VRAM).", x_l + Inches(0.2), y_bar + Inches(0.95), w_l - Inches(0.4), Inches(0.3), sz=11, bold=True, c=C_RED)
    
    optim_pts = [
        "1. fp16 Half Precision: Converts model parameters from float32 to float16, reducing core model memory usage from 8.5 GB to 4.2 GB.",
        "2. xFormers Attention: Integrates flash-attention kernels, decreasing attention matrix memory requirements by 30-40% during execution.",
        "3. Attention Slicing: Forces the model to evaluate multi-head attention components sequentially rather than concurrently.",
        "4. VAE Tiling/Slicing: Divides large scale latent representations into smaller sections for sequential VAE decoding operations."
    ]
    for idx, pt in enumerate(optim_pts):
        txt(sl, pt, x_l + Inches(0.2), Inches(3.6) + Inches(idx * 0.75), w_l - Inches(0.4), Inches(0.7), sz=10.5, c=C_TEXT_MAIN)
        
    # Right Box: Code execution
    x_r = Inches(7.1)
    txt(sl, "INFERENCE INITIALIZATION PIPELINE:", x_r, Inches(1.6), Inches(5.8), Inches(0.3), sz=13, bold=True, c=C_BLUE)
    
    opt_code = (
        "import torch\n"
        "from diffusers import StableDiffusionControlNetPipeline\n"
        "\n"
        "# Load pipeline with half precision float16 configurations\n"
        "pipeline = StableDiffusionControlNetPipeline.from_pretrained(\n"
        "    model_path,\n"
        "    controlnet=controlnet,\n"
        "    torch_dtype=torch.float16\n"
        ")\n"
        "\n"
        "# Apply key VRAM efficiency settings\n"
        "pipeline.enable_xformers_memory_efficient_attention()\n"
        "pipeline.enable_attention_slicing(slice_size=1)\n"
        "pipeline.enable_vae_tiling()\n"
        "pipeline.enable_vae_slicing()\n"
        "pipeline.to('cuda')"
    )
    code_box(sl, opt_code, x_r, Inches(1.95), Inches(5.8), Inches(4.95), sz=9.0)


def slide_11_backend(prs):
    sl = new_slide(prs)
    hdr(sl, "Backend API - FastAPI + Uvicorn 🌐", "Production REST server structure: handling background startup thread operations safely")
    
    # Left Block: Method List (visual list cards)
    x_l = Inches(0.4)
    txt(sl, "ENDPOINT SPECIFICATIONS:", x_l, Inches(1.6), Inches(6.0), Inches(0.3), sz=13, bold=True, c=C_BLUE)
    
    endpoints = [
        ("GET", "/", "Server info metadata (API version, schema routes)"),
        ("GET", "/api/health", "Retrieves GPU metrics, model states, loading errors"),
        ("POST", "/api/generate", "Transforms incoming IR images to RGB outputs"),
        ("GET", "/outputs/{file}", "Serves static generated files directly"),
    ]
    
    for idx, (method, route, desc) in enumerate(endpoints):
        y = Inches(1.95 + idx * 1.25)
        rounded_rect(sl, x_l, y, Inches(6.0), Inches(1.15), C_CARD_BG, C_CARD_BORDER)
        
        # Method badge
        c_badge = C_GREEN if method == "GET" else C_ORANGE
        rect(sl, x_l, y, Inches(0.85), Inches(1.15), c_badge)
        txt(sl, method, x_l, y + Inches(0.42), Inches(0.85), Inches(0.3), sz=11, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
        
        txt(sl, route, x_l + Inches(1.0), y + Inches(0.12), Inches(4.8), Inches(0.3), sz=12, bold=True, c=C_BLUE, fn="Consolas")
        txt(sl, desc, x_l + Inches(1.0), y + Inches(0.48), Inches(4.8), Inches(0.6), sz=10, c=C_TEXT_MUTED)
        
    # Right Block: Startup loading logic details
    x_r = Inches(6.6)
    rounded_rect(sl, x_r, Inches(1.6), Inches(6.3), Inches(5.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x_r, Inches(1.6), Inches(6.3), Pt(4), C_ORANGE)
    txt(sl, "BACKGROUND MODEL LOADING LIFECYCLE ⚙️", x_r + Inches(0.2), Inches(1.75), Inches(5.9), Inches(0.35), sz=14, bold=True, c=C_ORANGE)
    
    loading_pts = [
        "• Problem: Loading 6 GB weights into VRAM takes 60-90 seconds. Doing this on startup blocks incoming requests and causes timeouts.",
        "• Solution: Launch a separate background daemon loading thread during FastAPI startup.",
        "• Thread Operations: Instantiates ControlNet -> loads SD v1.5 base -> merges LoRA weights -> enables xFormers -> moves to CUDA.",
        "• Ready Check: API health routes report status='loading' until the load task ends.",
        "• Service Isolation: Uvicorn runs with workers=1 because PyTorch pipelines are not thread-safe for concurrent GPU access."
    ]
    for idx, pt in enumerate(loading_pts):
        txt(sl, pt, x_r + Inches(0.2), Inches(2.3) + Inches(idx * 0.95), Inches(5.9), Inches(0.9), sz=10.5, c=C_TEXT_MAIN)


def slide_12_schedulers(prs):
    sl = new_slide(prs)
    hdr(sl, "Noise Schedulers - DDPM vs UniPC 🕒", "Managing noise trajectories: step schedules used for model training vs real-time generation")
    
    # 2 Comparison Columns
    cols = [
        ("TRAINING SCHEDULER: DDPM 🔄", C_ORANGE, [
            "• Method: Denoising Diffusion Probabilistic Models.",
            "• Forward Path: Adds Gaussian noise step-by-step to training target images across t=[0, 1000].",
            "• Cumulative Scale Formula: z_t = √ᾱ_t * z_0 + √(1-ᾱ_t) * ε.",
            "• Backward Goal: UNet learns to isolate the added noise epsilon at each specific time step t.",
            "• Drawback: Requires full step evaluations to output results, making it too slow for real-time applications."
        ]),
        ("INFERENCE SCHEDULER: UniPC ⚡", C_GREEN, [
            "• Method: Unified Predictor-Corrector DPM Solver.",
            "• Design: High-order numerical ODE solver specifically designed for rapid diffusion evaluations.",
            "• Speed Gain: Compresses 1000 step schedules down to 50 fast inference steps with no loss in detail.",
            "• Multi-Step History: Evaluates previous denoising steps to project the next latent layout accurately.",
            "• Performance: Cuts RTX 3050 execution times from 15 minutes down to 36 seconds per image."
        ])
    ]
    
    for i, (title, c, bullet_points) in enumerate(cols):
        x = Inches(0.4 + i * 6.3)
        rounded_rect(sl, x, Inches(1.7), Inches(6.15), Inches(5.1), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(1.7), Inches(6.15), Pt(5), c)
        
        txt(sl, title, x + Inches(0.25), Inches(1.9), Inches(5.6), Inches(0.35), sz=15, bold=True, c=c)
        rect(sl, x + Inches(0.25), Inches(2.35), Inches(5.65), Pt(1.5), C_CARD_BORDER)
        
        for idx, pt in enumerate(bullet_points):
            txt(sl, pt, x + Inches(0.25), Inches(2.55) + Inches(idx * 0.8), Inches(5.65), Inches(0.75), sz=11, c=C_TEXT_MAIN)
            
    # Highlight bar at bottom
    rounded_rect(sl, Inches(0.4), Inches(6.92), Inches(12.5), Inches(0.45), C_CODE_BG, C_CARD_BORDER)
    txt(sl, "💡 Schedulers are swappable at runtime without retraining: pipeline.scheduler = UniPCMultistepScheduler.from_config(...)",
        Inches(0.5), Inches(6.98), Inches(12.3), Inches(0.3), sz=10.5, bold=True, c=C_TEXT_MUTED)


def slide_13_tech_stack(prs):
    sl = new_slide(prs)
    hdr(sl, "Complete Technology Stack 🛠️", "Core frameworks, runtime engines, and image processing tools powering the pipeline")
    
    # 4 Category cards
    cats = [
        ("AI ENGINE CORE 🧠", C_BLUE, [
            "• PyTorch 2.1.2 (CUDA 11.8)",
            "• diffusers 0.27.2",
            "• transformers 4.40.1",
            "• peft 0.10.0 (LoRA config)",
            "• accelerate 0.30.1",
            "• xFormers attention layers"
        ]),
        ("REST BACKEND API 🌐", C_ORANGE, [
            "• FastAPI web framework",
            "• Uvicorn ASGI server",
            "• CORS Middleware",
            "• StaticFiles handlers",
            "• python-multipart parsing",
            "• python-dotenv settings"
        ]),
        ("IMAGE OPERATION 🖼️", C_GREEN, [
            "• Pillow (PIL) 10.3.0",
            "• OpenCV (cv2) 4.9.0",
            "• NumPy array processors",
            "• imageio I/O libraries",
            "• albumentations 1.4.6",
            "• einops tensor wrappers"
        ]),
        ("MONITORING & DEV 📊", C_YELLOW, [
            "• TensorBoard logger",
            "• tqdm tracking meters",
            "• psutil memory diagnostic",
            "• matplotlib generators",
            "• Python 3.10 runtime",
            "• Git LFS file system"
        ])
    ]
    
    for idx, (name, c, libs) in enumerate(cats):
        x = Inches(0.4 + idx * 3.15)
        rounded_rect(sl, x, Inches(1.7), Inches(2.97), Inches(5.1), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(1.7), Inches(2.97), Pt(4), c)
        
        txt(sl, name, x + Inches(0.2), Inches(1.9), Inches(2.55), Inches(0.35), sz=12.5, bold=True, c=c)
        rect(sl, x + Inches(0.2), Inches(2.35), Inches(2.55), Pt(1.5), C_CARD_BORDER)
        
        for l_idx, lib in enumerate(libs):
            txt(sl, lib, x + Inches(0.2), Inches(2.55) + Inches(l_idx * 0.4), Inches(2.55), Inches(0.35), sz=10.5, c=C_TEXT_MAIN)
            
    # Specs Footer
    rounded_rect(sl, Inches(0.4), Inches(6.92), Inches(12.5), Inches(0.45), C_CODE_BG, C_CARD_BORDER)
    txt(sl, "Hardware Target: NVIDIA GeForce RTX 3050 Laptop GPU (Ampere, compute capabilities 8.6) | Windows 11",
        Inches(0.5), Inches(6.98), Inches(12.3), Inches(0.3), sz=10.5, bold=True, c=C_TEXT_MUTED, al=PP_ALIGN.CENTER)


def slide_14_code(prs):
    sl = new_slide(prs)
    hdr(sl, "Key Code Snippets 💻", "Core implementation details from backend loaders and training loops")
    
    # 2 Code blocks side by side
    txt(sl, "PIPELINE LOAD & OPTIMIZE (loader.py):", Inches(0.4), Inches(1.58), Inches(6.0), Inches(0.28), sz=12, bold=True, c=C_BLUE)
    code_a = (
        "from diffusers import (\n"
        "    StableDiffusionControlNetPipeline,\n"
        "    ControlNetModel, UniPCMultistepScheduler)\n"
        "import torch\n"
        "\n"
        "# 1. Load trained ControlNet model weights\n"
        "controlnet = ControlNetModel.from_pretrained(\n"
        "    cn_path, torch_dtype=torch.float16\n"
        ")\n"
        "# 2. Build pipeline using base model and CN\n"
        "pipeline = StableDiffusionControlNetPipeline\\\n"
        "  .from_pretrained(sd_base_path,\n"
        "    controlnet=controlnet,\n"
        "    torch_dtype=torch.float16)\n"
        "# 3. Optimize GPU layout properties\n"
        "pipeline.enable_xformers_memory_efficient_attention()\n"
        "pipeline.enable_attention_slicing(slice_size=1)\n"
        "pipeline = pipeline.to('cuda')"
    )
    code_box(sl, code_a, Inches(0.4), Inches(1.88), Inches(6.0), Inches(4.95), sz=8.0)
    
    txt(sl, "CORE TRAINING GRADIENT STEP (train.py):", Inches(6.8), Inches(1.58), Inches(6.0), Inches(0.28), sz=12, bold=True, c=C_ORANGE)
    code_b = (
        "# Encode target RGB into VAE latent space\n"
        "latents = vae.encode(pixel_values.to(vae.dtype))\\\n"
        "    .latent_dist.sample() * 0.18215\n"
        "\n"
        "# Add noise step schedule\n"
        "noise = torch.randn_like(latents)\n"
        "timesteps = torch.randint(0, 1000, (B,), device=device)\n"
        "noisy_latents = scheduler.add_noise(latents, noise, timesteps)\n"
        "\n"
        "# Extract ControlNet residuals\n"
        "down, mid = controlnet(noisy_latents, timesteps,\n"
        "    encoder_hidden_states=clip_embeddings,\n"
        "    controlnet_cond=thermal_input_image)\n"
        "\n"
        "# Calculate predicted noise and backward MSE loss\n"
        "eps_pred = unet(noisy_latents, timesteps, clip_embeddings,\n"
        "    down_block_additional_residuals=down,\n"
        "    mid_block_additional_residual=mid).sample\n"
        "loss = F.mse_loss(eps_pred.float(), noise.float())"
    )
    code_box(sl, code_b, Inches(6.8), Inches(1.88), Inches(6.1), Inches(4.95), sz=8.0)


def slide_15_results(prs):
    sl = new_slide(prs)
    hdr(sl, "Results & Evaluation 📊", "Benchmarking generation times, sharpness metrics, and structural quality parameters")
    
    # Left Box: Performance stats
    x_l = Inches(0.4)
    rounded_rect(sl, x_l, Inches(1.6), Inches(6.0), Inches(5.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x_l, Inches(1.6), Inches(6.0), Pt(4), C_BLUE)
    txt(sl, "GPU SYSTEM BENCHMARKS ⏱️", x_l + Inches(0.25), Inches(1.75), Inches(5.5), Inches(0.35), sz=14, bold=True, c=C_BLUE)
    
    benchmarks = [
        ("Generation Time (30 steps)", "36 seconds", "Fits rapid testing loops"),
        ("Generation Time (50 steps)", "60 seconds", "Optimal output detail level"),
        ("GPU VRAM Baseline", "6.0 GB", "RTX 3050 upper memory boundary"),
        ("Output File Format", "PNG (512x512)", "lossless pixel structure"),
        ("Server Concurrency Limit", "1 Worker", "PyTorch CUDA execution safety lock")
    ]
    
    for idx, (p, v, d) in enumerate(benchmarks):
        y_b = Inches(2.2 + idx * 0.9)
        rounded_rect(sl, x_l + Inches(0.25), y_b, Inches(5.5), Inches(0.75), C_CODE_BG, C_CARD_BORDER)
        txt(sl, p, x_l + Inches(0.45), y_b + Inches(0.08), Inches(3.2), Inches(0.25), sz=10.5, bold=True, c=C_TEXT_MAIN)
        txt(sl, v, x_l + Inches(3.8), y_b + Inches(0.08), Inches(2.0), Inches(0.25), sz=11, bold=True, c=C_BLUE)
        txt(sl, d, x_l + Inches(0.45), y_b + Inches(0.38), Inches(5.1), Inches(0.35), sz=9.5, c=C_TEXT_MUTED)
        
    # Right Column: Output analysis
    x_r = Inches(6.6)
    rounded_rect(sl, x_r, Inches(1.6), Inches(6.3), Inches(5.3), C_CARD_BG, C_CARD_BORDER)
    rect(sl, x_r, Inches(1.6), Inches(6.3), Pt(4), C_ORANGE)
    txt(sl, "OUTPUT QUALITY ANALYSIS 🔍", x_r + Inches(0.25), Inches(1.75), Inches(5.8), Inches(0.35), sz=14, bold=True, c=C_ORANGE)
    
    quality_pts = [
        ("OK  Structure Lock:", "ControlNet successfully maps IR scene geometries. Outlines of vehicles, trees, and lanes are locked onto target output coordinates.", C_GREEN),
        ("OK  VRAM Protection:", "Memory optimization settings prevent CUDA OOM crashes during long inference runs.", C_GREEN),
        ("WARN Color Probability:", "Generative models produce statistically likely colors rather than exact target details (e.g., green leaves instead of dry brown autumn leaves).", C_YELLOW),
        ("WARN Data Distribution:", "Cars tend to default to white, black, or grey finishes due to their dominance in the training dataset.", C_YELLOW),
        ("LIMIT Real Recovery:", "Perfect visible-light reconstruction is physically impossible. Thermal signals do not record color variations.", C_RED)
    ]
    
    for idx, (label, desc, c) in enumerate(quality_pts):
        y_q = Inches(2.2 + idx * 0.95)
        txt(sl, label, x_r + Inches(0.25), y_q, Inches(1.8), Inches(0.3), sz=11, bold=True, c=c)
        txt(sl, desc, x_r + Inches(0.25), y_q + Inches(0.26), Inches(5.8), Inches(0.65), sz=10, c=C_TEXT_MAIN)


def slide_16_challenges(prs):
    sl = new_slide(prs)
    hdr(sl, "Challenges & Solutions 🚧", "Technical roadblocks encountered during system setup and the resolutions applied")
    
    # 3 horizontal comparison columns
    challenges = [
        ("1. GPU MEMORY LIMITS 💾", C_RED,
         "Problem: The combined Stable Diffusion base, ControlNet model, and training layers need over 9.5 GB of VRAM, causing instant OOM crashes on the 6 GB RTX 3050.\n\n"
         "Solution: Swapped layers to fp16 half precision, integrated xFormers attention logic, and forced sequential VAE tile processing to stay under the 6 GB ceiling."),
        
        ("2. WINDOWS DATALOADER CRASH 💻", C_ORANGE,
         "Problem: PyTorch's multi-processing features during training data loading throw OS violations when num_workers > 0 on Windows systems.\n\n"
         "Solution: Configured dataloader parameters to num_workers=0. Loads data sequentially in the main process to ensure training run stability."),
        
        ("3. NETWORK & FILE ERRORS 🌐", C_GREEN,
         "Problem: Conda's SSL paths broke, causing HuggingFace model download failures. Git LFS issues also cloned hollow weight files.\n\n"
         "Solution: Added SSL override overrides in main.py. Programmed a fallback check that downloads config missing binaries directly from the hub.")
    ]
    
    for i, (title, c, desc) in enumerate(challenges):
        x = Inches(0.4 + i * 4.3)
        rounded_rect(sl, x, Inches(1.7), Inches(3.9), Inches(5.3), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(1.7), Inches(3.9), Pt(5), c)
        
        txt(sl, title, x + Inches(0.2), Inches(1.9), Inches(3.5), Inches(0.35), sz=13, bold=True, c=c)
        rect(sl, x + Inches(0.2), Inches(2.35), Inches(3.5), Pt(1.5), C_CARD_BORDER)
        txt(sl, desc, x + Inches(0.2), Inches(2.55), Inches(3.5), Inches(4.3), sz=10.5, c=C_TEXT_MAIN)


def slide_17_frontend(prs):
    sl = new_slide(prs)
    hdr(sl, "Frontend Web Interface 🖥️", "Vanilla HTML5/CSS3/JS Single Page Application: simple controls with immediate visual comparison")
    
    # Mockup layout: simulate a browser window
    x_m, y_m, w_m, h_m = Inches(0.4), Inches(1.6), Inches(6.5), Inches(5.3)
    rounded_rect(sl, x_m, y_m, w_m, h_m, C_CARD_BG, C_CARD_BORDER)
    
    # Browser title bar
    rect(sl, x_m, y_m, w_m, Inches(0.35), C_CODE_BG)
    circle(sl, x_m + Inches(0.1), y_m + Inches(0.12), Inches(0.12), C_RED)
    circle(sl, x_m + Inches(0.25), y_m + Inches(0.12), Inches(0.12), C_YELLOW)
    circle(sl, x_m + Inches(0.4), y_m + Inches(0.12), Inches(0.12), C_GREEN)
    txt(sl, "ThermoVision AI - Web UI Client Controller", x_m + Inches(0.85), y_m + Inches(0.06), Inches(4.5), Inches(0.25), sz=9.5, c=C_TEXT_MUTED)
    
    # Left Sidebar area inside mockup
    rect(sl, x_m + Inches(0.15), y_m + Inches(0.5), Inches(2.0), Inches(4.6), C_CODE_BG, C_CARD_BORDER)
    txt(sl, "Settings Panel ⚙️", x_m + Inches(0.25), y_m + Inches(0.65), Inches(1.8), Inches(0.25), sz=10, bold=True, c=C_BLUE)
    
    controls = ["Prompt Preset", "Inference Steps [50]", "Guidance Scale [7.5]", "ControlNet Weight [0.9]", "Generation Seed [-1]", " Laplacian Filter [OFF]"]
    for idx, ctrl in enumerate(controls):
        y_c = y_m + Inches(1.0 + idx * 0.55)
        rect(sl, x_m + Inches(0.25), y_c, Inches(1.8), Inches(0.35), C_CARD_BG, C_CARD_BORDER)
        txt(sl, ctrl, x_m + Inches(0.3), y_c + Inches(0.06), Inches(1.7), Inches(0.25), sz=8.5, c=C_TEXT_MAIN)
        
    # Main preview window inside mockup
    rounded_rect(sl, x_m + Inches(2.3), y_m + Inches(0.5), Inches(4.05), Inches(4.6), C_CARD_BG, C_CARD_BORDER)
    
    # Mock split screen comparison image box
    rect(sl, x_m + Inches(2.55), y_m + Inches(0.8), Inches(1.7), Inches(2.5), C_CODE_BG)
    txt(sl, "Thermal IR Input\n(Input scene)", x_m + Inches(2.55), y_m + Inches(1.8), Inches(1.7), Inches(0.8), sz=9.5, bold=True, c=C_TEXT_MUTED, al=PP_ALIGN.CENTER)
    
    rect(sl, x_m + Inches(4.25), y_m + Inches(0.8), Inches(1.8), Inches(2.5), C_BLUE)
    txt(sl, "Colorized RGB\n(Inferred output)", x_m + Inches(4.25), y_m + Inches(1.8), Inches(1.8), Inches(0.8), sz=9.5, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Split bar
    rect(sl, x_m + Inches(4.23), y_m + Inches(0.7), Pt(2.5), Inches(2.7), C_ORANGE)
    circle(sl, x_m + Inches(4.18), y_m + Inches(1.9), Inches(0.12), C_ORANGE)
    
    # Run status bar inside mockup
    rect(sl, x_m + Inches(2.55), y_m + Inches(3.6), Inches(3.5), Inches(0.42), C_GREEN)
    txt(sl, "Generation Completed in 36.42s   |   Seed: 8463921", x_m + Inches(2.55), y_m + Inches(3.68), Inches(3.5), Inches(0.3), sz=8.5, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
    
    # Right text content details
    x_text = Inches(7.1)
    txt(sl, "FRONTEND FEATURE SETS 🖥️:", x_text, Inches(1.6), Inches(5.8), Inches(0.3), sz=13, bold=True, c=C_BLUE)
    
    front_features = [
        ("Async Health Polling Loop", "Sends requests to backend API check routes every 30 seconds. Disables submit controls during background model load."),
        ("Interactive Comparison Slider", "Uses mouse events to dynamically adjust image widths, giving users side-by-side pixel alignment checks."),
        ("Validation & Error Toasting", "Catches size limit errors (>50MB) and non-responsive states instantly on client load, displaying toast popups."),
        ("Custom Script Deploy", "Requires no complex compilation steps or NPM installs. Can be hosted easily with Python's basic HTTP server module.")
    ]
    for idx, (title, desc) in enumerate(front_features):
        y_f = Inches(2.05 + idx * 1.25)
        rounded_rect(sl, x_text, y_f, Inches(5.8), Inches(1.15), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x_text, y_f, Inches(5.8), Pt(2.5), C_BLUE)
        txt(sl, title, x_text + Inches(0.2), y_f + Inches(0.12), Inches(5.4), Inches(0.3), sz=11, bold=True, c=C_BLUE)
        txt(sl, desc, x_text + Inches(0.2), y_f + Inches(0.48), Inches(5.4), Inches(0.6), sz=10, c=C_TEXT_MUTED)


def slide_18_future(prs):
    sl = new_slide(prs)
    hdr(sl, "Limitations & Future Work 🔮", "Current limitations of the architecture and development directions for production versions")
    
    # Two columns
    cols = [
        ("PROJECT LIMITATIONS ⚠️", C_RED, [
            "• Missing Data: Heat maps capture surface warmth, meaning visible light properties like color must be predicted.",
            "• Resolution Cap: Limited to native 512x512 sizes. Upscaling relies on basic interpolations.",
            "• Training Epochs: Only trained for 20 epochs on a limited set, which restricts generalization accuracy.",
            "• Concurrency Constraints: Single worker threads limit throughput. Simultaneous queries will stall.",
            "• No Quality Metrics: Doesn't log mathematical fidelity scores like SSIM, PSNR, or FID."
        ]),
        ("PROPOSED FUTURE UPGRADES 📈", C_GREEN, [
            "• High Resolution: Upgrade to SDXL models to handle native 1024x1024 generations without artifacts.",
            "• Local Model Storage: Save base models locally to prevent startup HuggingFace network dependencies.",
            "• Extended Training: Run joint models for 100 epochs on a broader array of nighttime street scenes.",
            "• Concurrent Inference: Deploy model weights across multiple GPU worker threads to process requests in parallel.",
            "• Automated Evaluations: Add FID/SSIM scoring tasks inside validation check routes."
        ])
    ]
    
    for i, (title, c, bullet_points) in enumerate(cols):
        x = Inches(0.4 + i * 6.3)
        rounded_rect(sl, x, Inches(1.7), Inches(6.15), Inches(5.1), C_CARD_BG, C_CARD_BORDER)
        rect(sl, x, Inches(1.7), Inches(6.15), Pt(5), c)
        
        txt(sl, title, x + Inches(0.25), Inches(1.9), Inches(5.6), Inches(0.35), sz=15, bold=True, c=c)
        rect(sl, x + Inches(0.25), Inches(2.35), Inches(5.65), Pt(1.5), C_CARD_BORDER)
        
        for idx, pt in enumerate(bullet_points):
            txt(sl, pt, x + Inches(0.25), Inches(2.55) + Inches(idx * 0.82), Inches(5.65), Inches(0.78), sz=11, c=C_TEXT_MAIN)
            
    # Bottom note
    rounded_rect(sl, Inches(0.4), Inches(6.92), Inches(12.5), Inches(0.45), C_CODE_BG, C_CARD_BORDER)
    txt(sl, "🎯 Target Goal: Shift from research-grade script pipeline to a deployable real-time edge processing sensor service.",
        Inches(0.5), Inches(6.98), Inches(12.3), Inches(0.3), sz=10.5, bold=True, c=C_TEXT_MUTED)


def slide_19_thankyou(prs):
    sl = new_slide(prs)
    # Background decorations (overlapping light tech accent panels)
    rect(sl, Inches(0), Inches(0), SLIDE_W, Pt(5), C_BLUE)
    rect(sl, Inches(0), Inches(7.42), SLIDE_W, Pt(5), C_ORANGE)
    
    # Title container
    rounded_rect(sl, Inches(0.5), Inches(1.5), Inches(12.33), Inches(2.2), C_CARD_BG, C_CARD_BORDER)
    rect(sl, Inches(0.5), Inches(1.5), Inches(12.33), Pt(4), C_BLUE)
    
    txt(sl, "Thank You 🙌", Inches(0.8), Inches(1.7), Inches(11.7), Inches(1.0),
        sz=64, bold=True, c=C_BLUE, al=PP_ALIGN.CENTER)
    txt(sl, "ThermoVision AI — Thermal IR to RGB Translation Pipeline Completed",
        Inches(0.8), Inches(2.8), Inches(11.7), Inches(0.6), sz=18, c=C_TEXT_MAIN, al=PP_ALIGN.CENTER)
    
    txt(sl, "Questions & Discussion", Inches(0.8), Inches(3.28), Inches(11.7), Inches(0.4), sz=24, bold=True, c=C_ORANGE, al=PP_ALIGN.CENTER)
    
    # Bullet points summaries
    bullet_summaries = [
        "✓ Joint ControlNet + LoRA weights trained and validated on GPU.",
        "✓ High-frequency spatial structures preserved using zero-convoluted skip-connections.",
        "✓ All VRAM efficiency optimizations (fp16, xFormers, attention slicing) deployed and working.",
        "✓ Multi-threaded FastAPI REST backend and vanilla SPA frontend fully running."
    ]
    
    for idx, bull in enumerate(bullet_summaries):
        y_b = Inches(4.0 + idx * 0.5)
        txt(sl, bull, Inches(1.0), y_b, Inches(11.3), Inches(0.4), sz=13.5, bold=True, c=C_TEXT_MAIN, al=PP_ALIGN.CENTER)
        
    # Badges row at the bottom
    bdata = [("PyTorch 2.1", C_ORANGE), ("Diffusers 0.27", C_BLUE), ("ControlNet", C_GREEN),
             ("LoRA/PEFT", C_PURPLE), ("FastAPI", C_YELLOW), ("RTX 3050 6GB", C_RED)]
    bx = Inches(1.8)
    for btxt, bc in bdata:
        bw = Inches(len(btxt) * 0.12 + 0.3)
        bh = Inches(0.35)
        rounded_rect(sl, bx, Inches(6.3), bw, bh, bc)
        txt(sl, btxt, bx, Inches(6.36), bw, bh, sz=10, bold=True, c=C_CARD_BG, al=PP_ALIGN.CENTER)
        bx += bw + Inches(0.2)


def main():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    print("Building ThermoVision AI Presentation...")
    slide_01_cover(prs)
    slide_02_overview(prs)
    slide_03_architecture(prs)
    slide_04_stable_diffusion(prs)
    slide_05_controlnet(prs)
    slide_06_lora(prs)
    slide_07_training(prs)
    slide_08_inference(prs)
    slide_09_dataset(prs)
    slide_10_vram(prs)
    slide_11_backend(prs)
    slide_12_schedulers(prs)
    slide_13_tech_stack(prs)
    slide_14_code(prs)
    slide_15_results(prs)
    slide_16_challenges(prs)
    slide_17_frontend(prs)
    slide_18_future(prs)
    slide_19_thankyou(prs)

    out_path = Path(__file__).parent / "ThermoVision_AI_Presentation_Graphical.pptx"
    prs.save(str(out_path))
    print(f"\nSaved: {out_path}")
    print(f"Total slides: {len(prs.slides)}")
    return str(out_path)


if __name__ == "__main__":
    main()
