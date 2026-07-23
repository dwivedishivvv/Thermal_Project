"""
content_front.py -- Title page, certificate, acknowledgement, abstract,
table of contents, list of figures, list of tables, abbreviations.
"""

from __future__ import annotations

from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

from report_builder import (
    para, rich, add_field, add_footer_page_number, add_header_text,
    set_page_numbering, table, callout, _bottom_border, BLACK, BODY_FONT,
)

TITLE = "ThermoVision AI"
SUBTITLE = ("Thermal and Grayscale to RGB Image Translation using "
            "Stable Diffusion, ControlNet and Low-Rank Adaptation")


def _blank(doc, n=1):
    for _ in range(n):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)


def title_page(doc):
    _blank(doc, 2)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("PROJECT REPORT")
    r.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = BLACK
    p.paragraph_format.space_after = Pt(2)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("─" * 28)
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    p.paragraph_format.space_after = Pt(26)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TITLE)
    r.bold = True
    r.font.size = Pt(40)
    r.font.color.rgb = BLACK
    p.paragraph_format.space_after = Pt(10)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(SUBTITLE)
    r.font.size = Pt(14)
    r.font.color.rgb = BLACK
    p.paragraph_format.space_after = Pt(24)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("─" * 28)
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    p.paragraph_format.space_after = Pt(20)

    for line, size, bold in [
        ("A report on the design, implementation, training and evaluation", 11, False),
        ("of an end-to-end cross-spectral image translation system", 11, False),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(line)
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = True
        r.font.color.rgb = BLACK
        p.paragraph_format.space_after = Pt(2)

    _blank(doc, 2)

    rows = [
        ("Submitted by", "Shiv Dwivedi"),
        ("Project title", "ThermoVision AI"),
        ("Domain", "Deep Learning, Generative Models, Computer Vision"),
        ("Training hardware", "NVIDIA GeForce RTX 3050 Laptop GPU (6 GB) and Google Colab"),
        ("Software stack", "Python 3.10, PyTorch 2.1.2 (CUDA 11.8), diffusers, transformers, peft"),
        ("Report date", "22 July 2026"),
    ]
    tbl = doc.add_table(rows=0, cols=2)
    tbl.alignment = 1
    for k, v in rows:
        tr = tbl.add_row()
        c0, c1 = tr.cells
        c0.text = ""; c1.text = ""
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(k + "   ")
        r0.bold = True
        r0.font.size = Pt(10.5)
        r0.font.color.rgb = BLACK
        p1 = c1.paragraphs[0]
        r1 = p1.add_run(v)
        r1.font.size = Pt(10.5)
        r1.font.color.rgb = BLACK
        c0.width = Cm(4.6)
        c1.width = Cm(10.6)

    _blank(doc, 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(
        "This report documents work carried out on a single consumer GPU. It distinguishes "
        "explicitly throughout between pretrained components used as-is and original engineering "
        "contributed by the author."
    )
    r.font.size = Pt(9.5)
    r.italic = True
    r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    doc.add_page_break()


def _front_heading(doc, text):
    p = doc.add_heading(level=1)
    r = p.add_run(text)
    r.font.color.rgb = BLACK
    _bottom_border(p, size=6, color="808080")
    return p


def certificate(doc):
    _front_heading(doc, "Certificate")
    _blank(doc, 1)
    para(doc,
         "This is to certify that the project entitled “ThermoVision AI — Thermal and Grayscale to RGB "
         "Image Translation using Stable Diffusion, ControlNet and Low-Rank Adaptation” has been carried "
         "out by Shiv Dwivedi. The work presented in this report is a record of original engineering "
         "undertaken by the candidate, comprising dataset construction, training-pipeline implementation, "
         "experimental diagnosis and full-stack deployment around pretrained generative components that "
         "are identified as such throughout.")
    para(doc,
         "The report accurately reflects the implementation contained in the accompanying source "
         "repository. All quantitative values reported herein — dataset counts, hyperparameters, "
         "checkpoint sizes and loss statistics — were extracted directly from the project's manifests, "
         "configuration files, TensorBoard event logs and saved training artefacts.")
    _blank(doc, 4)

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = 1
    for i, (role, name) in enumerate([("Project Guide", "________________________"),
                                      ("Head of Department", "________________________")]):
        c = tbl.cell(0, i)
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(name + "\n")
        r.font.size = Pt(10.5); r.font.color.rgb = BLACK
        r2 = p.add_run(role)
        r2.bold = True
        r2.font.size = Pt(10.5); r2.font.color.rgb = BLACK
        c.width = Cm(7.6)

    _blank(doc, 2)
    para(doc, "Date:  ______________                 Place:  ______________",
         align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()


def acknowledgement(doc):
    _front_heading(doc, "Acknowledgement")
    _blank(doc, 1)
    para(doc,
         "I would like to express my sincere gratitude to my project guide and to the faculty of the "
         "department for their guidance, for the latitude to pursue a problem that turned out to be harder "
         "than it first appeared, and for encouraging a rigorous rather than a flattering account of the "
         "results.")
    para(doc,
         "This project depends heavily on work done by others and released openly. I acknowledge the "
         "authors of Stable Diffusion, whose latent diffusion model forms the generative backbone of this "
         "system; Zhang, Rao and Agrawala, whose ControlNet architecture makes spatial conditioning "
         "possible; and Hu and colleagues, whose Low-Rank Adaptation technique makes fine-tuning feasible "
         "on consumer hardware. I am equally indebted to the maintainers of the HuggingFace diffusers, "
         "transformers and peft libraries, and to the PyTorch team.")
    para(doc,
         "I also want to record a debt to the failures documented in this report. The diagnosis of a "
         "harmful trained adapter, and the out-of-memory crashes that forced a migration to a hosted "
         "runtime, taught me considerably more about the behaviour of these systems than the runs that "
         "worked first time. They are reported here in full, because a project report that omits them "
         "would be a less useful document.")
    _blank(doc, 3)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run("Shiv Dwivedi")
    r.bold = True
    r.font.color.rgb = BLACK
    doc.add_page_break()


def abstract(doc):
    _front_heading(doc, "Abstract")
    _blank(doc, 1)

    para(doc,
         "A thermal infrared camera measures surface temperature rather than surface colour. Its output "
         "is invaluable precisely where visible-light imaging fails — in darkness, through smoke, and "
         "through fog — but it is visually alien: a person appears as a bright blob and a vehicle as a "
         "warm silhouette. This project addresses the resulting problem: given a single-channel intensity "
         "map, generate a plausible, photorealistic RGB rendering of the same scene.")

    para(doc,
         "The system, ThermoVision AI, composes three pretrained components — Stable Diffusion v1.5 as "
         "the generative backbone, ControlNet for spatial conditioning, and Low-Rank Adaptation for "
         "parameter-efficient domain adaptation — into a single pipeline that runs end to end on a 6 GB "
         "consumer laptop GPU. The Variational Autoencoder, CLIP text encoder and the entire 860-million-"
         "parameter UNet backbone are held frozen; approximately 363 million parameters, of which 99.6 "
         "percent belong to ControlNet, carry gradients.")

    para(doc,
         "The work proceeded in two phases, and the sequence is itself a finding. Phase 0 attacked real "
         "thermal data directly: a complete ControlNet-plus-LoRA run was trained on 4,146 paired "
         "thermal-infrared and RGB images. Post-mortem analysis surfaced two independent problems. The "
         "first is a physics-level ceiling: two objects at the same temperature but different visible "
         "colours are indistinguishable in thermal, making the inverse mapping fundamentally "
         "one-to-many. The second was an engineering fault — a three-way controlled ablation "
         "(ControlNet alone, ControlNet with LoRA, and LoRA alone with the conditioning scale zeroed) "
         "established that the trained adapter was actively harmful, producing blocky, oversaturated "
         "artifacts. Corrupted weights, fp16 merge precision, prompt mismatch and scheduler choice were "
         "each eliminated experimentally. The adapter remains disabled in production.")

    para(doc,
         "Because those two unknowns were confounded — is the science hard, or is the pipeline "
         "defective? — Phase 1 deliberately isolated the variable by moving to grayscale-to-RGB "
         "translation: identical pipeline mechanics, but with the physical ambiguity largely removed and "
         "perfect pixel alignment guaranteed by construction. Four dataset classes totalling 801 "
         "verified pairs, later extended by a 144-pair high-resolution set at approximately 12 "
         "megapixels per source image, were unified behind a single manifest schema. Measured on the "
         "held-out validation grid at step 1,500, the trained model retains structure with a mean "
         "luminance correlation of 0.942 against its conditioning input, while over-saturating colour by "
         "a factor of 2.0 to 4.7 — a genuine, quantified limitation reported here rather than elided.")

    para(doc,
         "Beyond the model, the system is deployed: a FastAPI backend with asynchronous model loading, "
         "health-check gating and best-of-N seed selection by sharpness metric, served to a web frontend "
         "with drag-and-drop upload and before-and-after comparison. Inference completes in "
         "approximately 36 seconds per 512×512 image on the target GPU.")

    para(doc,
         "The report is explicit about provenance. Neither the Stable Diffusion weights, nor the "
         "ControlNet architecture, nor the LoRA technique are original to this work. What is original is "
         "the adaptation of ControlNet to a conditioning modality it was not designed for — raw "
         "intensity rather than canny edges, depth or pose — together with the training infrastructure, "
         "multi-source data engineering, controlled failure diagnosis, memory budgeting and productionisation "
         "required to make those components work correctly together under a hard resource constraint.")

    _blank(doc, 1)
    p = doc.add_paragraph()
    r = p.add_run("Keywords:  ")
    r.bold = True
    r.font.color.rgb = BLACK
    r2 = p.add_run("thermal-to-visible translation, cross-spectral imaging, latent diffusion, "
                   "Stable Diffusion, ControlNet, LoRA, parameter-efficient fine-tuning, image "
                   "colourisation, one-to-many inverse problems, GPU memory optimisation.")
    r2.font.color.rgb = BLACK
    doc.add_page_break()


def _toc_field(doc, instr, title):
    _front_heading(doc, title)
    _blank(doc, 1)
    p = doc.add_paragraph()
    r = p.add_run("If the entries below appear blank or stale, select the field and press F9 "
                  "(or right-click and choose “Update Field”) to populate it.")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
    p.paragraph_format.space_after = Pt(10)

    p2 = doc.add_paragraph()
    add_field(p2, instr, "Right-click here and choose “Update Field”.")
    doc.add_page_break()


def toc(doc):
    _toc_field(doc, r' TOC \o "1-2" \h \z \u ', "Table of Contents")


def list_of_figures(doc):
    # Built over the FigureCaption style rather than a SEQ identifier, because
    # figure numbers here are chapter-scoped literals rather than SEQ fields.
    _toc_field(doc, r' TOC \h \z \t "FigureCaption,1" ', "List of Figures")


def list_of_tables(doc):
    _toc_field(doc, r' TOC \h \z \t "TableCaption,1" ', "List of Tables")


ABBREVIATIONS = [
    ("AdamW", "Adam optimiser with decoupled weight decay"),
    ("AMP", "Automatic Mixed Precision"),
    ("API", "Application Programming Interface"),
    ("CFG", "Classifier-Free Guidance"),
    ("CLIP", "Contrastive Language–Image Pre-training"),
    ("CNN", "Convolutional Neural Network"),
    ("CORS", "Cross-Origin Resource Sharing"),
    ("cGAN", "Conditional Generative Adversarial Network"),
    ("DDIM", "Denoising Diffusion Implicit Model"),
    ("DDPM", "Denoising Diffusion Probabilistic Model"),
    ("DiT", "Diffusion Transformer"),
    ("EMA", "Exponential Moving Average"),
    ("EXIF", "Exchangeable Image File Format"),
    ("FID", "Fréchet Inception Distance"),
    ("fp16 / fp32", "16-bit and 32-bit floating-point precision"),
    ("GAN", "Generative Adversarial Network"),
    ("GPU", "Graphics Processing Unit"),
    ("HSV", "Hue, Saturation, Value colour space"),
    ("IR", "Infrared"),
    ("JSONL", "JSON Lines (one JSON object per line)"),
    ("LANCZOS", "Lanczos resampling filter"),
    ("LDM", "Latent Diffusion Model"),
    ("LFS", "Large File Storage (Git extension)"),
    ("LoRA", "Low-Rank Adaptation"),
    ("LWIR", "Long-Wave Infrared"),
    ("Min-SNR", "Minimum Signal-to-Noise Ratio loss weighting"),
    ("MSE", "Mean Squared Error"),
    ("NIR", "Near Infrared"),
    ("OOM", "Out Of Memory"),
    ("PEFT", "Parameter-Efficient Fine-Tuning"),
    ("PSNR", "Peak Signal-to-Noise Ratio"),
    ("RGB", "Red, Green, Blue colour channels"),
    ("SD", "Stable Diffusion"),
    ("SDXL", "Stable Diffusion XL"),
    ("SSIM", "Structural Similarity Index Measure"),
    ("UNet", "U-shaped encoder–decoder convolutional network"),
    ("UniPC", "Unified Predictor-Corrector diffusion sampler"),
    ("VAE", "Variational Autoencoder"),
    ("ViT", "Vision Transformer"),
    ("VRAM", "Video Random Access Memory"),
]


def abbreviations(doc):
    _front_heading(doc, "List of Abbreviations")
    _blank(doc, 1)

    half = (len(ABBREVIATIONS) + 1) // 2
    left, right = ABBREVIATIONS[:half], ABBREVIATIONS[half:]
    tbl = doc.add_table(rows=0, cols=4)
    tbl.alignment = 1
    from report_builder import _table_borders, _cell_margins
    _table_borders(tbl, color="C8C8C8", size=2)

    for i in range(half):
        tr = tbl.add_row()
        pairs = [left[i] if i < len(left) else ("", ""),
                 right[i] if i < len(right) else ("", "")]
        for j, (abbr, full) in enumerate(pairs):
            ca = tr.cells[j * 2]
            cb = tr.cells[j * 2 + 1]
            ca.text = ""; cb.text = ""
            ra = ca.paragraphs[0].add_run(abbr)
            ra.bold = True
            ra.font.size = Pt(9)
            ra.font.color.rgb = BLACK
            rb = cb.paragraphs[0].add_run(full)
            rb.font.size = Pt(9)
            rb.font.color.rgb = BLACK
            ca.width = Cm(2.5); cb.width = Cm(5.3)
            _cell_margins(ca, 40, 40, 90, 60)
            _cell_margins(cb, 40, 40, 60, 90)
            for p in (ca.paragraphs[0], cb.paragraphs[0]):
                p.paragraph_format.space_after = Pt(0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def build_front(doc):
    title_page(doc)
    certificate(doc)
    acknowledgement(doc)
    abstract(doc)
    toc(doc)
    list_of_figures(doc)
    list_of_tables(doc)
    abbreviations(doc)
