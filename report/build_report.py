"""
build_report.py -- Assembles the complete ThermoVision AI project report
into report/ThermoVision_AI_Final_Report.docx.

Run:
    python report/build_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from docx.enum.section import WD_SECTION

from report_builder import (
    new_document, add_footer_page_number, add_header_text,
    set_page_numbering, REPORT_DIR,
)
import content_front
import content_a
import content_b
import content_c

OUTPUT = REPORT_DIR / "ThermoVision_AI_Final_Report.docx"


def main():
    print("Building ThermoVision AI final report...")
    doc = new_document()

    # -- Front matter section: lower-roman page numbers -----------------------
    front = doc.sections[0]
    set_page_numbering(front, fmt="lowerRoman", start=1, restart=True)
    add_footer_page_number(front)
    # Title page carries no header or footer
    front.different_first_page_header_footer = True

    print("  front matter")
    content_front.build_front(doc)

    # -- Body section: arabic page numbers restarting at 1 --------------------
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.footer.is_linked_to_previous = False
    body.header.is_linked_to_previous = False
    set_page_numbering(body, fmt="decimal", start=1, restart=True)
    add_footer_page_number(body)
    add_header_text(body, "ThermoVision AI  |  Project Report")

    chapters = [
        ("1  Introduction", content_a.chapter_1),
        ("2  Literature Review", content_a.chapter_2),
        ("3  Dataset", content_a.chapter_3),
        ("4  System Architecture", content_a.chapter_4),
        ("5  Methodology", content_a.chapter_5),
        ("6  Colab Training Analysis", content_b.chapter_6),
        ("7  Training Configuration", content_b.chapter_7),
        ("8  Loss Functions", content_b.chapter_8),
        ("9  Training Results", content_b.chapter_9),
        ("10 Phase 0 and LoRA Diagnosis", content_b.chapter_10),
        ("11 Phase 1 Results", content_b.chapter_11),
        ("12 HD Dataset", content_b.chapter_12),
        ("13 Engineering Contributions", content_c.chapter_13),
        ("14 Model Comparison", content_c.chapter_14),
        ("15 Challenges", content_c.chapter_15),
        ("16 Scaling Roadmap", content_c.chapter_16),
        ("17 Future Scope", content_c.chapter_17),
        ("18 Conclusion", content_c.chapter_18),
        ("19 References", content_c.chapter_19),
    ]

    first = True
    for label, fn in chapters:
        print(f"  chapter {label}")
        if first:
            # The body section already begins on a new page.
            import report_builder as rb
            orig = rb.h1

            def h1_nobreak(d, number, text, page_break=True):
                return orig(d, number, text, page_break=False)

            rb.h1 = h1_nobreak
            content_a.h1 = h1_nobreak
            fn(doc)
            rb.h1 = orig
            content_a.h1 = orig
            first = False
        else:
            fn(doc)

    doc.save(str(OUTPUT))

    figs, tabs = __import__("report_builder").get_lists()
    print(f"\nSaved: {OUTPUT}")
    print(f"  figures embedded: {len(figs)}")
    print(f"  tables generated: {len(tabs)}")


if __name__ == "__main__":
    main()
