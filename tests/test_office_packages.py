"""Office 三件套纯 Python 读写冒烟：缺包或内存 round-trip 损坏时失败。"""

from io import BytesIO


def test_docx_roundtrip():
    from docx import Document

    doc = Document()
    doc.add_paragraph("office-docx")
    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)

    assert Document(buf).paragraphs[0].text == "office-docx"


def test_pptx_roundtrip():
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "office-pptx"
    buf = BytesIO()
    prs.save(buf)
    buf.seek(0)

    loaded = Presentation(buf)
    assert loaded.slides[0].shapes[0].text_frame.text == "office-pptx"


def test_xlsx_roundtrip():
    from openpyxl import Workbook, load_workbook

    wb = Workbook()
    wb.active["A1"] = "office-xlsx"
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)

    assert load_workbook(buf).active["A1"].value == "office-xlsx"