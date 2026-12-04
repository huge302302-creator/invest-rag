"""直接用 pypdf 读取页，保留原始空白与物理页码。"""
from pypdf import PdfReader


def load_pdf_pages(path):
    with open(path, "rb") as stream:
        reader = PdfReader(stream)
        return [(index + 1, page.extract_text() or "") for index, page in enumerate(reader.pages)]
