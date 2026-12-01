import json

from langchain_core.documents import Document
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject, StreamObject

from invest_rag.data.documents import SourceTextSplitter, read_document, split_text


def test_pdf_loader_preserves_original_whitespace_and_physical_page(tmp_path):
    path = tmp_path / "source.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=500)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = StreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (   Financial evidence with verifiable text offsets and leading whitespace in a full annual report.   ) Tj ET")
    page[NameObject("/Contents")] = stream
    writer.write(path)
    path.with_suffix(".pdf.json").write_text(json.dumps({
        "doc_id": "pdf", "title": "Report", "company": "A", "period": "2022", "doc_type": "年报",
        "source_url": "https://example.org/report.pdf"}), encoding="utf-8")
    raw = PdfReader(path).pages[0].extract_text()
    _, pages = read_document(path)
    assert pages == [(1, raw)] and raw != raw.strip()


def test_splitter_carries_exact_offsets_with_repeated_sections():
    text = ("# 相同章节\n" + "营业收入100元。\n" * 80) * 2
    splitter = SourceTextSplitter(chunk_size=300, chunk_overlap=100, strip_whitespace=False)
    parts = splitter.split_documents([Document(page_content=text, metadata={"page": 7})])
    expected = list(split_text(text, 300, 100))
    assert [(p.metadata["start"], p.metadata["end"], p.metadata["section"]) for p in parts] == expected
    assert all(p.page_content == text[p.metadata["start"]:p.metadata["end"]] and p.metadata["page"] == 7 for p in parts)
