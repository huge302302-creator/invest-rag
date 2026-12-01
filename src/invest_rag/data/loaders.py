"""LangChain页读取适配，保留可核验的原始空白和字符位置。"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.parsers.pdf import PyPDFParser
from langchain_core.documents import Document
from pypdf import PdfReader


class SourcePDFParser(PyPDFParser):
    """默认解析器会strip正文，此处保留pypdf原文以兼容既有索引。"""

    def lazy_parse(self, blob):
        with blob.as_bytes_io() as stream:
            reader = PdfReader(stream, password=self.password)
            for index, page in enumerate(reader.pages):
                yield Document(page_content=page.extract_text() or "", metadata={"page": index})


def load_pdf_pages(path):
    loader = PyPDFLoader(path, mode="page")
    loader.parser = SourcePDFParser()
    return [(document.metadata["page"] + 1, document.page_content) for document in loader.load()]
