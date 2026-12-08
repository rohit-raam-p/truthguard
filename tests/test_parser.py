from types import ModuleType, SimpleNamespace

import pytest

from truthguard.ingestion import ingest_document, parser


def install_fake_pypdf(monkeypatch, pages):
    module = ModuleType("pypdf")
    module.PdfReader = lambda path: SimpleNamespace(pages=pages)
    monkeypatch.setitem(__import__("sys").modules, "pypdf", module)


def install_fake_docx(monkeypatch, paragraphs):
    module = ModuleType("docx")
    module.__path__ = []
    module.Document = lambda path: SimpleNamespace(paragraphs=paragraphs)
    opc_module = ModuleType("docx.opc")
    opc_module.__path__ = []
    exceptions_module = ModuleType("docx.opc.exceptions")
    exceptions_module.PackageNotFoundError = type("PackageNotFoundError", (Exception,), {})
    monkeypatch.setitem(__import__("sys").modules, "docx", module)
    monkeypatch.setitem(__import__("sys").modules, "docx.opc", opc_module)
    monkeypatch.setitem(__import__("sys").modules, "docx.opc.exceptions", exceptions_module)


def test_pdf_extraction_preserves_pages_order_and_source(tmp_path, monkeypatch):
    source_path = tmp_path / "policy.pdf"
    source_path.write_bytes(b"test PDF fixture")
    install_fake_pypdf(
        monkeypatch,
        [
            SimpleNamespace(extract_text=lambda: "First page evidence."),
            SimpleNamespace(extract_text=lambda: "   "),
            SimpleNamespace(extract_text=lambda: "Third page evidence."),
        ],
    )

    parsed = parser.parse_source(source_path)

    assert parsed.file_type == "pdf"
    assert [unit.text for unit in parsed.units] == [
        "First page evidence.",
        "Third page evidence.",
    ]
    assert [unit.page_number for unit in parsed.units] == [1, 3]
    assert all(unit.paragraph_number is None for unit in parsed.units)
    assert all(unit.source_file == str(source_path) for unit in parsed.units)


def test_docx_extraction_preserves_paragraph_order_and_numbers(tmp_path, monkeypatch):
    source_path = tmp_path / "policy.docx"
    source_path.write_bytes(b"test DOCX fixture")
    install_fake_docx(
        monkeypatch,
        [
            SimpleNamespace(text="First paragraph."),
            SimpleNamespace(text="  "),
            SimpleNamespace(text="Third paragraph."),
        ],
    )

    parsed = parser.parse_source(source_path)

    assert parsed.file_type == "docx"
    assert [unit.text for unit in parsed.units] == [
        "First paragraph.",
        "Third paragraph.",
    ]
    assert [unit.paragraph_number for unit in parsed.units] == [1, 3]
    assert all(unit.page_number is None for unit in parsed.units)
    assert all(unit.source_file == str(source_path) for unit in parsed.units)


@pytest.mark.parametrize(
    "suffix,installer,units",
    [
        (".pdf", install_fake_pypdf, [SimpleNamespace(extract_text=lambda: "   ")]),
        (".docx", install_fake_docx, [SimpleNamespace(text="  ")]),
    ],
)
def test_empty_documents_raise_explicit_error(
    tmp_path,
    monkeypatch,
    suffix,
    installer,
    units,
):
    source_path = tmp_path / f"empty{suffix}"
    source_path.write_bytes(b"empty fixture")
    if suffix == ".pdf":
        installer(monkeypatch, units)
    else:
        installer(monkeypatch, units)

    with pytest.raises(parser.EmptyDocumentError):
        parser.parse_source(source_path)


def test_scanned_pdf_is_not_reported_as_successfully_parsed(tmp_path, monkeypatch):
    source_path = tmp_path / "scanned.pdf"
    source_path.write_bytes(b"image-only fixture")
    install_fake_pypdf(
        monkeypatch,
        [SimpleNamespace(extract_text=lambda: None)],
    )

    with pytest.raises(parser.EmptyDocumentError, match="scanned/image-only"):
        parser.parse_source(source_path)


def test_invalid_file_type_is_rejected(tmp_path):
    source_path = tmp_path / "policy.txt"
    source_path.write_text("Evidence", encoding="utf-8")

    with pytest.raises(parser.UnsupportedFileTypeError):
        parser.parse_source(source_path)


def test_ingestion_interface_returns_validated_metadata_parse_and_chunks(tmp_path, monkeypatch):
    source_path = tmp_path / "policy.pdf"
    source_path.write_bytes(b"test PDF fixture")
    install_fake_pypdf(
        monkeypatch,
        [SimpleNamespace(extract_text=lambda: "Policy evidence.")],
    )
    structured_metadata = {
        "document_id": "HR-001",
        "version": "1.0",
        "title": "Travel policy",
        "status": "approved",
        "owner": "Human Resources",
        "scope": "All employees",
        "effective_from": "2025-01-01",
        "effective_to": None,
        "supersedes": [],
        "metadata_source": "manifest://registry",
        "metadata_verified": True,
    }

    result = ingest_document(
        source_path,
        structured_metadata,
        trusted_metadata_sources=["manifest://registry"],
        max_chunk_size=20,
    )

    assert result.metadata.document_id == "HR-001"
    assert result.parsed_source.file_type == "pdf"
    assert result.chunks[0].text == "Policy evidence."
