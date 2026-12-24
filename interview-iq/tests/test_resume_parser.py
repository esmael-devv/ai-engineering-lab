"""Generate PDF fixtures locally so tests never require a real resume."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from resume.parser import ResumeError, _normalize, parse_resume


class ResumeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.PDF"

    def write_pdf(self, *texts, encrypted=False):
        writer = PdfWriter()
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        for text in texts:
            page = writer.add_blank_page(width=612, height=792)
            if text:
                fonts = DictionaryObject({NameObject("/F1"): font})
                page[NameObject("/Resources")] = DictionaryObject(
                    {NameObject("/Font"): fonts}
                )
                stream = DecodedStreamObject()
                stream.set_data(f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode())
                page[NameObject("/Contents")] = stream
        if encrypted:
            writer.encrypt("test")
        writer.write(self.path)

    def test_pages(self):
        self.write_pdf("Java  and Kafka", "", "AWS")
        result = parse_resume(str(self.path))
        self.assertEqual(result["file_name"], "sample.PDF")
        self.assertEqual(result["total_pages"], 3)
        self.assertEqual([p["word_count"] for p in result["pages"]], [3, 0, 1])
        self.assertEqual(result["pages"][2]["page_number"], 3)
        self.assertEqual(result["pages"][0]["text"], "Java and Kafka")

    def test_sections(self):
        self.assertEqual(
            _normalize(" Skills\r\n\r\n\n Java\t AWS "), "Skills\n\nJava AWS"
        )

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            parse_resume(self.path)

    def test_wrong_extension(self):
        path = self.path.with_suffix(".txt")
        path.touch()
        with self.assertRaises(ResumeError):
            parse_resume(path)

    def test_invalid_files(self):
        for data in (b"", b"plain text", b"%PDF-1.7\nbroken"):
            with self.subTest(data=data), self.assertRaises(ResumeError):
                self.path.write_bytes(data)
                parse_resume(self.path)

    def test_no_text(self):
        self.write_pdf("")
        with self.assertRaisesRegex(ResumeError, "OCR"):
            parse_resume(self.path)

    def test_encrypted(self):
        self.write_pdf("Secret", encrypted=True)
        with self.assertRaisesRegex(ResumeError, "password"):
            parse_resume(self.path)

    def test_limits(self):
        self.write_pdf("Example")
        for setting in ("MAX_BYTES", "MAX_PAGES"):
            with patch("resume.parser." + setting, 0), self.assertRaises(ResumeError):
                parse_resume(self.path)
