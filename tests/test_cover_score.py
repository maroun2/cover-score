import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cover_score as cs  # noqa: E402


def run_cli(*args):
    out, err, code = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, "argv", ["cover-score", *args]):
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cs.main()
            except SystemExit as e:
                code = e.code
    return code, out.getvalue(), err.getvalue()


def write_pdf(path, text, size=(900, 666)):
    """Smallest one-page PDF with a line of Helvetica text."""
    stream = "BT /F1 24 Tf 600 620 Td (%s) Tj ET" % text
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>" % size,
        "<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body, offsets = "%PDF-1.4\n", []
    for number, obj in enumerate(objs, 1):
        offsets.append(len(body))
        body += "%d 0 obj\n%s\nendobj\n" % (number, obj)
    xref = len(body)
    body += "xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    body += "".join("%010d 00000 n \n" % o for o in offsets)
    body += "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    with open(path, "w", encoding="latin-1") as f:
        f.write(body)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def path(self, name, content=None):
        p = os.path.join(self.tmp, name)
        if content is not None:
            with open(p, "w", encoding="utf-8") as f:
                f.write(content)
        return p


class ColorMath(unittest.TestCase):
    def test_wcag_contrast_extremes(self):
        white, black = cs.relative_luminance(255, 255, 255), cs.relative_luminance(0, 0, 0)
        self.assertAlmostEqual(cs.contrast_ratio(white, black), 21.0, places=2)
        self.assertAlmostEqual(cs.contrast_ratio(white, white), 1.0)


class TitleZones(unittest.TestCase):
    def test_title_at_the_bottom_counts_like_title_at_the_top(self):
        def cover(y):
            img = Image.new("RGB", (600, 900), (200, 200, 200))
            ImageDraw.Draw(img).rectangle((50, y, 550, y + 150), fill=(0, 0, 0))
            return img

        for check in (cs.check_thumbnail_readability, cs.check_wcag_contrast):
            self.assertEqual(check(cover(50))["score"], check(cover(700))["score"], check.__name__)


class TexChecks(Base):
    def test_commented_out_boxes_are_ignored(self):
        tex = self.path("c.tex", "% \\fill[black] (0,0) rectangle (1,1);\n100\\% fun\n")
        boxes = cs.run_tex_checks(tex)[0]
        self.assertEqual((boxes["score"], boxes["critical"]), (10, None))

    def test_active_box_is_critical(self):
        tex = self.path("c.tex", "100\\% \\fill[black] (0,0) rectangle (1,1);\n")
        self.assertIsNotNone(cs.run_tex_checks(tex)[0]["critical"])

    def test_unverifiable_spine_earns_nothing(self):
        for tex in ("\\node {\\booktitle};", "nothing to parse here"):
            r = cs.tex_check_spine_match(tex)
            self.assertEqual((r["score"], r["max"], r["detail"]), (0, 0, "Skipped"), tex)

    def test_spine_using_the_title_macro_passes(self):
        r = cs.tex_check_spine_match("\\def\\booktitle{Cats}\n% Spine\n\\node {\\booktitle};\n")
        self.assertEqual((r["score"], r["max"]), (5, 5))


class SpineFalsePasses(Base):
    def assert_skipped(self, tex):
        r = cs.tex_check_spine_match(tex)
        self.assertEqual((r["score"], r["max"]), (0, 0), tex)

    def test_font_macro_is_not_the_title(self):
        # "% Spine Width" header followed by \\titlefont used to score 5/5
        self.assert_skipped("% Spine Width: 0.092in\n\\newfontfamily\\titlefont{X}\n")
        self.assert_skipped("% Spine\n\\node {\\titlefont Wrong Words};\n")

    def test_definition_near_a_spine_macro_is_not_a_use(self):
        self.assert_skipped("\\def\\spinewidth{0.2in}\n\\def\\booktitle{Cats}\n")
        self.assert_skipped("% Spine\n\\newcommand{\\booktitle}{Cats}\n")

    def test_commented_or_front_cover_title_does_not_count(self):
        self.assert_skipped("% Spine\n% \\node {\\booktitle};\n")
        self.assert_skipped("% Spine\n\\draw (0,0);\n% Front cover\n\\node {\\booktitle};\n")

    def test_banner_comment_marks_the_spine(self):
        r = cs.tex_check_spine_match("% ===== SPINE =====\n\\node[rotate=-90] {\\booktitle};\n")
        self.assertEqual((r["score"], r["max"]), (5, 5))

    def test_pdf_size_without_tex_is_not_scored(self):
        r = cs.pdf_check_dimensions(900, 666)
        self.assertEqual((r["score"], r["max"]), (0, 0))
        tex = self.path("c.tex", "paperwidth=12.5in, paperheight=9.25in")
        self.assertEqual(cs.pdf_check_dimensions(900, 666, tex)["score"], 5)
        self.assertEqual(cs.pdf_check_dimensions(200, 666)["max"], 5)  # too narrow still fails


class Cli(Base):
    def test_unreadable_inputs_exit_1_without_traceback(self):
        bad = self.path("bad.png", "not an image")
        code, out, _ = run_cli("--image", bad)
        self.assertEqual(code, 1)
        self.assertIn("ERROR: Cannot read image", out)
        with open(self.path("bad.tex"), "wb") as f:
            f.write(b"\xff\xfe\x00")
        self.assertEqual(run_cli("--tex", self.path("bad.tex"))[0], 1)

    def test_missing_pdftotext_fails_the_run(self):
        pdf = self.path("c.pdf", "%PDF-1.4")
        with mock.patch.object(cs.subprocess, "run", side_effect=FileNotFoundError):
            code, _, err = run_cli("--pdf", pdf)
        self.assertEqual(code, 2)
        self.assertIn("pdftotext not found", err)

    def test_image_report(self):
        p = self.path("front.png")
        Image.new("RGB", (1875, 2775), (30, 90, 200)).save(p)
        code, out, _ = run_cli(p)
        self.assertEqual(code, 0)
        self.assertIn("SCRIPT SCORE:", out)
        self.assertIn("skip", out)  # flat image: no subject to verify

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext not installed")
    def test_pdf_report(self):
        pdf = self.path("cover.pdf")
        write_pdf(pdf, "Sleepy Cats")
        code, out, _ = run_cli("--pdf", pdf)
        self.assertEqual(code, 0)
        self.assertIn("PDF Dimensions", out)
        self.assertIn("Title anchored", out)


if __name__ == "__main__":
    unittest.main()
