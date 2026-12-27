"""Kiểm thử cấu trúc đường dẫn, tài nguyên mô hình, template và cú pháp toàn dự án."""

import py_compile
import subprocess
import sys
import unittest

from backend import config


class TestProjectStructureAndConfig(unittest.TestCase):
    def test_required_directories_and_assets_exist(self) -> None:
        self.assertTrue(config.MODELS_DIR.is_dir())
        self.assertTrue(config.VENDOR_YOLOV5_DIR.is_dir())
        self.assertTrue((config.VENDOR_YOLOV5_DIR / "hubconf.py").is_file())
        self.assertTrue(config.LP_DETECTOR_MODEL.is_file())
        self.assertTrue(config.OCR_MODEL.is_file())
        self.assertTrue(config.GENERAL_DETECTOR_MODEL.is_file())
        self.assertTrue(config.EXEMPT_VEHICLES_CSV.is_file())
        self.assertTrue(config.VIOLATION_HISTORY_CSV.is_file())
        self.assertTrue(config.SAMPLES_DIR.is_dir())

        sample_images = list(config.SAMPLES_DIR.glob("*.jpg"))
        self.assertGreaterEqual(len(sample_images), 3)

    def test_all_web_templates_exist_and_have_html_doctype(self) -> None:
        expected_templates = [
            "dashboard.html",
            "history.html",
            "realtime.html",
            "stats.html",
            "upload_image.html",
            "upload_result.html",
            "upload_video.html",
            "upload_video_result.html",
        ]
        for name in expected_templates:
            path = config.TEMPLATES_DIR / name
            self.assertTrue(path.is_file(), f"Thiếu template: {name}")
            content = path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", content, f"Template {name} thiếu DOCTYPE")

        dashboard_html = (config.TEMPLATES_DIR / "dashboard.html").read_text(encoding="utf-8")
        self.assertIn('id="status-badge"', dashboard_html)

    def test_all_python_sources_compile_cleanly(self) -> None:
        py_files = [
            p
            for p in config.BACKEND_DIR.rglob("*.py")
            if "vendor" not in p.relative_to(config.BACKEND_DIR).parts
        ]
        py_files.extend((config.PROJECT_ROOT / "scripts").rglob("*.py"))
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)

    def test_cli_entrypoint_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(config.BACKEND_DIR / "main.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--host", proc.stdout)
        self.assertIn("--port", proc.stdout)
        self.assertNotIn("desktop", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
