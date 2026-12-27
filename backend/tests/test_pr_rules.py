"""Kiểm thử script kiểm tra quy tắc PR (scripts/check_pr_rules.py) cho các mảng dự án."""

import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.check_pr_rules import (
    PROJECT_ROOT,
    check_backend,
    check_data_and_models,
    check_frontend,
    check_structure_and_security,
    run_checks,
)


class TestPRQualityRules(unittest.TestCase):
    def test_current_repository_passes_all_rules(self) -> None:
        errors = run_checks("all", root=PROJECT_ROOT)
        self.assertEqual(errors, [], f"Repo hiện tại không đạt quy tắc PR: {errors}")

    def test_github_workflow_yaml_is_valid(self) -> None:
        workflow_path = PROJECT_ROOT / ".github" / "workflows" / "pr-quality-gate.yml"
        self.assertTrue(workflow_path.is_file())
        parsed = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, dict)
        self.assertIn("jobs", parsed)
        expected_jobs = (
            "pr-and-assets-check",
            "backend-core-test",
            "frontend-ui-check",
        )
        self.assertEqual(len(parsed["jobs"]), len(expected_jobs))
        for job_name in expected_jobs:
            self.assertIn(job_name, parsed["jobs"])

    def test_catches_structure_naming_and_security_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "backend").mkdir()
            (root / "backend" / "bad-name.py").write_text(
                'path = r"C:\\Users\\Student\\secret.txt"\n', encoding="utf-8"
            )
            (root / "debug.log").write_text("log", encoding="utf-8")

            errors = check_structure_and_security(root)
            joined = "\n".join(errors)
            self.assertIn("snake_case", joined)
            self.assertIn("đường dẫn máy cá nhân", joined)
            self.assertIn("debug.log", joined)

    def test_catches_backend_layer_and_bare_except_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "backend" / "core").mkdir(parents=True)
            (root / "backend" / "core" / "bad_module.py").write_text(
                "import flask\ntry:\n    pass\nexcept:\n    pass\n",
                encoding="utf-8",
            )

            errors = check_backend(root)
            joined = "\n".join(errors)
            self.assertIn("Vi phạm tách tầng", joined)
            self.assertIn("except:", joined)

    def test_catches_frontend_missing_id_and_hardcoded_localhost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tpl_dir = root / "frontend" / "templates"
            tpl_dir.mkdir(parents=True)
            (tpl_dir / "broken.html").write_text(
                "<html><body><script>"
                "document.getElementById('missing-badge').innerText = 'x';"
                "fetch('http://localhost:5000/api/status');"
                "</script></body></html>",
                encoding="utf-8",
            )

            errors = check_frontend(root)
            joined = "\n".join(errors)
            self.assertIn("DOCTYPE", joined)
            self.assertIn("missing-badge", joined)
            self.assertIn("http://localhost", joined)

    def test_catches_data_csv_and_stray_model_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "data" / "samples").mkdir(parents=True)
            (root / "backend" / "models").mkdir(parents=True)
            (root / "data" / "xe_mien_phat.csv").write_text(
                "bien_so,ghi_chu\n29A-12345,Xe A\n29A12345,Xe B\n", encoding="utf-8"
            )
            (root / "data" / "lich_su_vi_pham.csv").write_text(
                "wrong_col1,wrong_col2\n", encoding="utf-8"
            )
            (root / "stray_copy.pt").write_bytes(b"fake")

            errors = check_data_and_models(root)
            joined = "\n".join(errors)
            self.assertIn("trùng lặp", joined)
            self.assertIn("Header data/lich_su_vi_pham.csv", joined)
            self.assertIn("stray_copy.pt", joined)


if __name__ == "__main__":
    unittest.main()
