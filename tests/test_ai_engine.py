import sys
import unicodedata
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as ai_main
from model_arch import _skill_in_cv, extract_struct_features


class AiEngineTestCase(unittest.TestCase):
    def test_skill_boundary_prevents_false_substring_and_vietnamese_diacritic_matches(self):
        # Java should NOT match JavaScript
        self.assertFalse(_skill_in_cv("java", set(), "experienced with javascript and typescript"))
        self.assertTrue(_skill_in_cv("java", set(), "experienced with java, spring boot"))

        # C should NOT match C++ or C#
        self.assertFalse(_skill_in_cv("c", set(), "proficient in c++ and c# development"))
        self.assertTrue(_skill_in_cv("c++", set(), "proficient in c++ and python"))
        self.assertTrue(_skill_in_cv("c", set(), "embedded c programming on stm32"))

        # "ai" should NOT match inside Vietnamese accented words like "ngài" or "loại"
        self.assertFalse(_skill_in_cv("ai", set(), "quản lý phân loại hàng hóa cho ngài giám đốc"))
        self.assertTrue(_skill_in_cv("ai", set(), "ứng dụng ai và machine learning"))

    def test_extract_struct_features_normalizes_nfd_vietnamese_and_bounds(self):
        nfd_cv = unicodedata.normalize("NFD", "Kỹ sư kế toán tài chính với 4 năm kinh nghiệm Excel và SQL")
        nfc_jd = unicodedata.normalize("NFC", "Tuyển chuyên viên kế toán tài chính biết SQL")
        vec = extract_struct_features(
            nfd_cv,
            nfc_jd,
            ["Kế toán", "SQL"],
            ["Kế toán", "SQL"],
            ["Excel"],
            4.0,
            2.0,
        )
        self.assertEqual(vec.shape, (6,))
        self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in vec))
        self.assertEqual(float(vec[0]), 1.0)
        self.assertEqual(float(vec[1]), 1.0)
        self.assertEqual(float(vec[3]), 1.0)

    def test_health_metrics_and_predict_endpoints(self):
        with TestClient(ai_main.app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            h_body = h.json()
            self.assertEqual(h_body["status"], "UP")
            self.assertTrue(h_body["model_loaded"])

            m = client.get("/api/v1/ai-engine/metrics")
            self.assertEqual(m.status_code, 200)
            self.assertIsInstance(m.json(), dict)

            strong = client.post(
                "/api/v1/ai-engine/predict",
                json={
                    "cv_text": "Senior Java Backend Engineer with 5 years of Spring Boot, MySQL, Docker, AWS",
                    "jd_text": "Looking for Senior Java Spring Boot Developer with MySQL and Docker (4+ years)",
                    "cv_skills": ["Java", "Spring Boot", "MySQL", "Docker", "AWS"],
                    "jd_required_skills": ["Java", "Spring Boot", "MySQL", "Docker"],
                    "jd_optional_skills": ["AWS"],
                    "cv_years": 5.0,
                    "jd_required_years": 4.0,
                },
            )
            self.assertEqual(strong.status_code, 200)
            s_data = strong.json()
            self.assertTrue(70 <= s_data["overall_score"] <= 98)
            self.assertTrue(12 <= s_data["skill_score"] <= 98)

            intern = client.post(
                "/api/v1/ai-engine/predict",
                json={
                    "cv_text": "Sinh viên năm cuối mới ra trường biết cơ bản HTML CSS",
                    "jd_text": "Looking for Senior Java Spring Boot Developer with MySQL and Docker (5+ years)",
                    "cv_skills": ["HTML", "CSS"],
                    "jd_required_skills": ["Java", "Spring Boot", "MySQL", "Docker"],
                    "jd_optional_skills": ["Kubernetes"],
                    "cv_years": 0.0,
                    "jd_required_years": 5.0,
                },
            )
            self.assertEqual(intern.status_code, 200)
            i_data = intern.json()
            self.assertLessEqual(i_data["overall_score"], 40)
            self.assertGreater(s_data["overall_score"], i_data["overall_score"] + 30)

    def test_predict_rejects_invalid_negative_and_oversized_inputs(self):
        with TestClient(ai_main.app) as client:
            neg = client.post(
                "/api/v1/ai-engine/predict",
                json={"cv_text": "Java", "jd_text": "Java", "cv_years": -5.0, "jd_required_years": 2.0},
            )
            self.assertEqual(neg.status_code, 422)

            too_high = client.post(
                "/api/v1/ai-engine/predict",
                json={"cv_text": "Java", "jd_text": "Java", "cv_years": 99.0, "jd_required_years": 2.0},
            )
            self.assertEqual(too_high.status_code, 422)

            oversized = client.post(
                "/api/v1/ai-engine/predict",
                json={"cv_text": "A" * 130_000, "jd_text": "Java"},
            )
            self.assertEqual(oversized.status_code, 422)


if __name__ == "__main__":
    unittest.main()
