"""Tests for the Fake News Detector package."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from urllib import request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fake_news_detector.cli import main as cli_main  # noqa: E402
from fake_news_detector.data_loader import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    load_csv_dataset,
    load_kaggle_pair,
    parse_label,
)
from fake_news_detector.features import StylometricExtractor  # noqa: E402
from fake_news_detector.model import (  # noqa: E402
    TUTORIAL_VERDICT_AUTHENTIC,
    TUTORIAL_VERDICT_FAKE,
    VERDICT_AUTHENTIC,
    VERDICT_FAKE,
    FakeNewsDetector,
)
from fake_news_detector.preprocessing import (  # noqa: E402
    clean_text,
    combine_title_and_text,
    stemming,
)
from fake_news_detector.web import create_handler  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402


class PreprocessingTests(unittest.TestCase):
    def test_clean_text_strips_html_and_urls(self) -> None:
        raw = "<p>Read more at https://example.com/news! Email tip@news.org</p>"
        cleaned = clean_text(raw)
        self.assertNotIn("<p>", cleaned)
        self.assertIn("__url__", cleaned)
        self.assertIn("__email__", cleaned)

    def test_combine_title_and_text(self) -> None:
        self.assertEqual(combine_title_and_text("Headline", "Body"), "Headline. Body")
        self.assertEqual(combine_title_and_text("Headline!", "Body"), "Headline! Body")
        self.assertEqual(combine_title_and_text("", "Body only"), "Body only")
        self.assertEqual(
            combine_title_and_text("Headline", "Body", author="Jane Doe"),
            "Jane Doe Headline. Body",
        )

    def test_porter_stemming_pipeline(self) -> None:
        stemmed = stemming("The researchers are publishing 123 surprising findings!!")
        self.assertNotIn("the", stemmed.split())
        self.assertNotIn("123", stemmed)
        self.assertIn("research", stemmed)
        self.assertIn("publish", stemmed)


class StylometricTests(unittest.TestCase):
    def test_stylometric_signals_differentiate_clickbait_and_reporting(self) -> None:
        extractor = StylometricExtractor()
        fake_text = "SHOCKING BOMBSHELL!! Share this miracle cure before they delete it!!"
        auth_text = (
            "According to officials, the department published quarterly clinical trial data "
            "noting 14% improvement across 320 patients."
        )
        matrix = extractor.transform([fake_text, auth_text])
        self.assertEqual(matrix.shape, (2, len(StylometricExtractor.FEATURE_NAMES)))

        names = list(extractor.get_feature_names_out())
        excl_idx = names.index("exclamation_per_100_chars")
        sens_idx = names.index("sensational_cue_per_100_words")
        attr_idx = names.index("attribution_cue_per_100_words")

        self.assertGreater(matrix[0, excl_idx], matrix[1, excl_idx])
        self.assertGreater(matrix[0, sens_idx], matrix[1, sens_idx])
        self.assertGreater(matrix[1, attr_idx], matrix[0, attr_idx])


class DataLoaderTests(unittest.TestCase):
    def test_default_dataset_is_balanced_and_clean(self) -> None:
        samples = load_csv_dataset(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(len(samples), 140)
        fake_n = sum(1 for s in samples if s.label == 1)
        auth_n = sum(1 for s in samples if s.label == 0)
        self.assertGreaterEqual(fake_n, 60)
        self.assertGreaterEqual(auth_n, 60)

    def test_parse_label_aliases(self) -> None:
        self.assertEqual(parse_label("fake"), 1)
        self.assertEqual(parse_label("HOAX"), 1)
        self.assertEqual(parse_label("authentic"), 0)
        self.assertEqual(parse_label("Real"), 0)
        with self.assertRaises(ValueError):
            parse_label("unknown_tag")

    def test_load_kaggle_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_p = tmp / "Fake.csv"
            true_p = tmp / "True.csv"
            fake_p.write_text('title,text\n"Fake Title","Shocking hoax claim"\n', encoding="utf-8")
            true_p.write_text('title,text\n"Real Title","Agency officials confirmed data"\n', encoding="utf-8")
            samples = load_kaggle_pair(fake_p, true_p)
            self.assertEqual(len(samples), 2)
            self.assertEqual({s.label for s in samples}, {0, 1})

    def test_load_kaggle_train_csv_with_author(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = Path(tmpdir) / "train.csv"
            csv_p.write_text(
                'id,title,author,text,label\n'
                '0,"Central Bank Holds Rates","Reuters Staff","",0\n'
                '1,"SHOCKING MIRACLE CURE","Unknown Blogger","",1\n',
                encoding="utf-8",
            )
            samples = load_csv_dataset(csv_p)
            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0].author, "Reuters Staff")
            self.assertEqual(samples[0].label, 0)
            self.assertEqual(samples[1].label, 1)
            self.assertIn("Reuters Staff", samples[0].combined_text)


class ModelAndIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector, cls.report = FakeNewsDetector.train(dataset_path=DEFAULT_DATASET_PATH)

    def test_holdout_metrics_meet_quality_bar(self) -> None:
        self.assertGreaterEqual(self.report.holdout_metrics["accuracy"], 0.88)
        self.assertGreaterEqual(self.report.holdout_metrics["roc_auc"], 0.90)

    def test_unseen_fake_and_authentic_predictions(self) -> None:
        unseen_authentic = [
            (
                "Port authority approves $85 million terminal crane upgrade",
                "Port commissioners voted 6-2 Thursday to fund four electric gantry cranes to ease cargo delays. Construction is scheduled to finish by late 2028, officials said.",
            ),
            (
                "Researchers publish phase 3 results for RSV antibody in infants",
                "In a peer-reviewed medical journal study tracking 4,100 infants, the preventive antibody reduced severe hospitalizations by 76% compared with placebo, investigators reported.",
            ),
            (
                "Municipal transit agency restores rail service following signal repair",
                "Commuter trains resumed normal weekday schedules Friday morning after technicians replaced damaged track relays damaged during overnight thunderstorms.",
            ),
        ]
        unseen_fake = [
            (
                "SHOCKING LEAK: Banks will erase all checking accounts at midnight!!",
                "An anonymous whistleblower exposed secret documents proving every ATM will lock permanently tonight! Share this urgent warning before mainstream media deletes it!!",
            ),
            (
                "Miracle boiled onion peel tea cures arthritis and grows new cartilage in 24 hours!",
                "Big Pharma has hidden this $1 kitchen miracle for decades! Drinking boiled red onion water rebuilds worn joints overnight with 100% success! Wake up and share!",
            ),
            (
                "Unpublished memo alleges regulators secretly banned backyard rainfall collection nationwide",
                "According to an unverified blog citing unnamed insiders, federal bureaucrats quietly signed a midnight decree outlawing rain barrels and imposing five-thousand-dollar fines without public hearings.",
            ),
        ]

        for title, body in unseen_authentic:
            res = self.detector.predict(text=body, title=title)
            self.assertEqual(res.verdict, VERDICT_AUTHENTIC, msg=f"Misclassified authentic: {title} -> {res}")
            self.assertAlmostEqual(res.fake_probability + res.authentic_probability, 1.0, places=2)

        for title, body in unseen_fake:
            res = self.detector.predict(text=body, title=title)
            self.assertEqual(res.verdict, VERDICT_FAKE, msg=f"Misclassified fake: {title} -> {res}")
            self.assertAlmostEqual(res.fake_probability + res.authentic_probability, 1.0, places=2)

    def test_empty_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.detector.predict("   ")

    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.joblib"
            self.detector.save(model_path)
            reloaded = FakeNewsDetector.load(model_path)

            text = "Treasury department reported quarterly tax receipts increased 4.1% year over year."
            original = self.detector.predict(text)
            loaded = reloaded.predict(text)
            self.assertEqual(original.verdict, loaded.verdict)
            self.assertAlmostEqual(original.confidence, loaded.confidence, places=4)

    def test_tutorial_only_mode_and_verdicts(self) -> None:
        tutorial_detector, tutorial_report = FakeNewsDetector.train(
            dataset_path=DEFAULT_DATASET_PATH,
            tutorial_only=True,
        )
        self.assertEqual(tutorial_report.best_model_name, "stemmed_tfidf_logreg")
        self.assertGreaterEqual(tutorial_report.holdout_metrics["accuracy"], 0.80)

        res_fake = tutorial_detector.predict(
            author="Anonymous",
            title="SHOCKING: Miracle water cures every disease overnight!!",
            text="Share this urgent secret before mainstream media deletes it!",
        )
        self.assertEqual(res_fake.verdict, VERDICT_FAKE)
        self.assertEqual(res_fake.tutorial_verdict, TUTORIAL_VERDICT_FAKE)

        res_auth = tutorial_detector.predict(
            author="Reuters",
            title="Treasury department reports quarterly tax revenue increase",
            text="Officials confirmed Wednesday that federal tax receipts rose 4.1% year over year.",
        )
        self.assertEqual(res_auth.verdict, VERDICT_AUTHENTIC)
        self.assertEqual(res_auth.tutorial_verdict, TUTORIAL_VERDICT_AUTHENTIC)

    def test_streamlit_dataframe_helper(self) -> None:
        import pandas as pd
        import app as streamlit_app

        df = pd.DataFrame(
            [
                {"author": "AP", "title": "City approves budget", "text": "Council voted 7-2.", "label": 0},
                {"author": "Anon", "title": "Secret hoax!", "text": "Share before midnight!", "label": 1},
            ]
        )
        samples = streamlit_app._dataframe_to_samples(df)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].author, "AP")
        self.assertEqual(samples[1].label, 1)

    def test_web_api_and_cli_simple_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "cli_model.joblib"
            self.detector.save(model_path)

            stdout = StringIO()
            with patch("sys.stdout", stdout):
                code = cli_main(
                    [
                        "predict",
                        "--simple",
                        "--model",
                        str(model_path),
                        "SHOCKING BOMBSHELL! Anonymous insider reveals miracle lemon water cures every disease overnight!!",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(stdout.getvalue().strip(), "this is fake")

        server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(self.detector))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            payload = json.dumps(
                {
                    "title": "State highway agency opens repaired river bridge",
                    "text": "Engineers completed structural reinforcement work Thursday, reopening all four lanes ahead of weekend traffic, officials said.",
                }
            ).encode("utf-8")
            req = request.Request(
                f"http://127.0.0.1:{port}/api/predict",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["verdict"], "this is authentic")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
