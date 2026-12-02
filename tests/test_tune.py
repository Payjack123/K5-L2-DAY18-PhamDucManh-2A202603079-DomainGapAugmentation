import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tune


BASE = {
    "note": "Cấu hình kiểm thử điều phối, không phải kết quả train thực tế.",
    "real": 1, "synth": {"count": 100}, "augment": {}, "offline": {},
    "iterations": 400, "imgsz": 480, "freeze": 10,
}


class TuneTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="day18-tune-test-")
        self.temp = Path(self.directory.name).resolve()
        self.root = self.temp / "repo"
        (self.root / "results").mkdir(parents=True)
        self.root_patch = patch.object(tune, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.assertTrue(self.temp.is_relative_to(Path(tempfile.gettempdir()).resolve()))
        self.directory.cleanup()

    def test_cached_result_requires_current_labels_seed_config_and_evidence(self):
        row = {"name": "thu1", "seed": 0, "protocol": tune.lab.TRAIN_PROTOCOL,
               "labels": "current", "config": copy.deepcopy(BASE)}
        (self.root / "results/thu1.json").write_text(json.dumps(row), encoding="utf-8")
        with patch.object(tune.lab, "load_config", return_value=copy.deepcopy(BASE)), \
             patch.object(tune.lab, "labels_hash", return_value="current") as labels, \
             patch.object(tune.lab, "real_labels", return_value={}), \
             patch.object(tune.lab, "check_run") as evidence:
            self.assertEqual(tune.cached_result("thu1", 0), row)
            self.assertIsNone(tune.cached_result("thu1", 1))
            labels.return_value = "changed"
            self.assertIsNone(tune.cached_result("thu1", 0))
            labels.return_value = "current"
            evidence.side_effect = ValueError("Thiếu dự đoán")
            self.assertIsNone(tune.cached_result("thu1", 0))
        changed = {**BASE, "imgsz": 640}
        with patch.object(tune.lab, "load_config", return_value=changed), \
             patch.object(tune.lab, "labels_hash", return_value="current"):
            self.assertIsNone(tune.cached_result("thu1", 0))

    def test_candidates_preserve_parent_and_keep_style_and_paste_on_training_sources(self):
        parent = {"name": "thu2", "config": copy.deepcopy(BASE)}
        before = copy.deepcopy(parent)
        self.assertEqual(tune.candidate(parent, "real3")["real"], 3)
        self.assertEqual(tune.candidate(parent, "hist")["offline"]["apply_to"], "synth")
        self.assertEqual(tune.candidate(parent, "paste")["offline"]["apply_to"], "real")
        self.assertEqual(parent, before)
        with self.assertRaises(ValueError):
            tune.candidate(parent, "unknown")

    def test_search_does_not_select_a_lucky_repeat_seed_and_offline_trials_share_parent(self):
        captured = []

        def execute(name, seed):
            path = self.root / "experiments" / f"{name}.json"
            config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else copy.deepcopy(BASE)
            score = (40 + config["real"] * 2 + (config["iterations"] == 800) * 3
                     + (config["freeze"] == 0) + (config["imgsz"] == 640)
                     + bool(config["augment"].get("hsv_v")))
            score += 3 if config["offline"].get("style") else bool(config["offline"].get("paste_person"))
            score += 20 if seed else 0
            row = {"name": name, "seed": seed, "config": config,
                   "metrics": {"test_real": {"all": {"ap50": score}}}}
            captured.append(row)
            return row

        saved = []
        selected, repeats = tune.run_search(
            execute=execute,
            checkpoint=lambda rows, history, best, repeats: saved.append(copy.deepcopy(history)),
        )
        self.assertEqual(len(captured), 16)
        self.assertEqual(selected["seed"], 0)
        self.assertEqual(selected["metrics"]["test_real"]["all"]["ap50"],
                         max(tune.ap50(r) for r in captured if r["seed"] == 0))
        self.assertTrue(all(tune.ap50(r) > tune.ap50(selected) for r in repeats))
        history = saved[-1]
        hist = next(item for item in history if item["factor"] == "hist")
        paste = next(item for item in history if item["factor"] == "paste")
        self.assertEqual(hist["parent"], paste["parent"])

    def test_result_archive_excludes_weights_and_unrelated_files(self):
        for name in ("results/evidence.txt", "results/model.pt", "results/cache.cache",
                     "datasets/train.txt", "experiments/a.json", "scripts/tune.py", "secret.env"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test", encoding="utf-8")
        archive = tune.pack_results()
        self.assertEqual(archive.parent, self.temp)
        with ZipFile(archive) as z:
            names = z.namelist()
        self.assertIn("results/evidence.txt", names)
        self.assertIn("scripts/tune.py", names)
        self.assertNotIn("results/model.pt", names)
        self.assertNotIn("results/cache.cache", names)
        self.assertNotIn("secret.env", names)

    def test_summary_computes_gap_gain_and_repeat_stability(self):
        def row(name, score, seed=0):
            return {"name": name, "seed": seed, "config": copy.deepcopy(BASE), "metrics": {
                "test_real": {"all": {"ap50": score}, "car": {"ap50": score + 5}, "person": {"ap50": score - 5}},
                "test_synth": {"all": {"ap50": 70}},
            }}
        baseline = row("real_only", 30)
        synth = row("synth_only", 20)
        best = row("thu1", 40)
        repeat = row("confirm_thu1_s1", 42, 1)
        with patch.object(tune.lab, "labels_hash", return_value="fixture-labels"):
            tune.save_checkpoint([baseline, synth, best, repeat], [], best, [repeat])
        saved = json.loads((self.root / "results/tuning/search.json").read_text(encoding="utf-8"))
        text = (self.root / "results/tuning/summary.txt").read_text(encoding="utf-8")
        self.assertEqual(saved["selected"]["name"], "thu1")
        self.assertEqual(saved["repeat_mean"], 41)
        self.assertEqual(saved["repeat_std"], 1)
        self.assertIn("Domain gap (điểm AP50): 50.0", text)
        self.assertIn("+10.0 điểm AP50", text)


if __name__ == "__main__":
    unittest.main()
