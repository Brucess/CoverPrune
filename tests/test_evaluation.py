import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.metrics import answer, score, vsi_score
from evaluation.run import read_shards, run, scene_batches
from evaluation.table import commands
from evaluation.tasks import experiment, general_question, vsi_question


class EvaluationTests(unittest.TestCase):
    def test_remaining_ratios(self):
        extra = ["--selector", "optimized"]
        plan = list(commands("table2", 8, Path("out"), extra, [0.1, 0.05]))
        self.assertEqual(
            [Path(c[c.index("--output") + 1]).name for c in plan],
            ["coverprune-0.1", "coverprune_lite-0.1", "coverprune-0.05", "coverprune_lite-0.05"],
        )
        self.assertTrue(all("--resume" in c and c[-2:] == extra for c in plan))
        with self.assertRaises(ValueError):
            list(commands("table3", 1, Path("out"), [], [0.2]))

    def test_scene_batches_preserve_seed_indices(self):
        rows = [dict(video=v, id=i + 20) for i, v in enumerate("ABCBBACD")]
        pending = [(i, r) for i, r in enumerate(rows) if i not in (1, 6)]
        batches = scene_batches(pending, 2)
        self.assertEqual(sorted(item for b in batches for item in b), pending)
        self.assertEqual(sorted(map(len, batches)), [3, 3])
        for name in "ABCD":
            self.assertEqual(sum(any(r["video"] == name for _, r in b) for b in batches), 1)
        self.assertEqual(len(scene_batches(pending, 8)), 4)

    def test_presets(self):
        for table, count in [("table1", 12), ("table2", 8), ("table3", 4)]:
            plans = list(commands(table, 2, Path("out"), []))
            self.assertEqual(len(plans), count)
            self.assertEqual(len(set(c[c.index("--output") + 1] for c in plans)), count)
            self.assertEqual(
                {c[c.index("--method") + 1] for c in plans}, {"coverprune", "coverprune_lite"}
            )
            for cmd in plans:

                def get(flag):
                    return cmd[cmd.index(flag) + 1]

                name, cfg, _ = experiment(
                    get("--backend"), get("--task"), get("--method"), float(get("--keep-ratio"))
                )
                self.assertEqual(name, table)
                self.assertEqual(cfg["frames"], 32)

    def test_full_token_run_requires_explicit_ratio(self):
        plan = list(commands("table2", 1, Path("out"), [], [1.0]))
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0][plan[0].index("--method") + 1], "vanilla")

    def test_prompts(self):
        q = dict(
            id=12,
            dataset="scannet",
            scene_name="s",
            question_type="route_planning",
            question="Where?",
            ground_truth="A",
            options=["A. Left", "B. Right"],
        )
        p = vsi_question(dict(q, prediction="B"), "gs_reasoner")["prompt"]
        self.assertTrue(p.startswith("<image>\n"))
        self.assertTrue(p.endswith("Where?\nOptions:\nA. Left\nB. Right\n"))
        self.assertIn("letter", vsi_question(q, "vlm3r")["prompt"])
        cap = dict(
            id=1,
            video="scannet/scene",
            annotations=["a", "b"],
            metadata=dict(
                object=[dict(object_bbox=[[1, 2, 3, 2, 4, 6]])], question_type="multiple"
            ),
            conversations=[{"value": "<image>box <ground>"}, {"value": "a"}],
        )
        item = general_question(cap, "scan2cap", {})
        self.assertTrue(
            item["prompt"].endswith("<bbox>(0.0000, 0.0000, 0.0000, 2.0000, 4.0000, 6.0000)</bbox>")
        )
        self.assertEqual(item["reference"], ["a", "b"])

    def test_metrics(self):
        self.assertEqual(answer("<think>5</think><answer>3</answer>", "gs_reasoner"), "3")
        self.assertEqual(vsi_score("object_counting", "n/a", "4"), 0)
        self.assertEqual(vsi_score("object_counting", "2", "4"), 0.1)
        self.assertEqual(vsi_score("object_counting", "4 tables", "4"), 1)
        self.assertEqual(vsi_score("route_planning", "a. Left", "A"), 1)
        data = [
            ("object_rel_direction_easy", "A"),
            ("object_rel_direction_easy", "A"),
            ("object_rel_direction_medium", "B"),
            ("object_rel_direction_hard", "B"),
            ("route_planning", "A"),
        ]
        rows = [
            dict(id=i, question_type=t, prediction=p, reference="A")
            for i, (t, p) in enumerate(data)
        ]
        self.assertAlmostEqual(score("vsibench", rows)["overall"], 200 / 3)
        self.assertEqual(
            score("sqa3d", [dict(id=1, prediction="The piano!", reference="piano")])["EM"], 100
        )

    def test_resume_and_merge(self):
        rows = [dict(id=i, reference="blue") for i in [3, 1]]
        cfg = dict(task="sqa3d", sample_count=2, limit=2)
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "config.json").write_text(json.dumps(cfg))
            for i, row in enumerate(reversed(rows)):
                data = json.dumps(dict(row, prediction="blue")) + "\n"
                (output / f"part-{i}.jsonl").write_text(data + '{"interrupted":')
            run(cfg, rows, None, output, 2, True)
            saved = (output / "predictions.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(s)["id"] for s in saved], [3, 1])
            self.assertTrue((output / "metrics.json").exists())
            with self.assertRaises(ValueError):
                run(dict(cfg, seed=123), rows, None, output, 2, True)
            (output / "part-2.jsonl").write_text(saved[0] + "\n")
            with self.assertRaises(ValueError):
                read_shards(output, rows)
