import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backends.scene import scene_files
from evaluation import verify_data


class VerifyDataTests(unittest.TestCase):
    def test_vsi_content_and_order(self):
        rows = [
            dict(
                id=i,
                dataset="scannet",
                scene_name="a",
                question_type="object_counting",
                question="How many?",
                ground_truth=str(i),
                options=None,
            )
            for i in (2, 10)
        ]
        expected = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
        with TemporaryDirectory() as tmp, patch.object(verify_data, "CHECKSUMS", Path(tmp)):
            (Path(tmp) / "vsibench.sha256").write_text(f"{expected}  vsibench.json\n")
            src = Path(tmp) / "test.jsonl"
            args = ["--task", "vsibench", "--vsi-file", str(src)]
            src.write_text("".join(json.dumps(dict(r, extra=True)) + "\n" for r in reversed(rows)))
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
                self.assertEqual(verify_data.main(args), 0)
                self.assertIn("ID order differs", err.getvalue())
                src.write_text(src.read_text().replace("How many?", "Where?"))
                self.assertEqual(verify_data.main(args), 1)
                self.assertIn("SHA-256 mismatch", err.getvalue())

    def test_scene_inputs_and_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "scannet"
            colors = dataset / "color" / "val" / "a"
            colors.mkdir(parents=True)
            for n in range(33):
                (colors / f"{n}.jpg").write_bytes(str(n).encode())
            shared = dataset / "intrinsic" / "val" / "intrinsic_depth_a.txt"
            shared.parent.mkdir(parents=True)
            shared.write_text("intrinsic")
            video = "scannet/a"
            files = scene_files(root, video, 32)
            self.assertEqual(files.intrinsics, [shared])
            self.assertEqual([p.stem for p in files.colors], [str(i) for i in (*range(31), 32)])
            for path in files.depths + files.poses:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"frame")
            expected = dict(
                frames=32,
                rgb_sha256=verify_data.group_sha256(root, files.colors),
                geometry_sha256=verify_data.group_sha256(root, files.geometry()),
            )
            (colors / "31.jpg").write_bytes(b"unsampled")
            verify_data.check_scene(root, video, expected)
            shared.write_text("changed")
            with self.assertRaisesRegex(ValueError, "geometry SHA-256 mismatch"):
                verify_data.check_scene(root, video, expected)
            files.colors[0].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "rgb SHA-256 mismatch"):
                verify_data.check_scene(root, video, expected)
            files.poses[0].unlink()
            with self.assertRaises(FileNotFoundError):
                verify_data.check_scene(root, video, expected)


if __name__ == "__main__":
    unittest.main()
