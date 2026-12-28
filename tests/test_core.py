import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiment1.detect import audit
from experiment2.agent import chunks, parse_topics, safe_move
from experiment2.models import normalize
from experiment2.store import VectorStore


class CoreTests(unittest.TestCase):
    def test_audit_and_tie(self):
        rows, summary = audit([("n00000001_1.JPEG", "cat"), ("n00000001_2.JPEG", "cat"),
                               ("n00000001_3.JPEG", "dog"), ("n00000002_1.JPEG", "dog")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["inferred_label"], "cat")
        self.assertEqual(summary["prefix_groups"], 2)
        with self.assertRaises(ValueError):
            audit([("n00000001_1.JPEG", "cat"), ("n00000001_2.JPEG", "dog")])

    def test_chunks(self):
        result = chunks("a" * 1500)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result[0]), 650)
        self.assertTrue(all(result))
        self.assertEqual(chunks("   "), [])

    def test_topics(self):
        self.assertEqual(parse_topics("CV, NLP"), ["CV", "NLP"])
        for value in ("", "CV,cv", "../x", "CON", "a/b", "a\\b"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_topics(value)

    def test_safe_move_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "same.pdf"
            path.write_bytes(b"a")
            first = safe_move(path, root, "CV")
            path.write_bytes(b"b")
            second = safe_move(path, root, "CV")
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), b"a")
            self.assertEqual(second.read_bytes(), b"b")

    def test_store_separation_duplicates_and_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "x.pdf"
            path.write_bytes(b"test")
            s = VectorStore(root / "index.sqlite3")
            try:
                s.replace("paper", "one", path, [(1, "a"), (2, "b")],
                          normalize([[1, 0], [0, 1]]))
                self.assertTrue(s.unchanged("paper", "one", path))
                self.assertFalse(s.unchanged("paper", "other", path))
                result = s.search("paper", "one", np.array([0, 1]), 5)
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["page"], 2)
                self.assertEqual(s.search("paper", "other", np.array([0, 1]), 5), [])
                path.unlink()
                self.assertEqual(s.search("paper", "one", np.array([0, 1]), 5), [])
            finally:
                s.close()


if __name__ == "__main__":
    unittest.main()
