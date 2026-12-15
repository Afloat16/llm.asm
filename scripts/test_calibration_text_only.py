"""Custom calibration corpora can consist only of plain documents."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import make_imatrix as mi


class CalibrationTextTests(unittest.TestCase):
    def test_text_only_corpus_keeps_sorted_nonempty_paragraphs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "b.txt").write_text("third")
            (root / "a.txt").write_text("first\n\n \n\nsecond")
            with patch.object(mi, "tokenize", side_effect=lambda b, m, s: [len(s)]) as tokenize:
                self.assertEqual(mi.calib_sequences("engine", "tokenizer", td), [[5], [6], [5]])
                self.assertEqual([call.args[2] for call in tokenize.call_args_list],
                                 ["first", "second", "third"])

    def test_optional_chat_still_uses_template(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "chat.json").write_text(json.dumps([{"user": "u", "assistant": "a"}]))
            with patch.object(mi, "tokenize", side_effect=[[4], [5]]):
                seqs = mi.calib_sequences("engine", "tokenizer", td)
            self.assertEqual(seqs, [[mi.IM_START, mi.USER, mi.NL, 4, mi.IM_END, mi.NL,
                                     mi.IM_START, mi.ASSISTANT, mi.NL, mi.THINK, mi.NL2,
                                     mi.THINK_END, mi.NL2, 5, mi.IM_END, mi.NL]])

    def test_empty_corpus_does_not_publish_an_empty_imatrix(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "chat.json").write_text("[]")
            (root / "empty.txt").write_text("\n \n")
            out = root / "out.npz"
            argv = ["make_imatrix", "--bf16-dir", "model", "--tok-model", "tok",
                    "--calib-dir", td, "--out", str(out)]
            with patch("sys.argv", argv), patch.object(mi, "Bf16Ref") as ref:
                with self.assertRaises(SystemExit) as caught:
                    mi.main()
            self.assertEqual(caught.exception.code, 2)
            ref.assert_not_called()
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
