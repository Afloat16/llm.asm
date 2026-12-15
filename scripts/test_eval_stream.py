"""Check streamed reductions against direct probability-space calculations."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import eval_quant as eq


class StreamTests(unittest.TestCase):
    def test_multiple_models_and_partial_tile(self):
        rng = np.random.default_rng(97)
        arrays = rng.normal(size=(6, 36, 7)).astype(np.float32)
        ids = np.arange(36) % 7
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "text"
            source.write_text("example")
            report = Path(td) / "out.json"
            models = list("abcde")
            argv = ["eval", "--bf16-dir", td, "--models", *models,
                    "--texts", str(source), "--json", str(report)]
            previous = []
            normalize = eq.log_softmax

            def track(x):
                self.assertEqual(x.shape, (35, 7))
                if len(previous) > 2:
                    self.assertIsNone(previous[-1]())
                result = normalize(x)
                previous.append(weakref.ref(result))
                return result

            def engine(binary, model, *args):
                return arrays[1 + models.index(model)]

            with patch("sys.argv", argv), patch.object(eq, "Bf16Ref") as ref, \
                    patch.object(eq, "tokenize", return_value=ids.tolist()), \
                    patch.object(eq, "asm_logits", side_effect=engine), \
                    patch.object(eq, "log_softmax", track), contextlib.redirect_stdout(io.StringIO()):
                instance = ref.return_value.__enter__.return_value
                instance.cfg = {"vocab_size": 7}
                instance.logits.return_value = arrays[0]
                eq.main()
            summary = json.loads(report.read_text())["summary"]

        probs = np.exp(arrays[:, :-1].astype(np.float64))
        probs /= probs.sum(axis=2, keepdims=True)
        for name, p in zip(["bf16-ref", *models], probs):
            got = summary[name]
            self.assertAlmostEqual(got["ppl"], np.exp(-np.log(p[np.arange(35), ids[1:]]).mean()))
            for key, base in zip(("ref", "first"), probs[:2]):
                self.assertAlmostEqual(got["kl_" + key], (base * np.log(base / p)).sum() / 35)
                self.assertAlmostEqual(got["top1_" + key], (p.argmax(1) == base.argmax(1)).mean())
