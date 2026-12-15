"""Dense exports must retain extra special tokens in tokenizer_config.json."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import export_weights as ew
import make_synth_hf as fixture
from verify_ref import AsmBinModel


class DenseAddedTokenTests(unittest.TestCase):
    def test_extra_specials_survive_dense_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model, output = root / "checkpoint", root / "model.asmbin"
            with patch("sys.argv", ["make_synth_hf", "--out", str(model), "--shape", "tiny"]), \
                 contextlib.redirect_stderr(io.StringIO()):
                fixture.main()
            extra = "<|extra_audio|>"
            (model / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {
                "151700": {"content": extra}, "151644": {"content": "must not override"}
            }}))
            with contextlib.redirect_stdout(io.StringIO()):
                ew.export_model(str(model), str(output))
            ref = AsmBinModel(str(output))
            try:
                self.assertEqual(ref.decode([151700]), extra)
                self.assertEqual(ref.decode([151644]), "<|im_start|>")
            finally:
                ref.close()


if __name__ == "__main__":
    unittest.main()
