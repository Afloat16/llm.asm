"""Exercise the ISA scanner with real instruction encodings, not execution."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from check_isa import scan


@unittest.skipUnless(shutil.which("as") and shutil.which("objdump"), "requires GNU binutils")
class IsaScanTests(unittest.TestCase):
    def assemble(self, instructions, bits=64):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        binary = Path(directory.name) / "fixture.o"
        source = ".intel_syntax noprefix\n.code64\n.text\n" + instructions + "\n"
        subprocess.run(["as", f"--{bits}", "-o", str(binary), "-"],
                       input=source, text=True, check=True)
        return binary

    def test_legacy_and_vex_remain_accepted_at_their_baselines(self):
        legacy = self.assemble("add eax, 0x62\nmovdqa xmm0, xmm1\nret")
        self.assertEqual(scan(legacy), [])
        self.assertEqual(scan(legacy, "sse2"), ([], 3))
        vex = self.assemble("vaddps xmm0, xmm1, xmm2\nret")
        self.assertEqual(scan(vex), [])
        bad, count = scan(vex, "sse2")
        self.assertEqual((len(bad), count), (1, 2))

    def test_evex_without_zmm_or_mask_is_rejected(self):
        instructions = [
            "{evex} vaddps xmm0, xmm1, xmm2",
            "vaddps xmm16, xmm17, xmm18",
            "vpternlogd xmm1, xmm2, xmm3, 0x96",
            "{evex} vaddps xmm0, xmm1, [eax]",
        ]
        for bits in (64, 32):  # the bare-metal ELF32 wrapper contains 64-bit code
            with self.subTest(bits=bits):
                binary = self.assemble("\n".join(instructions), bits)
                self.assertEqual(len(scan(binary)), 4)
                bad, count = scan(binary, "sse2")
                self.assertEqual((len(bad), count), (4, 4))

    def test_vex_mask_instruction_is_beyond_sse2(self):
        binary = self.assemble("kmovw k1, eax")
        self.assertEqual(len(scan(binary)), 1)
        self.assertEqual(len(scan(binary, "sse2")[0]), 1)

    def test_existing_avx2_rejection(self):
        binary = self.assemble("vpaddd ymm0, ymm1, ymm2")
        self.assertEqual(len(scan(binary)), 1)
        self.assertEqual(len(scan(binary, "sse2")[0]), 1)


if __name__ == "__main__":
    unittest.main()
