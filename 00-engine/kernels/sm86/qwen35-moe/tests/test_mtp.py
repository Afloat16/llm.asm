"""Greedy MTP decode must produce the same token IDs as --no-mtp."""
import argparse
import subprocess

# (prompt, token count). The long cases cross positions 512 and 1024, where attention
# switches to split-K stripes on SM120 and SM86 respectively.
FILLER = "The river runs past the old mill, and the miller counts every sack of grain. "
CASES = [
    ("Name the capital of France.", 128),
    ("Explain how a CPU pipeline works, step by step.", 700),
    ("Write a short story about a lighthouse keeper.", 128),
    ("Scrivi una ricetta per la carbonara.", 128),
    ("Write a Python function that reverses a linked list.", 128),
    ("Implement a complete chess game in Python with all rules, undo and unit tests.", 1536),
    (FILLER * 25 + "Continue the story.", 250),
    (FILLER * 60 + "Continue the story.", 250),
]


def generate(cfg, prompt, count, *options):
    command = [cfg.executable, "-m", cfg.model, "--ple-gguf", cfg.ple, "--gpu", str(cfg.gpu),
               "--max-seq", "8192" if cfg.gsq else "4096", "--temp", "0",
               "--tokens", "-n", str(count), "-p", prompt, *options]
    return list(map(int, subprocess.check_output(command, timeout=120).split()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable")
    p.add_argument("model")
    p.add_argument("ple")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--gsq", action="store_true", help="SM86 GSQ_MMQ: explicit --mtp, FP16 KV")
    cfg = p.parse_args()
    failures = 0
    cases = CASES
    mtp_options = ("--mtp",) if cfg.gsq else ()
    if cfg.gsq:
        cases = CASES[:1] + [CASES[4], (FILLER * 120 + "Continue this story for 500 words.", 128)]
    for kv in (("--kv-fp16",) if cfg.gsq else ("--kv-fp16", "--kv-fp32")):
        for prompt, count in cases:
            single = generate(cfg, prompt, count, "--no-mtp", kv)
            mtp = generate(cfg, prompt, count, kv, *mtp_options)
            split = next((i for i, (a, b) in enumerate(zip(single, mtp)) if a != b),
                         min(len(single), len(mtp)) if len(single) != len(mtp) else None)
            ok = single == mtp and len(single) >= 2
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {kv} {prompt[:32]!r}: {len(single)}/{len(mtp)} IDs, "
                  f"first difference {split}", flush=True)
            if not ok:
                # A changing baseline cannot establish a verify-path regression.
                # Keep the original failure even if a retry happens to match.
                repeat_single = generate(cfg, prompt, count, "--no-mtp", kv)
                repeat_mtp = generate(cfg, prompt, count, kv, *mtp_options)
                print(f"     repeat matches: --no-mtp={single == repeat_single}, "
                      f"MTP={mtp == repeat_mtp}", flush=True)
    assert not failures, f"{failures} cases differ"


if __name__ == "__main__":
    main()
