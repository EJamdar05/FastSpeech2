# compare_pop_sentence.py
import os
import re
import shutil
import subprocess
import sys
import glob
import yaml
from pathlib import Path

# ==== USER SETTINGS ====
TEXT = "Pat took a big bite of cake."
PREPROCESS = "config/LJSpeech/preprocess.yaml"
MODEL = "config/LJSpeech/model.yaml"
TRAIN = "config/LJSpeech/train.yaml"
RESTORE_STEP = "900000"
POP_PROFILE = "config/pop_noise.json"   # leave as-is if you used my baseline
# =======================

# Helper: match the repo's "safe" basename (same rules as utils/tools.py)
def safe_name(name: str, limit: int = 100) -> str:
    name = re.sub(r'[<>:"/\\|?*]+', "_", str(name)).strip()
    return (name[:limit] or "sample")

def run_cmd(args):
    print(">>", " ".join(map(str, args)))
    subprocess.run(list(map(str, args)), check=True)

def read_result_path(train_yaml: str) -> Path:
    with open(train_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Most FastSpeech2 templates keep it here:
    result_path = cfg["path"]["result_path"]
    p = Path(result_path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def move_outputs(result_dir: Path, basename: str, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    # typical outputs: .png (mel plot) and .wav (audio). Grab anything that starts with basename
    for ext in ["png", "wav"]:
        for src in glob.glob(str(result_dir / f"{basename}*.{ext}")):
            tgt = dest_dir / Path(src).name
            print(f"Moving {src} -> {tgt}")
            shutil.move(src, tgt)

def make_comparison_figure(no_pop_png: Path, with_pop_png: Path, out_path: Path):
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    img1 = mpimg.imread(no_pop_png)
    img2 = mpimg.imread(with_pop_png)

    plt.figure(figsize=(12, 4.5))
    ax1 = plt.subplot(1, 2, 1)
    ax1.imshow(img1)
    ax1.set_title("No Pop")
    ax1.axis("off")

    ax2 = plt.subplot(1, 2, 2)
    ax2.imshow(img2)
    ax2.set_title("With Pop")
    ax2.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved comparison figure -> {out_path}")

def main():
    result_dir = read_result_path(TRAIN)
    basename = safe_name(TEXT, limit=100)

    compare_root = Path("comparison")
    no_pop_dir = compare_root / "no_pop"
    with_pop_dir = compare_root / "with_pop"

    # 1) Run baseline (no pop)
    cmd_base = [
        sys.executable, "synthesize.py",
        "--text", TEXT,
        "--restore_step", RESTORE_STEP,
        "--mode", "single",
        "-p", PREPROCESS, "-m", MODEL, "-t", TRAIN
    ]
    run_cmd(cmd_base)
    move_outputs(result_dir, basename, no_pop_dir)

    # 2) Run with pop enabled
    cmd_pop = cmd_base + ["--enable_pop", "--pop_profile_path", POP_PROFILE]
    run_cmd(cmd_pop)
    move_outputs(result_dir, basename, with_pop_dir)

    # 3) Build a side-by-side figure
    # Pick the first PNG in each folder that matches the basename
    np_pngs = sorted(no_pop_dir.glob(f"{basename}*.png"))
    wp_pngs = sorted(with_pop_dir.glob(f"{basename}*.png"))
    if not np_pngs or not wp_pngs:
        print("Could not find PNG outputs to compare. Check the result path and filenames.")
        return
    out_png = compare_root / f"{safe_name(TEXT)}__compare.png"
    make_comparison_figure(np_pngs[0], wp_pngs[0], out_png)

if __name__ == "__main__":
    main()
