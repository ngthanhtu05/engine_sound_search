"""Tải các mẫu động cơ FSD50K và mẫu cưa xích ESC-50."""
import os, csv, zipfile, subprocess, sys
sys.path.insert(0, os.path.dirname(__file__))
import fsd_fetch
from build_dataset import ENG, OK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "downloads"); os.makedirs(os.path.join(DL, "esc50"), exist_ok=True)


def get(url, dst):
    if not os.path.exists(dst):
        subprocess.run(["curl", "-sSL", "--retry", "3", "-o", dst, url], check=True)


for f in ["FSD50K.ground_truth.zip", "FSD50K.metadata.zip"]:
    get(fsd_fetch.BASE.format(f), os.path.join(DL, f)); zipfile.ZipFile(os.path.join(DL, f)).extractall(DL)
for split in ["dev", "eval"]:
    ids = [r["fname"] for r in csv.DictReader(open(os.path.join(DL, "FSD50K.ground_truth", f"{split}.csv"), encoding="utf-8"))
           if set(r["labels"].split(",")) & ENG and set(r["labels"].split(",")) <= OK]
    print(split, len(ids), "file")
    entries, last = fsd_fetch.central_directory(f"FSD50K.{split}_audio")
    os.makedirs(os.path.join(DL, "fsd_raw"), exist_ok=True)
    for i, fid in enumerate(ids):
        dst = os.path.join(DL, "fsd_raw", f"{fid}.wav")
        if not os.path.exists(dst):
            open(dst, "wb").write(fsd_fetch.fetch(f"FSD50K.{split}_audio", last, entries[f"{fid}.wav"]))
        if i % 100 == 0: print(f"  {i}/{len(ids)}")
raw = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
get(raw + "meta/esc50.csv", os.path.join(DL, "esc50", "esc50.csv"))
for r in csv.DictReader(open(os.path.join(DL, "esc50", "esc50.csv"), encoding="utf-8")):
    if r["category"] == "chainsaw":
        get(raw + "audio/" + r["filename"], os.path.join(DL, "esc50", r["filename"]))
print("Xong. Tiếp theo: python src/build_dataset.py && python src/extract_all.py && python src/evaluate.py && python src/db.py")
