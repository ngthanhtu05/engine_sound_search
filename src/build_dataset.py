"""Gán nhãn, lọc và cắt âm thanh từ FSD50K và ESC-50."""
import csv, json, os, re, random, collections
import numpy as np, librosa, soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "downloads")
OUT = os.path.join(ROOT, "data")
SR, SEG, MIN_LEN, MAX_SEG = 22050, 5.0, 2.5, 3
random.seed(42)

STATE_LABELS = {"Engine_starting": "start", "Idling": "idle", "Accelerating_and_revving_and_vroom": "rev"}
ENG = set(STATE_LABELS) | {"Engine"}
OK = ENG | {"Boat_and_Water_vehicle", "Bus", "Car", "Motor_vehicle_(road)", "Motorcycle",
            "Race_car_and_auto_racing", "Truck", "Vehicle"}

EXCLUDE = {"washing", "washer", "washing-machine", "laundry", "electric", "dental", "refrigerator", "fridge",
           "freezer", "appliance", "kitchen", "bathroom", "toy", "drone", "dryer", "spin", "rinse", "spinning",
           "traffic", "pass", "passing", "pass-by", "passby", "drive-by", "door", "slam", "slamming", "doors",
           "factory", "hair", "vacuum", "fan", "airplane", "aircraft", "helicopter", "train", "rc", "drill",
           "electric-motor", "servo", "printer", "sewing", "blender", "mixer", "pump", "compressor", "elevator"}
TYPE_RULES = [  # Luật loại động cơ theo thứ tự ưu tiên
    ("xuong_may", {"Boat_and_Water_vehicle"}, {"boat", "ship", "ferry", "outboard", "motorboat", "jetski"}),
    ("may_nho", set(), {"lawn", "mower", "lawnmower", "chainsaw", "generator", "leafblower", "blower", "strimmer",
                        "brushcutter", "cutter", "splitter", "trimmer", "weedwhacker", "rototiller", "tiller", "2-stroke", "chain", "saw",
                        "weedeater", "woodchipper", "chipper", "pull", "cord"}),
    ("xe_may", {"Motorcycle"}, {"motorcycle", "motorbike", "scooter", "moped", "moto", "atv", "harley", "vespa",
                               "dirtbike", "quad", "fireblade", "buell", "yamaha-mt03", "ducati", "kawasaki", "suzuki"}),
    ("xe_tai_bus", {"Truck", "Bus"}, {"truck", "lorry", "bus", "diesel", "tractor", "busman", "trucks", "semi", "tir", "digger",
                                     "tank", "excavator", "bulldozer", "leopard", "war-tank"}),
    ("o_to_dua", {"Race_car_and_auto_racing"}, {"racing", "f1", "formula", "dragster", "rally", "race", "race-car",
                                               "rallycar", "drag-race", "formula-ford", "formula-1", "nascar", "v8",
                                               "hotrod", "hot-rod", "ratrod", "muscle"}),
    ("o_to", {"Car"}, {"car", "automobile", "auto", "cars", "sedan", "honda", "toyota", "ford", "bmw", "mercedes",
                      "benz", "renault", "citroen", "chevrolet", "chevy", "camry", "corolla", "vw", "volkswagen",
                      "buick", "dodge", "porsche", "mini", "peugeot", "fiat", "audi", "volvo", "nissan", "car-engine", "4x4", "lancer", "jeep", "o4x4idle-normalise", "o4x4accrapid-normalise"}),
]
STATE_WORDS = {
    "start": {"start", "starting", "ignition", "startup", "cold-start", "engine-start", "start-up", "starter", "crank"},
    "idle": {"idle", "idling", "neutral", "ticking-over"},
    "rev": {"rev", "revving", "revs", "vroom", "accelerating", "acceleration", "accelerate", "throttle", "roar"},
    "run": {"driving", "drive", "running", "cruise", "cruising", "ride", "riding", "interior", "dyno",
            "dynamometer", "onboard", "highway", "motorway", "cutting", "mowing", "working", "loop"},
}


def tokens(info):
    words = set(t.lower() for t in info["tags"])
    words |= set(re.findall(r"[a-z0-9\-]+", info["title"].lower()))
    return words


def engine_type(labels, words):
    for code, labs, kws in TYPE_RULES:
        if labels & labs or words & kws:
            return code
    return None


def states_of(labels, words, etype):
    st = {STATE_LABELS[l] for l in labels if l in STATE_LABELS}
    if not st:
        st = {s for s, kws in STATE_WORDS.items() if words & kws}
    if not st:  # Mặc định trạng thái vận hành
        st = {"run"}
    return st


def segments(y, state):
    """Trả về các mốc bắt đầu và kết thúc của đoạn."""
    n, L = len(y), int(SEG * SR)
    if n < MIN_LEN * SR:
        return []
    if n <= L or state == "start":
        return [(0.0, min(n, L) / SR)]
    k = min(MAX_SEG, n // L)
    return [(i * SEG, (i + 1) * SEG) for i in range(k)]


def load_norm(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=40)
    if len(y) == 0 or np.max(np.abs(y)) < 1e-4:
        return None
    return y / np.max(np.abs(y)) * 10 ** (-1 / 20)


def main():
    info = {**json.load(open(f"{DL}/FSD50K.metadata/dev_clips_info_FSD50K.json", encoding="utf-8")),
            **json.load(open(f"{DL}/FSD50K.metadata/eval_clips_info_FSD50K.json", encoding="utf-8"))}
    cands, stats = [], collections.Counter()
    for split in ["dev", "eval"]:
        for r in csv.DictReader(open(f"{DL}/FSD50K.ground_truth/{split}.csv", encoding="utf-8")):
            labels = set(r["labels"].split(","))
            if not (labels & ENG and labels <= OK):
                continue
            fid, inf = r["fname"], info[r["fname"]]
            w = tokens(inf)
            if w & EXCLUDE:
                stats["loại: không phải động cơ đốt trong / lẫn âm khác"] += 1; continue
            et = engine_type(labels, w)
            if et is None:
                stats["loại: không xác định được loại động cơ"] += 1; continue
            st = states_of(labels, w, et)
            if st == {"start", "idle"}:
                st_plan = "start+idle"  # Đoạn đầu start, đoạn sau idle
            elif len(st) == 1:
                st_plan = next(iter(st))
            elif "start" in st:
                st_plan = "start"  # Chỉ lấy đoạn đầu
            else:
                stats["loại: trạng thái không rõ/nhiều trạng thái"] += 1; continue
            cands.append(dict(source="FSD50K", source_id=fid, path=f"{DL}/fsd_raw/{fid}.wav", etype=et,
                              plan=st_plan, author=inf["uploader"], license=inf["license"],
                              title=inf["title"], tags=" ".join(inf["tags"]), labels=r["labels"]))
    for r in csv.DictReader(open(f"{DL}/esc50/esc50.csv", encoding="utf-8")):
        if r["category"] == "chainsaw":
            cands.append(dict(source="ESC-50", source_id=r["filename"][:-4], path=f"{DL}/esc50/{r['filename']}",
                              etype="may_nho", plan="run", author="ESC-50 (Freesound)",
                              license="CC BY-NC 3.0", title=f"chainsaw {r['src_file']}", tags="chainsaw",
                              labels="chainsaw"))
    print("Ứng viên:", len(cands)); [print(" ", k, v) for k, v in stats.items()]

    # Giữ riêng xuồng máy và khoảng 10% mỗi lớp
    by = collections.defaultdict(list)
    for c in cands:
        by[(c["etype"], c["plan"].split("+")[0])].append(c)
    for key, lst in by.items():
        random.shuffle(lst)
        nq = len(lst) if key[0] == "xuong_may" else max(1, round(0.10 * len(lst)))
        for i, c in enumerate(lst):
            c["split"] = "query" if i < nq else "db"

    rows = []
    for c in cands:
        if not os.path.exists(c["path"]):
            continue
        y = load_norm(c["path"])
        if y is None:
            continue
        first_state = c["plan"].split("+")[0]
        segs = segments(y, first_state)
        if c["plan"] == "start+idle" and len(y) > 2 * SEG * SR:  # Lấy thêm đoạn idle
            n_idle = min(MAX_SEG - 1, int(len(y) // (SEG * SR)) - 1)
            segs += [((i + 1) * SEG, (i + 2) * SEG) for i in range(n_idle)]
        if c["split"] == "query":
            segs = segs[:1]
        for k, (a, b) in enumerate(segs):
            state = first_state if k == 0 else c["plan"].split("+")[-1]
            sub = y[int(a * SR):int(b * SR)]
            if np.max(np.abs(sub)) < 1e-4:  # Đoạn im lặng: bỏ, tránh chia cho 0
                continue
            sub = sub / np.max(np.abs(sub)) * 10 ** (-1 / 20)
            name = f"{c['etype']}_{state}_{c['source']}-{c['source_id']}_{k:02d}.wav"
            rel = os.path.join("queries" if c["split"] == "query" else "audio", c["etype"], state, name)
            os.makedirs(os.path.dirname(os.path.join(OUT, rel)), exist_ok=True)
            sf.write(os.path.join(OUT, rel), sub, SR, subtype="PCM_16")
            rows.append(dict(file=name, path=rel, split=c["split"], engine_type=c["etype"], state=state,
                             source=c["source"], source_id=c["source_id"],
                             group_id=f"{c['source']}-{c['source_id']}", seg_index=k,
                             seg_start_s=a, seg_end_s=round(a + len(sub) / SR, 3),
                             duration_s=round(len(sub) / SR, 3), sr=SR, author=c["author"],
                             license=c["license"], title=c["title"], tags=c["tags"], fsd_labels=c["labels"]))
    with open(os.path.join(OUT, "metadata.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    db = [r for r in rows if r["split"] == "db"]; q = [r for r in rows if r["split"] == "query"]
    print("File CSDL:", len(db), "| File truy vấn:", len(q))
    ct = collections.Counter((r["engine_type"], r["state"]) for r in db)
    for k in sorted(ct): print(" ", k, ct[k])


if __name__ == "__main__":
    main()
