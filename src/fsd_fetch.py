"""Tải WAV FSD50K từ ZIP nhiều phần bằng HTTP Range."""
import struct, zlib, subprocess, os, json, sys

BASE = "https://zenodo.org/api/records/4060432/files/{}/content"
PART = 3221225472

def rng(fname, start, end):  # Tính cả byte cuối
    for attempt in range(5):
        r = subprocess.run(["curl", "-sL", "--max-time", "120", "-r", f"{start}-{end}", BASE.format(fname)],
                           capture_output=True)
        if r.returncode == 0 and len(r.stdout) == end - start + 1:
            return r.stdout
    raise RuntimeError(f"range failed {fname} {start}-{end}")

def size_of(fname):
    out = subprocess.run(["curl", "-sIL", "--max-time", "60", BASE.format(fname)], capture_output=True, text=True).stdout
    return int([l for l in out.lower().splitlines() if l.startswith("content-length")][-1].split(":")[1])

def central_directory(prefix):
    last = f"{prefix}.zip"; total = size_of(last)
    tail = rng(last, total - 200000, total - 1)
    j = tail.rfind(b"PK\x06\x06")
    (_, _, _, _, disk, cd_disk, n_this, n, cd_size, cd_off) = struct.unpack("<4sQHHIIQQQQ", tail[j:j + 56])
    cd = rng(last, cd_off, cd_off + cd_size - 1)
    entries, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, _, method, _, _, crc, csize, usize, nlen, elen, clen, dstart, _, _, off) = \
            struct.unpack("<4sHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode()
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q < len(extra):  # Trường mở rộng ZIP64
            hid, hs = struct.unpack("<HH", extra[q:q + 4]); data = extra[q + 4:q + 4 + hs]; k = 0
            if hid == 1:
                if usize == 0xFFFFFFFF: usize = struct.unpack("<Q", data[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF: csize = struct.unpack("<Q", data[k:k + 8])[0]; k += 8
                if off == 0xFFFFFFFF: off = struct.unpack("<Q", data[k:k + 8])[0]; k += 8
                if dstart == 0xFFFF: dstart = struct.unpack("<I", data[k:k + 4])[0]
            q += 4 + hs
        entries[os.path.basename(name)] = dict(method=method, csize=csize, disk=dstart, off=off, crc=crc)
        p += 46 + nlen + elen + clen
    return entries, disk  # disk là chỉ số phần ZIP cuối

def part_name(prefix, disk, last):
    return f"{prefix}.zip" if disk == last else f"{prefix}.z{disk + 1:02d}"

def read_span(prefix, last, disk, off, n):
    out = b""
    while n > 0:
        take = min(n, PART - off) if disk != last else n
        out += rng(part_name(prefix, disk, last), off, off + take - 1)
        n -= take; disk += 1; off = 0
    return out

def fetch(prefix, last, e):
    hdr = read_span(prefix, last, e["disk"], e["off"], 30)
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = e["off"] + 30 + nlen + elen; disk = e["disk"]
    while disk != last and start >= PART: start -= PART; disk += 1
    data = read_span(prefix, last, disk, start, e["csize"])
    if e["method"] == 8: data = zlib.decompress(data, -15)
    assert zlib.crc32(data) & 0xFFFFFFFF == e["crc"], "CRC mismatch"
    return data

if __name__ == "__main__":
    prefix, listfile, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    entries, last = central_directory(prefix)
    want = [l.strip() for l in open(listfile, encoding="utf-8") if l.strip()]
    from concurrent.futures import ThreadPoolExecutor
    def job(fid):
        dst = os.path.join(outdir, f"{fid}.wav")
        if os.path.exists(dst): return
        open(dst, "wb").write(fetch(prefix, last, entries[f"{fid}.wav"]))
    with ThreadPoolExecutor(8) as ex: list(ex.map(job, want))
    print("done", len(want))
