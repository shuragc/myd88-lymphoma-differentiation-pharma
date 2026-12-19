"""
Step 13f: Use HTTP Range requests (remotezip-style, pure stdlib + requests) to inspect the
central directory of OSF DataFiles.zip (686.9 MB) and extract ONLY GDSC2_Expr & GDSC1_Expr
(typically ~30-60 MB each) without downloading the entire 687 MB archive!
"""
from pathlib import Path
import io
import os
import struct
import zipfile
import requests

PROJ = str(Path(__file__).resolve().parent.parent)
OUT  = os.path.join(PROJ, "data", "wp7_pharma")
URL  = "https://osf.io/download/temyk/"

class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.s = requests.Session()
        r = self.s.head(url, allow_redirects=True, timeout=30)
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        print(f"Resolved URL ({self.size/1e6:.2f} MB), Accept-Ranges={r.headers.get('Accept-Ranges')}", flush=True)

    def readable(self): return True
    def seekable(self): return True
    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        return self.pos
    def tell(self): return self.pos
    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

rf = HTTPRangeFile(URL)
with zipfile.ZipFile(rf) as zf:
    print("\n=== Files inside OSF oncoPredict DataFiles.zip ===", flush=True)
    targets = []
    for info in zf.infolist():
        if not info.is_dir():
            print(f"  {info.filename:65s} | comp={info.compress_size/1e6:6.2f} MB | raw={info.file_size/1e6:6.2f} MB", flush=True)
            fn = os.path.basename(info.filename)
            if fn in ("GDSC2_Expr (RMA Normalized and Log Transformed).rds",
                      "GDSC2_Res.rds",
                      "GDSC1_Expr (RMA Normalized and Log Transformed).rds",
                      "GDSC1_Res.rds"):
                targets.append(info)

    print(f"\nExtracting {len(targets)} compact GDSC expression/response matrices via HTTP Range...", flush=True)
    for info in targets:
        bn = os.path.basename(info.filename).replace(" ", "_").replace("(", "").replace(")", "")
        dest = os.path.join(OUT, bn)
        if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
            print(f"  [SKIP] {bn} already extracted", flush=True)
            continue
        print(f"  [EXTRACT] {info.filename} -> {bn} ({info.compress_size/1e6:.2f} MB comp)...", end=" ", flush=True)
        with zf.open(info) as src, open(dest, "wb") as dst:
            dst.write(src.read())
        print(f"OK ({os.path.getsize(dest)/1e6:.2f} MB)", flush=True)

print("\nDONE OSF RANGE EXTRACTION!", flush=True)
