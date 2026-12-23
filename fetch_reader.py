"""fetch_reader.py [OUT] [--reader argus-v3|reader-v3] [--url URL]: make sure that the reader checkpoint is in place: verify it if it is
there, otherwise download it.

Default reader: argus-v3 (Hugging Face user ruiconte, MIT, a weight average of four Reader v3 fine-tunes, never trained on PHerc0841 or
PHerc1447); reader-v3 (domenicor046, MIT) is kept as an option. Revisions and SHA-256 are fixed, so the file is always the one used for
the results in WRITEUP.md. Default OUT: weights/<reader>.pth. The addresses are tried in their order; --url puts another address
(or file://...) in front of them."""
import argparse, hashlib, os, urllib.request

READERS = {   # name: (addresses on the authors' pages, size, SHA-256); addresses of further copies can be added
    "argus-v3": (["https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth"], 272902857,
                 "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    "reader-v3": (["https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth"], 138379659,
                  "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="")
    ap.add_argument("--reader", default="argus-v3", choices=sorted(READERS))
    ap.add_argument("--url", default="", help="address of another copy of the same file"); a = ap.parse_args()
    URLS, SIZE, SHA256 = READERS[a.reader]
    a.out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", f"{a.reader}.pth")
    if os.path.exists(a.out):
        if sha256(a.out) != SHA256: raise SystemExit(f"{a.out} exists but is another file; remove it first")
        print(a.out, "is already there, SHA-256 correct"); return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); part = a.out + ".part"
    for url in ([a.url] if a.url else []) + URLS:
        try:
            with urllib.request.urlopen(url) as r, open(part, "wb") as f:
                while b := r.read(1 << 20): f.write(b)
        except OSError as e: print(url, "failed:", e); continue
        if os.path.getsize(part) == SIZE and sha256(part) == SHA256: os.replace(part, a.out); print(a.out, "downloaded, SHA-256 correct"); return
        os.remove(part); print(url, "gave a file with a wrong size or SHA-256; it was removed")
    raise SystemExit("no address gave the checkpoint; pass another one with --url")


if __name__ == "__main__":
    main()
