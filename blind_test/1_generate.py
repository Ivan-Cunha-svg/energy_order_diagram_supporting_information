"""Step 1 of the blind test: draws the systems from the entropy of the operating system (no seed is kept), writes the readings to
blind_curves.npz and the hidden values to the key file, and prints the SHA-256 of the key. The key is published only after the answers.
Usage: python3 1_generate.py KEY.json"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib, json, sys
from multiprocessing import Pool
import numpy as np
import forward as F

def one(a):
    kind, seed = a; rng = np.random.default_rng(seed); s = F.draw(rng, kind); return s, F.instrument(F.exact(s), rng)

if __name__ == "__main__":
    if os.path.exists("blind_curves.npz"): sys.exit("blind_curves.npz exists: the blind systems are drawn once")
    kinds = ["edge"] * 48 + ["gauss"] * 12; g = np.random.default_rng(); g.shuffle(kinds)
    with Pool() as p: L = p.map(one, [(k, int.from_bytes(os.urandom(8), "big")) for k in kinds], 1)
    d = {}
    for i, (_, C) in enumerate(L):
        for j, (b, T, r) in enumerate(C): d[f"{i:02d}_{j}"] = np.array([np.full(len(T), b), T, r], "f4")
    np.savez_compressed("blind_curves.npz", **d); t = json.dumps([s for s, _ in L], indent=0) + "\n"; open(sys.argv[1], "w").write(t)
    h = hashlib.sha256(t.encode()).hexdigest(); open("blind_key.sha256", "w").write(h + "\n"); print("systems:", len(L), " SHA-256 of the key:", h)
