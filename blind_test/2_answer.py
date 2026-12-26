"""Step 2: the protocol reads blind_curves.npz and nothing else (beta, T and r of each curve, declared errors of the instrument).
Usage: python3 2_answer.py   (writes blind_answers.json; about 20 s on four cores)"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
from multiprocessing import Pool
import numpy as np
import protocol as P
from forward import SPEC

def one(a): return P.analyse(a[1], SPEC, rng=np.random.default_rng(a[0]))

if __name__ == "__main__":
    z = np.load("blind_curves.npz"); D = {}
    for q in sorted(z.files): v = z[q].astype(float); D.setdefault(int(q[:2]), []).append((v[0, 0], v[1], v[2]))
    with Pool() as p: A = p.map(one, sorted(D.items()), 1)
    json.dump(A, open("blind_answers.json", "w"), indent=0); print("answers:", len(A), " edge resolved:", sum(a.get("resolved", False) for a in A))
