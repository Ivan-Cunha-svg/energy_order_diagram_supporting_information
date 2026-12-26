"""Step 3: checks the key against the SHA-256 published with the curves and compares it with the answers.
Criteria fixed beforehand: k within 0.5 and Emax within 3 %; errors within 2 s.e. in about 95 % of the systems.
Usage: python3 3_open_key.py > blind_output.txt"""
import hashlib, json
from train import table

t = open("blind_key.json").read(); assert hashlib.sha256(t.encode()).hexdigest() == open("blind_key.sha256").read().strip(), "key changed"
print("key matches its published SHA-256\n"); table(list(zip(json.loads(t), json.load(open("blind_answers.json")))))
