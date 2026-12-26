#!/bin/sh
# made-up films with a known distribution, read and fitted like the data (about two minutes each on one core)
python3 zubkov2007.py control exponential 8.5 1.05 13.8 4
python3 zubkov2007.py control edge2.6 7 8 13.8 4
python3 zubkov2007.py control edge1 7 6 13.8 4
python3 zubkov2007.py control Gaussian 8.8 1.7 13.8 4
