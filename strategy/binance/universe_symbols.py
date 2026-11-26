"""Helper (not part of the frozen evaluation): list every Binance symbol that ever enters the frozen universe in the
1h data, so 5m klines are only downloaded where they are needed.
    python universe_symbols.py "<binance_data_dir>" symbols_5m.txt"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "frozen"))
import oos_pipeline as op
P, V = op.load_binance(sys.argv[1]); M = op.binance_universe(P, V)
names = sorted(c for c in M.columns if M[c].any())
rev = {}
for sdir in (op.Path(sys.argv[1]) / "klines").iterdir():
    tk = sdir.name.removesuffix("USDT"); tk = tk[4:] if tk.startswith("1000") and len(tk) > 4 else tk
    rev.setdefault(tk, []).append(sdir.name)
syms = sorted({s for n in names for s in rev.get(n, [])})
open(sys.argv[2], "w").write("\n".join(syms) + "\n")
print(f"{len(names)} universe names -> {len(syms)} symbols written to {sys.argv[2]}")
