"""Backcast copy: adds --market spot. Download Binance USD-M futures (or SPOT) 1h klines (and optionally funding rates) from data.binance.vision.
Standard library only. Run on your own computer from strategy/backcast, e.g.:

    python download_binance_backcast.py --market spot --out ../../binance_spot_data --start 2017-09 --end 2021-12

The symbol list comes from the public S3 listing, which includes DELISTED contracts (avoids survivorship bias).
Files land in <out>/klines/<SYMBOL>/<SYMBOL>-1h-YYYY-MM.zip; every zip is checked against Binance's .CHECKSUM.
Re-running skips files already downloaded. Months a symbol did not trade simply return 404 and are skipped.
"""
import argparse, hashlib, re, sys, time, urllib.request, urllib.error, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://data.binance.vision/"
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix="
UA = {"User-Agent": "Mozilla/5.0"}


def get(url, tries=4):
    url = urllib.parse.quote(url, safe=":/?&=%")          # non-ASCII symbol names (e.g. Chinese meme tickers)
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed: {url}")


MARKET = "futures/um"


def list_symbols(kind):
    prefix = f"data/{MARKET}/monthly/{kind}/"
    syms, marker = [], ""
    while True:
        xml = get(LIST + prefix + (f"&marker={marker}" if marker else "")).decode()
        found = re.findall(r"<Prefix>" + re.escape(prefix) + r"([^/]+)/</Prefix>", xml)
        syms += found
        if "<IsTruncated>true</IsTruncated>" not in xml or not found:
            break
        marker = prefix + found[-1] + "/"
    return sorted(set(s for s in syms if s.endswith("USDT")))


def months(a, b):
    y, m = map(int, a.split("-")); y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield f"{y:04d}-{m:02d}"; m += 1
        if m == 13: y, m = y + 1, 1


def fetch(kind, sym, ym, out, interval):
    try:
        return _fetch(kind, sym, ym, out, interval)
    except Exception as e:                                    # one bad file must not stop the whole run
        print(f"  error {sym} {ym}: {e}", file=sys.stderr, flush=True)
        return "error"


def _fetch(kind, sym, ym, out, interval):
    if kind == "klines":
        rel = f"data/{MARKET}/monthly/klines/{sym}/{interval}/{sym}-{interval}-{ym}.zip"
        dest = out / "klines" / sym / f"{sym}-{interval}-{ym}.zip"
    else:
        rel = f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
        dest = out / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip"
    if dest.exists():
        return "skip"
    data = get(BASE + rel)
    if data is None:
        return "404"
    chk = get(BASE + rel + ".CHECKSUM")
    if chk is not None and chk.split()[0].decode() != hashlib.sha256(data).hexdigest():
        return "checksum_mismatch"
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(data)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--start", default="2022-01"); ap.add_argument("--end", required=True)
    ap.add_argument("--interval", default="1h"); ap.add_argument("--funding", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--market", choices=["um", "spot"], default="um")
    ap.add_argument("--symbols-file", default=None, help="optional: only these symbols (one per line)")
    a = ap.parse_args(); global MARKET; MARKET = "spot" if a.market == "spot" else "futures/um"
    if a.market == "spot" and a.funding: sys.exit("no funding rates for spot")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kinds = ["klines"] + (["fundingRate"] if a.funding else [])
    for kind in kinds:
        syms = list_symbols(kind)
        if a.symbols_file:
            keep = {l.strip() for l in open(a.symbols_file) if l.strip()}
            syms = [s for s in syms if s in keep]
        print(f"{kind}: {len(syms)} USDT symbols", flush=True)
        jobs = [(kind, s, ym) for s in syms for ym in months(a.start, a.end)]
        stats = {}
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(fetch, k, s, ym, out, a.interval) for k, s, ym in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result(); stats[r] = stats.get(r, 0) + 1
                if i % 500 == 0 or i == len(futs):
                    print(f"  {i}/{len(futs)} {stats}", flush=True)
        if stats.get("error"):
            print(f"WARNING: {stats['error']} files failed -> re-run the same command to retry them", file=sys.stderr)
        if stats.get("checksum_mismatch"):
            print("WARNING: checksum mismatches -> delete those files and re-run", file=sys.stderr)
    print("done ->", out)


if __name__ == "__main__":
    main()
