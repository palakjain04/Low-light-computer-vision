"""Live, readable progress of the current background job. Run: python -m lowlight.watch  (Ctrl+C to quit)"""
import shutil
import time
from pathlib import Path

import pandas as pd

from . import jobs
from .config import RUNS


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    last_epoch = None
    while True:
        s = jobs.current()
        if not s:
            print("No job.")
            return
        prog = jobs.progress(s)
        name = s["cmd"][s["cmd"].index("--name") + 1] if "--name" in s["cmd"] else None
        res = RUNS / name / "results.csv" if name else Path("-")
        if res.exists():
            df = pd.read_csv(res)
            df.columns = [c.strip() for c in df.columns]
            if len(df) and df["epoch"].iloc[-1] != last_epoch:
                r = df.iloc[-1]
                last_epoch = r["epoch"]
                print(f"\n[{time.strftime('%H:%M:%S')}] epoch {int(r['epoch'])} done  "
                      f"val mAP50={r['metrics/mAP50(B)']:.4f}  best={df['metrics/mAP50(B)'].max():.4f}  "
                      f"mAP50-95={r['metrics/mAP50-95(B)']:.4f}")
        width = max(40, shutil.get_terminal_size((100, 20)).columns - 1)  # never wrap, or \r can't overwrite
        print("\r" + prog[:width].ljust(width), end="", flush=True)
        if not s["alive"]:
            print(f"\nJob ended (exit code {s['returncode']}).")
            return
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
