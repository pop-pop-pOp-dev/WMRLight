from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from urllib.request import urlretrieve


DOWNLOADS = {
    "Jinan/3_4/roadnet_3_4.json": "https://raw.githubusercontent.com/LiangZhang1996/Advanced_XLight/master/data/Jinan/3_4/roadnet_3_4.json",
    "Hangzhou/4_4/roadnet_4_4.json": "https://raw.githubusercontent.com/LiangZhang1996/Advanced_XLight/master/data/Hangzhou/4_4/roadnet_4_4.json",
    "NewYork/28_7/roadnet_28_7.json": "https://raw.githubusercontent.com/LiangZhang1996/Advanced_XLight/master/data/newyork_28_7/28_7/roadnet_28_7.json",
    "NewYork/28_7/anon_28_7_newyork_real_double.json": "https://raw.githubusercontent.com/LiangZhang1996/Advanced_XLight/master/data/newyork_28_7/28_7/anon_28_7_newyork_real_double.json",
}


def _download(root: Path) -> None:
    for rel_path, url in DOWNLOADS.items():
        dst = root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[skip] {dst}")
            continue
        print(f"[download] {url} -> {dst}")
        urlretrieve(url, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/root/autodl-tmp/mbrl/plight/data"),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    _download(args.root)
    cmd = [
        "python",
        "-m",
        "src.scripts.generate_flow",
        "--root",
        str(args.root),
        "--seed",
        str(args.seed),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
