import argparse
import re
import tarfile
from pathlib import Path


def unpack(archive: Path, root: Path):
    folders = {"train": "bsd/train", "val": "bsd/val", "test": "eval/bsds500"}
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            match = re.fullmatch(
                r"BSR/BSDS500/data/images/(train|val|test)/([0-9]+[.]jpg)", member.name
            )
            if match and member.isfile():
                target = root / folders[match[1]] / match[2]
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as src, target.open("xb") as dst:
                    dst.write(src.read())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.root)
