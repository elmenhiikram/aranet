import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

RELEASES = (
    (
        "cszn/FFDNet",
        "e787f46df2f374ff3591186706229cb9a0591fea",
        {f"testsets/{name}": name for name in ("Set12", "BSD68", "Kodak24", "CBSD68")},
    ),
    (
        "majedelhelou/denoising_datasets",
        "58234876fef6f1b56306705c78dfd40cdb837b86",
        {"CUrban100": "Urban100"},
    ),
)


def verified(data, sha):
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest() == sha


def fetch_one(job):
    url, dest, sha = job
    if dest.exists():
        if not verified(dest.read_bytes(), sha):
            raise FileExistsError(f"Local file differs from source: {dest}")
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            if not verified(data, sha):
                raise OSError(f"Unexpected content: {dest}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as stream:
                stream.write(data)
            return
        except OSError:
            if attempt == 2:
                raise


def fetch(root):
    jobs = []
    for repo, revision, folders in RELEASES:
        url = f"https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1"
        with urlopen(url, timeout=30) as response:
            listing = json.load(response)
        for entry in listing["tree"]:
            name = entry["path"]
            parent, _, file = name.rpartition("/")
            if parent in folders and file.lower().endswith((".png", ".bmp", ".jpg")):
                raw = f"https://raw.githubusercontent.com/{repo}/{revision}/{name}"
                jobs.append((raw, root / folders[parent] / file, entry["sha"]))
    if len(jobs) != 272:
        raise ValueError(f"Expected 272 benchmark images, found {len(jobs)}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch_one, jobs))
    print(f"Verified {len(jobs)} images in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    fetch(parser.parse_args().root)
