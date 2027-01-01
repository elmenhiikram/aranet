import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/cszn/DPIR/15bca3fcc1f3cc51a1f99ccf027691e278c19354"
FILES = {
    "kernels/kernels_12.mat": "20a43a8b8b1a7922dcfe0e106e40f8d68be3fabd4e647c063e6f005937a4d8a9",
    "kernels/Levin09.mat": "377ce2fa5c95784cf454eb1c6e286038dc2ace76fb94a15ba6383a8f7b48aa1d",
    "testsets/set5/bird_GT.bmp": "498f50e8907f2421969d893aff61ee1a7c4aae23cb76452728a90e97c2889fb3",
    "testsets/set5/woman_GT.bmp": "2ab3c594c057d80c2f339c9be0bf6fb81487ce650562b60c2ad8cd816d509f56",
    "testsets/set3c/butterfly.png": "cd7245ebb9409e65d97fafb88406c4663b6dec8b890a68b9129ae21f4759e46d",
    "testsets/set5/butterfly_GT.bmp": "43534bd9f59f06ac7b0d6c8b991137baa4c764b8241a5bd1136b9dd810f4dba2",
    "testsets/set3c/leaves.png": "f36fb3442bf3f6bb7a566e9f71bde701aa24ed47922f11730c0d6546d868f267",
    "testsets/set3c/starfish.png": "da66f562a30b5be01cb0ce7cb74f7f844acee8dcdc700619e31343c656c4b281",
}


def fetch(root):
    def download(name):
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{name}", timeout=60) as stream:
                data = stream.read()
        checksum = sha256(data).hexdigest()
        if checksum != FILES[name]:
            raise ValueError(f"Unexpected file digest for {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as dest:
                dest.write(data)
        print(name, checksum)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, FILES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    fetch(parser.parse_args().root)
