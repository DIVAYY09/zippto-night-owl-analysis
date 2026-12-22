"""Download and unzip the Zippto Night Owl dataset into data/."""

from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

DATA_URL = (
    "https://d2ufls9ug2ki79.cloudfront.net/uploaded/"
    "1797833337810-zippto_night_owl_v1.1.zip"
)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def download_and_extract(url: str = DATA_URL, dest_dir: Path = DATA_DIR) -> list[str]:
    """Download the dataset zip and extract its files directly into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "zippto_night_owl.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)

        extracted: list[str] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                # Skip directories and macOS metadata folders.
                if member.is_dir() or "__MACOSX" in member.filename:
                    continue
                filename = Path(member.filename).name
                if not filename:
                    continue
                target_path = dest_dir / filename
                with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(filename)

    print(f"Extracted {len(extracted)} files into {dest_dir}: {', '.join(sorted(extracted))}")
    return sorted(extracted)


if __name__ == "__main__":
    download_and_extract()
