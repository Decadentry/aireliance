"""Download the Collab-CXR primary data file (Moehring et al., Sci Data 2025).

Source: Open Science Framework project z7apq, https://osf.io/z7apq/
Licence: CC BY 4.0 (OSF project licence). Please cite
Moehring A, et al. A Dataset for Understanding Radiologist-Artificial Intelligence
Collaboration. Sci Data 2025;12:739. doi:10.1038/s41597-025-05054-0.
The file is saved to data/ and is not redistributed by this repository.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://osf.io/download/g9rxd/"
SHA256 = "dc510cb01da6d1eaf00f12d73d987867a6985381b5abe0446eeda4ed3e52f0a9"
DEST = Path(__file__).resolve().parents[1] / "data" / "collabcxr_data_public.txt.gz"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"already present: {DEST}")
        return 0
    print("Collab-CXR (CC BY 4.0) from OSF z7apq ...")
    tmp = DEST.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)  # noqa: S310 (fixed https URL)
    got = sha256(tmp)
    if got != SHA256:
        print(f"checksum mismatch: {got}", file=sys.stderr)
        return 1
    tmp.replace(DEST)
    print(f"saved {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
