# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from realsr.config import PRETRAINED_DIR

RELEASE_URL = "https://github.com/Lornatang/realsr/releases/download/v1.0.0"
CHECKSUMS = {
    name: digest for digest, name in (line.split() for line in files("realsr").joinpath("SHA256SUMS").read_text(encoding="utf-8").splitlines())
}
WEIGHTS = {Path(name).stem: Path(PRETRAINED_DIR, name) for name in CHECKSUMS}


@contextmanager
def stage_output_file(path: Path) -> Iterator[Path]:
    """Replace a destination only after its temporary sibling is closed successfully.

    Args:
        path (Path): Destination path for the completed file.

    Yields:
        Path: Sibling temporary file, published atomically when the context exits successfully.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_weights(model: str) -> Path:
    """Download one released model or reuse a verified copy.

    Args:
        model (str): Built-in recipe name, for example realsr-rcan-x4.

    Returns:
        Path: Verified model file under the pretrained weights directory.

    Raises:
        ValueError: If the model name is unknown or the local or downloaded file fails checksum verification.
    """
    if model not in WEIGHTS:
        raise ValueError(f"Unknown model: {model}")
    target = WEIGHTS[model]
    if target.is_file():
        with target.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != CHECKSUMS[target.name]:
            raise ValueError(f"SHA-256 mismatch for {target}. Move the file aside before retrying.")
        return target
    url = f"{RELEASE_URL}/{target.name}"
    checksum = hashlib.sha256()
    with stage_output_file(target) as temporary:
        with urlopen(url, timeout=120) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                checksum.update(block)
                output.write(block)
        if checksum.hexdigest() != CHECKSUMS[target.name]:
            raise ValueError(f"SHA-256 mismatch for {target.name}")
    return target
