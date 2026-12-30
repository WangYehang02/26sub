"""Offline tests for staging and preserving hash-pinned inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
from unittest.mock import patch
from io import BytesIO

from data import FILES
from input_check import stage


def main():
    payload = b"local test only"
    example = "example.test"
    entry = {
        "url": "https://example.invalid/object",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "length": len(payload),
    }
    with patch.dict(FILES, {example: entry}), TemporaryDirectory() as empty:
        root = Path(empty)
        with patch("urllib.request.urlopen") as stream:
            try:
                stage(root, example)
                raise AssertionError("Failure expected for an absent file")
            except FileNotFoundError:
                pass
            stream.assert_not_called()
            stream.return_value = BytesIO(payload[:-1] + b"!")
            try:
                stage(root, example, 1, True)
                raise AssertionError("Invalid request body accepted")
            except ValueError:
                pass
            assert not list(root.iterdir()) and stream.call_count == 1
            stream.side_effect = [OSError("unavailable"), BytesIO(payload)]
            with patch("input_check.time.sleep"):
                stage(root, example, 1, True)
            assert (root / example).read_bytes() == payload and stream.call_count == 3
            stage(root, example, 1, True)
            (root / example).write_bytes(b"do not replace")
            try:
                stage(root, example, 1, True)
                raise AssertionError("Previously invalid file overwritten")
            except ValueError:
                pass
            assert (root / example).read_bytes() == b"do not replace" and stream.call_count == 3
    print("Offline input staging tests passed.")


if __name__ == "__main__":
    main()
