"""The container installs requirements-railway.txt; the tests install
requirements.txt. A package missing from the first only fails in a container.
"""

import re
from pathlib import Path

API = Path(__file__).resolve().parents[2]


def parse(text: str) -> dict[str, str]:
    found = {}
    for raw in text.splitlines():
        line = re.sub(r"\s", "", raw.split("#")[0]).lower()
        name = re.match(r"[a-z0-9_.]+[a-z0-9_.-]*", line)
        if name:  # Skips blank lines and pip options such as --extra-index-url.
            found[name.group()] = line
    return found


def test_the_image_gets_every_runtime_requirement_with_the_same_constraint():
    full = (API / "requirements.txt").read_text()
    runtime, marker, _development = full.partition("# Development\n")
    assert marker, "requirements.txt lost its Development section"
    expected = parse(runtime)
    image = parse((API / "requirements-railway.txt").read_text())
    assert len(expected) > 15
    assert image == expected
