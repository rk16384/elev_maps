"""Read and write location_configs.json, keeping its hand-written layout."""
from __future__ import annotations

import json
import os
import re

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "location_configs.json")


def dumps_config(obj) -> str:
    """json.dumps with indent=4, but short numeric arrays ([lat, lon], RGB) on one line."""
    body = json.dumps(obj, indent=4)
    return re.sub(r'\[\s+(-?[\d.]+(?:,\s+-?[\d.]+)*)\s+\]',
                  lambda m: '[' + re.sub(r',\s+', ', ', m.group(1)) + ']', body)


def load_configs() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def save_configs(configs: dict) -> None:
    text = dumps_config(configs) + "\n"
    json.loads(text)  # refuse to write a file that no longer parses
    with open(CONFIG_PATH, "w") as f:
        f.write(text)
