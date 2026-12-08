"""Compare bundled catalogues with a local upstream release. Requires PyYAML."""
import argparse
import json
from pathlib import Path
import subprocess

import yaml


def audit(checkout):
    raw = Path(__file__).resolve().parents[1] / "tuxemon_env_engine/data/raw"
    report = {"revision": subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()}
    for folder, filename, key in (("monster", "tuxemon_data.json", "monsters"),
                                  ("technique", "techniques.json", "techniques")):
        directory = checkout / "mods/tuxemon/db" / folder
        records = [yaml.safe_load(path.read_text(encoding="utf8")) for path in sorted(directory.glob("*.yaml"))]
        if not records:
            raise ValueError(f"No {folder} data in {directory}")
        official = {r["slug"]: r for r in records}
        bundled = {r["slug"]: r for r in json.loads((raw / filename).read_text(encoding="utf8"))[key]}
        shared = official.keys() & bundled.keys()
        entry = {"upstream": len(official), "bundled": len(bundled),
                 "only_upstream": sorted(official.keys() - bundled.keys()),
                 "only_bundled": sorted(bundled.keys() - official.keys()),
                 "changed_source_records": sorted(s for s in shared if official[s] != bundled[s]["source_data"])}
        if folder == "monster":
            entry["changed_learnsets"] = sorted(s for s in shared if official[s].get("moveset", []) != bundled[s]["moveset"])
        report[folder] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    print(json.dumps(audit(parser.parse_args().checkout), indent=2))
