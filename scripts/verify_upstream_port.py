"""Check vendored handler bodies against the pinned upstream checkout.

This verifies computational source preservation, not the graphical game client.
Imports are excluded because they intentionally point at headless adapters.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class WithoutImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


def fingerprint(node):
    return ast.dump(WithoutImports().visit(node), annotate_fields=True, include_attributes=False)


def verify(upstream):
    folder = ROOT / "tuxemon_env_engine/engine/upstream"
    manifest = json.loads((folder / "manifest.json").read_text())
    checked = []
    for name, entry in manifest["files"].items():
        original = (upstream / entry["source"]).read_bytes()
        generated = (folder / name).read_bytes().replace(b"tuxemon_env_engine.", b"battling_simulator.")
        assert hashlib.sha256(original).hexdigest() == entry["source_sha256"], entry["source"]
        assert hashlib.sha256(generated).hexdigest() == entry["output_sha256"], name
        if not name.endswith(".py"):
            continue
        source_tree, output_tree = ast.parse(original), ast.parse(generated)
        source_nodes = {
            n.name: n for n in source_tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        }
        output_nodes = {
            n.name: n for n in output_tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        }
        if entry.get("methods"):
            source_nodes = {
                n.name: n
                for n in source_nodes["CombatSession"].body
                if isinstance(n, ast.FunctionDef)
            }
            output_nodes = {
                n.name: n
                for n in output_nodes["CombatRules"].body
                if isinstance(n, ast.FunctionDef)
            }
        for definition, node in output_nodes.items():
            assert definition in source_nodes, (name, definition)
            assert fingerprint(node) == fingerprint(source_nodes[definition]), (name, definition)
            checked.append(f"{name}:{definition}")
    return {
        "revision": manifest["revision"],
        "verified_files": len(manifest["files"]),
        "verified_definitions": len(checked),
        "definitions": checked,
        "scope": "Source/output hashes and AST equivalence of retained computational definitions, excluding redirected imports. Not a full-client differential battle test.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.upstream)
    print(
        f"Verified {result['verified_definitions']} definitions across {result['verified_files']} files"
    )
