from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "experiments/04-retrieval-graph/_shortlist_audit_utils.py"
source = MODULE_PATH.read_text(encoding="utf-8")
module_ast = ast.parse(source, filename=str(MODULE_PATH))
selected_nodes = [
    node
    for node in module_ast.body
    if isinstance(node, ast.FunctionDef) and node.name in {"_json_ready", "write_json"}
]
compiled = compile(ast.Module(body=selected_nodes, type_ignores=[]), filename=str(MODULE_PATH), mode="exec")
namespace = {"json": json, "Path": Path, "np": np}
exec(compiled, namespace)
write_json = namespace["write_json"]


class ShortlistAuditWriteJsonTests(unittest.TestCase):
    def test_write_json_converts_numpy_values_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "summary.json"
            payload = {
                "array": np.asarray([[1, 2], [3, 4]], dtype=np.int32),
                "scalar": np.float32(1.25),
                "nested": {
                    "path": Path("artifacts/run-a"),
                    "items": [np.int64(7), np.asarray([8, 9], dtype=np.int16)],
                },
            }

            write_json(out_path, payload)
            saved = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(saved["array"], [[1, 2], [3, 4]])
        self.assertEqual(saved["scalar"], 1.25)
        self.assertEqual(saved["nested"]["path"], "artifacts/run-a")
        self.assertEqual(saved["nested"]["items"], [7, [8, 9]])


if __name__ == "__main__":
    unittest.main()
