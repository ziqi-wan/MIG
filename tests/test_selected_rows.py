import unittest
import json
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TOTALS = {'q10': 13107, 'q20': 26214, 'q30': 39321}
EXPECTED_LAYER_MIN_MAX = {'q10': (409, 410), 'q20': (819, 820), 'q30': (1228, 1229)}

def _rows_by_layer(obj):
    if isinstance(obj, dict):
        for key in ('target_pos', 'selected_rows', 'rows_by_layer', 'layers'):
            if key in obj:
                obj = obj[key]
                break
    if isinstance(obj, dict):
        rows = {}
        for layer, values in obj.items():
            if isinstance(values, dict):
                values = values.get('rows', values.get('target_pos', values.get('indices', [])))
            rows[int(layer)] = list(values)
        return rows
    if isinstance(obj, list):
        if len(obj) == 32 and all(isinstance(x, list) for x in obj):
            return {i: list(v) for i, v in enumerate(obj)}
        rows = {i: [] for i in range(32)}
        for item in obj:
            if isinstance(item, dict):
                layer = item.get('layer', item.get('layer_idx'))
                row = item.get('row', item.get('row_idx', item.get('index')))
                rows[int(layer)].append(int(row))
        return rows
    raise TypeError(type(obj))


def _validate_file(path: Path):
    match = re.search(r'q(10|20|30)', path.name)
    assert match, path
    q = 'q' + match.group(1)
    obj = json.loads(path.read_text(encoding='utf-8'))
    rows = _rows_by_layer(obj)
    assert sorted(rows) == list(range(32)), path
    counts = []
    for layer in range(32):
        values = rows[layer]
        counts.append(len(values))
        assert all(isinstance(v, int) for v in values), (path, layer)
        assert all(0 <= v < 4096 for v in values), (path, layer)
        assert len(values) == len(set(values)), (path, layer)
    assert sum(counts) == EXPECTED_TOTALS[q], (path, sum(counts), EXPECTED_TOTALS[q])
    assert (min(counts), max(counts)) == EXPECTED_LAYER_MIN_MAX[q], (path, min(counts), max(counts))
    return path.name, sum(counts)


class SelectedRowTests(unittest.TestCase):
    def test_selected_row_budgets(self):
        import numpy as np
        from mig_core.selection import select_rows
        rng = np.random.default_rng(42)
        base, context = rng.random((2, 32, 4096))
        valid = np.full_like(base, 8)
        with tempfile.TemporaryDirectory() as tmp:
            for quota in (10, 20, 30):
                path = Path(tmp) / f'q{quota}.json'
                path.write_text(json.dumps(select_rows(base, context, valid, valid, quota)))
                _validate_file(path)
