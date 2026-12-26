"""Check the exact classroom submission contract, using only the standard library."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'sample_submission.csv').open(newline='',encoding='utf-8-sig') as f:
    template=list(csv.DictReader(f))
with (root/'submission.csv').open(newline='',encoding='utf-8-sig') as f:
    reader=csv.DictReader(f)
    assert reader.fieldnames==['image_id','label'], 'Unexpected columns'
    rows=list(reader)
assert len(rows)==len(template)==378, 'Wrong number of rows'
assert [r['image_id'] for r in rows]==[r['image_id'] for r in template], 'ID or order mismatch'
assert len({r['image_id'] for r in rows})==378, 'Duplicate IDs'
assert all(r['label'] in set(map(str,range(10))) for r in rows), 'Non-integer or out-of-range labels'
assert all((root/'test'/(r['image_id']+'.png')).is_file() for r in rows), 'Missing test image'
print('PASS: 378 rows, exact IDs and order, two columns, integer labels 0-9.')

