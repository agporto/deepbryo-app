"""Developer tool: compare CSV folders written by the original app-cli.py and
by deepbryo-cli.  Rows are paired by content (the index column is ignored).

    python tools/dev/compare_csv.py ORIGINAL_DIR RUST_DIR
"""
import csv
import sys
from pathlib import Path

a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
NUM = slice(3, 23)
ok = True
for a_file in sorted(a_dir.glob("*.csv")):
    b_file = b_dir / a_file.name
    if not b_file.exists():
        print(f"{a_file.name}: MISSING in {b_dir}")
        ok = False
        continue
    a = list(csv.reader(open(a_file)))
    b = list(csv.reader(open(b_file)))
    if a[0] != b[0]:
        print(f"{a_file.name}: header differs")
        ok = False
    ra, rb = a[1:], b[1:]
    used = [False] * len(rb)
    matched, worst, exact_fields, fields = 0, 0.0, 0, 0
    for row in ra:
        va = [float(x) for x in row[NUM]]
        best, best_d = None, None
        for j, cand in enumerate(rb):
            if used[j] or cand[1:3] != row[1:3] or cand[23] != row[23]:
                continue
            vb = [float(x) for x in cand[NUM]]
            # relative difference over the geometric columns
            d = max(abs(x - y) / max(abs(x), abs(y), 1e-12) for x, y in zip(va[:11], vb[:11]))
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is not None and best_d < 1e-3:
            used[best] = True
            matched += 1
            worst = max(worst, best_d)
            fields += len(row) - 1
            exact_fields += sum(x == y for x, y in zip(row[1:], rb[best][1:]))
    extra = used.count(False)
    status = "ok" if matched == len(ra) and extra == 0 else "DIFFERENT"
    ok &= status == "ok"
    pct = 100.0 * exact_fields / max(fields, 1)
    print(f"{a_file.name}: {len(ra)} rows original, {len(rb)} rows rust, {matched} matched, "
          f"max relative difference {worst:.1e}, {pct:.1f}% of fields identical as text  [{status}]")
for b_file in sorted(b_dir.glob("*.csv")):
    if not (a_dir / b_file.name).exists():
        print(f"{b_file.name}: only written by the Rust CLI")
        ok = False
sys.exit(0 if ok else 1)
