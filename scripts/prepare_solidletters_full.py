import argparse
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


def read_stems(path: Path):
    return [x.strip() for x in path.read_text(encoding='utf-8', errors='ignore').splitlines() if x.strip()]


def split_train_val(stems, val_ratio=0.1):
    buckets = defaultdict(list)
    for s in stems:
        c = s[0].lower() if s else '_'
        buckets[c].append(s)
    train, val = [], []
    for c in sorted(buckets):
        items = buckets[c]
        # deterministic: every kth item to val, at least one if class has enough samples
        k = max(1, int(round(1.0 / val_ratio)))
        for i, s in enumerate(items):
            (val if i % k == 0 else train).append(s)
    return train, val


def extract_split(zipf, members, stems, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in dest.glob('*.step')}
    todo = [s for s in stems if s not in existing]
    print(f'{dest}: existing={len(existing)} todo={len(todo)} total={len(stems)}', flush=True)
    tmp = dest.parent / '_zip_tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    for idx, stem in enumerate(todo, 1):
        name = f'step/{stem}.step'
        if name not in members:
            print(f'[WARN] missing {name}', flush=True)
            continue
        zipf.extract(name, tmp)
        src = tmp / name
        shutil.move(str(src), str(dest / src.name))
        if idx % 1000 == 0:
            print(f'  extracted {idx}/{len(todo)} to {dest.name}', flush=True)
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=r'D:\代码合集\C_key_dataset\SolidLetters')
    ap.add_argument('--out', default=r'C:\Users\lenovo\Desktop\RI-BRT\formal_data\solidletters')
    ap.add_argument('--val_ratio', type=float, default=0.1)
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_stems = read_stems(src / 'train.txt')
    test_stems = read_stems(src / 'test.txt')
    train_stems, val_stems = split_train_val(train_stems, args.val_ratio)
    print(f'splits: train={len(train_stems)} val={len(val_stems)} test={len(test_stems)}', flush=True)
    with zipfile.ZipFile(src / 'step.zip') as z:
        members = set(z.namelist())
        extract_split(z, members, train_stems, out / 'train')
        extract_split(z, members, val_stems, out / 'val')
        extract_split(z, members, test_stems, out / 'test')
    print('full SolidLetters STEP preparation complete', flush=True)

if __name__ == '__main__':
    main()

