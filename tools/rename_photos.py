"""
Renames all the photos of a folder to <prefix>_01.jpg, <prefix>_02.jpg, ...

    python tools/rename_photos.py <folder> --prefix P2            # preview only
    python tools/rename_photos.py <folder> --prefix P2 --apply    # really rename

Order: by name (natural order, default) or by shooting/modification time (--sort time).
The extension is kept (lower case); videos and other files are left untouched. Renaming is
done in two steps through temporary names, so no file is ever overwritten.
"""

import argparse
import os
import re
import sys
import uuid

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic")


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def main():
    ap = argparse.ArgumentParser(description="Sequential renaming of the dataset photos.")
    ap.add_argument("folder")
    ap.add_argument("--prefix", required=True, help="e.g. the piece id: P2")
    ap.add_argument("--start", type=int, default=1, help="first number (default 1)")
    ap.add_argument("--digits", type=int, default=2, help="digits of the number (default 2)")
    ap.add_argument("--sort", choices=["name", "time"], default="name")
    ap.add_argument("--apply", action="store_true", help="really rename (default: preview)")
    a = ap.parse_args()

    files = [f for f in os.listdir(a.folder)
             if os.path.isfile(os.path.join(a.folder, f)) and not f.startswith(".")
             and os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    if not files:
        sys.exit(f"No photos in '{a.folder}'.")
    if a.sort == "time":
        files.sort(key=lambda f: os.path.getmtime(os.path.join(a.folder, f)))
    else:
        files.sort(key=natural_key)

    plan = [(f, f"{a.prefix}_{i:0{a.digits}d}{os.path.splitext(f)[1].lower()}")
            for i, f in enumerate(files, a.start)]
    others = set(os.listdir(a.folder)) - set(files)
    clash = [new for _, new in plan if new in others]
    if clash:
        sys.exit(f"These names already exist and are not part of the renaming: {', '.join(clash)}")

    for old, new in plan:
        print(f"  {old:40s} -> {new}")
    if not a.apply:
        print(f"\n{len(plan)} file(s). Preview only: add --apply to rename.")
        return
    tmp = []
    for old, new in plan:                      # step 1: temporary names (no collisions)
        t = f".tmp_{uuid.uuid4().hex}{os.path.splitext(old)[1]}"
        os.rename(os.path.join(a.folder, old), os.path.join(a.folder, t))
        tmp.append((t, new))
    for t, new in tmp:                         # step 2: final names
        os.rename(os.path.join(a.folder, t), os.path.join(a.folder, new))
    print(f"\n{len(plan)} file(s) renamed.")


if __name__ == "__main__":
    main()
