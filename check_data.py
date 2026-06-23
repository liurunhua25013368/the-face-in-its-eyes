from pathlib import Path

DATA = Path("data")

makeup_dir = DATA / "makeup"
ai_dir = DATA / "ai_bare"
real_dir = DATA / "real_bare"
ref_path = DATA / "reference" / "reference.jpg"

makeup_files = sorted(makeup_dir.glob("makeup_*.jpg"))
ai_files = sorted(ai_dir.glob("ai_*.jpg"))
real_files = sorted(real_dir.glob("real_*.jpg"))

print("makeup images:", len(makeup_files))
print("ai_bare images:", len(ai_files))
print("real_bare images:", len(real_files))
print("reference exists:", ref_path.exists())

print("\nPairs:")
for m, a in zip(makeup_files, ai_files):
    print(m.name, "→", a.name)
    