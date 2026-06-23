from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine
from deepface import DeepFace

OUT = Path("outputs")


processed_makeup = OUT / "processed" / "makeup"
processed_ai = OUT / "processed" / "ai_bare"
processed_real = OUT / "processed" / "real_bare"
processed_reference = OUT / "processed" / "reference"

average_dir = OUT / "average_aligned"
plots_dir = OUT / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)


def get_image_files(folder):
    allowed = [".jpg", ".jpeg", ".png"]
    files = []
    for file in folder.iterdir():
        if file.is_file() and file.suffix.lower() in allowed:
            files.append(file)
    return sorted(files)


def get_embedding(image_path, model_name="Facenet"):
    
    result = DeepFace.represent(
        img_path=str(image_path),
        model_name=model_name,
        enforce_detection=False
    )
    return np.array(result[0]["embedding"])



reference_files = get_image_files(processed_reference)

if len(reference_files) == 0:
    raise FileNotFoundError("No reference image found in outputs/processed/reference")

reference_path = reference_files[0]
print("Reference image:", reference_path)

ref_embedding = get_embedding(reference_path)

makeup_files = get_image_files(processed_makeup)
ai_files = get_image_files(processed_ai)
real_files = get_image_files(processed_real)

print("Makeup images:", len(makeup_files))
print("AI bare images:", len(ai_files))
print("Real bare images:", len(real_files))

rows = []


for i, (m, a, r) in enumerate(zip(makeup_files, ai_files, real_files), start=1):
    m_emb = get_embedding(m)
    a_emb = get_embedding(a)
    r_emb = get_embedding(r)

    dist_makeup = cosine(ref_embedding, m_emb)
    dist_ai = cosine(ref_embedding, a_emb)
    dist_real = cosine(ref_embedding, r_emb)

    rows.append({
        "id": i,
        "makeup_file": m.name,
        "ai_file": a.name,
        "real_file": r.name,
        "distance_reference_makeup": dist_makeup,
        "distance_reference_ai_bare": dist_ai,
        "distance_reference_real_bare": dist_real
    })

df = pd.DataFrame(rows)

csv_path = OUT / "face_embedding_distances.csv"
df.to_csv(csv_path, index=False)

print("\nSaved CSV:", csv_path)
print(df)


plt.figure(figsize=(10, 5))

plt.plot(
    df["id"],
    df["distance_reference_makeup"],
    marker="o",
    label="reference vs makeup"
)

plt.plot(
    df["id"],
    df["distance_reference_ai_bare"],
    marker="o",
    label="reference vs AI bare"
)

plt.plot(
    df["id"],
    df["distance_reference_real_bare"],
    marker="o",
    label="reference vs real bare"
)

plt.xlabel("Image pair")
plt.ylabel("Cosine distance from reference")
plt.title("Face Embedding Distance from Reference")
plt.legend()
plt.grid(True)

plot_path = plots_dir / "face_distance_curve.png"
plt.savefig(plot_path, dpi=200)

print("Saved plot:", plot_path)

avg_makeup = average_dir / "average_makeup_aligned.jpg"
avg_ai = average_dir / "average_ai_bare_aligned.jpg"
avg_real = average_dir / "average_real_bare_aligned.jpg"

avg_rows = []

for label, path in [
    ("average_makeup", avg_makeup),
    ("average_ai_bare", avg_ai),
    ("average_real_bare", avg_real)
]:
    if path.exists():
        emb = get_embedding(path)
        dist = cosine(ref_embedding, emb)
        avg_rows.append({
            "image": label,
            "file": path.name,
            "distance_from_reference": dist
        })

df_avg = pd.DataFrame(avg_rows)

avg_csv_path = OUT / "average_face_embedding_distances.csv"
df_avg.to_csv(avg_csv_path, index=False)

print("\nAverage face embedding distances:")
print(df_avg)
print("Saved average embedding CSV:", avg_csv_path)

plt.show()