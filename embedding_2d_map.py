from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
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


if not folder.exists():
    print("Folder not found:", folder)
    return files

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

```
embedding = result[0]["embedding"]
return np.array(embedding, dtype=np.float32)
```

# =========================================================

# 3. Collect images and extract embeddings

# =========================================================

rows = []
embeddings = []

def add_images_to_dataset(files, category):
for file in files:
print("Embedding:", category, file.name)

```
    try:
        emb = get_embedding(file)
        embeddings.append(emb)

        rows.append({
            "filename": file.name,
            "category": category,
            "path": str(file)
        })

    except Exception as e:
        print("Failed:", file, e)
```

# Individual cropped images

makeup_files = get_image_files(processed_makeup)
ai_files = get_image_files(processed_ai)
real_files = get_image_files(processed_real)
reference_files = get_image_files(processed_reference)

add_images_to_dataset(makeup_files, "makeup")
add_images_to_dataset(ai_files, "ai_bare")
add_images_to_dataset(real_files, "real_bare")
add_images_to_dataset(reference_files, "reference")

# Average faces

average_files = [
average_dir / "average_makeup_aligned.jpg",
average_dir / "average_ai_bare_aligned.jpg",
average_dir / "average_real_bare_aligned.jpg"
]

for file in average_files:
if file.exists():
if "makeup" in file.name:
category = "average_makeup"
elif "ai_bare" in file.name:
category = "average_ai_bare"
elif "real_bare" in file.name:
category = "average_real_bare"
else:
category = "average"

```
    print("Embedding:", category, file.name)

    try:
        emb = get_embedding(file)
        embeddings.append(emb)

        rows.append({
            "filename": file.name,
            "category": category,
            "path": str(file)
        })

    except Exception as e:
        print("Failed:", file, e)
```



if len(embeddings) < 2:
raise ValueError(
"Not enough face embeddings found. "
"Please check outputs/processed and outputs/average_aligned."
)

X = np.array(embeddings)

print("Embedding array shape:", X.shape)



pca = PCA(n_components=2)
points_2d = pca.fit_transform(X)

print("Explained variance ratio:", pca.explained_variance_ratio_)



df = pd.DataFrame(rows)
df["PC1"] = points_2d[:, 0]
df["PC2"] = points_2d[:, 1]

csv_path = OUT / "embedding_2d_points.csv"
df.to_csv(csv_path, index=False)

print("Saved CSV:", csv_path)
print(df)



plt.figure(figsize=(10, 8))

categories = df["category"].unique()

for category in categories:
subset = df[df["category"] == category]


if category.startswith("average") or category == "reference":
    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        label=category,
        s=140,
        marker="X"
    )

    for _, row in subset.iterrows():
        plt.text(
            row["PC1"],
            row["PC2"],
            row["category"],
            fontsize=9
        )

else:
    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        label=category,
        s=70,
        alpha=0.8
    )


plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Face Embedding 2D Map")
plt.legend()
plt.grid(True)

plot_path = plots_dir / "embedding_2d_map.png"
plt.savefig(plot_path, dpi=200)

print("Saved plot:", plot_path)

plt.close()

print("\nDone.")
