from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

OUT = Path("outputs")

processed_makeup = OUT / "processed" / "makeup"
processed_ai = OUT / "processed" / "ai_bare"
processed_real = OUT / "processed" / "real_bare"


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

def load_gray(path, size=512):
    img = Image.open(path).convert("L")
    img = img.resize((size, size))
    return np.array(img)

makeup_files = get_image_files(processed_makeup)
ai_files = get_image_files(processed_ai)
real_files = get_image_files(processed_real)

rows = []


for i, (m, a, r) in enumerate(zip(makeup_files, ai_files, real_files), start=1):
    makeup_img = load_gray(m)
    ai_img = load_gray(a)
    real_img = load_gray(r)

    rows.append({
        "id": i,
        "makeup_file": m.name,
        "ai_file": a.name,
        "real_file": r.name,
        "ssim_makeup_ai": ssim(makeup_img, ai_img),
        "ssim_ai_real": ssim(ai_img, real_img),
        "ssim_makeup_real": ssim(makeup_img, real_img)
    })

df = pd.DataFrame(rows)

csv_path = OUT / "similarity_ssim.csv"
df.to_csv(csv_path, index=False)
print("Saved CSV:", csv_path)
print(df)


plt.figure(figsize=(10, 5))
plt.plot(df["id"], df["ssim_makeup_ai"], marker="o", label="makeup vs AI bare")
plt.plot(df["id"], df["ssim_ai_real"], marker="o", label="AI bare vs real bare")
plt.plot(df["id"], df["ssim_makeup_real"], marker="o", label="makeup vs real bare")

plt.xlabel("Image pair")
plt.ylabel("SSIM similarity")
plt.title("Image Similarity Comparison")
plt.legend()
plt.grid(True)

plot_path = plots_dir / "ssim_similarity_curve.png"
plt.savefig(plot_path, dpi=200)
print("Saved plot:", plot_path)


avg_makeup = average_dir / "average_makeup_aligned.jpg"
avg_ai = average_dir / "average_ai_bare_aligned.jpg"
avg_real = average_dir / "average_real_bare_aligned.jpg"

if avg_makeup.exists() and avg_ai.exists() and avg_real.exists():
    avg_makeup_img = load_gray(avg_makeup)
    avg_ai_img = load_gray(avg_ai)
    avg_real_img = load_gray(avg_real)

    avg_rows = [
        {
            "comparison": "average_makeup vs average_ai_bare",
            "ssim": ssim(avg_makeup_img, avg_ai_img)
        },
        {
            "comparison": "average_ai_bare vs average_real_bare",
            "ssim": ssim(avg_ai_img, avg_real_img)
        },
        {
            "comparison": "average_makeup vs average_real_bare",
            "ssim": ssim(avg_makeup_img, avg_real_img)
        }
    ]

    df_avg = pd.DataFrame(avg_rows)
    avg_csv_path = OUT / "average_face_ssim.csv"
    df_avg.to_csv(avg_csv_path, index=False)

    print("\nAverage face similarity:")
    print(df_avg)
    print("Saved average CSV:", avg_csv_path)

plt.show()