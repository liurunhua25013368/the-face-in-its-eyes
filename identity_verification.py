from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from deepface import DeepFace

OUT = Path("outputs")

processed_makeup = OUT / "processed" / "makeup"
processed_ai = OUT / "processed" / "ai_bare"
processed_real = OUT / "processed" / "real_bare"

plots_dir = OUT / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)


def get_image_files(folder):
    allowed = [".jpg", ".jpeg", ".png"]
    files = []

    for file in folder.iterdir():
        if file.is_file() and file.suffix.lower() in allowed:
            files.append(file)

    return sorted(files)


def verify_faces(img1, img2, model_name="Facenet"):
   
    result = DeepFace.verify(
        img1_path=str(img1),
        img2_path=str(img2),
        model_name=model_name,
        enforce_detection=False
    )

    return {
        "verified": result["verified"],
        "distance": result["distance"],
        "threshold": result["threshold"],
        "model": result["model"]
    }


makeup_files = get_image_files(processed_makeup)
ai_files = get_image_files(processed_ai)
real_files = get_image_files(processed_real)

print("makeup images:", len(makeup_files))
print("ai_bare images:", len(ai_files))
print("real_bare images:", len(real_files))

rows = []

for i, (makeup, ai, real) in enumerate(zip(makeup_files, ai_files, real_files), start=1):
    print(f"\nProcessing pair {i}")

    # makeup vs ai
    result_makeup_ai = verify_faces(makeup, ai)

    # makeup vs real
    result_makeup_real = verify_faces(makeup, real)

    # ai vs real
    result_ai_real = verify_faces(ai, real)

    rows.append({
        "id": i,

        "makeup_file": makeup.name,
        "ai_file": ai.name,
        "real_file": real.name,

        "makeup_ai_verified": result_makeup_ai["verified"],
        "makeup_ai_distance": result_makeup_ai["distance"],
        "makeup_ai_threshold": result_makeup_ai["threshold"],

        "makeup_real_verified": result_makeup_real["verified"],
        "makeup_real_distance": result_makeup_real["distance"],
        "makeup_real_threshold": result_makeup_real["threshold"],

        "ai_real_verified": result_ai_real["verified"],
        "ai_real_distance": result_ai_real["distance"],
        "ai_real_threshold": result_ai_real["threshold"],
    })

df = pd.DataFrame(rows)

csv_path = OUT / "identity_verification_results.csv"
df.to_csv(csv_path, index=False)

print("\nSaved:", csv_path)
print(df)



summary = {
    "makeup vs AI bare": df["makeup_ai_verified"].sum(),
    "makeup vs real bare": df["makeup_real_verified"].sum(),
    "AI bare vs real bare": df["ai_real_verified"].sum()
}

plt.figure(figsize=(8, 5))
plt.bar(summary.keys(), summary.values())
plt.ylim(0, len(df))
plt.ylabel("Number verified as same identity")
plt.title("Machine Identity Verification Summary")
plt.grid(axis="y")

plot_path = plots_dir / "identity_verification_summary.png"
plt.savefig(plot_path, dpi=200)
print("Saved plot:", plot_path)

plt.close()