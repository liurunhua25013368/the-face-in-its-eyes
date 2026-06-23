from pathlib import Path
from PIL import Image
import numpy as np

OUT = Path("outputs")


ai_dir = OUT / "processed" / "ai_bare"
makeup_dir = OUT / "processed" / "makeup"
real_dir = OUT / "processed" / "real_bare"

average_dir = OUT / "average_aligned"
average_dir.mkdir(parents=True, exist_ok=True)


def load_image(path, size=512):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size))
    return np.array(img).astype(np.float32)


def make_average_face(files, output_path, size=512):
    images = []

    for file in files:
        img = load_image(file, size=size)
        images.append(img)

    if len(images) == 0:
        print("No images found for", output_path)
        return

    avg = np.mean(images, axis=0)
    avg = np.clip(avg, 0, 255).astype(np.uint8)

    Image.fromarray(avg).save(output_path)
    print("Saved:", output_path)


def get_image_files(folder):
    files = []
    files += list(folder.glob("*.jpg"))
    files += list(folder.glob("*.jpeg"))
    files += list(folder.glob("*.png"))
    files += list(folder.glob("*.JPG"))
    return sorted(files)


ai_files = get_image_files(ai_dir)
makeup_files = get_image_files(makeup_dir)
real_files = get_image_files(real_dir)

print("AI bare images:", len(ai_files))
print("Makeup images:", len(makeup_files))
print("Real bare images:", len(real_files))

make_average_face(ai_files, average_dir / "average_ai_bare_aligned.jpg")
make_average_face(makeup_files, average_dir / "average_makeup_aligned.jpg")
make_average_face(real_files, average_dir / "average_real_bare_aligned.jpg")