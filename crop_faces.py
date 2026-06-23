from pathlib import Path
from PIL import Image
import cv2
import numpy as np


DATA = Path("data")
OUT = Path("outputs")


folders = {
    "makeup": DATA / "makeup",
    "ai_bare": DATA / "ai_bare",
    "real_bare": DATA / "real_bare",
    "reference": DATA / "reference"
}


processed_dir = OUT / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)


face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(face_cascade_path)


def center_crop_square(img):
   
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def crop_face(image_path, output_path, size=512, margin=0.6):
    
    img_pil = Image.open(image_path).convert("RGB")
    img_np = np.array(img_pil)


    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

  
    if len(faces) == 0:
        print("No face found, using center crop:", image_path)
        cropped = center_crop_square(img_pil)
        cropped = cropped.resize((size, size))
        cropped.save(output_path)
        return

  
    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
    x, y, w, h = faces[0]

    cx = x + w // 2
    cy = y + h // 2
    side = int(max(w, h) * (1 + margin))

    left = max(cx - side // 2, 0)
    top = max(cy - side // 2, 0)
    right = min(cx + side // 2, img_pil.size[0])
    bottom = min(cy + side // 2, img_pil.size[1])

    cropped = img_pil.crop((left, top, right, bottom))
    cropped = cropped.resize((size, size))
    cropped.save(output_path)

    print("Saved:", output_path)

def get_image_files(folder):
    allowed = [".jpg", ".jpeg", ".png"]
    files = []

    for file in folder.iterdir():
        if file.is_file() and file.suffix.lower() in allowed:
            files.append(file)

    
    files = sorted(list(set(files)))
    return files


for name, folder in folders.items():
    out_folder = processed_dir / name
    out_folder.mkdir(parents=True, exist_ok=True)

    files = get_image_files(folder)

    print(f"\nProcessing {name}: {len(files)} images")

    for file in files:
        output_path = out_folder / file.name
        crop_face(file, output_path)

print("\nDone cropping faces.")