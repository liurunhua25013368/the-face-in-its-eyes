from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from deepface import DeepFace

import torch
from torch import nn
from torchvision import transforms

OUT = Path("outputs")
PROCESSED = OUT / "processed"
LATENT_CSV = OUT / "autoencoder" / "autoencoder_latent_2d_points_detail.csv"
AE_MODEL_PATH = OUT / "autoencoder" / "simple_autoencoder_detail.pth"
MAKEUP_DIR = PROCESSED / "makeup"
AI_DIR = PROCESSED / "ai_bare"
REAL_DIR = PROCESSED / "real_bare"
REFERENCE_DIR = PROCESSED / "reference"
INTERACTIVE_OUT = OUT / "interactive_latent"
INTERACTIVE_OUT.mkdir(parents=True, exist_ok=True)

WINDOW_NAME = "Interactive Autoencoder Latent Space"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on device:", DEVICE)
VERIFY_MODEL = "Facenet"
CUSTOM_THRESHOLD = 0.19

CANVAS_W = 1500
CANVAS_H = 900
MAP_X = 50
MAP_Y = 120
MAP_W = 820
MAP_H = 630
SIDE_X = 910
SIDE_Y = 90
PREVIEW_SIZE = 180
RESULT_SIZE = 180
BUTTON_X = 910
BUTTON_Y = 435
BUTTON_W = 330
BUTTON_H = 52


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


def resolve_image_path(group, filename):
    group_dirs = {
        "makeup": MAKEUP_DIR,
        "ai_bare": AI_DIR,
        "real_bare": REAL_DIR,
    }
    if group not in group_dirs:
        return None
    path = group_dirs[group] / filename
    if path.exists():
        return path
    for candidate in group_dirs[group].iterdir():
        if candidate.name == filename:
            return candidate
    return None


def load_bgr(path, size=None):
    img = cv2.imread(str(path))
    if img is None:
        pil = Image.open(path).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    if size is not None:
        img = cv2.resize(img, size)
    return img


def paste_image(canvas, img, x, y):
    h, w = img.shape[:2]
    x2 = min(x + w, canvas.shape[1])
    y2 = min(y + h, canvas.shape[0])
    if x >= canvas.shape[1] or y >= canvas.shape[0]:
        return
    canvas[y:y2, x:x2] = img[:y2 - y, :x2 - x]


def put_text(canvas, text, x, y, scale=0.5, color=(30, 30, 30), thickness=1):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_button(canvas, text, x, y, w, h, active=True):
    if active:
        fill = (230, 230, 230)
        border = (30, 30, 30)
        text_color = (20, 20, 20)
    else:
        fill = (215, 215, 215)
        border = (160, 160, 160)
        text_color = (120, 120, 120)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), border, 2)
    put_text(canvas, text, x + 20, y + 34, scale=0.7, color=text_color, thickness=2)


def point_in_rect(x, y, rx, ry, rw, rh):
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def cosine_distance(vec1, vec2):
    vec1 = np.array(vec1, dtype=np.float32)
    vec2 = np.array(vec2, dtype=np.float32)
    denom = np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8
    similarity = np.dot(vec1, vec2) / denom
    return 1 - similarity


def average_two_images(path1, path2, size=(RESULT_SIZE, RESULT_SIZE)):
    img1 = load_bgr(path1, size)
    img2 = load_bgr(path2, size)
    avg = (img1.astype(np.float32) + img2.astype(np.float32)) / 2
    return np.clip(avg, 0, 255).astype(np.uint8)


def save_temp_image(img, filename="temp_average_from_latent_selection.jpg"):
    temp_path = INTERACTIVE_OUT / filename
    cv2.imwrite(str(temp_path), img)
    return temp_path


def save_snapshot(canvas):
    filename = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    path = INTERACTIVE_OUT / filename
    cv2.imwrite(str(path), canvas)
    print("Saved snapshot:", path)


def verify_pair(path1, path2):
    result = DeepFace.verify(
        img1_path=str(path1),
        img2_path=str(path2),
        model_name=VERIFY_MODEL,
        enforce_detection=False,
    )
    distance = result["distance"]
    verified = distance < CUSTOM_THRESHOLD
    return {
        "verified": verified,
        "distance": distance,
        "threshold": CUSTOM_THRESHOLD,
        "original_verified": result["verified"],
        "original_threshold": result["threshold"],
        "model": result["model"],
    }


def get_embedding(path):
    result = DeepFace.represent(
        img_path=str(path),
        model_name=VERIFY_MODEL,
        enforce_detection=False,
    )
    return np.array(result[0]["embedding"], dtype=np.float32)


class SimpleAutoEncoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, latent_dim),
        )
        self.decoder_input = nn.Linear(latent_dim, 128 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder_input(z)
        x_hat = self.decoder(x_hat)
        return x_hat

    def encode(self, x):
        return self.encoder(x)


AE_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


def load_autoencoder():
    if not AE_MODEL_PATH.exists():
        print("Autoencoder model not found:", AE_MODEL_PATH)
        print("Verified branch will use original images instead of autoencoder reconstructions.")
        return None
    model = SimpleAutoEncoder(latent_dim=128).to(DEVICE)
    state = torch.load(str(AE_MODEL_PATH), map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print("Loaded autoencoder:", AE_MODEL_PATH)
    return model


def reconstruct_with_autoencoder(bgr_img, model):
    if model is None:
        return cv2.resize(bgr_img, (RESULT_SIZE, RESULT_SIZE))
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    x = AE_TRANSFORM(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        y = model(x)
    y_np = y.squeeze(0).cpu().permute(1, 2, 0).numpy()
    y_np = np.clip(y_np * 255, 0, 255).astype(np.uint8)
    y_bgr = cv2.cvtColor(y_np, cv2.COLOR_RGB2BGR)
    return cv2.resize(y_bgr, (RESULT_SIZE, RESULT_SIZE))


def load_latent_points():
    if not LATENT_CSV.exists():
        raise FileNotFoundError(f"Latent CSV not found: {LATENT_CSV}")
    df = pd.read_csv(LATENT_CSV)
    required = ["group", "file", "pc1", "pc2"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"CSV missing column: {col}")
    items = []
    for _, row in df.iterrows():
        group = str(row["group"])
        filename = str(row["file"])
        path = resolve_image_path(group, filename)
        if path is None or not path.exists():
            print("Image not found for row:", group, filename)
            continue
        items.append({
            "group": group,
            "file": filename,
            "pc1": float(row["pc1"]),
            "pc2": float(row["pc2"]),
            "path": path,
        })
    if len(items) < 2:
        raise ValueError("Not enough valid latent points.")
    return items


def load_reference():
    refs = get_image_files(REFERENCE_DIR)
    if len(refs) == 0:
        raise FileNotFoundError("No reference image found in outputs/processed/reference")
    return refs[0]


def compute_map_coordinates(items):
    pc1_values = [item["pc1"] for item in items]
    pc2_values = [item["pc2"] for item in items]
    min_x = min(pc1_values)
    max_x = max(pc1_values)
    min_y = min(pc2_values)
    max_y = max(pc2_values)
    if abs(max_x - min_x) < 1e-8:
        max_x += 1
        min_x -= 1
    if abs(max_y - min_y) < 1e-8:
        max_y += 1
        min_y -= 1
    padding = 40
    for item in items:
        norm_x = (item["pc1"] - min_x) / (max_x - min_x)
        norm_y = (item["pc2"] - min_y) / (max_y - min_y)
        screen_x = int(MAP_X + padding + norm_x * (MAP_W - padding * 2))
        screen_y = int(MAP_Y + padding + (1 - norm_y) * (MAP_H - padding * 2))
        item["sx"] = screen_x
        item["sy"] = screen_y
    return items


def find_nearest_point(items, x, y, max_dist=18):
    nearest = None
    nearest_dist = 999999
    for item in items:
        dx = item["sx"] - x
        dy = item["sy"] - y
        d = (dx * dx + dy * dy) ** 0.5
        if d < nearest_dist:
            nearest_dist = d
            nearest = item
    if nearest is not None and nearest_dist <= max_dist:
        return nearest
    return None


def get_group_color(group):
    if group == "makeup":
        return (220, 90, 90)
    if group == "ai_bare":
        return (80, 150, 230)
    if group == "real_bare":
        return (80, 170, 100)
    return (120, 120, 120)


def draw_latent_map(canvas, items, selected_items):
    cv2.rectangle(canvas, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), (255, 255, 255), -1)
    cv2.rectangle(canvas, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), (120, 120, 120), 1)
    put_text(canvas, "Autoencoder Latent Space Map", MAP_X, MAP_Y - 25, scale=0.72, color=(20, 20, 20), thickness=2)
    put_text(canvas, "Click two points to select two face images", MAP_X, MAP_Y + MAP_H + 32, scale=0.48)
    for i in range(1, 5):
        gx = MAP_X + int(i * MAP_W / 5)
        gy = MAP_Y + int(i * MAP_H / 5)
        cv2.line(canvas, (gx, MAP_Y), (gx, MAP_Y + MAP_H), (230, 230, 230), 1)
        cv2.line(canvas, (MAP_X, gy), (MAP_X + MAP_W, gy), (230, 230, 230), 1)
    for item in items:
        color = get_group_color(item["group"])
        radius = 6
        if item in selected_items:
            radius = 11
            cv2.circle(canvas, (item["sx"], item["sy"]), radius + 5, (20, 20, 20), 2)
        cv2.circle(canvas, (item["sx"], item["sy"]), radius, color, -1)
    legend_x = MAP_X + 20
    legend_y = MAP_Y + 25
    for idx, group in enumerate(["makeup", "ai_bare", "real_bare"]):
        color = get_group_color(group)
        y = legend_y + idx * 26
        cv2.circle(canvas, (legend_x, y), 7, color, -1)
        put_text(canvas, group, legend_x + 18, y + 5, scale=0.42)


def draw_selected_panel(canvas, selected_items, result, reference_path, center_img=None):
    put_text(canvas, "Selected Images", SIDE_X, SIDE_Y, scale=0.78, color=(20, 20, 20), thickness=2)
    if len(selected_items) >= 1:
        item = selected_items[0]
        img = load_bgr(item["path"], (PREVIEW_SIZE, PREVIEW_SIZE))
        paste_image(canvas, img, SIDE_X, SIDE_Y + 40)
        put_text(canvas, "A", SIDE_X, SIDE_Y + 32, scale=0.65, thickness=2)
        put_text(canvas, f"{item['group']} / {item['file']}", SIDE_X, SIDE_Y + 240, scale=0.38)
        put_text(canvas, f"pc1: {item['pc1']:.2f}  pc2: {item['pc2']:.2f}", SIDE_X, SIDE_Y + 265, scale=0.36)
    else:
        put_text(canvas, "Click first point", SIDE_X, SIDE_Y + 120, scale=0.58, color=(100, 100, 100))
    second_x = SIDE_X + 230
    if len(selected_items) >= 2:
        item = selected_items[1]
        img = load_bgr(item["path"], (PREVIEW_SIZE, PREVIEW_SIZE))
        paste_image(canvas, img, second_x, SIDE_Y + 40)
        put_text(canvas, "B", second_x, SIDE_Y + 32, scale=0.65, thickness=2)
        put_text(canvas, f"{item['group']} / {item['file']}", second_x, SIDE_Y + 240, scale=0.38)
        put_text(canvas, f"pc1: {item['pc1']:.2f}  pc2: {item['pc2']:.2f}", second_x, SIDE_Y + 265, scale=0.36)
    else:
        put_text(canvas, "Click second point", second_x, SIDE_Y + 120, scale=0.58, color=(100, 100, 100))
    draw_button(canvas, "START VERIFY", BUTTON_X, BUTTON_Y, BUTTON_W, BUTTON_H, active=(len(selected_items) == 2))
    put_text(canvas, "C = clear | S = save screenshot | Q / ESC = quit", SIDE_X, BUTTON_Y + 82, scale=0.43)
    put_text(canvas, f"custom threshold: {CUSTOM_THRESHOLD:.2f}", SIDE_X, BUTTON_Y + 105, scale=0.43, color=(80, 80, 80))
    result_y = BUTTON_Y + 135
    if result is None:
        put_text(canvas, "Result will appear here after verification.", SIDE_X, result_y, scale=0.48, color=(90, 90, 90))
        return
    if result["mode"] == "verified":
        put_text(canvas, "SAME IDENTITY", SIDE_X, result_y, scale=0.78, color=(20, 130, 20), thickness=2)
        put_text(canvas, f"distance: {result['distance']:.4f}", SIDE_X, result_y + 34, scale=0.48)
        put_text(canvas, f"custom threshold: {result['threshold']:.4f}", SIDE_X, result_y + 62, scale=0.48)
        put_text(canvas, f"DeepFace default threshold: {result['original_threshold']:.4f}", SIDE_X, result_y + 90, scale=0.42)
        put_text(canvas, "Autoencoder morph:", SIDE_X, result_y + 125, scale=0.48, color=(60, 60, 60), thickness=2)
        morph_y = result_y + 145
        paste_image(canvas, center_img if center_img is not None else result["display_img"], SIDE_X, morph_y)
    elif result["mode"] == "different":
        put_text(canvas, "DIFFERENT IDENTITY", SIDE_X, result_y, scale=0.78, color=(0, 0, 180), thickness=2)
        put_text(canvas, f"pair distance: {result['distance']:.4f}", SIDE_X, result_y + 34, scale=0.48)
        put_text(canvas, f"custom threshold: {result['threshold']:.4f}", SIDE_X, result_y + 62, scale=0.48)
        put_text(canvas, f"DeepFace default threshold: {result['original_threshold']:.4f}", SIDE_X, result_y + 90, scale=0.42)
        put_text(canvas, f"average vs reference: {result['ref_distance']:.4f}", SIDE_X, result_y + 118, scale=0.48)
        image_y = result_y + 150
        put_text(canvas, "Average Face", SIDE_X, image_y - 12, scale=0.48, color=(80, 40, 120), thickness=2)
        paste_image(canvas, result["average_img"], SIDE_X, image_y)
        ref_x = SIDE_X + 230
        put_text(canvas, "Reference", ref_x, image_y - 12, scale=0.48, color=(120, 80, 40), thickness=2)
        ref_img = load_bgr(reference_path, (RESULT_SIZE, RESULT_SIZE))
        paste_image(canvas, ref_img, ref_x, image_y)


def render_screen(items, selected_items, result, reference_path, center_img=None):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 245, dtype=np.uint8)
    put_text(canvas, "Machine-Readable Face: Latent Space Interaction", 40, 38, scale=0.85, color=(10, 10, 10), thickness=2)
    put_text(canvas, "The face becomes a point, a distance, a threshold, and a reconstruction.", 40, 66, scale=0.45, color=(60, 60, 60))
    draw_latent_map(canvas, items, selected_items)
    draw_selected_panel(canvas, selected_items, result, reference_path, center_img=center_img)
    return canvas


def run_verified_animation(items, selected_items, result, reference_path, ae_model):
    item_a = selected_items[0]
    item_b = selected_items[1]
    img_a = load_bgr(item_a["path"])
    img_b = load_bgr(item_b["path"])
    recon_a = reconstruct_with_autoencoder(img_a, ae_model)
    recon_b = reconstruct_with_autoencoder(img_b, ae_model)
    result["display_img"] = recon_b
    alphas = list(np.linspace(0, 1, 35)) + list(np.linspace(1, 0, 35))
    for alpha in alphas:
        morph = cv2.addWeighted(recon_a, 1 - alpha, recon_b, alpha, 0)
        canvas = render_screen(items, selected_items, result, reference_path, center_img=morph)
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(45) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:
            break
    return result


def run_different_branch(selected_items, reference_embedding):
    item_a = selected_items[0]
    item_b = selected_items[1]
    average_img = average_two_images(item_a["path"], item_b["path"])
    temp_path = save_temp_image(average_img)
    avg_embedding = get_embedding(temp_path)
    ref_distance = cosine_distance(avg_embedding, reference_embedding)
    return average_img, ref_distance


class InteractionState:
    def __init__(self):
        self.selected_items = []
        self.result = None
        self.last_canvas = None
        self.should_verify = False


state = InteractionState()


def mouse_callback(event, x, y, flags, userdata):
    items = userdata["items"]
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if point_in_rect(x, y, BUTTON_X, BUTTON_Y, BUTTON_W, BUTTON_H):
        if len(state.selected_items) == 2:
            state.should_verify = True
        return
    clicked = find_nearest_point(items, x, y)
    if clicked is not None:
        if clicked in state.selected_items:
            state.selected_items.remove(clicked)
            state.result = None
            return
        if len(state.selected_items) >= 2:
            state.selected_items = []
        state.selected_items.append(clicked)
        state.result = None


def main():
    items = load_latent_points()
    items = compute_map_coordinates(items)
    reference_path = load_reference()
    print("Reference image:", reference_path)
    print("Getting reference embedding...")
    reference_embedding = get_embedding(reference_path)
    ae_model = load_autoencoder()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1450, 850)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback, {"items": items})
    while True:
        canvas = render_screen(items, state.selected_items, state.result, reference_path)
        state.last_canvas = canvas.copy()
        cv2.imshow(WINDOW_NAME, canvas)
        if state.should_verify:
            state.should_verify = False
            if len(state.selected_items) == 2:
                loading = render_screen(items, state.selected_items, None, reference_path)
                put_text(loading, "Processing... please wait", SIDE_X, BUTTON_Y + 135, scale=0.65, color=(0, 0, 180), thickness=2)
                cv2.imshow(WINDOW_NAME, loading)
                cv2.waitKey(1)
                try:
                    item_a = state.selected_items[0]
                    item_b = state.selected_items[1]
                    verify_result = verify_pair(item_a["path"], item_b["path"])
                    print("\nVerification:")
                    print(item_a["group"], item_a["file"])
                    print(item_b["group"], item_b["file"])
                    print(verify_result)
                    if verify_result["verified"]:
                        state.result = {
                            "mode": "verified",
                            "distance": verify_result["distance"],
                            "threshold": verify_result["threshold"],
                            "original_threshold": verify_result["original_threshold"],
                            "original_verified": verify_result["original_verified"],
                            "display_img": None,
                        }
                        state.result = run_verified_animation(items, state.selected_items, state.result, reference_path, ae_model)
                    else:
                        average_img, ref_distance = run_different_branch(state.selected_items, reference_embedding)
                        state.result = {
                            "mode": "different",
                            "distance": verify_result["distance"],
                            "threshold": verify_result["threshold"],
                            "original_threshold": verify_result["original_threshold"],
                            "original_verified": verify_result["original_verified"],
                            "average_img": average_img,
                            "ref_distance": ref_distance,
                        }
                except Exception as e:
                    print("Error during verification:", e)
                    state.result = None
        key = cv2.waitKey(30) & 0xFF
        if key in [ord("c"), ord("C")]:
            state.selected_items = []
            state.result = None
        elif key in [ord("s"), ord("S")]:
            if state.last_canvas is not None:
                save_snapshot(state.last_canvas)
        elif key in [ord("q"), ord("Q"), 27]:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
