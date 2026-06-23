from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# PyTorch
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# torchvision
from torchvision import transforms
from PIL import Image

# PCA for latent space visualisation
from sklearn.decomposition import PCA



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Project running on device:", DEVICE)

config = {
    "batch_size": 16,
    "epochs": 80,
    "lr": 5e-4,
    "image_size": 128,
    "latent_dim": 128
}

OUT = Path("outputs")
PROCESSED = OUT / "processed"
AE_OUT = OUT / "autoencoder"
PLOTS = OUT / "plots"

AE_OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)



class FaceDataset(Dataset):
    def __init__(self, folders, transform=None):
        self.items = []
        self.transform = transform

        for group_name, folder in folders.items():
            if not folder.exists():
                print("Folder not found:", folder)
                continue

            files = []
            files += list(folder.glob("*.jpg"))
            files += list(folder.glob("*.jpeg"))
            files += list(folder.glob("*.png"))
            files += list(folder.glob("*.JPG"))

            files = sorted(list(set(files)))

            for path in files:
                self.items.append({
                    "path": path,
                    "group": group_name,
                    "name": path.name
                })

        print("Total images:", len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img = Image.open(item["path"]).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, item["group"], item["name"]



transform = transforms.Compose([
    transforms.Resize((config["image_size"], config["image_size"])),
    transforms.ToTensor()
])

folders = {
    "makeup": PROCESSED / "makeup",
    "ai_bare": PROCESSED / "ai_bare",
    "real_bare": PROCESSED / "real_bare"
}

dataset = FaceDataset(folders, transform=transform)
loader = DataLoader(
    dataset,
    batch_size=config["batch_size"],
    shuffle=True
)



class SimpleAutoEncoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()

        # Encoder:
        # Input: 3 x 128 x 128
        # Output: latent vector
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),   # 128 -> 64
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 16 -> 8
            nn.ReLU(),

            nn.Flatten(),
            nn.Linear(128 * 8 * 8, latent_dim)
        )

        
        self.decoder_input = nn.Linear(latent_dim, 128 * 8 * 8)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 8, 8)),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 16 -> 32
            nn.ReLU(),

            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),   # 32 -> 64
            nn.ReLU(),

            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),    # 64 -> 128
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder_input(z)
        x_hat = self.decoder(x_hat)
        return x_hat

    def encode(self, x):
        return self.encoder(x)


model = SimpleAutoEncoder(
    latent_dim=config["latent_dim"]
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=config["lr"]
)


mse_loss = nn.MSELoss()
l1_loss = nn.L1Loss()




loss_history = []

for epoch in range(config["epochs"]):
    model.train()
    total_loss = 0

    for imgs, groups, names in loader:
        imgs = imgs.to(DEVICE)

        reconstructed = model(imgs)

        loss = mse_loss(reconstructed, imgs) + 0.5 * l1_loss(reconstructed, imgs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    loss_history.append(avg_loss)

    print(f"Epoch {epoch + 1}/{config['epochs']} - loss: {avg_loss:.6f}")


# Save model
model_path = AE_OUT / "simple_autoencoder_detail.pth"
torch.save(model.state_dict(), model_path)
print("Saved model:", model_path)




plt.figure(figsize=(8, 5))
plt.plot(loss_history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Reconstruction loss")
plt.title("Autoencoder Training Loss - Detail Version")
plt.grid(True)

loss_plot_path = PLOTS / "autoencoder_loss_detail.png"
plt.savefig(loss_plot_path, dpi=200)
print("Saved loss plot:", loss_plot_path)


# plt.show()
plt.close()




model.eval()


eval_transform = transforms.Compose([
    transforms.Resize((config["image_size"], config["image_size"])),
    transforms.ToTensor()
])

eval_dataset = FaceDataset(folders, transform=eval_transform)
eval_loader = DataLoader(
    eval_dataset,
    batch_size=8,
    shuffle=False
)

imgs, groups, names = next(iter(eval_loader))
imgs = imgs.to(DEVICE)

with torch.no_grad():
    recon = model(imgs)

imgs_np = imgs.cpu().permute(0, 2, 3, 1).numpy()
recon_np = recon.cpu().permute(0, 2, 3, 1).numpy()

fig, axes = plt.subplots(2, len(imgs_np), figsize=(16, 4))

for i in range(len(imgs_np)):
    axes[0, i].imshow(imgs_np[i])
    axes[0, i].axis("off")
    axes[0, i].set_title("input", fontsize=8)

    axes[1, i].imshow(recon_np[i])
    axes[1, i].axis("off")
    axes[1, i].set_title("recon", fontsize=8)

plt.tight_layout()

recon_plot_path = PLOTS / "autoencoder_reconstruction_examples_detail.png"
plt.savefig(recon_plot_path, dpi=200)
print("Saved reconstruction examples:", recon_plot_path)

# plt.show()
plt.close()




latents = []
rows = []

model.eval()

for img, group, name in eval_dataset:
    img_batch = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        z = model.encode(img_batch)

    z_np = z.cpu().numpy().flatten()

    latents.append(z_np)
    rows.append({
        "group": group,
        "file": name
    })

latents = np.array(latents)

pca = PCA(n_components=2)
points = pca.fit_transform(latents)

for i in range(len(rows)):
    rows[i]["pc1"] = points[i, 0]
    rows[i]["pc2"] = points[i, 1]

df = pd.DataFrame(rows)

latent_csv_path = AE_OUT / "autoencoder_latent_2d_points_detail.csv"
df.to_csv(latent_csv_path, index=False)
print("Saved latent points:", latent_csv_path)


plt.figure(figsize=(10, 8))

for group in df["group"].unique():
    sub = df[df["group"] == group]
    plt.scatter(
        sub["pc1"],
        sub["pc2"],
        label=group
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Autoencoder Latent Space Map - Detail Version")
plt.legend()
plt.grid(True)

latent_plot_path = PLOTS / "autoencoder_latent_space_detail.png"
plt.savefig(latent_plot_path, dpi=200)
print("Saved latent space plot:", latent_plot_path)

# plt.show()
plt.close()


print("\nDone.")