import torch
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np
from tqdm import tqdm

# --- Configuration ---
IMAGE_DIR = 'images/'
OUTPUT_FILE = 'output/image_embeddings.npz'
BATCH_SIZE = 64 # A reasonable batch size for an RTX 3050 with 4GB VRAM

def get_image_paths(directory):
    """Gets a list of all .jpg file paths in the directory."""
    return [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.jpg')]

def main():
    print("Starting image feature extraction...")

    # --- 1. Set up Model and Device ---
    # Check if a GPU is available and set the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load a pre-trained EfficientNet model
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    # Modify the model to remove the final classification layer
    # We want the features from the layer before classification
    model.classifier = torch.nn.Identity()

    model.to(device) # Move the model to the GPU
    model.eval()     # Set the model to evaluation mode

    # --- 2. Set up Image Transformations ---
    # Get the transformations required by the model
    preprocess = weights.transforms()

    # --- 3. Process Images in Batches ---
    image_paths = get_image_paths(IMAGE_DIR)
    print(f"Found {len(image_paths)} images to process.")

    all_features = []
    all_filenames = []

    # Process images in batches to manage memory
    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Extracting Features"):
        batch_paths = image_paths[i:i + BATCH_SIZE]
        batch_images = []

        # Load and preprocess each image in the batch
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                batch_images.append(preprocess(img))
            except Exception as e:
                print(f"Warning: Could not open or process {path}. Skipping. Error: {e}")

        if not batch_images:
            continue

        # Stack images into a single tensor
        batch_tensor = torch.stack(batch_images).to(device)

        # Get model predictions (features)
        with torch.no_grad(): # Important: disables gradient calculation for inference
            features = model(batch_tensor)

        # Move features back to CPU and store them
        all_features.append(features.cpu().numpy())
        all_filenames.extend([os.path.basename(p) for p in batch_paths])

    # Combine all features into a single NumPy array
    final_features = np.vstack(all_features)

    # --- 4. Save Embeddings ---
    print(f"\nSaving {len(all_filenames)} embeddings to {OUTPUT_FILE}...")
    np.savez_compressed(OUTPUT_FILE, features=final_features, filenames=all_filenames)
    print("✅ Feature extraction complete!")

if __name__ == '__main__':
    main()