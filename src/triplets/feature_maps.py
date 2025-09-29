"""
feature_maps.py

Usage Example:
    1) python feature_maps.py --image_path path/to/image.jpg
       Generates a Grad-CAM heatmap for a single image, saved in 'output/'.

    2) python feature_maps.py --average_path path/to/folder
       Generates an average Grad-CAM across multiple images in that folder,
       saved as 'cam_average.png' in 'output/'.
"""

import argparse
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

from src.model import SiameseNetwork
import src.config as cfg

# -------------------------------------------------------------------
# Grad-CAM Hook
# -------------------------------------------------------------------
class GradCAM:
    """
    Grad-CAM for a Siamese/Embedding network.
    It locates the final conv layer in embedding_net.features automatically.
    """
    def __init__(self, model):
        """
        model: Typically the loaded SiameseNetwork(embedding_dim=...).
               We'll detect `model.embedding_net` if it exists; 
               otherwise, assume `model` is already an EmbeddingNet.
        """
        self.model = model
        self.model.eval()

        # We'll figure out if model has 'embedding_net'
        if hasattr(model, "embedding_net"):
            self.embedding_model = model.embedding_net
        else:
            self.embedding_model = model

        self.gradient = None
        self.activation = None

        # We'll attempt to find the 'features' module
        if not hasattr(self.embedding_model, "features"):
            raise AttributeError("No 'features' attribute in embedding_model. Adjust GradCAM accordingly.")

        # Automatic detection of the last conv layer
        feature_extractor = self.embedding_model.features
        layer_names = list(dict(feature_extractor.named_children()).keys())

        if not layer_names:
            raise AttributeError("No named children in 'features'. Cannot attach GradCAM hooks.")

        self.target_layer_name = layer_names[-1]
        print("Available layers in embedding_model.features:", layer_names)
        print(f"Auto-detected target layer for Grad-CAM: {self.target_layer_name}")

        target_layer = dict(feature_extractor.named_children())[self.target_layer_name]

        # Register hooks
        def forward_hook(module, inp, out):
            self.activation = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradient = grad_out[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def __call__(self, x, device):
        """
        x: input image tensor of shape (1, C, H, W)
        device: 'cuda' or 'cpu'

        Returns a heatmap (H, W) as a numpy array in [0,1].
        """
        self.model.zero_grad()
        x = x.to(device)

        # Pass the single image through the network => embedding
        # We'll call model(...) or embedding_model(...) directly
        with torch.no_grad():
            embedding = self.model(x)  # shape (1, embed_dim)

        # We want gradients => let's do a second pass in eval but with grad:
        # We'll re-run with grad since we used torch.no_grad() above inadvertently.
        self.gradient = None
        self.activation = None

        x.requires_grad = True
        out = self.model(x)  # forward pass with grad
        # We'll define the "target" = sum of squares of the embedding => L2 norm^2
        target = (out ** 2).sum()
        target.backward()

        # Now self.activation => (batch, num_channels, H, W)
        # self.gradient   => (batch, num_channels, H, W)
        act = self.activation[0]    # remove batch => (num_channels, H, W)
        grad = self.gradient[0]     # same shape
        alpha = grad.view(grad.size(0), -1).mean(dim=1)  # (num_channels,)

        weighted = act * alpha[:, None, None]
        cam = weighted.sum(dim=0)  # (H, W)

        cam = F.relu(cam)
        # Normalize to [0,1]
        cam_min, cam_max = cam.min(), cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.cpu().numpy()

# -------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------
def overlay_heatmap_on_image(img_pil, cam, alpha=0.5):
    """
    Overlays a CAM heatmap (H, W in [0,1]) on top of the original PIL image.
    """
    cam_resized = Image.fromarray((cam * 255).astype(np.uint8)).resize(img_pil.size)
    cam_resized = np.array(cam_resized)

    img_np = np.array(img_pil.convert('RGB'))
    heatmap = plt.cm.jet(cam_resized)[:, :, :3]  # (H, W, 3), ignoring alpha

    overlay = alpha * heatmap * 255 + (1 - alpha) * img_np
    overlay = overlay.astype(np.uint8)
    return Image.fromarray(overlay)

def generate_average_cam(model, img_paths, device, transform, gradcam, save_path='output/cam_average.png'):
    """
    Generate the average CAM over a list of image paths.
    """
    cams = []
    for path in tqdm(img_paths, desc="Grad-CAM on images"):
        pil_img = Image.open(path).convert('RGB')
        img_t = transform(pil_img).unsqueeze(0)  # (1, C, H, W)
        cam = gradcam(img_t, device)
        cams.append(cam)

    avg_cam = np.mean(cams, axis=0)
    avg_cam = (avg_cam - avg_cam.min()) / (avg_cam.max() - avg_cam.min() + 1e-8)

    ref_img = Image.open(img_paths[0]).convert('RGB')
    overlay_pil = overlay_heatmap_on_image(ref_img, avg_cam)
    overlay_pil.save(save_path)
    print(f"Average CAM saved to {save_path}")

# -------------------------------------------------------------------
# Main / CLI
# -------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, default=None,
                        help='Path to a single image to visualize Grad-CAM.')
    parser.add_argument('--average_path', type=str, default=None,
                        help='Path to a folder of images to compute average Grad-CAM.')
    args = parser.parse_args()

    # Make sure output folder exists
    if not os.path.exists('output'):
        os.makedirs('output')

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the trained model
    model = SiameseNetwork(embedding_dim=128).to(device)
    model_ckpt = 'models/siamese_model.pth'
    if not os.path.exists(model_ckpt):
        print(f"Model checkpoint not found at '{model_ckpt}'")
        return
    model.load_state_dict(torch.load(model_ckpt, map_location=device))

    # Create GradCAM instance
    gradcam = GradCAM(model)

    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Case 1: Single image
    if args.image_path:
        pil_img = Image.open(args.image_path).convert('RGB')
        img_t = transform(pil_img).unsqueeze(0)  # (1, C, H, W)

        cam = gradcam(img_t, device)
        overlay_pil = overlay_heatmap_on_image(pil_img, cam, alpha=0.5)

        # Save outputs
        pil_img.save("output/original_single.png")
        print("Saved original image as 'output/original_single.png'")

        plt.figure()
        plt.imshow(cam, cmap='jet')
        plt.axis('off')
        plt.savefig("output/cam_heatmap.png", bbox_inches='tight')
        plt.close()
        print("Saved raw CAM heatmap as 'output/cam_heatmap.png'")

        overlay_path = "output/cam_single.png"
        overlay_pil.save(overlay_path)
        print(f"Saved overlay as '{overlay_path}'")

    # Case 2: Average CAM across multiple images
    if args.average_path:
        if not os.path.exists(args.average_path):
            print(f"Folder '{args.average_path}' does not exist.")
            return
        image_paths = sorted(glob.glob(os.path.join(args.average_path, '*.jpg')))
        if len(image_paths) == 0:
            print(f"No JPG images found in '{args.average_path}'")
        else:
            print(f"Computing average CAM over {len(image_paths)} images in '{args.average_path}'")
            generate_average_cam(
                model=model, 
                img_paths=image_paths,
                device=device,
                transform=transform,
                gradcam=gradcam,
                save_path="output/cam_average.png"
            )

if __name__ == '__main__':
    main()
