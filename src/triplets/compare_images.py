import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import argparse
import re
import os
import ast
import pandas as pd

# Import your Siamese network architecture and configuration.
from src.model import SiameseNetwork
import src.config as cfg

def parse_model_name(model_name):
    pattern = (
        r"bb(?P<backbone>.*?)_ed(?P<embedding_dim>\d+)_dt(?P<distance_type>[^_]+)_"
        r"lr(?P<lr>[\d\.e-]+)_m(?P<margin>[\d\.e-]+)_bs(?P<batch_size>\d+)_"
        r"un(?P<use_neck>[^_]+)_dp(?P<p_dropout>[\d\.e-]+)_(?P<name_extra>.+?)(?:\.pth)?$"
    )
    match = re.match(pattern, model_name)
    if match:
        args = match.groupdict()
        args["embedding_dim"] = int(args["embedding_dim"])
        args["lr"] = float(args["lr"])
        args["margin"] = float(args["margin"])
        args["batch_size"] = int(args["batch_size"])
        args["p_dropout"] = float(args["p_dropout"])

        # Convert use_neck from string to bool.
        un_val = args["use_neck"].lower()
        if un_val in ("true", "1"):
            args["use_neck"] = True
        elif un_val in ("false", "0"):
            args["use_neck"] = False
        else:
            raise ValueError(f"Invalid value for use_neck: {args['use_neck']}")
        return args
    else:
        raise ValueError("Model name format is incorrect.")

def load_precomputed_embedding(image_path, df):
    """
    Looks up the precomputed embedding corresponding to 'image_path' in the dataframe.
    Assumes that the CSV file has at least two columns: 'path' and 'embeddings'.
    The 'embeddings' field should be stored as a string representation of a list (or similar).
    """
    row = df[df['path'] == image_path]
    if row.empty:
         raise ValueError(f"No precomputed embedding found for image path: {image_path}")
    embedding_str = row.iloc[0]['embeddings']
    # Convert the string to a list if needed.
    embedding = ast.literal_eval(embedding_str) if isinstance(embedding_str, str) else embedding_str
    return torch.tensor(embedding, dtype=torch.float32)

def main():
    parser = argparse.ArgumentParser(
        description="Compute cosine similarity between two images (or precomputed embeddings) using a Siamese network"
    )
    parser.add_argument("--image1", type=str, required=True, help="Path to the first image or key for precomputed embedding")
    parser.add_argument("--image2", type=str, required=True, help="Path to the second image or key for precomputed embedding")
    parser.add_argument("--model", type=str, default="triplet_model.pth", help="Model checkpoint filename")
    parser.add_argument("--data_source", type=str, default=cfg.PATH_DF, help="Path to CSV file with precomputed embeddings")
    args = parser.parse_args()

    # Set device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Parse the model configuration from its filename.
    parsed_args = parse_model_name(args.model)
    print("Parsed model parameters:", parsed_args)
    
    # Determine whether to use precomputed embeddings.
    # For example, if the backbone is 'retfound', we assume embeddings are precomputed.
    use_precomputed = True if parsed_args['backbone'] == 'retfound' else False

    # Create the Siamese model with the parsed configuration.
    model = SiameseNetwork(
        embedding_dim=parsed_args['embedding_dim'],
        backbone_name=parsed_args['backbone'],
        pretrained=True,
        freeze_backbone=True,
        use_neck=parsed_args['use_neck'],
        neck_hidden_dim=128,
        p_dropout=parsed_args['p_dropout'],
    ).to(device)

    # Load model checkpoint from the models/ directory.
    model_ckpt = os.path.join("models", args.model)
    if not os.path.exists(model_ckpt):
        print(f"Checkpoint {model_ckpt} not found!")
        return

    model.load_state_dict(torch.load(model_ckpt, map_location=device))
    model.eval()

    if use_precomputed:
        # Load the CSV file with precomputed embeddings.
        if not os.path.exists(args.data_source):
            print(f"Data source file {args.data_source} not found!")
            return
        df = pd.read_csv(args.data_source)
        emb1 = load_precomputed_embedding(args.image1, df)
        emb2 = load_precomputed_embedding(args.image2, df)
        # Add a batch dimension.
        emb1 = emb1.unsqueeze(0).to(device)
        emb2 = emb2.unsqueeze(0).to(device)
        input1, input2 = emb1, emb2
    else:
        # Define the transformation (must match the one used during training/inference).
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        # Open and preprocess the two images.
        img1 = Image.open(args.image1).convert('RGB')
        img2 = Image.open(args.image2).convert('RGB')
        img1 = transform(img1).unsqueeze(0).to(device)
        img2 = transform(img2).unsqueeze(0).to(device)
        input1, input2 = img1, img2

    # Compute the embeddings and cosine similarity.
    with torch.no_grad():
        out1, out2 = model(input1, input2)
        cosine_sim = F.cosine_similarity(out1, out2, dim=1)
        print("Cosine Similarity:", cosine_sim.item())

if __name__ == "__main__":
    main()
