import cv2
import numpy as np
import os
from icecream import ic
from tqdm import tqdm
import pandas as pd

def grayscale_score(img):
    """
    Compute a score from 0 (grayscale) to 1 (colored) for an image.
    :param img: image.
    :return: A float between 0 and 1 indicating how colored the image is.
    """
    
    # Convert to float for precise calculations
    img = img.astype(np.float32) / 255.0  
    
    # Split channels
    b, g, r = cv2.split(img)
    
    # Compute standard deviation across channels
    std_dev = np.std([r, g, b], axis=0)
    
    # Compute the mean standard deviation across the image
    color_variability = np.mean(std_dev)
    
    # Normalize to a 0-1 scale (empirical scaling)
    score = min(1.0, max(0.0, color_variability * 10))
    
    return score

def precrop(image_path, path_to_save, lower_thresh=10, upper_thresh=245):
    image = cv2.imread(image_path)
    
    gs = grayscale_score(image)
    
    if gs < 0.001:
        ic(f'Image {image_path} is already grayscale')
        return gs

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    # Initialize boundaries
    y1, y2, x1, x2 = 0, height - 1, 0, width - 1

    # Find y1 (top boundary) - vertical scan from top to bottom in the middle column
    middle_x = width // 2
    for y in range(height):
        if lower_thresh < gray[y, middle_x] < upper_thresh:
            y1 = y
            break

    # Find y2 (bottom boundary) - vertical scan from bottom to top in the middle column
    for y in range(height - 1, -1, -1):
        if lower_thresh < gray[y, middle_x] < upper_thresh:
            y2 = y
            break

    # Find x1 (left boundary) - horizontal scan from left to right in the middle row
    middle_y = height // 2
    for x in range(width):
        if lower_thresh < gray[middle_y, x] < upper_thresh:
            x1 = x
            break

    # Find x2 (right boundary) - horizontal scan from right to left in the middle row
    for x in range(width - 1, -1, -1):
        if lower_thresh < gray[middle_y, x] < upper_thresh:
            x2 = x
            break

    # Crop the image
    cropped = image[y1:y2, x1:x2]
    final_dir = os.path.join('/', path_to_save, os.path.basename(image_path))
    ic(final_dir)
    
    # You might want to ensure that the directory exists
    os.makedirs(os.path.dirname(final_dir), exist_ok=True)
    
    cv2.imwrite(final_dir, cropped)
    ic(image.shape, cropped.shape)
    
    return gs

# Helper to compute the top-k similar rows based on cosine similarity.
def add_top_k_similar(data_list, embeddings, k=100):
    """
    Given a list of data dictionaries and their corresponding embeddings,
    compute the cosine similarity matrix and add a new key "top100" to each
    dictionary containing the indices of the top k similar rows (excluding self).
    
    Args:
        data_list (list): List of dictionaries representing your dataset.
        embeddings (np.array): Array of shape (n_samples, embedding_dim).
        k (int): Number of similar rows to return.
    
    Returns:
        List of lists: For each sample, the indices of its top k similar samples.
    """
    # Since embeddings are L2-normalized, cosine similarity is the dot product.
    sim_matrix = np.dot(embeddings, embeddings.T)
    n = sim_matrix.shape[0]
    
    # Exclude self-similarity by setting the diagonal to -infinity.
    np.fill_diagonal(sim_matrix, -np.inf)
    
    top_k_similar = []
    for i in tqdm(range(n), desc="Computing top-k similar"):
        # Get indices of top k most similar embeddings.
        top_indices = np.argsort(sim_matrix[i])[::-1][:k].tolist()
        top_k_similar.append(top_indices)
        # Add these indices as a new column in your data dictionary.
        data_list[i]['top100'] = top_indices
    
    return top_k_similar


def load_precomputed_embeddings(csv_path):
    """
    Loads precomputed embeddings from a CSV file.
    
    The CSV file is expected to have the following structure:
        - A column named "name" containing the image filename.
        - Feature columns named as "feature_0", "feature_1", ..., up to "feature_1023" (for 1024 features).
    
    Args:
        csv_path (str): Path to the CSV file (e.g., "datasets/retfound_embeddings.csv").
    
    Returns:
        tuple: (names, embeddings)
            - names: A list of image names.
            - embeddings: A numpy array of shape (n_samples, 1024) with dtype float32.
    """
    df = pd.read_csv(csv_path)
    names = df['name'].tolist()
    # Select all columns starting with "feature_"
    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    embeddings = df[feature_cols].values.astype(np.float32)
    return names, embeddings
