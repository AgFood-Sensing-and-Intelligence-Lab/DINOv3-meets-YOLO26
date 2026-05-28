import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import config as cfg
# Load DINOv3 model

pretrained_model = cfg.load_official_model()
model = pretrained_model
model.eval()
model = model.cuda()

# Prepare image transforms
transform = T.Compose([
    T.Resize(518),  # or 224, 322, 518 depending on model
    T.CenterCrop(518),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_cls_patch_similarities(image_path, model, patch_size=14):
    """
    Compute cosine similarity between CLS token and all patch tokens
    """
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_t = transform(img).unsqueeze(0).cuda()
    
    # Get features
    with torch.no_grad():
        # Get all tokens (CLS + patches)
        features = model.forward_features(img_t)
        tokens = features['x_norm_patchtokens']  # patch tokens
        cls_token = features['x_norm_clstoken']  # CLS token
        
    # Compute cosine similarity
    # Normalize tokens
    cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True)
    tokens = tokens / tokens.norm(dim=-1, keepdim=True)
    
    # Compute similarities: (1, 1, D) @ (1, N, D).T -> (1, N)
    similarities = (cls_token @ tokens.transpose(-2, -1)).squeeze(0)
    
    # Reshape to 2D grid
    n_patches = int(np.sqrt(similarities.shape[1]))
    sim_map = similarities.reshape(n_patches, n_patches).cpu().numpy()
    
    return sim_map, img

def visualize_similarities(image_path, model, save_path=None):
    """
    Create visualization similar to the paper figure
    """
    sim_map, orig_img = get_cls_patch_similarities(image_path, model)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    axes[0].imshow(orig_img)
    axes[0].axis('off')
    axes[0].set_title('Image')
    
    # Similarity map
    im = axes[1].imshow(sim_map, cmap='viridis', interpolation='nearest')
    axes[1].axis('off')
    axes[1].set_title('CLS-Patch Cosine Similarity')
    
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    return sim_map

import os
# Usage
image_dir = '/mnt/d/Dataset/WeedData/WeedFoundationData/img/train/weed_self_collected_unlabeled_tiled_vegetation_coverage'
image_path = os.path.join(image_dir, '24_2024_10_18_12_40_59_cabbage_frame_3345_tile_2_3.jpg')  # replace with your image
sim_map = visualize_similarities(image_path, model, save_path='/mnt/d/test/xxx.jpg')


def create_comparison_figure(image_paths, models_dict, save_path='comparison.jpg'):
    """
    Create a grid comparing multiple images and models
    
    Args:
        image_paths: list of image paths
        models_dict: dict like {'200k': model1, '1M': model2}
    """
    n_images = len(image_paths)
    n_models = len(models_dict)
    
    fig, axes = plt.subplots(n_images, n_models + 1, 
                             figsize=(4 * (n_models + 1), 4 * n_images))
    
    if n_images == 1:
        axes = axes.reshape(1, -1)
    
    for i, img_path in enumerate(image_paths):
        # Original image
        img = Image.open(img_path).convert('RGB')
        axes[i, 0].imshow(img)
        axes[i, 0].axis('off')
        if i == 0:
            axes[i, 0].set_title('Image', fontsize=14)
        
        # Similarity maps for each model
        for j, (model_name, model) in enumerate(models_dict.items()):
            sim_map, _ = get_cls_patch_similarities(img_path, model)
            
            im = axes[i, j + 1].imshow(sim_map, cmap='viridis', 
                                       interpolation='nearest',
                                       vmin=0, vmax=1)
            axes[i, j + 1].axis('off')
            if i == 0:
                axes[i, j + 1].set_title(model_name, fontsize=14)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()

# # Usage for comparison
# image_paths = ['sheep.jpg', 'flower.jpg']
# models = {
#     '200k': model_200k,  # Load different checkpoints
#     '1M': model_1M,
# }
# create_comparison_figure(image_paths, models)