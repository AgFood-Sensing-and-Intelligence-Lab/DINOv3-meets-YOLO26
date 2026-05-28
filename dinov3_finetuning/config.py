
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '.'))

# True False
"""
dinov3_vits16_pretrain_lvd1689m-08c60483.pth
dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
"""
# accumulation_steps = 2  # bad?
# accumulation_steps = 10
accumulation_steps = 1

"""
for P, G phase training?
True False
"""
use_official_pretrain_backbone = False
use_frozen_backbone = False
use_frozen_backbone_step = -1

use_pretrained_heads = False
use_pretrained_heads_weights_path = None

use_pretrained_ckpt = False
use_pretrained_ckpt_dir = None

use_model_update_gram_m_tiny = False
use_load_gram_model_again = False

use_config_ffn_mlp_layer = True
"""
use_config_qkv_bias=True for dinov3_vits16_pretrain_lvd1689m-08c60483.pth
use_config_qkv_bias=False as default of DINOv3
"""
use_config_qkv_bias = True

use_config_unite_global_and_local_cls_norm = False
use_config_fp8_enabled = False

use_config_ffn_ratio = 3

use_less_intensive_color_jitter = True

def ddp_is_active() -> bool:
    """
    since current code is incomplete, have to use init_fsdp_model_from_checkpoint 
    for loading pretrained ckpt in weight inilialization for phase G

    However, torch.distributed.is_initialized() is False
    """
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()

        and torch.distributed.get_world_size() >= 1
        # and torch.distributed.get_world_size() > 1
    )

def ddp_world_size() -> int:
    return torch.distributed.get_world_size() if ddp_is_active() else 1

def load_official_model():
    DINOV3_LOCATION = './'
    # examples of available DINOv3 models:
    MODEL_DINOV3_VITS = "dinov3_vits16"
    MODEL_DINOV3_VITSP = "dinov3_vits16plus"
    MODEL_DINOV3_VITB = "dinov3_vitb16"
    MODEL_DINOV3_VITL = "dinov3_vitl16"
    MODEL_DINOV3_VITHP = "dinov3_vith16plus"
    MODEL_DINOV3_VIT7B = "dinov3_vit7b16"
    source="local" 
    print('source:', source)
    MODEL_NAME = MODEL_DINOV3_VITS
    # MODEL_NAME = MODEL_DINOV3_VITL
    # backbone_weights / weights
    """
    set dir as /mnt/d/BoyangDeng/FoundationModel/dinov3
    weights='/data/hardik/dinov3/weights/dinov3_vit7b16_coco_detr_head-b0235ff7.pth', 
    backbone_weights='/data/hardik/dinov3/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth'

    dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd
    dinov3_vits16_pretrain_lvd1689m-08c60483
    """
    pretrained_model = torch.hub.load(
        repo_or_dir=DINOV3_LOCATION,
        model=MODEL_NAME,
        source=source,
        weights='../models_github/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
        # weights='../models_github/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    )
    pretrained_model.cuda()
    return pretrained_model

def load_pretrained_backbone(model) -> bool:
    try:
        pretrained_model = load_official_model()
        
        # Load with strict=False, but maybe log mismatches
        model.student.backbone.load_state_dict(pretrained_model.state_dict(), strict=True)
        model.teacher.backbone.load_state_dict(pretrained_model.state_dict(), strict=True)
        model.model_ema.backbone.load_state_dict(pretrained_model.state_dict(), strict=True)

        model.model_ema = model.teacher
        model.teacher.requires_grad_(False)
        model.model_ema.requires_grad_(False)

        # if use_frozen_backbone:
        #     model.student.requires_grad_(False)
        #     for param in model.student.backbone.parameters():
        #         param.requires_grad = False
        #     print(f"use_frozen_backbone: is set to True, freeze student backbone parameters. {use_frozen_backbone_step} steps.")
        return True
    except Exception as e:
        print(f"Failed to load pretrained weights: {e}")
        return False


def load_pretrained_heads(model) -> bool:
    """
        self.student.backbone.init_weights()
        self.student.dino_head.init_weights()
        self.student.ibot_head.init_weights()
        self.dino_loss.init_weights()
        self.ibot_patch_loss.init_weights()
        self.model_ema.load_state_dict(self.student.state_dict())

        skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
        keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
    """
    weights_path = use_pretrained_heads_weights_path
    print(f'Loading heads ckpt from {weights_path}...')
    self_trained_model = torch.load(weights_path)

    # Extract only the head parameters
    dino_head_state_dict = {}
    ibot_head_state_dict = {}

    for key in self_trained_model['teacher'].copy():
        if '_head' in key:
            if key.startswith('dino_head.'):
                # Remove 'dino_head.' prefix
                new_key = key.replace('dino_head.', '')
                dino_head_state_dict[new_key] = self_trained_model['teacher'][key]
            elif key.startswith('ibot_head.'):
                # Remove 'ibot_head.' prefix
                new_key = key.replace('ibot_head.', '')
                ibot_head_state_dict[new_key] = self_trained_model['teacher'][key]
            
            # Remove from the teacher dict to avoid conflicts
            del self_trained_model['teacher'][key]

    # Load the backbone (remaining weights after heads removed)
    # model.teacher.load_state_dict(self_trained_model['teacher'], strict=False)

    """
    should I update teacher heads only, because student is learning from teacher?
    """
    # Load the heads
    model.teacher.dino_head.load_state_dict(dino_head_state_dict, strict=True)
    model.teacher.ibot_head.load_state_dict(ibot_head_state_dict, strict=True)

    model.student.dino_head.load_state_dict(dino_head_state_dict, strict=True)
    model.student.ibot_head.load_state_dict(ibot_head_state_dict, strict=True)

    model.model_ema.dino_head.load_state_dict(dino_head_state_dict, strict=True)
    model.model_ema.ibot_head.load_state_dict(ibot_head_state_dict, strict=True)

    # Optionally load the centers if needed
    # model.dino_loss.center.load_state_dict(self_trained_model.dino_loss.center.state_dict(), strict=True)
    # model.ibot_patch_loss.center.load_state_dict(self_trained_model.ibot_head.state_dict(), strict=True)

    
def load_pretrained_ckpt(model, process_subgroup, optimizer=None) -> bool:
    """
    load full checkpoint for finetuning phase G
    """
    # ckpt_dir = use_pretrained_ckpt_dir
    # print(f'Loading full ckpt from {ckpt_dir}...')
    # self_trained_model = torch.load(os.path.join(ckpt_dir, 'checkpoint.pth'))

    # # Load the full model state dict
    # model.load_state_dict(self_trained_model['model'], strict=True)

    """
    For prelaod model.dino_loss.center/ibot_patch_loss.center,
    However, softmax_center_teacher is not used fro dino/ibot losses?

    init_fsdp_model_from_checkpoint(
        self.student,
        self.cfg.student.resume_from_teacher_chkpt,
        skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
        keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
        process_group=distributed.get_process_subgroup(),
    )

    apply_center_update
    self.async_batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
    """
    from dinov3.checkpointer import (
        load_checkpoint,
    )
    load_checkpoint(
        use_pretrained_ckpt_dir,
        model=model,
        optimizer=optimizer,
        strict_loading=False,
        process_group=process_subgroup,
    )


def show_images(images, denorm=False):
    """
    Display images from a tensor of shape [batch, channels, height, width]
    """
    import matplotlib.pyplot as plt
    import torch
    import numpy as np
    
    # Convert from [B, C, H, W] to [B, H, W, C] for matplotlib
    images = images.float()
    # Convert from [B, C, H, W] to [B, H, W, C]
    if len(images.shape) == 4:
        if denorm:
            # Denormalize using ImageNet stats
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

            # Move mean and std to same device as images
            mean = mean.to(images.device)
            std = std.to(images.device)
            # Reverse normalization: x_original = x_normalized * std + mean
            images = images * std + mean
        images = images.permute(0, 2, 3, 1)

    if len(images.shape) == 2 and images.shape[1] == 256:
        images = images.view(-1, 16, 16, 1)
    print('Reshaped images to:', images.shape)

    # Clamp to [0, 1] range
    # images = images.clamp(0, 1)
    
    # Create a grid based on number of images
    im_num = images.shape[0]
    grid_size = int(np.ceil(im_num**0.5))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    
    # Handle case where there's only 1 image (axes won't be an array)
    if im_num == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()
    
    for idx in range(im_num):
        axes[idx].imshow(images[idx].cpu().numpy())
        axes[idx].axis('off')
        axes[idx].set_title(f'Image {idx + 1}')
    
    # Hide unused subplots
    for idx in range(im_num, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()


def notify_by_email(text=''):
    import win32com.client as win32
    outlook = win32.Dispatch('outlook.application')
    mail = outlook.CreateItem(0)
    mail.To = 'dengboy1@msu.edu'
    mail.Subject = 'Training Finished'
    mail.Body = ''
    mail.HTMLBody = f'<h2>Training Finished {text}</h2>'  # this field is optional
    mail.Send()