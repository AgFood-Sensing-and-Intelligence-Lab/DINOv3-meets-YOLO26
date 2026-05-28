"""
batch_size=16
im_size=800
"""
import config as cfg
from datetime import datetime
import ultralytics
from ultralytics import YOLO, nn
import yaml
from os.path import join
import shutil
import platform
import os
import torch
import time
import sys

sys.path.insert(0, r'D:\BoyangDeng\Detection\ultralytics')
sys.path.insert(0, r'D:\BoyangDeng\FoundationModel\dinov3')

cfg.is_val = False
print = cfg.log_xalg

current_datetime = datetime.now()

sys_name = platform.system()

target_name = cfg.target_name

single_cls = False
max_det = cfg.max_det

config_file_dir = r'D:\BoyangDeng\Detection\ultralytics_yolov8\ultralytics\yolo\data\datasets'
# config_file_dir = r'D:\BoyangDeng\Detection\ultralytics\ultralytics\cfg\datasets'

model_dir_pretrained = r'D:\BoyangDeng\Detection\ultralytics\pretrained'
save_period = -1

workers = 0
if target_name == 'weed_10_to_2025':
    data_cfg = join(config_file_dir, 'weed_10_to_2025.yaml')
if target_name == 'COCO':
    data_cfg = join(config_file_dir, 'COCO.yaml')


with open(data_cfg, 'r', encoding='UTF-8') as file:
    data_info = yaml.safe_load(file)
data_train = data_info['train']
data_val = data_info['val']

model_name_list = None
resume = False
is_finetunning = False
if is_finetunning:
    warmup_bias_lrs = [0.01, ]
    lr0s = [0.001, ]
else:
    warmup_bias_lrs = [0.1, ]
    lr0s = [0.01, ]
lrfs = [0.01, ]
warmup_epochs = [3, ]
# MuSGD SGD
optimizers = ['SGD']
model_names = ['yolo26l']
# model_names = ['yolov10l']
# model_names = ['yolov11l']
# config_paths = ['yolov10l.yaml']
# config_paths = ['yolo11l.yaml']
# config_paths = ['yolo26l.yaml']                                                                                                       

# config_paths = ['yolo26l_v3.yaml']
config_paths = ['yolo26-dinov3_v3.yaml']
# config_paths = ['yolo26-dinov3STAs_v3.yaml']
# config_paths = ['yolo26-dinov3_dual_v3.yaml']
# config_paths = ['yolo26-dinov3_dual_v5.yaml']
# config_paths = ['yolo26-dinov3STAs_dual_v5.yaml']
# epochs = [68]
epochs = [50]
close_mosaic = min(int(epochs[-1] * 0.2), 10)
imgsz = 800
max_det = cfg.max_det
batch = 8
if target_name == 'COCO':
    imgsz = 640
    epochs = [60]
    max_det = 300

model_dirs = {}
run_idx = 0
max_idx = len(model_names)
use_same_hyper = True
while run_idx < max_idx:
    if use_same_hyper:
        hyper_index = 0
    else:
        hyper_index = run_idx

    lr0 = lr0s[hyper_index]
    lrf = lrfs[hyper_index]
    warmup_epoch = warmup_epochs[hyper_index]
    warmup_bias_lr = warmup_bias_lrs[hyper_index]
    optimizer = optimizers[hyper_index]
    epoch = epochs[hyper_index]

    model_name = model_names[run_idx]
    config_path = config_paths[run_idx]
    
    resume = False
    model_dirs[hyper_index] = model_dir_pretrained
    if cfg.use_pretrained_weights:
        resume = True
        save_dir = r'D:\BoyangDeng\Detection\ultralytics\runs\detect\yolo26-dinov3_dual_v3.yaml_68epochs_800_train_data_lettuce_corrected_seed_42_val_data_lettuce_corrected_seed_42_20260204_015707'
        model_dirs[hyper_index] = os.path.join(save_dir, 'weights')
        if resume:
            model_name = 'last'
        else:
            model_name = 'best'
        # model_name = 'xxx'
        save_period = -1
        cfg.transfer_weights = False

    model_dir = model_dirs[hyper_index]

    subfix = ''
    if cfg.is_debug:
        subfix += '_debug'
        workers = 0
        batch = 2

    if cfg.use_date:
        formatted_time = current_datetime.strftime("%Y%m%d_%H%M%S")
        subfix += '_'+formatted_time
    pretrained_model_name = model_dirs[hyper_index].strip(os.sep).split(os.sep)[-2]
    if pretrained_model_name == 'ultralytics':
        pretrained_model_name = ''

    if not resume:
        if cfg.use_custom_model:
            save_dir = f'./runs/detect/{config_path}_{epochs[0]}epochs_{imgsz}_{data_train}_{data_val}'+subfix
        else:
            save_dir = f'./runs/detect/{model_name}_{epochs[0]}epochs_{imgsz}_{data_train}_{data_val}'+subfix
        os.makedirs(save_dir, exist_ok=True)

    cfg.log_path = os.path.join(save_dir, 'log.txt')

    print(ultralytics.__version__)
    print('resume:', resume)
    print('model_name:', model_name)
    print('save_dir:', save_dir)
    
    cfg.log_cfg(cfg)

    print('cfg.train_roi:', cfg.train_roi)

    print('lr0:', lr0)
    print('lrf:', lrf)
    print('warmup_epoch:', warmup_epoch)
    print('warmup_bias_lr:', warmup_bias_lr)
    print('optimizer:', optimizer)
    print('epoch:', epoch)
    print('batch:', batch)
    print('single_cls:', single_cls)
    print('max_det:', max_det)
    print('imgsz:', imgsz)

    project = save_dir

    t0 = time.time()
    model_path = os.path.join(model_dir, model_name+'.pt')
    print('pretained model_path:', model_path)
    assert os.path.exists(model_path), model_path

    def transfer_yolo_weights(model_path, config_path, transfer_weights, output_path="yolo26-dinov3-init.pt"):
        # 1. Load the pre-trained YOLO26 model (The source for the HEAD)
        model_default = YOLO(model_path)
        default_weights = model_default.model.state_dict()
        if not cfg.use_custom_model:
            return model_default, None
        # 2. Initialize the custom model with DINOv3 backbone (The source for the BACKBONE)
        # This model will have its backbone randomly initialized or 
        # loaded from a DINOv3 checkpoint if specified in the YAML.
        model_custom = YOLO(config_path)
        custom_state_dict = model_custom.model.state_dict()
        if not transfer_weights:
            return model_default, model_custom
        print("--- Transferring Default Head Weights to Custom Architecture ---")

        # Define the source boundary (Backbone ends at 10 in yolo26l.txt)
        # BACKBONE_END_INDEX = 10 
        # BACKBONE_END_INDEX = 8

        # Define the shift (Default Layer 11 becomes Custom Layer 6)
        # ViT only
        # LAYER_OFFSET = -5 
        if 'dual' not in config_path:
            layer_idx_map_dict = {
                9: 4,
                10: 5,
                11: 6,
                12: 7,
                13: 8,
                14: 9,
                15: 10,
                16: 11,
                17: 12,
                18: 13,
                19: 14,
                20: 15,
                21: 16,
                22: 17,
                23: 18,
            }
        else:
            # Dual
            # LAYER_OFFSET = 12
            layer_idx_map_dict = {
                0: 7,
                1: 8,
                2: 9,
                3: 10,
                4: 11,
                5: 12,
                6: 13,
                7: 14,
                8: 15,
                9: 16,
                10: 17,

                11: 24,
                12: 25,
                13: 26,
                14: 27,
                15: 28,
                16: 29,
                17: 30,
                18: 31,
                19: 32,
                20: 33,
                21: 34,
                22: 35,
                23: 36,
            }
       
        print("--- Starting Robust Head Weight Transfer ---")
        transferred_count = 0

        for key, value in default_weights.items():
            # Split the key to find the layer index (e.g., 'model.11.cv1.conv.weight')
            parts = key.split('.')
            
            # Standard Ultralytics keys have the index at parts[1] or parts[2]
            # Check if the key belongs to the model layers
            if len(parts) > 1 and parts[1].isdigit():
                layer_num = int(parts[1])
                if layer_num in layer_idx_map_dict:
                    layer_num_new = layer_idx_map_dict[layer_num]
                # if layer_num > BACKBONE_END_INDEX:
                #     layer_num_new = layer_num + LAYER_OFFSET
                    
                    # Construct the new key by replacing only the specific index part
                    # This is safer than key.replace()
                    parts_new = list(parts)
                    parts_new[1] = str(layer_num_new)
                    key_new = ".".join(parts_new)
                    
                    if key_new in custom_state_dict:
                        # Shape compatibility check
                        if custom_state_dict[key_new].shape == value.shape:
                            custom_state_dict[key_new] = value
                            transferred_count += 1
                        else:
                            print(f"Shape Mismatch (Skipped): {key} -> {key_new}, {value.shape} -> {custom_state_dict[key_new].shape}")
                    else:
                        print(f"Layer index {layer_num_new}: {key_new} not found in custom model for key: {key}")

        # Load the updated state_dict into the custom model
        model_custom.model.load_state_dict(custom_state_dict, strict=False)
        print(f"--- Success: Transferred {transferred_count} head parameters ---")
        # 4. Save the hybrid model
        model_custom.save("./pretrained/yolo26_dinov3_hybrid.pt")
        print("\nHybrid model saved. Backbone: DINOv3 | Head: YOLO26 Default")
        return model_default, model_custom
    
    if cfg.use_pretrained_weights:
        model_custom = YOLO(model_path)
    else:
        model_default, model_custom = transfer_yolo_weights(model_path, config_path, transfer_weights=cfg.transfer_weights)
    # # Train with the DINOv3 part (Index 0) frozen
    # model.train(data="coco8.yaml", epochs=100, optimizer="MuSGD", lr0=0.001, freeze=1)
    # freeze=[11, 12, 13, 14],
    if cfg.use_custom_model:
        model = model_custom
        if 'dual' in config_path:
            freeze = 2
        elif 'dinov3STAs' in config_path:
            freeze = 0
        elif 'dinov3' in config_path:
            freeze = 1
        else:
            freeze = 0
    else:
        model = model_default
        freeze = 0

    if cfg.no_freeze:
        freeze = 0

    if cfg.partial_epoch_num_freeze:
        cfg.partial_epoch_num = round(epochs[-1]/2)
        print('cfg.partial_epoch_num:', cfg.partial_epoch_num)
        freeze = 0

    print('freeze:', freeze)

    if resume:
        model.ckpt_path=model_path

    # model = model_default
    # # Verify frozen parameters
    # for name, param in model.model.named_parameters():
    #     if "model.0." in name:  # Index 0 is our DINOv3 backbone
    #         print(f"{name} is frozen: {not param.requires_grad}")

    # model.model.yaml['channels'] = 4
    if data_info['channels'] == 4:
        from ultralytics.nn.tasks import parse_model
        from copy import deepcopy
        model.model.model, model.model.save = parse_model(deepcopy(model.model.yaml), ch=4)
        print(f"First conv layer: {model.model.model[0].conv}")
        # If it still shows 3 channels, manually modify it
        if model.model.model[0].conv.in_channels != 4:
            conv = model.model.model[0].conv
            model.model.model[0].conv = nn.Conv2d(
                in_channels=4,
                out_channels=conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding
            )
            print(f"Modified first conv layer: {model.model.model[0].conv}")
    
    results = model.train(data=data_cfg,
                          epochs=epoch,
                          imgsz=imgsz,
                          rect=cfg.rect,
                          workers=workers,
                          lr0=lr0, lrf=lrf,
                          warmup_bias_lr=warmup_bias_lr, warmup_epochs=warmup_epoch,
                          optimizer=optimizer, batch=batch, 
                          close_mosaic=close_mosaic,
                          save_dir=save_dir,
                          project=project,
                          single_cls=single_cls,
                          max_det=max_det,
                          seed=0,
                          resume=resume,
                          save_period=save_period,
                          freeze=freeze,
                          )
    t1 = time.time()
    used_time_txt = f"used time (minute): {round((t1 - t0) / 60.0, 2)}", 
    print(used_time_txt)
    del model
    torch.cuda.empty_cache()
    run_idx += 1
    text_emial = f'{config_path} {model_names} {used_time_txt}'
    cfg.notify_by_email(text=config_path)
