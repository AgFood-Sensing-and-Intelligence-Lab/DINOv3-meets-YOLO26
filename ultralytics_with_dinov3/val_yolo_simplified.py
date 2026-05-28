import os
import torch
#os.environ['CUDA_LAUNCH_BLOCKING']='1'
current_file_path = os.path.abspath(__file__)  
current_file_directory= os.path.dirname(current_file_path)
import platform
import sys
sys_name = platform.system()

from ultralytics import YOLO
sys.path.insert(0, current_file_directory)
# sys.path.insert(0, r'D:\BoyangDeng\Detection\ultralytics\ultralytics\nn\modules')
sys.path.insert(0, r'D:\BoyangDeng\FoundationModel\dinov3')

import yaml
from os.path import join
import config as cfg
print = cfg.log_xalg

target_name = cfg.target_name

model_dir_root=r"runs\detect\yolo26-dinov3_v3.yaml_68epochs_800_train_data_lettuce_corrected_seed_0_val_data_lettuce_corrected_seed_0_20260213_084544"
model_dir = join(model_dir_root, 'weights')

config_file_dir = r'D:\BoyangDeng\Detection\ultralytics_yolov8\ultralytics\yolo\data\datasets'

data_dir_root = join(current_file_directory, r'.\ultralytics\yolo\data\datasets')
if target_name == 'weed_10_to_2025':
    data_cfg = join(config_file_dir, 'weed_10_to_2025_test.yaml')
    # data_cfg = join(config_file_dir, 'weed_10_to_2025.yaml')

with open(data_cfg, 'r', encoding='UTF-8') as file:
    data_info = yaml.safe_load(file)
data_train = data_info['train']
data_val = data_info['val']

model_path = os.path.join(model_dir, 'best.pt')
print('model_path:', model_path)

save_dir = os.path.join('./runs/detect', 'val_'+data_info['val']+'_'+ os.path.split(model_dir_root)[1])
print('save_dir:', save_dir)

cfg.log_cfg(cfg)

conf=cfg.val_bbox_conf
iou = cfg.val_nms_iou
verbose = cfg.verbose

# checkpoint = torch.load(model_path, map_location="cpu")
# old_model_object = checkpoint['model']
# weights = old_model_object.state_dict()

# config_paths = ['yolo26-dinov3.yaml']
# model = YOLO(config_paths[0])
# model.model.load_state_dict(weights)
model = YOLO(model_path)

# Add this line to print detailed parameter info
# model.info(detailed=True)

model.model.names = data_info['names']
cfg.label_idx_names = data_info['names']
batch = 8
# batch = 2
# results = model.val(data=data_cfg, workers=0, batch=batch, verbose=verbose, project=save_dir, save_json=True)
results = model.val(data=data_cfg, workers=0, batch=batch, conf=conf, iou=iou, verbose=verbose, project=save_dir, save_json=True)
