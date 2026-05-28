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
"""
use_mean_std_preprocess / use_mean_std_preprocess_along_YOLOdefault = True / False
"""
model_dir_root=r"runs\detect\yolo26-dinov3_v3.yaml_68epochs_800_train_data_lettuce_corrected_seed_0_val_data_lettuce_corrected_seed_0_20260213_084544"
# model_dir_root=r"runs\detect\yolo26l_v3.yaml_68epochs_800_train_data_lettuce_corrected_seed_0_val_data_lettuce_corrected_seed_0_20260203_185435"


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

save_dir = os.path.join('./runs/detect', 'test_'+data_info['val']+'_'+ os.path.split(model_dir_root)[1])
print('save_dir:', save_dir)

cfg.log_cfg(cfg)

conf=cfg.val_bbox_conf
iou = cfg.val_nms_iou
verbose = cfg.verbose


def list_dir(path, list_name, extension, return_names=False):
    for file in os.listdir(path):
        file_path = os.path.join(path, file)
        if os.path.isdir(file_path):
            list_dir(file_path, list_name, extension)
        else:
            if file_path.endswith(extension):
                if return_names:
                    list_name.append(file)
                else:
                    list_name.append(file_path)
    try:
        list_name = sorted(list_name)
    except Exception as e:
        print(e)
    return list_name

model = YOLO(model_path)

model.model.names = data_info['names']
cfg.label_idx_names = data_info['names']
batch = 1
conf = 0.25

data_dir =r'D:\Dataset\WeedData\WeedData2025\test_data_lettuce_corrected_seed_0'
data_dir =r'D:\Dataset\WeedData\WeedData2024\seed_0_300_corrected'
data_dir =r'D:\Dataset\WeedData\weed_10_species_2021_to_2023\test2017_300_corrected'
im_paths = list_dir(data_dir, [], '.jpg')
for im_path in im_paths:
    # results = model.val(data=data_cfg, workers=0, batch=batch, conf=conf, iou=iou, verbose=verbose, project=save_dir, save_json=True, save=True, plots=True)
    results = model.predict(source=im_path, workers=0, save=True, batch=batch, conf=conf, iou=iou, max_det=cfg.max_det, verbose=verbose, project=save_dir, show_labels=True, exist_ok=True)