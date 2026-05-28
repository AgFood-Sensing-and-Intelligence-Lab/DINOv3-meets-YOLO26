"""
save_txt: False 
not generate "predict" folder when training
"""
# True False
is_debug = False
if is_debug:
    val_epoch_interval = 10
    step_num_per_epoch = 10

use_custom_model = True
use_pretrained_weights = False and use_custom_model

transfer_weights = False
no_freeze = True
partial_epoch_num_freeze = False and no_freeze is False
partial_epoch_num = -1

use_self_trained_ViT = True
use_mean_std_preprocess_along_YOLOdefault = False
use_mean_std_preprocess = True
use_weed_loss = False
weed_loss_weight = 1.0
if use_weed_loss:
    record_each_layer_output = True
    each_layer_output_dict = {}
else:
    record_each_layer_output = False

metric_with_ghost_predictions = False

# DINOv3
DINOv3STAs_use_weed_trained_ViT = False
DINOv3STAs_ViT_path = r'D:\BoyangDeng\FoundationModel\dinov3\models_github\dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
DINOv3STAs_freeze_ViT_only = False
qkv_bias = True
ffn_ratio = 4

def normalize_batch(im, mean_vals=None, std_vals=None, reverse=False):
    """
    Revised for input shape [B, 3, H, W], e.g., [2, 3, 800, 800]
    """
    # 1. Ensure the image is a float and in the [0, 1] range
    # YOLO often provides images in [0, 255] during certain stages
    import torch

    if reverse:
        if len(im.shape) == 3:
            if mean_vals is None:
                mean_vals = torch.tensor([0.485, 0.456, 0.406], device=im.device, dtype=im.dtype).view(3, 1, 1)
            if std_vals is None:
                std_vals = torch.tensor([0.229, 0.224, 0.225], device=im.device, dtype=im.dtype).view(3, 1, 1)
        elif len(im.shape) == 4:
            if mean_vals is None:
                mean_vals = torch.tensor([0.485, 0.456, 0.406], device=im.device, dtype=im.dtype).view(1, 3, 1, 1)
            if std_vals is None:
                std_vals = torch.tensor([0.229, 0.224, 0.225], device=im.device, dtype=im.dtype).view(1, 3, 1, 1)
        return im * std_vals + mean_vals
    else:
        assert len(im.shape) == 4
        if im.max() > 1.0:
            im = im.float() / 255.0
        if im.max() <=1.0 and im.min() >=0:
            # 3. Apply: (x - mean) / std
            # 2. Define ImageNet constants (or your custom DINOv3 values)
            # Shapes are [1, 3, 1, 1] to broadcast across Batch, Height, and Width
            if mean_vals is None:
                mean_vals = torch.tensor([0.485, 0.456, 0.406], device=im.device, dtype=im.dtype).view(1, 3, 1, 1)
            if std_vals is None:
                std_vals = torch.tensor([0.229, 0.224, 0.225], device=im.device, dtype=im.dtype).view(1, 3, 1, 1)
            return (im - mean_vals) / std_vals
        else:
            return im

label_idx_names = {}
merge_labels = False
target_name = 'weed_10_to_2025'
# target_name = 'COCO'
merge_labels_dict = {}
if target_name == 'weed_10_to_2025':
    if merge_labels:
        vegetable_names = ['Radish', 'Turnip', 'Lettuce', 'Cabbage', 'Carrot', 'Onion', 'Beet']
        crop_label_idxes = [43, 28, 44, 33, 40, 41, 39]
        vegetable_names_idx_dict = {}
        for i_veg, vegetable_name in enumerate(vegetable_names):
            vegetable_names_idx_dict[vegetable_name] = crop_label_idxes[i_veg]
        target_veg_idx = vegetable_names_idx_dict['Lettuce']
        target_weed_idx = 29


def modify_label_in_data(labels):
    for one_im_info in labels:
        for i_cls in range(len(one_im_info['cls'])):
            cls_idx = one_im_info['cls'][i_cls][0]
            """
            another way to reassign the labels
            """
            # if cls_idx != target_veg_idx:
            #     one_im_info['cls'][i_cls][0] = target_weed_idx

            if cls_idx in crop_label_idxes:
                # lettuce
                one_im_info['cls'][i_cls][0] = target_veg_idx 
            else:
                one_im_info['cls'][i_cls][0] = target_weed_idx
    return labels

def modify_label_in_validator(preds):
    for i_pred in range(len(preds[0]['cls'])): 
        cls_idx = preds[0]['cls'][i_pred]
        # if cls_idx != target_veg_idx:
        #     preds[0]['cls'][i_pred] = target_weed_idx

        if cls_idx in crop_label_idxes:
            preds[0]['cls'][i_pred] = target_veg_idx
            # preds[0]['cls'][i_pred] = 39
        else:
            preds[0]['cls'][i_pred] = target_weed_idx
    assert preds[0]['cls'][i_pred] == target_veg_idx or preds[0]['cls'][i_pred] == target_weed_idx
    return preds

rect = False
set_rectangle_resort_ims = False

# 3520
max_size = 3520
# 5000 1000
max_det = 1000
val_batch = 2

#consider_exif = False
data_dir = None
data_train = None
data_val = None

is_val = True
use_date = True
if is_debug:
    use_date = False
    # if y.__class__.__name__ == 'IterableSimpleNamespace':
    #     return
verbose = True

train_roi = False

# val_pad = 0.5
val_pad = 0
if is_val:
    max_size = 5000

not_show_label = False and is_val
plot_all_eval_images = False and is_val
plot_each_sku_separately = False and is_val

use_large_label_size = False
#label rect_shape self.batch_shapes
# not work dur to model constrait input size
no_pad_in_plot_im = False

conf_show_percentage = True
use_file_name_as_result_name = True

plot_correct_with_box_size = False
plot_wrong_with_box_size = False

show_recal_per_im = False and is_val
# show certain bboxes
show_uncorrected_detections = False and is_val
test_use_roi_model = False and is_val
compare_original_prediction = False and test_use_roi_model

use_EM_Merger = False and is_val

plot_maturity_rate_and_counting = True and is_val and target_name == 'blueberry_dense'

use_val_bbox_conf = False and is_val
if target_name == 'weed_10_to_2025':
    # default conf=0.25 0.001
    plot_bbox_conf = 0.25
    # default.yaml
    # val_bbox_conf = 0.25
    val_bbox_conf = 0.001
    pred_bbox_conf = 0.001


control_the_conf_t_for_p_and_r = False and is_val
if control_the_conf_t_for_p_and_r:
    controled_the_conf_t = 0.2

val_nms_iou = 0.5

use_color_filter_postprocess = False and is_val
current_im = None
current_im_origin = None
current_im_name = None
current_im_im_base_name = None

test_use_letter_box = False and is_val

test_use_nms_agnostic_for_overlaps = False
roi_model = None
# 256 448 416?
roi_new_shape = 448
use_new_boxes = False and test_use_roi_model
use_update_boxes = False and test_use_roi_model

use_nms_after_roi = False and test_use_roi_model
preds_original = None


update_box_idxes = []
new_box_idxes = []
update_box_precision_per_im = {}
new_box_precision_per_im = {}
update_box_tot_box_num = 0
update_box_tot_correct_box_num = 0
update_box_tot_precision = 0
new_box_tot_box_num = 0
new_box_tot_correct_box_num = 0
new_box_tot_precision = 0

not_consider_boundary_bboxes = False and is_val
if not_consider_boundary_bboxes:
    boundary_margin = 5


def notify_by_email(text=''):
    import win32com.client as win32
    
    try:
        # Try to get existing Outlook instance first
        outlook = win32.GetActiveObject('Outlook.Application')
    except Exception as e:
        # If no instance exists, create a new one
        outlook = win32.Dispatch('Outlook.Application')
    
    mail = outlook.CreateItem(0)  # 0 = olMailItem
    mail.To = 'dengboy1@msu.edu'
    mail.Subject = 'Training Finished'
    mail.HTMLBody = f'<h2>Training Finished {text}</h2>'
    
    # Choose one of these send methods:
    mail.Send()  # Sends immediately (may trigger security prompt)
    # mail.Display()  # Opens draft for review before sending
    
    print("Email sent successfully!")

# cfg.show_image_simple(roi_im[:, :, ::-1])
# cfg.show_image_simple(obj)


def show_image_simple(image, wait=True, name="x"):
    import numpy as np
    import cv2 as cv
    # img = image.cpu().detach().numpy().copy()
    if isinstance(image, np.ndarray):
        features_np = image.copy()
    else:
        # import paddle
        # if isinstance(features, paddle.Tensor):
        #    features_np = features.numpy().copy()
        import torch
        if isinstance(image, torch.Tensor):
            image = image.cpu().detach().numpy().copy()

    print(image.min(), image.max())
    img = cv.normalize(image, None, 0, 255, cv.NORM_MINMAX)
    img = img.astype(np.uint8)
    cv.namedWindow(name, 0)
    cv.imshow(name, img)
    cv.waitKey()
    # image = (image-image.min())/(image.max()-image.min())
    # from matplotlib import pyplot as plt
    # plt.figure()
    # print(image.min(), image.max())
    # plt.imshow(image)
    # plt.show()


"""
target bbox in im
cfg.show_image_with_bbox(img_show, targets=one_im_pred[i_pred:i_pred+1], font_scale=1.5, font_thickness=3, name='target bbox in im')

target bbox in roi
cfg.show_image_with_bbox(np.transpose(roi_lettered_torch.cpu().numpy()[0], (1, 2, 0))[:,:,::-1], targets=original_pred_roi, font_scale=0.8, font_thickness=2, name='target bbox in roi')

roi_preds in roi
cfg.show_image_with_bbox(np.transpose(roi_lettered_torch.cpu().numpy()[0], (1, 2, 0))[:,:,::-1], targets=roi_preds, font_scale=0.5, font_thickness=1, name='roi_preds in roi')

global_preds in roi
cfg.show_image_with_bbox(img_show, targets=in_region_one_im_pred, font_scale=0.5, font_thickness=2, name='global_preds in roi')

the newest new box
cfg.show_image_with_bbox(np.transpose(roi_lettered_torch.cpu().numpy()[0], (1, 2, 0))[:,:,::-1], targets=new_boxes, font_scale=0.8, font_thickness=2, name='the newest new box')

all new_boxes
cfg.show_image_with_bbox(img_show, targets=one_im_new_boxes, font_scale=0.8, font_thickness=2, name='new_boxes'+im_base_name, save =True, show=False)

one_im_update_boxes
cfg.show_image_with_bbox(img_show, targets=one_im_update_boxes, font_scale=0.8, font_thickness=2, name='update_boxes'+im_base_name, save =True, show=False)

plot uncorrected bboxes?
"""

def show_image_with_bbox(x, targets=None, colors=None, label_idx=5, conf_idx=4, use_cxcywh=False, font_scale=0.5, font_thickness=2, name='x', save=False, show=True, rgb2bgr=False):
    import cv2
    import os
    import numpy as np

    tot_bbox_num = 0
    tot_im_num = 0

    tot_im_num += 1

    if isinstance(x, np.ndarray):
        y = x.copy()
    else:
        import torch
        if isinstance(x, torch.Tensor):
            if x.shape[1] == 3:
                x_new = x.permute(0, 2, 3, 1)[0]
                y = x_new.cpu().detach().numpy().copy()
            else:
                y = x.cpu().detach().numpy().copy()
    if len(y.shape) == 4 and y.shape[0] == 1:
        y = y[0]
    if y.max() <= 1.0:
        z = np.zeros(y.shape, dtype=np.float32)
        z = cv2.normalize(y, z, alpha=0, beta=255.0, norm_type=cv2.NORM_MINMAX)
    else:
        z = y
    z = z.astype(np.uint8)
    # print("image range: {} -> {}".format(z.min(), z.max()))
    z = np.ascontiguousarray(z, dtype=np.uint8)
    if targets is not None:
        if type(targets) == list:
            targets_ = targets
        else:
            targets_ = targets.cpu().numpy()
            targets_y = targets_[:, label_idx]

        bbox_num = len(targets_)
        # print("bbox_num: {}".format(bbox_num))
        tot_bbox_num += bbox_num
        for i_y in range(bbox_num):
            sku_id = int(targets_[i_y, label_idx])
            conf = round(targets_[i_y, conf_idx], 2) 
            conf = round(conf*100)
            bbox_start_idx = 0
            bbox_end_idx = 4

            x0, y0, x1, y1 = targets_[i_y, bbox_start_idx:bbox_end_idx]

            if colors is not None:
                color = tuple(colors[sku_id])
            else:
                color = (0, 255, 255)
            thickness = font_thickness
            font_scale = font_scale
            if target_name == 'blueberry_dense':
                if sku_id == 0:
                    sku_id = 'Unblue'
                    color = (204, 255, 229)
                if sku_id == 3:
                    sku_id = 'Blue'
                    color = (255, 128, 0)
            cv2.rectangle(z, (int(x0), int(y0)), (int(x1), int(y1)), color, thickness)
            
            color = (0, 128, 255)
            cv2.putText(z, str(conf)+'%', (int(x0), int(y0)-5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
            # cv2.putText(z, str(sku_id), (int(x0)  + 50, int(y0)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

    # print("tot_bbox_num: {}".format(tot_bbox_num))
    if tot_im_num > 1:
        mean_bbox_num = tot_bbox_num / tot_im_num
        print("mean_bbox_num: {}".format(mean_bbox_num))
    if show:
        if len(z.shape) == 2:
            z = cv2.applyColorMap(z, cv2.COLORMAP_JET)
        elif z.shape[0] == 3:
            z = np.transpose(z, (1, 2, 0))
        cv2.namedWindow(name, 0)
        print(z.shape)
        if rgb2bgr:
            z = z[:, :, ::-1]
        cv2.imshow(name, z)
        cv2.waitKey()
    if save:
        save_dir = r'D:\test'
        if not name.endswith('.jpg'):
            name = name + '.jpg'
        save_path = os.path.join(save_dir, name)
        cv2.imwrite(save_path, z)


log_path = None
def log_xalg(*info, show=True, end=None, overwrite=False):
    global log_path
    import os
    if show:
        if end is not None:
            print(*info, end=end)
        else:
            print(*info)
    if log_path:
        if overwrite or not os.path.exists(log_path):
            f_log = open(log_path, 'w')
        else:
            f_log = open(log_path, 'a')
        print(*info, file=f_log)
        f_log.close()

def log_cfg(cfg):
    for name in dir(cfg):
        # Skip system attributes (those that start with double underscores)
        if not name.startswith("__"):
            value = getattr(cfg, name)
            log_xalg(f"{name} = {value}")


if compare_original_prediction:
    log_xalg('', log_path=r'D:\test\_update_box_precision_per_im.txt', overwrite=True)
    log_xalg('', log_path=r'D:\test\_new_box_precision_per_im.txt', overwrite=True)
    log_xalg('', log_path=r'D:\test\_original_precision_per_im.txt', overwrite=True)
    log_xalg('', log_path=r'D:\test\_optimized_precision_per_im.txt', overwrite=True)


if __name__ == '__main__':
    notify_by_email()