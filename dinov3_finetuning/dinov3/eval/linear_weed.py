# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import json
import logging
import numpy as np
import os
import sys
sys.path.insert(0, r'D:\BoyangDeng\FoundationModel\dinov3')
sys.path.insert(0, '/mnt/d/BoyangDeng/FoundationModel/dinov3')
from dinov3.models import build_model, build_model_from_cfg  # <--- Add this
from dinov3.eval.setup import setup_and_build_model  # <--- Add this
from omegaconf import OmegaConf

from sklearn.metrics import classification_report

os.environ["TORCH_ENABLE_SCALED_MM"] = "0"
os.environ["TORCHDYNAMO_DISABLE"] = "1"       # disable torch.compile / dynamo
os.environ["TORCHINDUCTOR_DISABLE"] = "1"     # optional: disable inductor JIT
os.environ["TORCH_COMPILE_DISABLE"] = "1"  # newer flag, redundant but safe

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import config as cfg


import time
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
# Add these specific scheduler imports
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, OneCycleLR

from omegaconf import MISSING
from torch.nn.parallel import DistributedDataParallel

import dinov3.distributed as distributed
from dinov3.checkpointer import (
    CheckpointRetentionPolicy,
    cleanup_checkpoint,
    find_latest_checkpoint,
    keep_last_n_checkpoints,
)
from dinov3.data import SamplerType, make_data_loader, make_dataset
from dinov3.data.adapters import DatasetWithEnumeratedTargets
from dinov3.data.transforms import (
    CROP_DEFAULT_SIZE,
    RESIZE_DEFAULT_SIZE,
    make_classification_eval_transform,
    make_classification_train_transform,
)
from dinov3.eval.data import create_train_dataset_dict, get_num_classes, pad_multilabel_and_collate
from dinov3.eval.helpers import args_dict_to_dataclass, cli_parser, write_results
from dinov3.eval.metrics import ClassificationMetricType, build_classification_metric
from dinov3.eval.setup import ModelConfig, load_model_and_context
from dinov3.eval.utils import LossType, ModelWithIntermediateLayers, average_metrics, evaluate
from dinov3.eval.utils import save_results as default_save_results_func
from dinov3.logging import MetricLogger, SmoothedValue
from dinov3.run.init import job_context

logger = logging.getLogger("dinov3")

RESULTS_FILENAME = "results-linear.csv"
# Can be several keys, depending on if multiple test sets are chosen and if doing few-shot
MAIN_METRICS = [".*_accuracy(_mean)?"]

# True False
based_on_self_trained_ViT = True
train_main_model_from_scratch = False and based_on_self_trained_ViT
use_yolo = False  and train_main_model_from_scratch # <--- SET THIS TO 
use_vit = not use_yolo and train_main_model_from_scratch


from ultralytics import YOLO  # Make sure to pip install ultralytics


class YOLOBackboneWrapper(nn.Module):
    def __init__(self, model_name='yolov8l.yaml', pretrained=False):
        super().__init__()
        # Load standard YOLO model (e.g., YOLOv8-Large)
        # If you have a custom 'yolo26.yaml', point to that path
        print(f"Loading YOLO backbone: {model_name} (Pretrained: {pretrained})")
        self.yolo = YOLO(model_name) 
        if not pretrained:
            self.yolo.model.apply(self._reset_weights) # Ensure generic initialization

        # Extract the backbone (typically layers 0-9 in YOLOv8)
        # We will just forward pass through the whole model and grab the last feature map
        self.model = self.yolo.model
        
    def _reset_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 1. Run standard YOLO forward pass
        # The ultralytics model returns a list of outputs from different scales.
        # We usually want the deepest (last) one for classification.
        features = self.model(x) 
        
        # Depending on version, features might be a list. Take the last one (lowest res, highest semantic).
        if isinstance(features, list):
            last_feature = features[-1] # Shape: [B, Channels, H, W]
        else:
            last_feature = features

        # 2. Reshape to mimic ViT Tokens
        # Shape: [B, C, H, W] -> [B, C, H*W] -> [B, H*W, C] (Batch, Num_Tokens, Dim)
        B, C, H, W = last_feature.shape
        patch_tokens = last_feature.flatten(2).transpose(1, 2) 
        
        # 3. Create a fake "Class Token" via Global Average Pooling
        class_token = last_feature.mean(dim=(2, 3)) # Shape: [B, C]

        # 4. Return in the list format DINOv3 expects: [(patch_tokens, class_token)]
        # The script creates a list of blocks, we just provide one "final block"
        return [(patch_tokens, class_token)]
    

class OptimizerType(Enum):
    SGD = "sgd"
    ADAMW = "adamw"

    def get_optimizer(self, optim_param_groups):
        if self == OptimizerType.ADAMW:
            optimizer = torch.optim.AdamW(optim_param_groups, weight_decay=0)
        else:
            optimizer = torch.optim.SGD(optim_param_groups, momentum=0.9, weight_decay=0)
        return optimizer


class SchedulerType(Enum):
    COSINE_ANNEALING = "cosine_annealing"
    ONE_CYCLE = "one_cycle"
    WARMUP_COSINE = "warmup_cosine"  # <--- NEW OPTION

    def get_scheduler(self, optimizer, optim_param_groups, epoch_length, epochs, max_iter):
        if self == SchedulerType.ONE_CYCLE:
            lr_list = [optim_param_groups[i]["lr"] for i in range(len(optim_param_groups))]
            scheduler = OneCycleLR(
                optimizer, max_lr=lr_list, steps_per_epoch=epoch_length, epochs=epochs
            )
        elif self == SchedulerType.WARMUP_COSINE:
            # --- NEW LOGIC ---
            # 1. Define Warmup Length (e.g., 5 epochs)
            warmup_epochs = 10
            warmup_iters = warmup_epochs * epoch_length
            
            # 2. Scheduler 1: Linear Warmup (0 -> Target LR)
            scheduler1 = LinearLR(
                optimizer, 
                start_factor=0.001, # Start at 0.1% of target LR
                end_factor=1.0,     # End at 100% of target LR
                total_iters=warmup_iters
            )
            
            # 3. Scheduler 2: Cosine Decay (Target LR -> 0)
            scheduler2 = CosineAnnealingLR(
                optimizer, 
                T_max=(max_iter - warmup_iters), 
                eta_min=0
            )
            
            # 4. Combine them sequentially
            scheduler = SequentialLR(
                optimizer, 
                schedulers=[scheduler1, scheduler2], 
                milestones=[warmup_iters]
            )
        else:
            scheduler = CosineAnnealingLR(optimizer, max_iter, eta_min=0)
        return scheduler


# _DEFAULT_LR_LIST: Tuple[float, ...] = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1)
_DEFAULT_LR_LIST: Tuple[float, ...] = (0.1,)

if train_main_model_from_scratch:
    # Use a single good LR for training from scratch (e.g., 0.001 or 5e-4)
    _DEFAULT_LR_LIST: Tuple[float, ...] = (0.1,)


@dataclass
class TrainConfig:
    dataset: str = MISSING  # train dataset path
    val_dataset: str = MISSING  # val dataset path
    val_metric_type: ClassificationMetricType = ClassificationMetricType.PER_CLASS_ACCURACY
    batch_size: int = 128  # batch size (per GPU)
    # batch_size: int = 100  # batch size (per GPU)
    num_workers: int = 2
    # Linear Head Parameters
    learning_rates: Tuple[float, ...] = _DEFAULT_LR_LIST  # learning rates to grid search
    n_last_blocks_list: Tuple[int] = (1,)  # number of backbone last blocks used for the linear classifier
    loss_type: LossType = LossType.CROSS_ENTROPY
    optimizer_type: OptimizerType = OptimizerType.SGD

    scheduler_type: SchedulerType = SchedulerType.COSINE_ANNEALING
    """
    ViT from sctrach
    use_vit = True
    """
    # scheduler_type: SchedulerType = SchedulerType.WARMUP_COSINE

    # epochs: int = 100  # number of training epochs
    epochs: int = 30  # number of training epochs
    # epoch_length: int = 1250  # length of an epoch in number of iterations
    # epoch_length: int = 100  # length of an epoch in number of iterations
    # epoch_length: int = 3  # 4200 images for training, batch size 128, so 
    epoch_length: int = 47  # 4200 images for training, batch size 128, so 

    save_checkpoint_iterations: int | None = (
        235  # number of iterations between two checkpoint saves (default: one epoch)
    )
    eval_period_iterations: int | None = 235  # number of iterations between two evaluations (default: one epoch)
    checkpoint_retention_policy: CheckpointRetentionPolicy = CheckpointRetentionPolicy.LAST_AND_BEST  # keep checkpoints or not
    resume: bool = False  # whether to resume from existing checkpoints
    classifier_fpath: Optional[str] = None  # path to a file containing pretrained linear classifiers


@dataclass
class EvalConfig:
    test_datasets: Tuple[str, ...] = ()  # additional test dataset paths
    test_metric_types: Tuple[ClassificationMetricType, ...] = ()
    batch_size: int = 256  # batch size (per GPU)
    num_workers: int = 8


@dataclass
class TransformConfig:
    resize_size: int = RESIZE_DEFAULT_SIZE
    crop_size: int = CROP_DEFAULT_SIZE


@dataclass
class FewShotConfig:
    enable: bool = False  # whether to use few-shot evaluation
    k_or_percent: Optional[float] = None  # number of elements or % to take per class
    n_tries: int = 1  # number of tries for few-shot evaluation


@dataclass
class LinearEvalConfig:
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    few_shot: FewShotConfig = field(default_factory=FewShotConfig)
    # save_results: bool = False  # save predictions and targets in the output directory
    save_results: bool = True  
    output_dir: str = ""


def has_ddp_wrapper(m: nn.Module) -> bool:
    return isinstance(m, DistributedDataParallel)


def remove_ddp_wrapper(m: nn.Module) -> nn.Module:
    return m.module if has_ddp_wrapper(m) else m


def create_linear_input(x_tokens_list, use_n_blocks, use_avgpool):
    intermediate_output = x_tokens_list[-use_n_blocks:]
    output = torch.cat([class_token for _, class_token in intermediate_output], dim=-1)
    if use_avgpool:
        output = torch.cat(
            (
                output,
                torch.mean(intermediate_output[-1][0], dim=1),  # patch tokens
            ),
            dim=-1,
        )
        output = output.reshape(output.shape[0], -1)
    return output.float()


class LinearClassifier(nn.Module):
    """Linear layer to train on top of frozen features"""

    def __init__(self, out_dim, use_n_blocks, use_avgpool, num_classes=1000):
        super().__init__()
        self.out_dim = out_dim
        self.use_n_blocks = use_n_blocks
        self.use_avgpool = use_avgpool
        self.num_classes = num_classes
        self.linear = nn.Linear(out_dim, num_classes)
        self.linear.weight.data.normal_(mean=0.0, std=0.01)
        self.linear.bias.data.zero_()

    def forward(self, x_tokens_list):
        output = create_linear_input(x_tokens_list, self.use_n_blocks, self.use_avgpool)
        return self.linear(output)


class AllClassifiers(nn.Module):
    def __init__(self, classifiers_dict):
        super().__init__()
        self.classifiers_dict = nn.ModuleDict()
        self.classifiers_dict.update(classifiers_dict)

    def forward(self, inputs):
        return {k: v.forward(inputs) for k, v in self.classifiers_dict.items()}

    def __len__(self):
        return len(self.classifiers_dict)


class LinearPostprocessor(nn.Module):
    def __init__(self, linear_classifier, class_mapping=None):
        super().__init__()
        self.linear_classifier = linear_classifier
        self.register_buffer("class_mapping", None if class_mapping is None else torch.LongTensor(class_mapping))

    def forward(self, samples, targets):
        preds = self.linear_classifier(samples)
        return {
            "preds": preds[:, self.class_mapping] if self.class_mapping is not None else preds,
            "target": targets,
        }


def scale_lr(learning_rates, batch_size):
    return learning_rates * (batch_size * distributed.get_world_size()) / 256.0


def setup_linear_classifiers(sample_output, n_last_blocks_list, learning_rates, batch_size, num_classes=1000):
    linear_classifiers_dict = nn.ModuleDict()
    optim_param_groups = []
    for n in n_last_blocks_list:
        for avgpool in [True]:
            for _lr in learning_rates:
                lr = scale_lr(_lr, batch_size)
                out_dim = create_linear_input(sample_output, use_n_blocks=n, use_avgpool=avgpool).shape[1]
                linear_classifier = LinearClassifier(
                    out_dim, use_n_blocks=n, use_avgpool=avgpool, num_classes=num_classes
                )
                linear_classifier = linear_classifier.cuda()
                linear_classifiers_dict[
                    f"classifier_{n}_blocks_avgpool_{avgpool}_lr_{lr:.5f}".replace(".", "_")
                ] = linear_classifier
                optim_param_groups.append({"params": linear_classifier.parameters(), "lr": lr})

    linear_classifiers = AllClassifiers(linear_classifiers_dict)
    if distributed.is_enabled():
        linear_classifiers = nn.parallel.DistributedDataParallel(linear_classifiers)

    return linear_classifiers, optim_param_groups


def make_eval_transform(config: TransformConfig):
    if config.resize_size / config.crop_size != 256 / 224:
        logger.warning(
            f"Default resize / crop ratio is 256 / 224, here we have {config.resize_size} / {config.crop_size}"
        )
    transform = make_classification_eval_transform(resize_size=config.resize_size, crop_size=config.crop_size)
    return transform


def make_eval_data_loader(
    *,
    test_dataset_str,
    transform_config,
    batch_size,
    num_workers,
    metric_type,
):
    transform = make_eval_transform(transform_config)
    test_dataset = make_dataset(dataset_str=test_dataset_str, transform=transform)

    class_mapping = None
    if hasattr(test_dataset, "get_imagenet_class_mapping"):
        class_mapping = test_dataset.get_imagenet_class_mapping()

    test_data_loader = make_data_loader(
        dataset=DatasetWithEnumeratedTargets(test_dataset, pad_dataset=True, num_replicas=distributed.get_world_size()),
        batch_size=batch_size,
        num_workers=num_workers,
        # sampler_type=SamplerType.DISTRIBUTED,
        sampler_type=SamplerType.EPOCH,
        drop_last=False,
        shuffle=False,
        persistent_workers=False,
        collate_fn=pad_multilabel_and_collate if metric_type == ClassificationMetricType.ANY_MATCH_ACCURACY else None,
    )
    return test_data_loader, class_mapping


@dataclass
class Evaluator:
    batch_size: int
    num_workers: int
    transform_config: TransformConfig
    dataset_str: str
    metric_type: ClassificationMetricType
    metrics_file_path: str
    training_num_classes: int
    save_results_func: Optional[Callable]

    def __post_init__(self):
        self.data_loader, self.class_mapping = make_eval_data_loader(
            test_dataset_str=self.dataset_str,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            transform_config=self.transform_config,
            metric_type=self.metric_type,
        )
        self.main_metric_name = f"{self.dataset_str}_accuracy"

    @torch.no_grad()
    def _evaluate_linear_classifiers(
        self,
        *,
        feature_model,
        linear_classifiers,
        iteration,
        prefixstring="",
        best_classifier_on_val=None,
        accumulate_results=False,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
        logger.info("running validation !")

        num_classes = len(self.class_mapping) if self.class_mapping is not None else self.training_num_classes
        metric = build_classification_metric(self.metric_type, num_classes=num_classes)
        postprocessors = {
            k: LinearPostprocessor(v, self.class_mapping) for k, v in linear_classifiers.classifiers_dict.items()
        }
        metrics = {k: metric.clone() for k in linear_classifiers.classifiers_dict}

        _, results_dict_temp, accumulated_results = evaluate(
            feature_model,
            self.data_loader,
            postprocessors,
            metrics,
            torch.cuda.current_device(),
            accumulate_results=accumulate_results,
        )
        logger.info("")
        results_dict = {}
        max_accuracy = 0
        best_classifier = ""
        for _, (classifier_string, metric) in enumerate(results_dict_temp.items()):
            logger.info(f"{prefixstring} -- Classifier: {classifier_string} * {metric}")
            accs = metric["top-1"].cpu().numpy()
            ave_acc = round(float(np.mean(accs)), 4)
            if (
                best_classifier_on_val is None and ave_acc > max_accuracy
            ) or classifier_string == best_classifier_on_val:
                max_accuracy = ave_acc
                best_classifier = classifier_string

        results_dict["best_classifier"] = {"name": best_classifier, "accuracy": max_accuracy}
        # , "acc_lettuce": round(float(accs[0]), 4), "acc_weed": round(float(accs[1]), 4)
        logger.info(f"best classifier: {results_dict['best_classifier']}")

        # --- NEW CODE START: PER-CLASS ACCURACY ---
        if accumulated_results is not None and best_classifier in accumulated_results:
            logger.info(f"\n--- Per-Class Performance for {best_classifier} ---")
            
            # 1. Get best predictions and targets
            best_data = accumulated_results[best_classifier]
            preds_raw = best_data["preds"]  # These are logits
            targets = best_data["target"]
            
            # 2. Convert to CPU numpy
            if torch.is_tensor(preds_raw):
                preds = preds_raw.argmax(dim=1).cpu().numpy()
                targets = targets.cpu().numpy()
            else:
                preds = preds_raw
                targets = targets
            
            # 3. Define class names (Adjust these if your dataset is different)
            # Assuming 0=Crop, 1=Weed. If unsure, check your folder structure alphabetical order.
            target_names = ["Lettuce", "Weed"] 
            
            # 4. Print Report
            try:
                report = classification_report(targets, preds, target_names=target_names, digits=4)
                logger.info(f"\n{report}")
            except Exception as e:
                logger.info(f"Could not generate classification report: {e}")
        # --- NEW CODE END ---

        accumulated_best_results = None
        if accumulated_results is not None:
            accumulated_best_results = accumulated_results[best_classifier]

        if distributed.is_main_process():
            with open(self.metrics_file_path, "a") as f:
                f.write(f"iter: {iteration}\n")
                for k, v in results_dict.items():
                    f.write(json.dumps({k: v}) + "\n")
                f.write("\n")

        return results_dict, accumulated_best_results

    def evaluate_and_maybe_save(
        self,
        feature_model,
        linear_classifiers,
        iteration: int,
        best_classifier_on_val: Optional[Any] = None,
        save_filename_suffix: str = "",
        prefixstring: str = "",
    ):
        logger.info(f"Testing on {self.dataset_str}")
        save_results = self.save_results_func is not None
        full_results_dict, accumulated_best_results = self._evaluate_linear_classifiers(
            feature_model=feature_model,
            linear_classifiers=remove_ddp_wrapper(linear_classifiers),
            iteration=iteration,
            prefixstring=prefixstring,
            best_classifier_on_val=best_classifier_on_val,
            accumulate_results=save_results,
        )
        if self.save_results_func is not None:
            save_name = self.dataset_str.split(":")[0]
            self.save_results_func(
                filename_suffix=f"{save_name}{save_filename_suffix}", **accumulated_best_results
            )

        results_dict = {
            self.main_metric_name: 100.0 * full_results_dict["best_classifier"]["accuracy"],
            "best_classifier": full_results_dict["best_classifier"]["name"],
        }
        return results_dict


def make_evaluators(
    eval_config: EvalConfig,
    val_metric_type: ClassificationMetricType,
    val_dataset: str,
    transform_config: TransformConfig,
    metrics_file_path: str,
    training_num_classes: int,
    save_results_func: Optional[Callable],
):
    test_metric_types = eval_config.test_metric_types
    if len(test_metric_types) == 0:
        test_metric_types = (val_metric_type,) * len(eval_config.test_datasets)
    else:
        assert len(test_metric_types) == len(eval_config.test_datasets)
    val_evaluator, *test_evaluators = [
        Evaluator(
            dataset_str=dataset_str,
            batch_size=eval_config.batch_size,
            num_workers=eval_config.num_workers,
            transform_config=transform_config,
            metric_type=metric_type,
            metrics_file_path=metrics_file_path,
            training_num_classes=training_num_classes,
            save_results_func=save_results_func,
        )
        for dataset_str, metric_type in zip(
            (val_dataset,) + tuple(eval_config.test_datasets),
            (val_metric_type,) + tuple(test_metric_types),
        )
    ]
    return val_evaluator, test_evaluators


def setup_linear_training(
    *,
    config: TrainConfig,
    sample_output: torch.Tensor,
    training_num_classes: int,
    checkpoint_output_dir: str,
    feature_model: nn.Module, # <--- 1. Add this argument
):
    linear_classifiers, optim_param_groups = setup_linear_classifiers(
        sample_output,
        config.n_last_blocks_list,
        config.learning_rates,
        config.batch_size,
        training_num_classes,
    )
    if train_main_model_from_scratch:
        # <--- 2. Add Backbone Parameters to Optimizer
        # Note: We use the first learning rate in the list for the backbone. 
        # Ideally, set _DEFAULT_LR_LIST to a single value (e.g., 5e-4 or 1e-4) to avoid conflict.
        # backbone_lr = config.learning_rates[0] * 0.1 # Usually backbone needs smaller LR than head
        backbone_lr = config.learning_rates[0] 
        optim_param_groups.append({
            "params": feature_model.parameters(), 
            "lr": backbone_lr
        })
        # <--- End Change

    max_iter = config.epochs * config.epoch_length
    optimizer = config.optimizer_type.get_optimizer(optim_param_groups=optim_param_groups)
    scheduler = config.scheduler_type.get_scheduler(
        optimizer=optimizer,
        optim_param_groups=optim_param_groups,
        epoch_length=config.epoch_length,
        epochs=config.epochs,
        max_iter=max_iter,
    )
    start_iter = 0
    best_accuracy = -1
    if config.resume and (
        last_checkpoint_dir := find_latest_checkpoint(config.classifier_fpath or checkpoint_output_dir)
    ):
        logger.info(f"Checkpoint found {last_checkpoint_dir}")
        checkpoint = torch.load(last_checkpoint_dir / "checkpoint.pth")
        start_iter = checkpoint.get("iteration", -1) + 1
        best_accuracy = checkpoint.get("best_accuracy", -1)
        linear_classifiers.load_state_dict(checkpoint["linear_classifiers"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    if config.loss_type == LossType.BINARY_CROSS_ENTROPY:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    return (
        linear_classifiers,
        start_iter,
        max_iter,
        criterion,
        optimizer,
        scheduler,
        best_accuracy,
    )


def train_linear_classifiers(
    *,
    feature_model,
    train_dataset,
    train_config: TrainConfig,
    training_num_classes: int,
    val_evaluator: Evaluator,
    checkpoint_output_dir: str,
    autocast_dtype: str,
):
    with torch.autocast("cuda", dtype=autocast_dtype):
        sample = train_dataset[0][0].unsqueeze(0).to(dtype=torch.bfloat16, device="cuda")
        if use_yolo:
            sample_output = feature_model['model'](sample)
            feature_output = feature_model['P5']['P5']
        else:
            sample_output = feature_model(sample)

    if train_main_model_from_scratch:
        # <--- 1. UNFREEZE THE BACKBONE
        if use_yolo:
            feature_model['model'].train() 
            feature_model['model'].requires_grad_(True)
        else:
            feature_model.train() 
            feature_model.requires_grad_(True)

    if use_yolo:
        model = feature_model['model']
    else:
        model = feature_model

    (linear_classifiers, start_iter, max_iter, criterion, optimizer, scheduler, 
    best_accuracy,) = setup_linear_training(
        config=train_config,
        sample_output=sample_output,
        training_num_classes=training_num_classes,
        checkpoint_output_dir=checkpoint_output_dir,
        feature_model=model, # <--- Pass the feature
    )
    checkpoint_period = train_config.save_checkpoint_iterations or train_config.epoch_length
    print('checkpoint_period:', checkpoint_period)
    eval_period = train_config.eval_period_iterations or train_config.epoch_length
    print('eval_period:', eval_period)

    sampler_type = SamplerType.INFINITE
    train_data_loader = make_data_loader(
        dataset=train_dataset,
        batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        shuffle=True,
        seed=0,
        sampler_type=sampler_type,
        sampler_advance=start_iter,
        # drop_last=True,
        drop_last=False,
        persistent_workers=True,
    )

    iteration = start_iter
    logger.info("Starting training from iteration {}".format(start_iter))
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6g}"))
    header = "Training"
    for data, labels in metric_logger.log_every(
        train_data_loader,
        10,
        header,
        max_iter,
        start_iter,
    ):
        data = data.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        if use_yolo:
            model_output = feature_model['model'](data)
            features = feature_model['P5']['P5']
        else:
            features = feature_model(data)
        outputs = linear_classifiers(features)

        if len(labels.shape) > 1:
            labels = labels.float()
        losses = {f"loss_{k}": criterion(v, labels) for k, v in outputs.items()}
        loss = sum(losses.values())

        # compute the gradients
        optimizer.zero_grad()
        loss.backward()

        # step
        optimizer.step()
        scheduler.step()

        if train_main_model_from_scratch:
            # Clip backbone gradients
            if use_yolo:
                torch.nn.utils.clip_grad_norm_(feature_model['model'].parameters(), max_norm=1.0)
            elif use_vit:
                torch.nn.utils.clip_grad_norm_(feature_model.parameters(), max_norm=1.0)
            else:
                torch.nn.utils.clip_grad_norm_(linear_classifiers.parameters(), max_norm=1.0)
                 
        # log
        if iteration % 10 == 0:
            torch.cuda.synchronize()
            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # Checkpointing
        is_last_iteration = (iteration + 1) == max_iter
        is_ckpt_iteration = ((iteration + 1) % checkpoint_period == 0) or is_last_iteration
        if is_ckpt_iteration:
            ckpt_dir = Path(checkpoint_output_dir).expanduser()
            if distributed.is_subgroup_main_process():
                ckpt_sub_dir = "final" if is_last_iteration else str(iteration)
                (ckpt_dir / ckpt_sub_dir).mkdir(parents=True, exist_ok=True)
                checkpoint = {
                    "iteration": iteration,
                    "linear_classifiers": linear_classifiers.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_accuracy": best_accuracy,
                }
                torch.save(checkpoint, ckpt_dir / ckpt_sub_dir / "checkpoint.pth")
                keep_last_n_checkpoints(ckpt_dir, train_config.checkpoint_retention_policy.max_to_keep)

        if eval_period > 0 and (iteration + 1) % eval_period == 0 and iteration != max_iter - 1:
            val_results_dict = val_evaluator.evaluate_and_maybe_save(
                feature_model=model,
                linear_classifiers=linear_classifiers,
                prefixstring=f"ITER: {iteration}",
                iteration=iteration,
            )
            val_accuracy = val_results_dict[val_evaluator.main_metric_name]
            if val_accuracy >= best_accuracy:
                best_accuracy = val_accuracy
                (ckpt_dir / "best").mkdir(parents=True, exist_ok=True)
                checkpoint = {
                    "iteration": iteration,
                    "linear_classifiers": linear_classifiers.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_accuracy": best_accuracy,
                }
                torch.save(checkpoint, ckpt_dir / "best" / "checkpoint.pth")
        if cfg.ddp_is_active():
            torch.distributed.barrier()
        iteration = iteration + 1

    return feature_model, linear_classifiers, iteration


def make_train_transform(config: TransformConfig):
    train_transform = make_classification_train_transform(crop_size=config.crop_size)
    return train_transform


def make_train_dataset(train_dataset: str, transform_config: TransformConfig):
    train_transform = make_train_transform(transform_config)
    return make_dataset(dataset_str=train_dataset, transform=train_transform)


def eval_linear_with_model(*, model: torch.nn.Module, autocast_dtype, config: LinearEvalConfig):
    start = time.time()
    cudnn.benchmark = True

    train_dataset = make_train_dataset(config.train.dataset, config.transform)
    training_num_classes = get_num_classes(train_dataset)
    train_dataset_dict = create_train_dataset_dict(
        train_dataset,
        few_shot_eval=config.few_shot.enable,
        few_shot_k_or_percent=config.few_shot.k_or_percent,
        few_shot_n_tries=config.few_shot.n_tries,
    )
    n_last_blocks = max(config.train.n_last_blocks_list)
    autocast_ctx = partial(torch.autocast, device_type="cuda", enabled=True, dtype=autocast_dtype)

    # --- MODIFICATION: Bypass wrapper for YOLO ---
    if isinstance(model, YOLOBackboneWrapper):
        feature_model = {}
        feature_model["model"] = model # YOLO wrapper already formats output correctly

        # Method 1: Using forward hooks
        features_P5 = {}
        model.model.model[10].register_forward_hook(
            lambda m, i, o: features_P5.update({'P5': o})
        )
        # img = torch.randn(1, 3, 640, 640).to(device='cuda')
        # _ = model(img)
        # p5 = features_P5['P5']  # Shape: [1, C, 20, 20] for 640x640 input
        feature_model['P5'] = features_P5
    else:
        feature_model = ModelWithIntermediateLayers(model, n_last_blocks, autocast_ctx)
    # ---------------------------------------------

    save_results_func = None
    if config.save_results:
        save_results_func = partial(default_save_results_func, output_dir=config.output_dir)

    metrics_file_path = os.path.join(config.output_dir, "results_eval_linear.json")
    val_evaluator, test_evaluators = make_evaluators(
        eval_config=config.eval,
        val_metric_type=config.train.val_metric_type,
        val_dataset=config.train.val_dataset,
        transform_config=config.transform,
        metrics_file_path=metrics_file_path,
        training_num_classes=training_num_classes,
        save_results_func=save_results_func,
    )
    results_dict = {}
    checkpoint_output_dirs: list = []
    for _try in train_dataset_dict.keys():
        if len(train_dataset_dict) > 1:
            checkpoint_output_dir = os.path.join(config.output_dir, f"checkpoints_{_try}")
            save_filename_suffix = f"_{_try}"
        else:
            checkpoint_output_dir = os.path.join(config.output_dir, "checkpoints")
            save_filename_suffix = ""
        os.makedirs(checkpoint_output_dir, exist_ok=True)

        feature_model, linear_classifiers, iteration = train_linear_classifiers(
            feature_model=feature_model,
            train_dataset=train_dataset_dict[_try],
            train_config=config.train,
            training_num_classes=training_num_classes,
            val_evaluator=val_evaluator,
            checkpoint_output_dir=checkpoint_output_dir,
            autocast_dtype=autocast_dtype,
        )
        checkpoint_output_dirs.append(checkpoint_output_dir)
        results_dict[_try] = val_evaluator.evaluate_and_maybe_save(
            feature_model=feature_model,
            linear_classifiers=linear_classifiers,
            iteration=iteration,
            save_filename_suffix=save_filename_suffix,
        )
        for test_evaluator in test_evaluators:
            eval_results_dict = test_evaluator.evaluate_and_maybe_save(
                feature_model=feature_model,
                linear_classifiers=linear_classifiers,
                iteration=iteration,
                best_classifier_on_val=results_dict[_try]["best_classifier"],
                save_filename_suffix=save_filename_suffix,
            )
            results_dict[_try] = {**eval_results_dict, **results_dict[_try]}

    if len(train_dataset_dict) > 1:
        results_dict = average_metrics(results_dict, ignore_keys=["best_classifier"])
    else:
        results_dict = {**results_dict[_try]}

    for checkpoint_output_dir in checkpoint_output_dirs:
        if distributed.is_subgroup_main_process():
            cleanup_checkpoint(checkpoint_output_dir, config.train.checkpoint_retention_policy)

    logger.info("Test Results Dict " + str(results_dict))
    logger.info(f"Linear evaluation done in {int(time.time() - start)}s")
    return results_dict

def check_model(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f" -> Trainable Parameters: {trainable_params:,} / {total_params:,}")

    first_param = next(model.parameters())
    print(f" -> Model Device: {first_param.device}")
    print(f" -> Model Dtype:  {first_param.dtype}")

    print(f" -> Model Mode:   {'TRAINING' if model.training else 'EVAL'}")
    if not model.training:
        print(" -> Model is in EVAL mode. Switching to TRAIN.")
        model.train()

def load_model_from_scratch(model_config: ModelConfig, output_dir: str):
    logger.info("!!! BUILDING MODEL FROM SCRATCH (No Pretrained Weights) !!!")

    # 1. Build the model architecture (It will be on 'meta' device)
    # model = build_model(args)
    model, base_model_context = setup_and_build_model(
        config_file=model_config.config_file,
        pretrained_weights=model_config.pretrained_weights,
        output_dir=output_dir,
    )
    model.to_empty(device="cuda")

    # 4. Initialize Weights (Fill garbage memory with real numbers)
    # We must do this BEFORE converting to BFloat16 to avoid numerical stability issues during init
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    model.apply(init_weights)
    model = model.to(dtype=base_model_context["autocast_dtype"])
    check_model(model)
    return model, base_model_context


def benchmark_launcher(eval_args: dict[str, object]) -> dict[str, Any]:
    """Initialization of distributed and logging are preconditions for this method"""
    dataclass_config, output_dir = args_dict_to_dataclass(eval_args=eval_args, config_dataclass=LinearEvalConfig)

    if use_yolo:
        logger.info("!!! REPLACING DINOV3 WITH YOLO26-LARGE BACKBONE !!!")
        # Initialize YOLO wrapper (adjust 'yolo26l.yaml' to your specific config)
        cfg_dir = '/mnt/d/BoyangDeng/Detection/ultralytics/ultralytics/cfg/models/26'
        model_cfg_path = f"{cfg_dir}/yolo26l_backbone.yaml"
        model = YOLOBackboneWrapper(model_name=model_cfg_path, pretrained=False)
        model = model.cuda()
        
        # Mock context (DINOv3 script expects this dict)
        model_context = {"autocast_dtype": torch.float32} 
    else:
        if train_main_model_from_scratch:
            # NEW CODE:
            model, model_context = load_model_from_scratch(dataclass_config.model, output_dir=output_dir)
        else:
            # Standard DINOv3 loading
            model, model_context = load_model_and_context(dataclass_config.model, output_dir=output_dir)
        # --- MODIFICATION END ---

    results_dict = eval_linear_with_model(
        model=model, config=dataclass_config, autocast_dtype=model_context["autocast_dtype"]
    )
    write_results(results_dict, output_dir, RESULTS_FILENAME)
    return results_dict

def parse_args_str(args_raw):
    args_raw = args_raw.split(' ')
    args = []
    for x in args_raw:
        if len(x.strip()) > 0:
            args.append(x)
    return args


def load_model_inference():
    # 1. Define the model architecture exactly as you trained it
    # (Assuming you used 1 block and avgpool=True based on previous logs)
    linear_classifier = LinearClassifier(out_dim=384, use_n_blocks=1, use_avgpool=True, num_classes=2)

    # 2. Load the weights
    state_dict = torch.load("path/to/checkpoints/best/best_weights_only.pth")

    # 3. Apply weights
    # Note: The state_dict keys might have prefixes like "module." or "classifiers_dict..." 
    # depending on your DistributedDataParallel usage. You might need to adjust keys:
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    linear_classifier.load_state_dict(new_state_dict, strict=False)

    linear_classifier.eval()


def main(argv=None):
    """
    pip install openpyxl

    python ./dinov3/eval/linear_weed.py

    models_github/dinov3_vits16_pretrain_lvd1689m-08c60483.pth

    training_49999
    training_24999
    training_2999

    """
    # load_model_inference()

    # config_name = 'weed_distillation_dinov2_weed_fast_trial1_to_vits_trial1/vits' 
    # config_name = 'weed_pretrain_P_trial15' 
    # config_name = 'weed_pretrain_G_trial15_v5' 
    config_name = 'weed_pretrain_H_trial15_v5' 
    target_dataset = 'test_no_generic_weed'
    if based_on_self_trained_ViT:
        # model_name = 'training_29999'
        # model_name = 'training_49999'
        # model_name = 'training_9999'
        model_name = 'training_4999'
        args_raw = rf'model.config_file={config_name}/config.yaml model.pretrained_weights={config_name}/eval/{model_name}/teacher_checkpoint.pth output_dir=./{config_name}/eval_linear_{model_name}_{target_dataset} train.dataset=ImageNet:split=TRAIN:root=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/img_{target_dataset}:extra=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/extra_{target_dataset} train.val_dataset=ImageNet:split=VAL:root=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/img_{target_dataset}:extra=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/extra_{target_dataset}'
    else:
        # Official model
        model_name = 'dinov3_vits16_pretrain_lvd1689m'
        args_raw = rf'model.config_file={config_name}/config.yaml model.pretrained_weights=models_github/dinov3_vits16_pretrain_lvd1689m-08c60483.pth output_dir=./models_github/eval_linear_{model_name}_{target_dataset} train.dataset=ImageNet:split=TRAIN:root=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/img_{target_dataset}:extra=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/extra_{target_dataset} train.val_dataset=ImageNet:split=VAL:root=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/img_{target_dataset}:extra=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/extra_{target_dataset}'
    
    if train_main_model_from_scratch:
        config_name = 'weed_pretrain_G_trial15' 
        model_name = 'training_scratch'
        args_raw = rf'model.config_file={config_name}/config.yaml output_dir=./{config_name}/eval_linear_{model_name}_{target_dataset} train.dataset=ImageNet:split=TRAIN:root=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/img_{target_dataset}:extra=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/extra_{target_dataset} train.val_dataset=ImageNet:split=VAL:root=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/img_{target_dataset}:extra=/mnt/d/Dataset/WeedData/WeedFoundationData/linear_probing/extra_{target_dataset}'

    argv = parse_args_str(args_raw)

    if argv is None:
        argv = sys.argv[1:]
    eval_args = cli_parser(argv)
    with job_context(output_dir=eval_args["output_dir"]):
        benchmark_launcher(eval_args=eval_args)

    print('model_name:', model_name)
    return 0


if __name__ == "__main__":
    main()
