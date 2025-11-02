#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

import torch
import numpy as np
import cv2
from slowfast.utils import logging

logger = logging.get_logger(__name__)

class YOLOPredictor:
    """
    Base YOLO Predictor class for object detection.
    """
    def __init__(self, cfg, gpu_id=None):
        """
        Args:
            cfg (CfgNode): configs. Details can be found in
                slowfast/config/defaults.py
            gpu_id (Optional[int]): GPU id.
        """
        self.cfg = cfg
        self.gpu_id = gpu_id
        self.model = None
        self.device = torch.device(
            f"cuda:{gpu_id}" if cfg.NUM_GPUS > 0 and gpu_id is not None else "cpu"
        )
        
    def load_model(self):
        """
        Load the YOLO model weights.
        """
        raise NotImplementedError("load_model() must be implemented in subclass")
    
    def __call__(self, task):
        """
        Return bounding boxes predictions as a tensor.
        Args:
            task (TaskInfo object): task object that contain
                the necessary information for action prediction. (e.g. frames)
        Returns:
            task (TaskInfo object): the same task info object but filled with
                prediction values (a tensor) and the corresponding boxes for
                action detection task.
        """
        if self.model is None:
            self.load_model()
        
        middle_frame = task.frames[len(task.frames) // 2]
        
        # Run inference
        results = self.model(middle_frame)
        
        # Extract human instances (class 0 in COCO)
        pred_boxes = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                # Filter human instances
                human_mask = boxes.cls == 0
                human_boxes = boxes.xyxy[human_mask]
                human_conf = boxes.conf[human_mask]
                
                # Apply confidence threshold
                conf_mask = human_conf >= self.conf_thresh
                filtered_boxes = human_boxes[conf_mask]
                
                if filtered_boxes.numel() > 0:
                    pred_boxes.append(filtered_boxes)
        
        if pred_boxes:
            pred_boxes = torch.cat(pred_boxes, dim=0)
            task.add_bboxes(pred_boxes)
        else:
            task.add_bboxes(torch.empty((0, 4)))
        
        return task

class YOLOv11Predictor(YOLOPredictor):
    """
    YOLOv11 Predictor class for object detection.
    """
    def __init__(self, cfg, gpu_id=None):
        super().__init__(cfg, gpu_id)
        self.conf_thresh = cfg.DEMO.YOLOV11_THRESH
        self.weights = cfg.DEMO.YOLOV11_WEIGHTS
        
    def load_model(self):
        """
        Load YOLOv11 model weights.
        """
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.weights)
            self.model.to(self.device)
            logger.info(f"Loaded YOLOv11 model with weights: {self.weights}")
        except ImportError:
            logger.error("Ultralytics library not found. Please install it with 'pip install ultralytics'")
            raise

class YOLOv11MambaPredictor(YOLOPredictor):
    """
    YOLOv11-Mamba Predictor class for object detection.
    """
    def __init__(self, cfg, gpu_id=None):
        super().__init__(cfg, gpu_id)
        self.conf_thresh = cfg.DEMO.YOLOV11_MAMBA_THRESH
        self.weights = cfg.DEMO.YOLOV11_MAMBA_WEIGHTS
        
    def load_model(self):
        """
        Load YOLOv11-Mamba model weights.
        """
        try:
            # Try to load YOLOv11-Mamba from ultralytics if available
            from ultralytics import YOLO
            self.model = YOLO(self.weights)
            self.model.to(self.device)
            logger.info(f"Loaded YOLOv11-Mamba model with weights: {self.weights}")
        except Exception as e:
            # If ultralytics doesn't support YOLOv11-Mamba, try custom implementation
            logger.warning(f"Failed to load YOLOv11-Mamba from ultralytics: {e}")
            logger.info("Attempting to load custom YOLOv11-Mamba implementation...")
            
            # Placeholder for custom YOLOv11-Mamba implementation
            # You would need to replace this with your actual implementation
            try:
                from custom_yolov11_mamba import YOLOv11Mamba
                self.model = YOLOv11Mamba(self.weights)
                self.model.to(self.device)
                logger.info(f"Loaded custom YOLOv11-Mamba model with weights: {self.weights}")
            except Exception as e2:
                logger.error(f"Failed to load custom YOLOv11-Mamba implementation: {e2}")
                raise