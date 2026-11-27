# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Process rank check for DETR backbone initialization."""
import torch.distributed as dist


def is_main_process():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return True
