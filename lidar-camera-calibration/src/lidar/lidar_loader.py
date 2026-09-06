from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from frame import Frame  # type: ignore
from lidar.pillarization import Pillarization  # type: ignore


class LidarTrainDataset(Dataset):

    def __init__(self, pillarization: Pillarization, 
                 object_type: str,
                 path_lidar: str,
                 path_calib: str,
                 path_label: str) -> None:
        
        self.pillarization = pillarization
        self.object_type = object_type

        self.path_lidar = path_lidar
        self.path_calib = path_calib
        self.path_label = path_label

        self.frame_ids = sorted(
            path.stem for path in Path(path_lidar).glob("*.bin")
        )

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, index: int) -> dict:

        frame_id = self.frame_ids[index]

        frame = Frame(
            frame_id=frame_id,
            path_img="",  # no need to load image
            path_lidar=self.path_lidar,
            path_calib=self.path_calib,
            path_label=self.path_label,
        )

        aug_pillars, non_empty_coords, pillar_mask = (
            self.pillarization.preprocess(frame=frame)
        )

        frame.load_calibration()
        frame.load_labels()
        
        cls_target, reg_target, yaw_target = (
            self.pillarization.object3d_to_targets(
                objects=frame.objects,
                filter=self.object_type,
                conv_matrix=np.linalg.inv(frame.lidar_to_cam),
            )
        )

        return {
            "frame_id": frame_id,
            "pillars": torch.from_numpy(aug_pillars),
            "pillar_coords": torch.from_numpy(non_empty_coords),
            "pillar_mask": torch.from_numpy(pillar_mask),
            "cls_target": torch.from_numpy(cls_target).unsqueeze(0),
            "reg_target": torch.from_numpy(reg_target),
            "yaw_target": torch.from_numpy(yaw_target),
        }


