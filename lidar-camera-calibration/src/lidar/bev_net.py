from torch import nn

from lidar.bev_backbone import BEVBackbone  #type: ignore
from lidar.pfn import PFNLayer  #type: ignore
from lidar.pillarization import Pillarization  #type: ignore


class PointPillars(nn.Module):

    def __init__(self, pillarization: Pillarization):
        super().__init__()

        self.pillarization = pillarization

        self.pfn = PFNLayer(in_channels=9, out_channels=64)

        self.backbone = BEVBackbone(in_channels=64)

        self.cls_head = nn.Conv2d(128, 1, 1) # Probability for car

        self.reg_head = nn.Conv2d(128, 6, 1) # x,y,z,w,l,h of car

        self.yaw_head = nn.Conv2d(128, 2, 1) # car orientation

    def forward(self, pillars, coords, pillar_mask):

        batch_size, num_pillars, num_points, num_features = pillars.shape

        pillars = pillars.reshape(batch_size * num_pillars,
                                  num_points,
                                  num_features)

        pillar_features = self.pfn(pillars)
        pillar_features = pillar_features.reshape(batch_size, num_pillars, -1)
        pillar_features = pillar_features * pillar_mask.unsqueeze(-1).to(dtype=pillar_features.dtype)

        bev = self.pillarization.scatter_bev(pillar_features, coords)

        features = self.backbone(bev)

        cls = self.cls_head(features)
        reg = self.reg_head(features)
        yaw = self.yaw_head(features)

        return cls, reg, yaw
