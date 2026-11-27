from typing import Literal

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from .object3d import Object3D
from .object_extractor import ObjectExtractor


class Frame:

    def __init__(self, 
                 frame_id: str,
                 path_img: str,
                 path_lidar: str,
                 path_calib: str,
                 path_label: str) -> None:

        self._frame_id = frame_id
        self._path_img = path_img
        self._path_lidar = path_lidar
        self._path_calib = path_calib
        self._path_label = path_label
        self.objects: list[Object3D] = []

    def load_image(self) -> None:

        self.img = cv2.imread(self._path_img+self._frame_id+'.png')
        self.H, self.W = self.img.shape[:2] #type: ignore
        
    def load_calibration(self) -> None:

        with open(file=self._path_calib+self._frame_id+'.txt', mode='r') as doc:
            lines = doc.readlines()

        p2 = np.array(lines[2].split(':')[1].strip().split(),
                      dtype=np.float32).reshape(3,4)

        r0 = np.array(lines[4].split(':')[1].strip().split(),
                      dtype=np.float32).reshape(3,3)
        r0_rect = np.eye(4, dtype=np.float32) # convert to the same 4x4 rotation matrix
        r0_rect[:3, :3] = r0

        tr = np.array(lines[5].split(':')[1].strip().split(),
                      dtype=np.float32).reshape(3,4)
        tr_velo_to_cam = np.eye(4, dtype=np.float32) # add a homogeneous row to make 4x4
        tr_velo_to_cam[:3, :] = tr

        self.lidar_to_cam = r0_rect @ tr_velo_to_cam
        self.lidar_to_pixels = p2 @ self.lidar_to_cam

    def load_lidar(self) -> None:

        raw_points = np.fromfile(self._path_lidar+self._frame_id+'.bin', dtype=np.float32).reshape(-1, 4)
        self.raw_lidar = raw_points # points x,y,z in lidar coords

    def project_lidar(self) -> None:
        """Projects LIDAR points into camera coordinates."""

        try:

            # convert to image pixels
            pts, reflectance = self.raw_lidar[:, :3], self.raw_lidar[:, 3]
            n = pts.shape[0]
            h_pts = np.hstack([pts, np.ones((n, 1), dtype=np.float32)]) # to homogeneous coordinates
            im_pts = self.lidar_to_pixels @ h_pts.T # (3x4) @ (4, N) -> needs (x,y,z,1) vertically

            u = im_pts[0] / im_pts[2] # back to cartesian
            v = im_pts[1] / im_pts[2]

            # only keep valid points: ahead of vehicle + finite & not NaN
            depth = im_pts[2] # z in camera frame (metres)
            valid = (depth > 0) & (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H) & np.isfinite(reflectance)
            d_v, u_v, v_v, r_v = depth[valid], u[valid], v[valid], reflectance[valid]

            self.transformed_lidar = im_pts # points x,y,z in camera coords
            self.valid_lidar = d_v
            self.u = u_v
            self.v = v_v
            self.r = r_v

        except AttributeError:
            print('The calibration matrix must be loaded before projecting lidar coordinates onto the image.')

    def load_labels(self) -> None:

        extractor = ObjectExtractor(path_label=self._path_label)
        self.objects += extractor.extract(frame_id=self._frame_id)

    def eval_pred(self,
                  k: int,
                  cls_pred: torch.Tensor,
                  reg_pred: torch.Tensor,
                  yaw_pred: torch.Tensor) -> None:

        scores = torch.sigmoid(cls_pred[0, 0])
        k = min(k, scores.numel())
        top_scores, top_indices = torch.topk(scores.flatten(), k)

        objects = []
        cam_to_pixels = self.lidar_to_pixels @ np.linalg.inv(self.lidar_to_cam)

        print(f"Predictions for frame {self._frame_id}:")
        for score, index in zip(top_scores, top_indices):
            row, col = torch.unravel_index(index, scores.shape)

            box = reg_pred[0, :, row, col]
            yaw = torch.atan2(yaw_pred[0, 0, row, col],
                              yaw_pred[0, 1, row, col])
            x, y, z, width, length, height = box.detach().cpu().tolist()
            lidar_yaw = yaw.item()

            loc_cam_h = self.lidar_to_cam @ np.array([x, y, z, 1.], dtype=np.float32)
            loc_cam = loc_cam_h[:3] / loc_cam_h[3]
            rotation_y = -lidar_yaw - np.pi / 2
            rotation_y = (rotation_y + np.pi) % (2 * np.pi) - np.pi
            alpha = rotation_y - np.arctan2(loc_cam[0], loc_cam[2])
            alpha = (alpha + np.pi) % (2 * np.pi) - np.pi

            print(
                f"score={score.item():.4f}, "
                f"cell=(y={row.item()}, x={col.item()}), "
                f"box_xyzwhl={box.cpu().numpy()}, "
                f"yaw={lidar_yaw:.4f}"
            )

            obj = Object3D(frame_id=self._frame_id,
                           type='Car',
                           truncated=0.,
                           occluded=0,
                           alpha=float(alpha),
                           bbox_x1=0.,
                           bbox_y1=0.,
                           bbox_x2=0.,
                           bbox_y2=0.,
                           height=height,
                           width=width,
                           length=length,
                           loc_x=float(loc_cam[0]),
                           loc_y=float(loc_cam[1]),
                           loc_z=float(loc_cam[2]),
                           rotation_y=float(rotation_y))

            corners_cam = obj.corners_3D()
            corners_cam_h = np.vstack(
                [corners_cam, np.ones((1, corners_cam.shape[1]), dtype=np.float32)]
            )
            corners_pixels = cam_to_pixels @ corners_cam_h
            visible = (corners_pixels[2] > 0) & np.isfinite(corners_pixels).all(axis=0)

            if visible.any():
                u = corners_pixels[0, visible] / corners_pixels[2, visible]
                v = corners_pixels[1, visible] / corners_pixels[2, visible]
                if hasattr(self, 'W') and hasattr(self, 'H'):
                    u = np.clip(u, 0, self.W - 1)
                    v = np.clip(v, 0, self.H - 1)

                obj.bbox_x1 = float(u.min())
                obj.bbox_y1 = float(v.min())
                obj.bbox_x2 = float(u.max())
                obj.bbox_y2 = float(v.max())

            objects.append(obj)

        self.objects += objects

    def stats(self):
        print(
            f'Frame ID: {self._frame_id}\n'
            f'Image Resolution: {self.W}x{self.H}\n'
            f'Raw LIDAR: {self.transformed_lidar.shape[1]} points\n'
            f'Filtered LIDAR: {len(self.u)} points\n'
            f'Depth of Raw LIDAR in Camera Coordinates:\n'
            f'\t Min: {self.transformed_lidar.min()} m\n'
            f'\t Max: {self.transformed_lidar.max()} m\n'
            f'\t Median: {np.median(self.valid_lidar)} m'
            )

    def load(self, verbose: bool) -> None:

        self.load_image()
        self.load_calibration()
        self.load_lidar()
        self.project_lidar()
        self.load_labels()

        if verbose:
            self.stats()
    
    def display(self, boxes: bool = True) -> None:

        r_norm = np.clip(self.r, 0, 1)

        colors = cv2.applyColorMap((r_norm * 255).astype(np.uint8), cv2.COLORMAP_JET).reshape(-1, 3)
    
        # draw each point as a filled circle on a copy
        overlay = self.img.copy() #type: ignore

        for i in range(len(self.u)):
            cv2.circle(overlay, (int(self.u[i]), int(self.v[i])),
                    radius=2, color=colors[i].tolist(), thickness=-1)
    
        if boxes: # then draw bounding boxes

            for object in self.objects:
                object.draw_2D(img=overlay)
    
        # blend so points don't fully hide the road scene
        out = cv2.addWeighted(overlay, 0.7, self.img, 0.3, 0) #type: ignore

        cv2.imshow("lidar overlay", out); cv2.waitKey(0)
    
    def plot_bev(self, intensity: Literal["z", "r"], boxes: bool = True) -> None:

        if intensity not in ("z", "r"):
            raise ValueError(f"Unsupported intensity: {intensity!r}")

        x_min, x_max = 0, 50
        y_min, y_max = -25, 25
        plt.xlim((x_min,x_max))
        plt.ylim((y_min,y_max))

        if intensity == 'z':
            plt.scatter(self.raw_lidar[:,0], self.raw_lidar[:,1],
                        s=0.5, c=self.raw_lidar[:,2], cmap='jet')
            plt.colorbar().set_label('Height $z$ (m)')
        else:
            plt.scatter(self.raw_lidar[:,0], self.raw_lidar[:,1],
                        s=0.5, c=self.raw_lidar[:,3], cmap='viridis') # reflectance
            plt.colorbar().set_label('Reflectance $r$')

        plt.xlabel('$x$ (m): ahead of vehicle')
        plt.ylabel('$y$ (m): left/right of vehicle')
        plt.title('LIDAR points (LIDAR coordinate system)\n Vehicle is at the origin.')

        if boxes:

            for object in self.objects:
                corners = object.corners_3D(conv_matrix=np.linalg.inv(self.lidar_to_cam)) # switching to lidar coordinates
                x = corners[0, [0, 1, 2, 3, 0, 4, 5, 6, 7, 4]]
                y = corners[1, [0, 1, 2, 3, 0, 4, 5, 6, 7, 4]]
                plt.plot(x, y, color='blue', linewidth=3.0)

        plt.show()
