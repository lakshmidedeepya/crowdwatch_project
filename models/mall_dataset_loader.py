"""
Mall Dataset Loader for CSRNet Fusion
------------------------------------
Supports:
  - RGB frames from mall_dataset/frames
  - Precomputed features (HOG/LBP/keypoints) from mall_feat.mat
  - Ground-truth crowd counts or density maps from mall_gt.mat
  - Optional ROI mask from perspective_roi.mat

Handles both:
  • Full density maps
  • Count-only annotations (fallback -> uniform pseudo-density)
"""

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from scipy.io import loadmat
from skimage.feature import local_binary_pattern
from scipy.ndimage import gaussian_filter

class MallDataset(Dataset):
    def __init__(self,
                 img_dir: str,
                 feat_mat_path: str,
                 gt_mat_path: str,
                 roi_mat_path: str = None,
                 resize_shape=(512, 512),
                 normalize=True):
        self.img_dir = img_dir
        self.feat_data = loadmat(feat_mat_path)
        self.gt_data = loadmat(gt_mat_path)
        self.roi_data = loadmat(roi_mat_path) if roi_mat_path else None
        self.resize_shape = resize_shape
        self.normalize = normalize

        # Print for debugging
        print(f"mall_gt.mat keys: {list(self.gt_data.keys())}")

        # --- Detect keys dynamically ---
        self.hog_key = self._find_key(self.feat_data, ["hog", "HOG", "hog_features", "x"])
        self.lbp_key = self._find_key(self.feat_data, ["lbp", "LBP", "lbp_features"])
        self.kp_key = self._find_key(self.feat_data, ["keypoints", "kp_map", "interest_points"])
        self.gt_key = self._find_key(self.gt_data,["density", "gt", "ground_truth", "count"])

        # --- Frame setup ---
        self.img_paths = sorted(
            [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".jpg")]
        )
        self.length = min(len(self.img_paths), self.feat_data[self.hog_key].shape[0])

        print(f"✅ Mall Dataset Loaded:")
        print(f"   Frames: {self.length}")
        print(f"   HOG key: {self.hog_key}, LBP key: {self.lbp_key}, KP key: {self.kp_key}")
        print(f"   GT key: {self.gt_key}")

    def _find_key(self, source, possible_keys):
        """Safe key lookup for .mat structures."""
        for key in possible_keys:
            if key in source:
                return key

        # Fallback options
        if "x" in source:
            print(" Using fallback: features found under key 'x'")
            return "x"
        elif "feat" in source:
            print(" Using fallback: features found under key 'feat'")
            return "feat"

        return None

    def __len__(self):
        return self.length
    def _compute_lbp_keypoints(self, frame_gray):
        """Compute LBP and keypoint maps dynamically."""
        # LBP
        lbp = local_binary_pattern(frame_gray, P=8, R=1, method='uniform')
        lbp = (lbp / lbp.max() * 255).astype(np.uint8)

        # ORB keypoints
        orb = cv2.ORB_create(nfeatures=300)
        kp = orb.detect(frame_gray, None)
        kp_map = np.zeros_like(frame_gray, dtype=np.uint8)
        for p in kp:
            x, y = int(p.pt[0]), int(p.pt[1])
            if 0 <= x < frame_gray.shape[1] and 0 <= y < frame_gray.shape[0]:
                kp_map[y, x] = 255

        return lbp, kp_map

    def __getitem__(self, idx):
        # ---- Load RGB ----
        img_path = self.img_paths[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Missing frame: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.resize_shape)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # ---- HOG ----
        if self.hog_key:
            feat_vec = self.feat_data[self.hog_key][idx]
            feat_len = feat_vec.size
            side = int(np.sqrt(feat_len))
            if side * side == feat_len:
                hog_map = feat_vec.reshape(side, side)
            else:
                hog_map = cv2.resize(feat_vec.reshape(-1, 1), (64, 64))
        else:
            hog_map = np.zeros((64, 64), dtype=np.float32)

        # ---- LBP + KP ----
        if self.lbp_key and self.kp_key:
            lbp_map = self.feat_data[self.lbp_key][idx]
            kp_map = self.feat_data[self.kp_key][idx]
        else:
            lbp_map, kp_map = self._compute_lbp_keypoints(gray)

        if self.normalize:
            img = img / 255.0
            hog_map = hog_map / (hog_map.max() + 1e-6)
            lbp_map = lbp_map / (lbp_map.max() + 1e-6)
            kp_map = kp_map / 255.0

        # ---- Ground Truth (pseudo if count only) ----
        if self.gt_key is None:
            gt_map = np.zeros((self.resize_shape[0] // 4, self.resize_shape[1] // 4), dtype=np.float32)
        else:
            gt_data = self.gt_data[self.gt_key]
            if isinstance(gt_data, np.ndarray) and gt_data.ndim <= 2:
                gt_count = float(gt_data.flatten()[idx])
                gt_map = np.ones((self.resize_shape[0] // 4, self.resize_shape[1] // 4), dtype=np.float32)
                gt_map *= gt_count / gt_map.size
                gt_map = gaussian_filter(gt_map, sigma=1)
            else:
                gt_map = gt_data[..., idx]
                gt_map = cv2.resize(gt_map, (self.resize_shape[0] // 4, self.resize_shape[1] // 4))

        # ---- ROI mask (robust handling for MATLAB structs) ----
        if self.roi_data is not None:
            roi_map = None
            try:
                if "roi" in self.roi_data:
                    roi_struct = self.roi_data["roi"]
                    # MATLAB struct -> numpy structured array
                    if isinstance(roi_struct, np.ndarray) and "mask" in roi_struct.dtype.names:
                        roi_map = roi_struct["mask"][0, 0]
                elif "pMapN" in self.roi_data:
                    roi_map = self.roi_data["pMapN"]
            except Exception as e:
                print(f"Warning: could not parse ROI map — {e}")

            if roi_map is not None:
                roi_map = cv2.resize(roi_map.astype(np.float32), gt_map.shape[::-1])
                gt_map *= roi_map


        # ----  Convert to tensors ----
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
        # Upsample HOG, LBP, KP maps to image resolution
        hog_map = cv2.resize(hog_map, self.resize_shape)
        lbp_map = cv2.resize(lbp_map, self.resize_shape)
        kp_map = cv2.resize(kp_map, self.resize_shape)

        hog_t = torch.from_numpy(hog_map).unsqueeze(0).float()
        lbp_t = torch.from_numpy(lbp_map).unsqueeze(0).float()
        kp_t = torch.from_numpy(kp_map).unsqueeze(0).float()

        x = torch.cat([img_t, hog_t, lbp_t, kp_t], dim=0)

        y = torch.from_numpy(gt_map).unsqueeze(0).float()

        if idx == 0:
            print(f" Sample[0]: x={x.shape}, y={y.shape}, gt_sum={y.sum():.2f}")

        return x, y, img_path
