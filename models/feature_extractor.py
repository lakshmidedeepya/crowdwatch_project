"""
Feature Extraction Module for CrowdWatch Project
-------------------------------------------------
Combines:
    - HOG (Histogram of Oriented Gradients)
    - Keypoint-based (SIFT / ORB / AKAZE)
    - Texture (LBP / GLCM)

Used for classical feature analysis and fusion with CSRNet deep model.
"""

import cv2
import numpy as np
from typing import Tuple, List, Dict
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops


# --------------------------------------------------------------
# 1. HOG Feature Extractor
# --------------------------------------------------------------

class HOGExtractor:
    """Extract Histogram of Oriented Gradients features."""

    def __init__(self,
                 orientations: int = 9,
                 pixels_per_cell: Tuple[int, int] = (8, 8),
                 cells_per_block: Tuple[int, int] = (2, 2)):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    def extract_hog(self, image: np.ndarray,
                    visualize: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract HOG features and optionally return HOG visualization.

        Returns:
            (features, hog_image) if visualize=True
            (features,) otherwise
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if visualize:
            features, hog_image = hog(
                image,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                visualize=True,
                feature_vector=True,
                block_norm='L2-Hys'
            )
            hog_image = cv2.normalize(hog_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return features, hog_image
        else:
            features = hog(
                image,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                visualize=False,
                feature_vector=True,
                block_norm='L2-Hys'
            )
            return features


# --------------------------------------------------------------
# 2. Keypoint Feature Extractor (ORB / SIFT / AKAZE)
# --------------------------------------------------------------

class KeypointExtractor:
    """Extract keypoint features using SIFT, ORB, or AKAZE."""

    def __init__(self, method: str = 'orb'):
        self.method = method.lower()

        if self.method == 'sift':
            self.detector = cv2.SIFT_create()
        elif self.method == 'orb':
            self.detector = cv2.ORB_create(nfeatures=1000)
        elif self.method == 'akaze':
            self.detector = cv2.AKAZE_create()
        else:
            raise ValueError(f"Unknown keypoint method: {method}")

    def detect_and_compute(self, image: np.ndarray) -> Tuple[list, np.ndarray]:
        """Detect keypoints and compute descriptors."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        return keypoints, descriptors

    def draw_keypoints(self, image: np.ndarray, keypoints: list) -> np.ndarray:
        """Draw keypoints on an image."""
        return cv2.drawKeypoints(
            image, keypoints, None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            color=(0, 255, 0)
        )

    def get_keypoint_count(self, image: np.ndarray) -> int:
        """Return number of detected keypoints."""
        keypoints, _ = self.detect_and_compute(image)
        return len(keypoints)


# --------------------------------------------------------------
# 3. Texture Feature Extractor (LBP + GLCM)
# --------------------------------------------------------------

class TextureExtractor:
    """Extract texture features using LBP and GLCM."""

    def __init__(self, lbp_radius: int = 3):
        self.lbp_radius = lbp_radius
        self.lbp_n_points = 8 * self.lbp_radius

    # ---- LBP ----
    def extract_lbp(self, image: np.ndarray, method: str = 'uniform') -> np.ndarray:
        """Extract Local Binary Pattern image."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(image, self.lbp_n_points, self.lbp_radius, method=method)
        return lbp

    def extract_lbp_histogram(self, image: np.ndarray, bins: int = 256) -> np.ndarray:
        """Extract normalized LBP histogram."""
        lbp = self.extract_lbp(image)
        hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins), density=True)
        return hist

    # ---- GLCM ----
    def extract_glcm_features(self, image: np.ndarray,
                              distances: list = [1, 2, 3],
                              angles: list = [0, np.pi/4, np.pi/2, 3*np.pi/4]) -> Dict[str, float]:
        """
        Extract GLCM features averaged over distances and angles.
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Normalize image to 0–255 range
        image = np.uint8(image * 255 / image.max() if image.max() > 0 else image)

        glcm = graycomatrix(image, distances=distances, angles=angles,
                            levels=256, symmetric=True, normed=True)

        features = {
            'contrast': graycoprops(glcm, 'contrast').flatten(),
            'dissimilarity': graycoprops(glcm, 'dissimilarity').flatten(),
            'homogeneity': graycoprops(glcm, 'homogeneity').flatten(),
            'energy': graycoprops(glcm, 'energy').flatten(),
            'ASM': graycoprops(glcm, 'ASM').flatten(),
            'correlation': graycoprops(glcm, 'correlation').flatten()
        }

        # Average across all distances/angles
        return {k: float(np.mean(v)) for k, v in features.items()}


# --------------------------------------------------------------
# 4. Unified Wrapper (optional)
# --------------------------------------------------------------

class UnifiedFeatureExtractor:
    """
    Combines HOG, Keypoint, and Texture extractors for integrated feature pipeline.
    Returns both visualization maps and numerical summaries.
    """

    def __init__(self):
        self.hog_extractor = HOGExtractor()
        self.kp_extractor = KeypointExtractor(method='orb')
        self.texture_extractor = TextureExtractor()

    def extract_all(self, image: np.ndarray) -> Dict:
        """
        Extracts all features from input image.
        Returns dictionary with visual maps and scalar stats.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # HOG
        _, hog_vis = self.hog_extractor.extract_hog(gray, visualize=True)
        hog_mean = float(np.mean(hog_vis))

        # Keypoints
        keypoints, _ = self.kp_extractor.detect_and_compute(gray)
        kp_count = len(keypoints)
        kp_vis = self.kp_extractor.draw_keypoints(gray, keypoints)

        # Texture
        lbp_img = self.texture_extractor.extract_lbp(gray)
        glcm_feats = self.texture_extractor.extract_glcm_features(gray)
        texture_mean = float(np.mean(lbp_img))

        return {
            "hog_map": hog_vis,
            "hog_mean": hog_mean,
            "keypoints": keypoints,
            "kp_count": kp_count,
            "kp_vis": kp_vis,
            "lbp_map": lbp_img,
            "texture_mean": texture_mean,
            "glcm": glcm_feats
        }
