import torch
import cv2
import numpy as np
from models.csrnet_fusion import CSRNet_Fusion

class CSRNetInference:
    def __init__(self, model_path=None, in_channels=3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f" Using device: {self.device}")
        self.model = CSRNet_Fusion(in_channels=in_channels).to(self.device)
        self.model.eval()

        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f" Loaded CSRNet weights from {model_path}")
        else:
            print("Using randomly initialized CSRNet (no pretrained weights found)")

    def predict_density(self, frame, feature_maps=None):
        """
        Predicts crowd density map and returns (predicted_count, heatmap)
        """
        # Preprocess frame
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (512, 512))
        frame = torch.from_numpy(frame.transpose(2,0,1)).float().unsqueeze(0) / 255.0

        # If fusion features provided (HOG, LBP, KP), append them
        if feature_maps:
            hog = torch.from_numpy(feature_maps["hog"]).unsqueeze(0).unsqueeze(0)
            lbp = torch.from_numpy(feature_maps["lbp"]).unsqueeze(0).unsqueeze(0)
            kp  = torch.from_numpy(feature_maps.get("kp", np.zeros_like(feature_maps["hog"]))).unsqueeze(0).unsqueeze(0)
            frame = torch.cat([frame, hog, lbp, kp], dim=1)  # → [1, 6, H, W]

        frame = frame.to(self.device)
        with torch.no_grad():
            density_map = self.model(frame)
            count = float(density_map.sum().item())

        # Convert to visual heatmap
        density_np = density_map.squeeze().cpu().numpy()
        heatmap = cv2.applyColorMap((density_np / density_np.max() * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return count, heatmap
