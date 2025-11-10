import cv2, os, argparse, torch
import numpy as np

from config import *
from database.db_handler import setup_database, log_incident, log_frame_metrics
from preprocessing.background_model import create_background_model
from preprocessing.frame_processor import process_frame
from preprocessing.visualization import draw_hud
from models.csrnet_infer import CSRNetInference
from utils.helpers import load_images_from_folder
from models.mall_dataset_loader import MallDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["classical", "csrnet"], default="classical",
                        help="Choose detection mode: 'classical' or 'csrnet'")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to pretrained CSRNet weights (optional)")
    parser.add_argument("--mat_data", action="store_true",
                        help="Use precomputed Mall dataset features (.mat files)")
    args = parser.parse_args()

    # ---  Database Setup ---
    db_conn = setup_database()
    morph_kernel = np.ones(MORPH_KERNEL_SIZE, np.uint8)

    print(f" Running in {args.mode.upper()} mode...")
    img_dir=os.path.join(DATA_FOLDER, "frames")
    # ---  Load Data ---
    if args.mat_data:
        dataset = MallDataset(
            img_dir=img_dir,
            feat_mat_path=os.path.join(DATA_FOLDER, "mall_feat.mat"),
            gt_mat_path=os.path.join(DATA_FOLDER, "mall_gt.mat"),
            roi_mat_path=os.path.join(DATA_FOLDER, "perspective_roi.mat")
        )
        print(f" Loaded Mall dataset with {len(dataset)} samples.")
        data_iter = range(len(dataset))
    else:
        img_paths = load_images_from_folder(img_dir, "jpg")
        if not img_paths:
            print(" No frames found in dataset path.")
            return
        gray_bg_model = None
        data_iter = img_paths[BG_MODEL_FRAMES:]

    # ---  Background Model (for Classical Mode) ---
    if args.mode == "classical":
        if not args.mat_data:
            gray_bg_model = create_background_model(img_paths[:BG_MODEL_FRAMES])
            if gray_bg_model is None:
                print(" Error: Could not build background model.")
                return
        else:
            print("ℹ Skipping background model — using precomputed Mall dataset frames.")

    # ---  CSRNet Setup ---
    if args.mode == "csrnet":
        in_channels = 6 if args.mat_data else 3
        csrnet = CSRNetInference(model_path=args.model_path, in_channels=in_channels)
        print(f" CSRNet initialized with {in_channels} input channels")

    previous_status = "SAFE"

    # --- 5️ Main Processing Loop ---
    for i in data_iter:
        # --- Load Frame ---
        if args.mat_data:
            x, y, img_path = dataset[i]
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Extract feature maps from tensor
            hog_map = x[3].numpy()
            lbp_map = x[4].numpy()
            kp_map = x[5].numpy()
            kp_count = int(np.count_nonzero(kp_map > 0.5))
        else:
            img_path = i if not args.mat_data else img_path
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            hog_map = lbp_map = kp_map = np.zeros(frame.shape[:2], dtype=np.float32)
            kp_count = 0

        orig_frame = frame.copy()

        # ---  Occupancy / Density Estimation ---
        if args.mode == "classical":
            occupancy, mask, heatmap = process_frame(frame, gray_bg_model, morph_kernel)
            predicted_count = occupancy  # for DB consistency
        else:
            feature_maps = {"hog": hog_map, "lbp": lbp_map, "kp": kp_map}
            predicted_count, heatmap = csrnet.predict_density(frame, feature_maps=feature_maps)
            mask = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)

        # ---  Alert Logic ---
        if predicted_count > OCCUPANCY_CRIT_LEVEL:
            status, color = "CRITICAL", (0, 0, 255)
        elif predicted_count > OCCUPANCY_WARN_LEVEL:
            status, color = "WARNING", (0, 255, 255)
        else:
            status, color = "SAFE", (0, 255, 0)

        # --- Log alerts ---
        if status != previous_status and status in ["CRITICAL", "WARNING"]:
            log_incident(db_conn, status, predicted_count)
        previous_status = status

        # ---  Log Frame Metrics ---
        log_frame_metrics(
            db_conn,
            frame_path=img_path,
            occupancy_classical=(predicted_count if args.mode == "classical" else None),
            count_csrnet=(predicted_count if args.mode == "csrnet" else None),
            hog_mean=float(hog_map.mean() if hog_map.size > 0 else 0),
            keypoint_count=kp_count,
            texture_features={"contrast": 0, "homogeneity": 0}  # optional extension
        )

        # ---  Visualization ---
        frame_display = draw_hud(orig_frame, predicted_count, status, color)
        cv2.imshow("CrowdWatch - Live Feed", frame_display)
        cv2.imshow("Density / Mask", heatmap)

        if args.mat_data:
            cv2.imshow("HOG Map", cv2.normalize(hog_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
            cv2.imshow("LBP Map", cv2.normalize(lbp_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
            cv2.imshow("Keypoint Map", cv2.normalize(kp_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ---  Cleanup ---
    db_conn.close()
    cv2.destroyAllWindows()
    print(" Application closed successfully.")


if __name__ == "__main__":
    main()
