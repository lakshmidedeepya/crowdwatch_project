import glob, os, random
import cv2

def load_images_from_folder(folder, ext="jpg", limit=None):
    paths = glob.glob(os.path.join(folder, f"*.{ext}"))
    print(f"Found {len(paths)} images in {folder} with extension .{ext}")
    if limit:
        paths = paths[:limit]
    return paths

def show_side_by_side(img1, img2, title1="Original", title2="Processed"):
    """Display two images side by side for visual comparison."""
    combined = cv2.hconcat([img1, img2])
    cv2.imshow(f"{title1} | {title2}", combined)
