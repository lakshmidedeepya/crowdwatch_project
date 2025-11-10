import cv2
from utils.helpers import load_images_from_folder

def load_sample_images(dataset_path, n=5):
    """Load a few random samples for quick testing."""
    import random
    img_paths = load_images_from_folder(dataset_path, "jpg")
    random.shuffle(img_paths)
    return [cv2.imread(p) for p in img_paths[:n]]
def show_sample_images(images):
    """Display sample images in a single window."""
    if not images:
        print("No images to display.")
        return
    combined = cv2.hconcat(images)
    cv2.imshow("Sample Images", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows() 