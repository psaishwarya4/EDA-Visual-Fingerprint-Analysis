from pathlib import Path
import sys

import cv2
import joblib
import numpy as np
import pandas as pd


# Find the main project folder and load the saved Random Forest model.
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "outputs" / "results" / "visual_fingerprint_random_forest.pkl"

FEATURE_NAMES = [
    "avg_red",
    "avg_green",
    "avg_blue",
    "mean_gray",
    "std_gray",
    "edge_density",
    "contour_area",
    "laplacian_variance",
]


def extract_features(image_path):
    """Extract the same eight features used when training the model."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("The image could not be opened. Check the file path.")

    # Average RGB colour values (OpenCV reads images in BGR format).
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    avg_red, avg_green, avg_blue = image_rgb.mean(axis=(0, 1))

    # Grayscale texture features.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_gray = gray.mean()
    std_gray = gray.std()

    # Edge density using the same Canny settings as the notebook.
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.mean(edges > 0)

    # Largest contour area using Otsu thresholding.
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours:
        contour_area = cv2.contourArea(
            max(contours, key=cv2.contourArea)
        )
    else:
        contour_area = 0.0

    # Laplacian variance.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_variance = laplacian.var()

    values = [
        avg_red,
        avg_green,
        avg_blue,
        mean_gray,
        std_gray,
        edge_density,
        contour_area,
        laplacian_variance,
    ]

    return pd.DataFrame([values], columns=FEATURE_NAMES)


def main():
    if len(sys.argv) < 2:
        print('Usage: python predict_image.py "path_to_image"')
        return

    image_path = Path(sys.argv[1]).expanduser()

    if not image_path.is_file():
        print(f"Image file not found: {image_path}")
        return

    if not MODEL_PATH.is_file():
        print(f"Trained model not found: {MODEL_PATH}")
        return

    model = joblib.load(MODEL_PATH)
    image_features = extract_features(image_path)
    prediction = model.predict(image_features)[0]

    print("\nImage prediction completed!")
    print(f"Predicted category: {prediction.upper()}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(image_features)[0]
        print("\nModel scores (not guaranteed probabilities of correctness):")
        for category, score in sorted(
            zip(model.classes_, probabilities),
            key=lambda item: item[1],
            reverse=True,
        ):
            print(f"{category}: {score * 100:.2f}%")


if __name__ == "__main__":
    main()
