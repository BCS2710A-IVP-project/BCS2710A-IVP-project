
import csv
import re
import cv2
from pathlib import Path
from clock_visualization import ClockVisualization

BASE = Path(__file__).resolve().parent
TEST_DIR = BASE / "test"
OUTPUT_FILE = BASE / "submission.csv"
LOG_FILE = BASE / "logs" / "submission_log.txt"

clock = ClockVisualization(LOG_FILE)
clock.save = lambda *args, **kwargs: None
clock.log = lambda *args, **kwargs: None

# Load all test images
image_paths = sorted(
    path for path in TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not image_paths:
    raise RuntimeError("No test images found.")

results = []
failed = []

# Predict the time for each image
for i, path in enumerate(image_paths, start=1):
    print(f"[{i}/{len(image_paths)}] {path.name}", flush=True)
    try:
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError("Cannot read image")

        result = clock.run(image, image_name=path.name)

    except Exception as error:
        print(f"Error: {path.name}: {error}")
        result = None

    # Check the prediction format
    if not isinstance(result, str) or not re.fullmatch(
        r"(0[1-9]|1[0-2]):[0-5][0-9]", result
    ):
        failed.append(path.name)
        result = "12:00"

    results.append([path.name, result])

# Create the Kaggle submission file
with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["ID", "time"])
    writer.writerows(results)

# Display the summary
print("\n--- SUBMISSION SUMMARY ---")
print(f"Total images: {len(results)}")
print(f"Successful detections: {len(results) - len(failed)}")
print(f"Failed detections: {len(failed)}")

for name in failed:
    print(f"Failed: {name}")

print(f"Submission saved to: {OUTPUT_FILE}")
