import cv2
import os
import json
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

# ======================
# Config
# ======================
IMG_DIR = "./tmp/image"
MASK_DIR = "./tmp/masks"
OUT_JSON = "./tmp/masks.json"
SAM_CKPT = "../weights/sam_vit_b_01ec64.pth"

os.makedirs(MASK_DIR, exist_ok=True)

# ======================
# Load SAM
# ======================
sam = sam_model_registry["vit_b"](checkpoint=SAM_CKPT)

sam = sam.cuda()
predictor = SamPredictor(sam)

# ======================
# Load images
# ======================
images = sorted([
    f for f in os.listdir(IMG_DIR)
    if f.endswith(".jpg") or f.endswith(".png")
])

results = {}

# ======================
# Mouse interaction
# ======================
points = []      # [(x, y), ...]
labels = []      # [1 or 0]

def mouse_cb(event, x, y, flags, param):
    global points, labels
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        labels.append(1)   # positive
    elif event == cv2.EVENT_RBUTTONDOWN:
        points.append([x, y])
        labels.append(0)   # negative

# ======================
# Main loop
# ======================
idx = 0
while idx < len(images):
    name = images[idx]
    img = cv2.imread(os.path.join(IMG_DIR, name))
    assert img is not None, name

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    predictor.set_image(img_rgb)

    points = []
    labels = []

    cv2.namedWindow("annotator")
    cv2.setMouseCallback("annotator", mouse_cb)

    while True:
        vis = img.copy()

        # draw points
        for (x, y), lb in zip(points, labels):
            color = (0, 255, 0) if lb == 1 else (0, 0, 255)
            cv2.circle(vis, (x, y), 5, color, -1)

        cv2.putText(
            vis,
            "LMB:+  RMB:-  n:next  r:reset  q:quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("annotator", vis)
        key = cv2.waitKey(20) & 0xFF

        # -------- confirm & run SAM --------
        if key == ord('n') and len(points) > 0:
            pts = np.array(points)
            lbs = np.array(labels)

            masks, scores, _ = predictor.predict(
                point_coords=pts,
                point_labels=lbs,
                multimask_output=False
            )

            mask = (masks[0] * 255).astype(np.uint8)

            mask_name = os.path.splitext(name)[0] + ".png"
            mask_path = os.path.join(MASK_DIR, mask_name)
            cv2.imwrite(mask_path, mask)

            results[name] = {
                "mask": mask_path
            }

            idx += 1
            break

        # -------- reset --------
        elif key == ord('r'):
            points = []
            labels = []

        # -------- quit --------
        elif key == ord('q'):
            idx = len(images)
            break

    cv2.destroyAllWindows()

# ======================
# Save JSON
# ======================
with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)

print(f"Saved masks to {OUT_JSON}")
