import cv2
import os
import json

IMG_DIR = "./tmp/image"  # 你的图像目录
OUT_JSON = "./tmp/bboxes.json"  # 输出的JSON文件路径

images = sorted([
    f for f in os.listdir(IMG_DIR)
    if f.endswith(".jpg") or f.endswith(".png")
])

bboxes = {}
drawing = False
ix, iy = -1, -1
cur_rect = None

def mouse_cb(event, x, y, flags, param):
    global ix, iy, drawing, cur_rect
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        cur_rect = None
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cur_rect = (ix, iy, x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cur_rect = (ix, iy, x, y)

idx = 0
while idx < len(images):
    name = images[idx]
    img = cv2.imread(os.path.join(IMG_DIR, name))
    disp = img.copy()
    cur_rect = None

    cv2.namedWindow("annotator")
    cv2.setMouseCallback("annotator", mouse_cb)

    while True:
        vis = disp.copy()
        if cur_rect is not None:
            x1, y1, x2, y2 = cur_rect
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow("annotator", vis)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('n') and cur_rect is not None:
            x1, y1, x2, y2 = cur_rect
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            bboxes[name] = dict(cx=cx, cy=cy, w=w, h=h)
            idx += 1
            break

        elif key == ord('r'):
            cur_rect = None

        elif key == ord('q'):
            idx = len(images)
            break

    cv2.destroyAllWindows()

with open(OUT_JSON, "w") as f:
    json.dump(bboxes, f, indent=2)

print(f"Saved bbox annotations to {OUT_JSON}")
