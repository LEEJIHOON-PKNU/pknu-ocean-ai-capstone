"""물에 빠진 사람 찾기 기준선: 일반 사진으로 배운 AI가 드론 사진 속 사람을 몇 % 찾고,
원본을 조각내 자세히 보면 나아지는지, 높이 날수록 얼마나 놓치는지 본다.
자료: https://huggingface.co/datasets/dronefreak/SeaDronesSee (검증용 사진 120장, 약 300MB를 직접 내려받는다)
실행: 빈 폴더에서  uv run --with ultralytics people_in_water.py
"""
import json
import random
import statistics
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch
from torchvision.ops import nms
from ultralytics import YOLO

BASE = "https://huggingface.co/datasets/dronefreak/SeaDronesSee/resolve/main/data/images/val/shard_000/"
Path("img").mkdir(exist_ok=True)


def fetch(name):
    path = Path("img") / name
    if not path.exists():
        with urllib.request.urlopen(BASE + name, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


def inside_any(box, targets):
    """예측 상자의 중심이 선박/제트스키 상자 안에 들어 있거나 겹침 비율이 0.3 이상인지 확인한다."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for x, y, w, h in targets:
        if (x <= cx <= x + w and y <= cy <= y + h) or overlap(box, (x, y, x + w, y + h)) >= 0.3:
            return True
    return False


photos = []
for line in fetch("metadata.jsonl").read_text().splitlines():
    p = json.loads(line)
    people = [b for b, c in zip(p["objects"]["bbox"], p["objects"]["category"]) if c == "swimmer"]
    vessels = [b for b, c in zip(p["objects"]["bbox"], p["objects"]["category"]) if c in ("boat", "jetski")]
    if people:
        photos.append((p["file_name"], people, vessels, p["altitude_m"]))
level = lambda a: "높이 모름" if a is None else "높이 20m 아래" if a < 20 else "높이 20~60m" if a < 60 else "높이 60m 위"
print("사람이 찍힌 사진", len(photos), "/ 사람 크기 중앙값", round(statistics.median((w * h) ** 0.5 for _, b, _, _ in photos for _, _, w, h in b)), "픽셀")
for group in sorted({level(p[3]) for p in photos}):
    print(" ", group, "사람 크기 중앙값", round(statistics.median((w * h) ** 0.5 for _, b, _, a in photos if level(a) == group for _, _, w, h in b)), "픽셀")

random.seed(0)
picked = random.sample(photos, 120)
with ThreadPoolExecutor(12) as pool:
    files = list(pool.map(lambda p: fetch(p[0]), picked))
model, device = YOLO("yolo11m.pt"), "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"
SIDE, STEP = 1280, 1120  # 조각은 160픽셀씩 겹친다


def look(photo):
    """사람 상자 목록 셋: 사진을 1280픽셀로 줄여 본 것, 원본을 조각내 본 것, 둘을 합친 것."""
    high, wide = photo.shape[:2]
    starts = lambda size: sorted({min(a, max(size - SIDE, 0)) for a in range(0, size, STEP)})
    corners = [(x, y) for y in starts(high) for x in starts(wide)]
    boxes, sure = [], []
    for part, (x, y) in [(photo, (0, 0)), *((photo[y : y + SIDE, x : x + SIDE], (x, y)) for x, y in corners)]:
        found = model.predict(part, imgsz=SIDE, conf=0.25, classes=[0], device=device, verbose=False)[0].boxes
        boxes.append(found.xyxy.cpu() + torch.tensor([x, y, x, y]))
        sure.append(found.conf.cpu())
    keep = lambda b, s: torch.cat(b)[nms(torch.cat(b), torch.cat(s), 0.5)].tolist()
    return keep(boxes[:1], sure[:1]), keep(boxes[1:], sure[1:]), keep(boxes, sure)


ways = ["1280픽셀로 줄여 봄", "원본을 조각내 봄", "둘을 합침"]
false_water, false_vessel, score = Counter(), Counter(), {way: {} for way in ways}
for path, (_, people, vessels, height) in zip(files, picked):
    for way, boxes in zip(ways, look(cv2.imread(str(path)))):
        for x, y, w, h in people:
            size = (w * h) ** 0.5
            match = next((b for b in boxes if overlap(b, (x, y, x + w, y + h)) >= 0.3), None)
            for group in ("모두", "20픽셀 미만" if size < 20 else "20~40픽셀" if size < 40 else "40픽셀 이상", level(height)):
                tally = score[way].setdefault(group, [0, 0])
                tally[0] += match is not None
                tally[1] += 1
            if match:
                boxes.remove(match)
        # 남은 검출 중 보트·제트스키 위 탑승자 추정 검출과 순수 바다 오탐을 구분해 집계한다.
        on_vessel = sum(inside_any(b, vessels) for b in boxes)
        false_vessel[way] += on_vessel
        false_water[way] += len(boxes) - on_vessel
for way in ways:
    total_fp = false_water[way] + false_vessel[way]
    print(f"{way}: 미매칭 검출 {total_fp}번 (순수 바다 오탐 {false_water[way]}번, 선박·제트스키 위 {false_vessel[way]}번), 찾은 사람",
          ", ".join(f"{g} {a}/{b} ({a / b:.0%})" for g, (a, b) in sorted(score[way].items())))
