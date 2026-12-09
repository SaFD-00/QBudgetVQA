"""Render two development examples from recorded predictions and source images."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def draw_panel(canvas, image, frame, position, title, bbox=None):
    left, top, width, height = position
    view = image.crop(frame)
    rendered = ImageOps.contain(view, (width, height))
    x = left + (width - rendered.width) // 2
    y = top + (height - rendered.height) // 2
    canvas.paste(rendered, (x, y))
    draw = ImageDraw.Draw(canvas)
    if bbox is not None:
        scale = rendered.width / view.width
        box = [x + (bbox[0] - frame[0]) * scale, y + (bbox[1] - frame[1]) * scale,
               x + (bbox[2] - frame[0]) * scale, y + (bbox[3] - frame[1]) * scale]
        draw.rectangle(box, outline="#d6293e", width=3)
    font = ImageFont.truetype(str(ROOT / "reports/fonts/NanumGothic-Regular.ttf"), 20)
    draw.text((left + 5, 10), title, font=font, fill="#26334b")


def main():
    labels = {row["instance_id"]: row for row in load(ROOT / "data/hrbench/manifest.jsonl")}
    global_rows = {row["instance_id"]: row for row in load(ROOT / "runs/dev/baseline_global_4k/merged.jsonl")}
    crop_rows = {row["instance_id"]: row for row in load(ROOT / "runs/dev/fixed_crop_4k/merged.jsonl")}
    examples = [
        ("improvement", "1a456fcb74f57ad4c8c076e8dcdf0cd5c03b5d8be32991737a3cb9f4bd2b2ba5",
         "번호판 지역 관찰의 성공",
         "차량과 번호판을 포함한 원본 crop에서 V-223-LV를 읽어 정답 D를 선택했다. "
         "global-only의 A(V-224-LV)에서 정답으로 바뀐 개발 사례다. 확대 관찰이 유용할 수 있음을 보여주지만 전체 평균의 개선을 뜻하지는 않는다."),
        ("regression", "4658313409094e9bd9026c851b2871b65d98e0e01c6039889159862b3ec75297",
         "질문 대상 선택의 실패",
         "질문은 여자아이의 상의 색을 묻지만 선택된 crop은 파란 상의의 남성을 중심으로 잡고 여자아이를 충분히 포함하지 않았다. "
         "global-only의 정답 D(Pink)가 crop Reader에서 C(Blue)로 바뀌어 위치 선택 오류가 지역 확대의 이득을 상쇄한 사례다."),
    ]
    records = []
    destination = ROOT / "reports/figures"
    destination.mkdir(parents=True, exist_ok=True)
    for number, (kind, identifier, title, analysis) in enumerate(examples, 1):
        label, baseline, crop = labels[identifier], global_rows[identifier], crop_rows[identifier]
        expected = label["answer"]
        assert label["split"] == "dev" and crop["metadata"]["observation_mode"] == "guided_crops"
        assert (crop["answer"] == expected and baseline["answer"] != expected) if kind == "improvement" else (crop["answer"] != expected and baseline["answer"] == expected)
        box = tuple(crop["metadata"]["crop_boxes"][0])
        with Image.open(ROOT / "data/hrbench" / label["image_path"]) as source:
            image = source.convert("RGB")
        center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        frame_w, frame_h = (box[2] - box[0]) * 3, (box[3] - box[1]) * 3
        context = (max(0, round(center_x - frame_w / 2)), max(0, round(center_y - frame_h / 2)),
                   min(image.width, round(center_x + frame_w / 2)), min(image.height, round(center_y + frame_h / 2)))
        canvas = Image.new("RGB", (1200, 410), "white")
        draw_panel(canvas, image, (0, 0, image.width, image.height), (0, 42, 390, 360), "Original overview", box)
        draw_panel(canvas, image, context, (405, 42, 390, 360), "Context (illustration)", box)
        draw_panel(canvas, image, box, (810, 42, 390, 360), "Qwen reader crop")
        relative = f"reports/figures/case{number}.png"
        canvas.save(ROOT / relative)
        reader_crop = f"reports/figures/case{number}-reader.png"
        image.crop(box).save(ROOT / reader_crop)
        records.append({"kind": kind, "budget": 4096, "title": title, "question": label["question"],
                        "choices": label["choices"], "correct_answer": expected,
                        "global_answer": baseline["answer"], "crop_answer": crop["answer"],
                        "image": reader_crop, "context_image": relative,
                        "caption": f"실제 Reader crop. 원본 좌표 {list(box)}.",
                        "analysis": analysis, "source_instance_id": identifier, "boxes": [list(box)],
                        "global_visual_tokens": baseline["usage"]["visual_tokens"],
                        "crop_visual_tokens": crop["usage"]["visual_tokens"], "scope": "development"})
    (destination / "cases.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
