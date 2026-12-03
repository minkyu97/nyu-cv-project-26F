"""One comparison image per case of the sample (README, Section 2.5) -> results/cases/<case id>.jpg. CPU only.

Each image shows, with the camera, sighting id, GT label and score written beside each part:
  A  the query: its crop (cut from its GT box like the query crops: 5 % margin, longest side 512 px) and its full frame
     with the GT box drawn
  B  the wrong top-1 sighting: its thumbnail (the crop of its largest box), 4 of its embedding crops evenly spaced over its
     embedding frames, and the full frame of its largest box with the box drawn
  C  the best-ranked correct sighting: its thumbnail, 4 of its embedding crops evenly spaced, and its rank
Frames are decoded from the videos (vehicle_search.search.sighting_frames); crops are cut with vehicle_search.crops.crop.
The images carry no labels of the sample. JPEG quality is lowered until an image is at most MAX_BYTES.

  uv run python case_images.py --index <final S05 index>     # needs results/sample.csv
"""
import argparse
import csv
import io
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import common

WIDTH, MAX_BYTES = 1150, 100_000
CASES = os.path.join(common.OUT, "cases")
FONT = ImageFont.load_default(size=15)
SMALL = ImageFont.load_default(size=13)
BG, INK, GREY = (252, 252, 251), (11, 11, 11), (82, 81, 78)
RED, GREEN, BLUE = (214, 39, 40), (27, 140, 72), (42, 120, 214)  # B, C, A


def read_sample():
    with open(os.path.join(common.OUT, "sample.csv"), newline="") as f:
        return list(csv.DictReader(f))


def frame_rgb(D, cam, frame):
    from vehicle_search import dataset

    f, img = next(dataset.iter_frames(dataset.video_path(D["root"], common.SCENARIO, cam), frame, frame))
    assert f == frame
    return np.ascontiguousarray(img[:, :, ::-1])


def crop(img, box):
    """The crop of the query and index code; a grey tile when a side is below the minimum (crops.crop returns None)."""
    from vehicle_search import crops

    c = crops.crop(img, box, 0.05, 512)
    return np.full((16, 16, 3), 200, np.uint8) if c is None else c


def sighting(D, row):
    """Thumbnail crop and frame number, 4 embedding crops, and the full frame of the largest box."""
    from vehicle_search import crops, search

    idx = D["idx"]
    b = idx.boxes(row)
    big = b[int(np.argmax(b[:, 3] * b[:, 4]))]
    emb = [int(f) for f in idx.sightings[row]["embedding_frames"]]
    pick = [emb[k] for k in np.linspace(0, len(emb) - 1, min(4, len(emb))).round().astype(int)]
    want = sorted(set(pick) | {int(big[0])})
    frames = {f.frame: f for f in search.sighting_frames(idx, row, frames=want, box_color=None, dataset_root=D["root"])}
    thumb = crop(frames[int(big[0])].image, big[1:5])
    strip = [crop(frames[f].image, frames[f].box) for f in sorted(set(pick))]
    full = frames[int(big[0])].image.copy()
    return thumb, int(big[0]), strip, full, big[1:5]


def fit(img, w, h):
    """img resized to fit into w x h (aspect kept), centred on the background."""
    im = Image.fromarray(np.ascontiguousarray(img))
    s = min(w / im.width, h / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (w, h), BG)
    out.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return out


def draw_box(img, box, colour):
    out = np.ascontiguousarray(img).copy()
    x, y, w, h = (float(v) for v in box)
    t = max(3, round(max(out.shape[:2]) / 300))
    cv2.rectangle(out, (round(x), round(y)), (round(x + w), round(y + h)), colour, t)
    return out


def text(d, xy, lines, colour=INK, font=FONT):
    x, y = xy
    for k, line in enumerate(lines):
        d.text((x, y + k * (font.size + 3)), line, fill=colour if k == 0 else GREY, font=font)


def compose(D, case):
    i = int(case["query_index"])
    sid = {s: k for k, s in enumerate(D["sid"])}
    wrow, crow = sid[case["wrong_sighting"]], sid[case["correct_sighting"]]
    qcam, qframe = case["query_camera"], int(case["query_frame"])
    qbox = np.array([float(x) for x in case["query_box"].split()])
    qfull = frame_rgb(D, qcam, qframe)
    qcrop = crop(qfull, qbox)
    w_thumb, w_frame, w_strip, w_full, w_box = sighting(D, wrow)
    c_thumb, c_frame, c_strip, _, _ = sighting(D, crow)
    wl = int(case["wrong_label"])
    W3, H1, HS, H3 = WIDTH // 3, 250, 110, 250
    canvas = Image.new("RGB", (WIDTH, 40 + 56 + H1 + 26 + HS + 30 + H3 + 8), BG)
    d = ImageDraw.Draw(canvas)
    d.text((10, 10), f"Case {case['case_id']}   query {qcam} / vehicle {case['query_vehicle']}", fill=INK, font=ImageFont.load_default(size=18))
    y = 40
    heads = [(BLUE, ["A  query", f"{qcam}, GT vehicle {case['query_vehicle']}, frame {qframe}"]),
             (RED, ["B  wrong top-1 sighting (rank 1)", f"{case['wrong_sighting']}",
                    f"GT: {'vehicle ' + str(wl) if wl >= 0 else 'no GT label'};  score {float(case['wrong_score']):.3f}"]),
             (GREEN, [f"C  best correct sighting (rank {case['correct_rank']})", f"{case['correct_sighting']}",
                      f"GT: vehicle {case['query_vehicle']};  score {float(case['correct_score']):.3f}"])]
    for k, (col, lines) in enumerate(heads):
        d.rectangle((k * W3 + 6, y, k * W3 + 10, y + 50), fill=col)
        text(d, (k * W3 + 16, y), lines, font=SMALL)
    y += 56
    for k, im in enumerate((qcrop, w_thumb, c_thumb)):
        canvas.paste(fit(im, W3 - 12, H1), (k * W3 + 6, y))
    y += H1 + 4
    d.text((W3 + 10, y), "B: 4 of its 10 embedding crops", fill=GREY, font=SMALL)
    d.text((2 * W3 + 10, y), "C: 4 of its 10 embedding crops", fill=GREY, font=SMALL)
    d.text((10, y), "A: query crop (largest GT box)", fill=GREY, font=SMALL)
    y += 22
    sw = (W3 - 12) // 4
    for k0, strip in ((1, w_strip), (2, c_strip)):
        for j, im in enumerate(strip):
            canvas.paste(fit(im, sw - 4, HS), (k0 * W3 + 6 + j * sw, y))
    y += HS + 8
    d.text((10, y), f"A: full frame {qframe} of {qcam}, GT box", fill=GREY, font=SMALL)
    d.text((W3 + 10, y), f"B: full frame {w_frame} of {D['cam'][wrow]}, box of the wrong sighting", fill=GREY, font=SMALL)
    y += 22
    # the query's frame in the left third, the wrong sighting's frame over the remaining width
    canvas.paste(fit(draw_box(qfull, qbox, BLUE), W3 - 12, H3), (6, y))
    canvas.paste(fit(draw_box(w_full, w_box, RED), 2 * W3 - 12, H3), (W3 + 6, y))
    return canvas


def save_jpeg(img, path):
    for q in range(85, 30, -5):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q, optimize=True)
        if buf.tell() <= MAX_BYTES:
            break
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    return q, buf.tell()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--cases", nargs="*", help="only these case ids")
    args = ap.parse_args()
    D = common.load(args.index, with_scores=False)
    os.makedirs(CASES, exist_ok=True)
    for case in read_sample():
        if args.cases and case["case_id"] not in args.cases:
            continue
        q, size = save_jpeg(compose(D, case), os.path.join(CASES, f"{case['case_id']}.jpg"))
        print(case["case_id"], f"quality {q}, {size / 1000:.0f} KB", flush=True)


if __name__ == "__main__":
    main()
