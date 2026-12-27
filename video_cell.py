"""폐암 병변 탐지: 성능 평가, 샘플 3장, 결과 영상 생성 (로컬 실행용)

이 파일과 같은 폴더에 둘 것
  best.pt                              학습된 가중치
  Lung-Cancer-Detection-(Model)-1/     data.yaml, valid/, test/ 포함

설치: python -m pip install ultralytics pandas imageio-ffmpeg
실행: python lungca_local.py
다른 위치를 쓰려면: python lungca_local.py --data 폴더 --weights best.pt경로 --out 결과폴더

주의: 실제 환자 영상은 식별정보를 제거한 뒤 사용하고, 기관의 데이터 반출 규정을 확인할 것.
"""
import argparse
import subprocess
import sys
from pathlib import Path

try:
    import cv2
    import imageio_ffmpeg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from ultralytics import YOLO
except ImportError as e:
    sys.exit(f"패키지가 없습니다: {e.name}\n아래 명령으로 설치하세요.\n"
             f'& "{sys.executable}" -m pip install ultralytics pandas imageio-ffmpeg')

# ---------- 설정 ----------
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "Lung-Cancer-Detection-(Model)-1"
WEIGHTS = BASE / "best.pt"
OUT_DIR = BASE / "lungca_outputs"

DATA_VERSION = 1            # Roboflow 데이터셋 버전
RUN_LABEL = "v12m_e3"
IMGSZ = 640
BATCH = 8
CONF = 0.3                  # 예측 화면용 신뢰도 기준 (mAP 계산에는 쓰지 않음)
MATCH_IOU = 0.5             # 정답과 일치로 보는 IoU 기준
SEED = 42
N_SAMPLES = 3
DEVICE = 0 if torch.cuda.is_available() else "cpu"
TARGETS = {"mAP50": 0.80, "Recall": 0.85, "Precision": 0.80}

# 영상 설정
VIDEO_N = 16             # 영상에 넣을 이미지 수
SEC_IMAGE = 1.0          # 박스 없이 원본만 보여주는 시간(초)
SEC_RESULT = 2.5         # 박스와 판정을 보여주는 시간(초)
SHOW_FILENAME = False    # False: Sample 01처럼 표시 (외부 공유용)
FPS = 10
W, H, PANEL = 1280, 720, 520

BG, WHITE, GRAY = (24, 24, 28), (240, 240, 240), (165, 165, 170)   # RGB
GREEN, ORANGE = (0, 230, 90), (255, 165, 0)
STATUS_COLOR = {"Hit": GREEN, "Missed": (255, 85, 85), "Mislocated": (255, 205, 60),
                "False positive": (255, 85, 85), "True negative": GREEN}

IMG_EXT = {".jpg", ".jpeg", ".png"}


# ---------- 로딩 ----------
def read_rgb(path):
    """한글 경로에서도 읽히도록 바이트로 읽어 디코딩."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def list_images(split):
    return sorted(p for p in (DATA_DIR / split / "images").iterdir() if p.suffix.lower() in IMG_EXT)


def label_path(img_path):
    return img_path.parent.parent / "labels" / f"{img_path.stem}.txt"


def parse_yolo_labels(text, w, h):
    """YOLO 라벨을 픽셀 좌표 (x1, y1, x2, y2)로 변환. 다각형 라벨은 외접 박스로 변환."""
    boxes = []
    for line in text.splitlines():
        v = [float(x) for x in line.split()[1:]]
        if len(v) == 4:
            x, y, bw, bh = v
            boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
        elif len(v) >= 6:
            xs, ys = v[0::2], v[1::2]
            boxes.append([min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


# ---------- 파생 ----------
def box_iou(a, b):
    """박스 배열 a(N,4)와 b(M,4)의 IoU 행렬(N,M)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def classify_image(gt, pred, thr):
    """이미지 단위 분류. 병변 중 하나라도 IoU 기준을 넘으면 Hit."""
    if len(gt) == 0:
        return ("False positive" if len(pred) else "True negative"), 0.0
    if len(pred) == 0:
        return "Missed", 0.0
    best = float(box_iou(gt, pred).max())
    return ("Hit" if best >= thr else "Mislocated"), best


def predict_test(model, images):
    """테스트셋 전체를 예측하고 이미지별 표를 반환. stream=True로 메모리 사용을 줄임."""
    rows = []
    stream = model.predict(source=str(images[0].parent.resolve()), imgsz=IMGSZ, conf=CONF, device=DEVICE,
                           stream=True, save=True, save_txt=True, verbose=False,
                           workers=0, project=str(OUT_DIR), name="test_pred")
    for r in stream:
        path = Path(r.path)
        h, w = r.orig_shape
        lp = label_path(path)
        gt = parse_yolo_labels(lp.read_text(encoding="utf-8"), w, h) if lp.exists() else np.empty((0, 4))
        pred = r.boxes.xyxy.cpu().numpy()
        score = r.boxes.conf.cpu().numpy()
        status, iou = classify_image(gt, pred, MATCH_IOU)
        rows.append(dict(image=path.name, path=str(path), label_exists=lp.exists(), n_gt=len(gt),
                         n_pred=len(pred), max_conf=float(score.max()) if len(score) else np.nan,
                         best_iou=iou, status=status, gt=gt, pred=pred, score=score,
                         save_dir=str(r.save_dir)))
    return pd.DataFrame(rows)


# ---------- 집계 ----------
def metrics_row(split, res):
    return {"split": split, "mAP50": res.box.map50, "mAP50-95": res.box.map,
            "Precision": res.box.mp, "Recall": res.box.mr}


def pick_samples(df, n, seed):
    """Hit, Missed, Mislocated 순으로 1장씩 뽑고, 없는 유형은 나머지에서 채움."""
    picked = []
    for s in ["Hit", "Missed", "Mislocated"]:
        pool = df[df["status"] == s]
        if len(pool) and len(picked) < n:
            picked.append(pool.sample(1, random_state=seed).index[0])
    rest = df.drop(index=picked)
    k = min(n - len(picked), len(rest))
    if k > 0:
        picked += list(rest.sample(k, random_state=seed).index)
    return df.loc[picked]


# ---------- 시각화 ----------
def draw_boxes(ax, boxes, color, scores=None):
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=2))
        if scores is not None:
            ax.text(x1, max(y1 - 4, 8), f"{scores[i]:.2f}", color="black", fontsize=8,
                    bbox=dict(fc=color, ec="none", pad=1))


def plot_samples(samples, save_path):
    """행: 샘플 / 열: 원본, 정답, YOLO 예측."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(12.5, 4.3 * len(samples)), squeeze=False)
    for row, (_, s) in zip(axes, samples.iterrows()):
        img = read_rgb(s["path"])
        for ax in row:
            ax.imshow(img)
            ax.axis("off")
        draw_boxes(row[1], s["gt"], "lime")
        draw_boxes(row[2], s["pred"], "orange", s["score"])
        row[0].set_title(s["image"].split(".rf.")[0], fontsize=9)
        row[1].set_title(f"Ground truth (n={s['n_gt']})", fontsize=9)
        row[2].set_title(f"YOLO: {s['status']} (n={s['n_pred']}, IoU={s['best_iou']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_metrics(df, save_path):
    names = ["mAP50", "mAP50-95", "Precision", "Recall"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (_, r) in enumerate(df.iterrows()):
        bars = ax.bar(x + (i - 0.5) * 0.36, [r[n] for n in names], 0.34, label=r["split"])
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
    for j, n in enumerate(names):
        if n in TARGETS:
            ax.hlines(TARGETS[n], j - 0.4, j + 0.4, colors="crimson", linestyles="--",
                      label="target" if j == 0 else None)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.05), ylabel="Score",
           title=f"Detection performance ({RUN_LABEL})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------- 영상 ----------
def pick_proportional(df, n, seed):
    """전체 판정 비율에 맞춰 무작위 추출 (최대 잉여법)."""
    n = min(n, len(df))
    quota = df["status"].value_counts() / len(df) * n
    take = np.floor(quota).astype(int)
    for s in (quota - take).sort_values(ascending=False).index[: n - int(take.sum())]:
        take[s] += 1
    idx = [i for s, k in take.items() for i in df[df["status"] == s].sample(k, random_state=seed).index]
    return df.loc[idx].sample(frac=1, random_state=seed)


def put(img, text, x, y, size=0.7, color=WHITE, bold=1, center=False):
    if center:
        x -= cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, bold)[0][0] // 2
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA)


def panel(path, boxes=(), color=WHITE, scores=None):
    img = read_rgb(path)
    k = PANEL / max(img.shape[:2])
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((PANEL, PANEL, 3), np.uint8)
    h, w = min(img.shape[0], PANEL), min(img.shape[1], PANEL)
    oy, ox = (PANEL - h) // 2, (PANEL - w) // 2
    canvas[oy:oy + h, ox:ox + w] = img[:h, :w]
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v * k)) for v in b]
        cv2.rectangle(canvas, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), color, 2, cv2.LINE_AA)
        if scores is not None:
            ty = y1 + oy - 8 if y1 + oy > 28 else y2 + oy + 22
            put(canvas, f"{scores[i]:.2f}", min(x1 + ox, PANEL - 50), ty, 0.6, color, 2)
    return canvas


def sample_frame(s, no, total, show_result):
    f = np.full((H, W, 3), BG, np.uint8)
    title = s["image"].split(".rf.")[0] if SHOW_FILENAME else f"Sample {no:02d}"
    put(f, title, 80, 45, 0.9, WHITE, 2)
    put(f, f"{no} / {total}", W - 170, 45, 0.7, GRAY)
    lx, rx, y = 80, W - 80 - PANEL, 100
    put(f, "Ground truth", lx, 88, 0.65, GREEN)
    put(f, f"YOLO prediction (conf >= {CONF})", rx, 88, 0.65, ORANGE)
    f[y:y + PANEL, lx:lx + PANEL] = panel(s["path"], s["gt"] if show_result else (), GREEN)
    f[y:y + PANEL, rx:rx + PANEL] = panel(s["path"], s["pred"] if show_result else (), ORANGE, s["score"])
    if show_result:
        put(f, s["status"].upper(), 80, 672, 1.1, STATUS_COLOR[s["status"]], 3)
        put(f, f"GT {s['n_gt']}   Pred {s['n_pred']}   best IoU {s['best_iou']:.2f}", rx, 668, 0.7, WHITE)
    return f


def card(title, lines):
    f = np.full((H, W, 3), BG, np.uint8)
    put(f, title, W // 2, 190, 1.3, WHITE, 3, center=True)
    for i, (text, color) in enumerate(lines):
        put(f, text, W // 2, 280 + i * 55, 0.8, color, 2 if color != GRAY else 1, center=True)
    put(f, "Research use only. Not for diagnosis.", W // 2, H - 40, 0.6, GRAY, 1, center=True)
    return f


def make_video(df, metrics, out_path):
    picks = pick_proportional(df, VIDEO_N, SEED)
    m = metrics[metrics["split"] == "test"].iloc[0]
    counts = df["status"].value_counts()

    scenes = [(card("Lung lesion detection (YOLOv12m)", [
        (f"Run {RUN_LABEL}  |  Test set: {len(df)} images", WHITE),
        (f"{len(picks)} random samples, drawn in proportion to all results", GRAY),
        ("Green: ground truth   Orange: YOLO", WHITE)]), 3.5)]
    for no, (_, s) in enumerate(picks.iterrows(), 1):
        scenes.append((sample_frame(s, no, len(picks), False), SEC_IMAGE))
        scenes.append((sample_frame(s, no, len(picks), True), SEC_RESULT))
    lines = [(f"mAP50 {m['mAP50']:.3f}   Precision {m['Precision']:.3f}   Recall {m['Recall']:.3f}", WHITE)]
    lines += [(f"{k}: {v} images ({v / len(df) * 100:.1f}%)", STATUS_COLOR[k]) for k, v in counts.items()]
    lines.append((f"Image-level status at conf >= {CONF}, IoU >= {MATCH_IOU}", GRAY))
    scenes.append((card("Overall test-set result", lines), 5))

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-movflags", "+faststart", str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_frames = 0
    for frame, sec in scenes:
        for _ in range(round(sec * FPS)):
            p.stdin.write(frame.tobytes())
            n_frames += 1
    p.stdin.close()
    assert p.wait() == 0, "영상 인코딩 실패"

    # QC: 영상에 쓴 표본의 판정 비율을 전체와 비교
    qc = pd.DataFrame({"all_pct": counts / len(df) * 100,
                       "video_pct": picks["status"].value_counts() / len(picks) * 100}).fillna(0).round(1)
    return n_frames / FPS, qc


# ---------- 단위 테스트 ----------
def run_unit_tests():
    assert np.allclose(parse_yolo_labels("0 0.5 0.5 0.2 0.4", 100, 100), [[40, 30, 60, 70]])
    assert np.allclose(parse_yolo_labels("0 0.1 0.1 0.3 0.1 0.3 0.5", 100, 100), [[10, 10, 30, 50]])
    assert parse_yolo_labels("", 100, 100).shape == (0, 4)
    a = [[0, 0, 10, 10]]
    assert np.isclose(box_iou(a, a)[0, 0], 1)
    assert np.isclose(box_iou(a, [[5, 0, 15, 10]])[0, 0], 1 / 3)
    assert box_iou(a, [[20, 20, 30, 30]])[0, 0] == 0
    assert classify_image(a, [], 0.5)[0] == "Missed"
    assert classify_image([], a, 0.5)[0] == "False positive"
    assert classify_image([], [], 0.5)[0] == "True negative"
    assert classify_image(a, [[5, 0, 15, 10]], 0.5)[0] == "Mislocated"
    assert classify_image(a, a, 0.5)[0] == "Hit"
    print("단위 테스트 통과")


# ---------- 실행 ----------
def check_inputs():
    """QC: 필요한 파일이 모두 있는지 먼저 확인."""
    need = [WEIGHTS, DATA_DIR / "data.yaml"]
    need += [DATA_DIR / s / d for s in ("valid", "test") for d in ("images", "labels")]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        sys.exit("아래 파일 또는 폴더가 없습니다.\n  " + "\n  ".join(missing))


def write_local_yaml():
    """Colab 경로에 의존하지 않도록 현재 위치 기준의 data.yaml을 새로 만듦."""
    src = yaml.safe_load((DATA_DIR / "data.yaml").read_text(encoding="utf-8"))
    cfg = dict(path=str(DATA_DIR.resolve()), train="valid/images", val="valid/images",
               test="test/images", nc=src["nc"], names=src["names"])  # 평가만 하므로 train은 쓰지 않음
    p = OUT_DIR / "data_local.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def main():
    global DATA_DIR, WEIGHTS, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    DATA_DIR, WEIGHTS, OUT_DIR = args.data.resolve(), args.weights.resolve(), args.out.resolve()

    run_unit_tests()
    check_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("장치:", "GPU" if DEVICE == 0 else "CPU (시간이 걸릴 수 있습니다)")
    data_yaml = write_local_yaml()
    model = YOLO(str(WEIGHTS))

    print("[1/4] 성능 평가")
    metrics_df = pd.DataFrame([
        metrics_row(s, model.val(data=str(data_yaml), split=s, imgsz=IMGSZ, batch=BATCH, device=DEVICE,
                                 workers=0, verbose=False, project=str(OUT_DIR), name=f"eval_{s}"))
        for s in ["val", "test"]])
    metrics_df.insert(0, "run", RUN_LABEL)
    metrics_df.insert(1, "data_version", DATA_VERSION)
    metrics_df.to_csv(OUT_DIR / "metrics.csv", index=False)
    print(metrics_df.round(3).to_string(index=False))
    plot_metrics(metrics_df, OUT_DIR / "metrics.png")

    print("[2/4] 테스트셋 예측")
    images = list_images("test")
    pred_df = predict_test(model, images)
    n_detected = int((pred_df["n_pred"] > 0).sum())
    n_txt = len(list((Path(pred_df["save_dir"].iloc[0]) / "labels").glob("*.txt")))
    # QC: 입력, 예측, 저장된 txt 건수 대조
    assert len(pred_df) == len(images) and pred_df["image"].is_unique, "입력과 예측 건수 불일치 또는 중복"
    assert n_txt == n_detected, f"txt {n_txt}건 / 검출 {n_detected}건 불일치"
    print(f"입력 {len(images)}건, 검출 {n_detected}건, 미검출 {len(images) - n_detected}건, "
          f"라벨 파일 없음 {(~pred_df['label_exists']).sum()}건")
    print(pred_df["status"].value_counts().to_string())
    pred_df.drop(columns=["gt", "pred", "score", "path", "save_dir"]).to_csv(
        OUT_DIR / "test_image_level.csv", index=False)

    print("[3/4] 샘플 이미지")
    plot_samples(pick_samples(pred_df, N_SAMPLES, SEED), OUT_DIR / "samples.png")

    print("[4/4] 영상 생성")
    video_path = OUT_DIR / "detection_video.mp4"
    seconds, video_qc = make_video(pred_df, metrics_df, video_path)
    print(video_qc.to_string())
    print(f"완료: {video_path} ({seconds:.0f}초)")


if __name__ == "__main__":
    main()