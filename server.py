"""
ShelfSense – FastAPI backend v4 (SQLite database)
Run: uvicorn server:app --reload --port 8000

AI Models:
  1. YOLOv8x         – product detection (Ultralytics)
  2. LinearRegression – ML depletion forecasting (scikit-learn)
  3. IsolationForest  – ML anomaly detection (scikit-learn)

Database:
  - SQLite via SQLAlchemy 2.0 ORM
  - Table: scans
  - shelfsense.db auto-created on startup
  - scan_log.json auto-migrated on first run if it exists
"""

import io, base64, json, os, time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy.orm import Session
from sqlalchemy import select, delete

from database import engine, get_db, Base
from models import Scan

MODEL_PATH   = os.environ.get("MODEL_PATH", "best.pt")
LOG_FILE     = Path("scan_log.json")
CAPACITY_DEF = 50
LOW_THR_DEF  = 20
ZSCORE_DEF   = 2.0

app = FastAPI(title="ShelfSense API", version="4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)
    if LOG_FILE.exists():
        db = next(get_db())
        try:
            existing = db.execute(select(Scan)).scalars().all()
            if not existing:
                print("Migrating scan_log.json → shelfsense.db ...")
                old_logs = json.loads(LOG_FILE.read_text())
                for entry in old_logs:
                    try:    ts = datetime.strptime(entry["timestamp"], "%Y-%m-%d %H:%M:%S")
                    except: ts = datetime.now()
                    db.add(Scan(
                        timestamp      = ts,
                        ts_source      = entry.get("ts_source", "auto"),
                        source         = entry.get("source", "upload"),
                        count          = int(entry.get("count", 0)),
                        status         = entry.get("status", "UNKNOWN"),
                        fill_pct       = entry.get("fill_pct"),
                        inference_ms   = entry.get("inference_ms"),
                        conf_threshold = entry.get("conf_threshold"),
                        iou_threshold  = entry.get("iou_threshold"),
                    ))
                db.commit()
                print(f"Migrated {len(old_logs)} records.")
        finally:
            db.close()


_yolo = None
def get_model():
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(MODEL_PATH)
    return _yolo


def scans_to_log(scans):
    return [
        {
            "timestamp":      s.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "ts_source":      s.ts_source,
            "source":         s.source,
            "count":          s.count,
            "status":         s.status,
            "fill_pct":       s.fill_pct,
            "inference_ms":   s.inference_ms,
            "conf_threshold": s.conf_threshold,
            "iou_threshold":  s.iou_threshold,
            "id":             s.id,
        }
        for s in scans
    ]


def classify_shelf(count, low_thr=LOW_THR_DEF):
    if count == 0:      return "EMPTY"
    if count < low_thr: return "LOW STOCK"
    return "STOCK OK"


def annotate(img, result):
    draw = ImageDraw.Draw(img)
    w, h = img.size
    lw = max(2, int(min(w, h) * 0.003))
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(12, lw * 5))
    except:
        font = ImageFont.load_default()
    for box in result.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 107, 53), width=lw)
        tag = f"product {conf:.0%}"
        tb  = draw.textbbox((x1, y1 - lw * 5 - 4), tag, font=font)
        draw.rectangle(tb, fill=(255, 107, 53))
        draw.text((x1, y1 - lw * 5 - 4), tag, fill=(0, 0, 0), font=font)
    return img


def img_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def fmt_duration(hours):
    if hours is None: return None
    mins = round(float(hours) * 60)
    if mins < 1:  return "< 1 min"
    if mins < 60: return f"{mins} min"
    h, m = divmod(mins, 60)
    return f"{h}h {m}m" if m else f"{h}h"


def eta_ts(hours):
    if hours is None: return None
    return (datetime.now() + timedelta(hours=float(hours))).strftime("%Y-%m-%d %H:%M")


# ── AI MODEL 2: Linear Regression ─────────────────────────────
def ml_regression(timestamps, counts, capacity, low_thr):
    try:
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
    except ImportError:
        return None
    if len(counts) < 3: return None
    t0 = timestamps[0]
    X  = np.array([(t - t0).total_seconds() / 3600 for t in timestamps]).reshape(-1, 1)
    y  = np.array(counts, dtype=float)
    if X.max() - X.min() < 0.01: return None
    lr   = LinearRegression().fit(X, y)
    r2   = round(float(r2_score(y, lr.predict(X))), 4)
    rate = round(float(-lr.coef_[0]), 4)
    cur_h = float(X[-1][0])
    proj  = []
    for h in range(1, 25):
        pc = max(0.0, float(lr.predict([[cur_h + h]])[0]))
        proj.append({
            "label":  f"+{h}h ({(datetime.now()+timedelta(hours=h)).strftime('%H:%M')})",
            "hour":   h,
            "count":  round(pc, 1),
            "fill":   round(pc / max(capacity, 1) * 100, 1),
            "status": classify_shelf(round(pc), low_thr),
        })
    return {"rate_per_hour": rate, "r2": r2, "projection": proj, "model": "LinearRegression"}


# ── AI MODEL 3: Isolation Forest ──────────────────────────────
def ml_isolation_forest(counts, timestamps=None):
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        return None
    if len(counts) < 5: return None
    arr = np.array(counts, dtype=float).reshape(-1, 1)
    if timestamps and len(timestamps) == len(counts):
        t0    = timestamps[0]
        t_arr = np.array([(t - t0).total_seconds() / 3600 for t in timestamps]).reshape(-1, 1)
        feat  = np.hstack([arr, t_arr])
    else:
        feat = arr
    cont = min(0.2, max(0.05, 1.0 / len(counts)))
    clf  = IsolationForest(contamination=cont, random_state=42).fit(feat)
    preds  = clf.predict(feat)
    scores = [round(float(s), 4) for s in clf.score_samples(feat)]
    return {
        "anomaly_indices": [i for i, p in enumerate(preds) if p == -1],
        "scores":          scores,
        "model":           "IsolationForest",
        "contamination":   round(cont, 3),
    }


# ── Analytics ──────────────────────────────────────────────────
def compute_analytics(log, capacity=CAPACITY_DEF, low_thr=LOW_THR_DEF, zscore_thr=ZSCORE_DEF):
    counts = [e["count"] for e in log]
    if not counts: return {}

    stats = {
        "total_scans":      len(counts),
        "latest":           counts[-1],
        "mean":             round(float(np.mean(counts)), 2),
        "min":              int(np.min(counts)),
        "max":              int(np.max(counts)),
        "std":              round(float(np.std(counts)), 2),
        "fill_pct":         round(counts[-1] / max(capacity, 1) * 100, 1),
        "status_breakdown": dict(Counter(e["status"] for e in log)),
    }

    timestamps = []
    for e in log:
        try:    timestamps.append(datetime.strptime(e["timestamp"], "%Y-%m-%d %H:%M:%S"))
        except: timestamps.append(None)
    valid_ts = [t for t in timestamps if t is not None]

    lr = None
    if len(valid_ts) >= 3 and len(valid_ts) == len(counts):
        lr = ml_regression(valid_ts, counts, capacity, low_thr)
        if lr: stats["linear_regression"] = {"r2": lr["r2"], "rate_per_hour": lr["rate_per_hour"]}

    if_res = None
    if len(counts) >= 5:
        if_res = ml_isolation_forest(counts, valid_ts if len(valid_ts) == len(counts) else None)
        if if_res: stats["isolation_forest"] = if_res

    if len(counts) >= 2:
        diffs = [counts[i] - counts[i-1] for i in range(1, len(counts))]
        tdh   = []
        for i in range(1, len(timestamps)):
            if timestamps[i] and timestamps[i-1]:
                dt = (timestamps[i] - timestamps[i-1]).total_seconds() / 3600
                tdh.append(dt if dt > 0 else None)
            else:
                tdh.append(None)

        if lr and lr["rate_per_hour"] > 0:
            rate_per_hour = lr["rate_per_hour"]
            rate_model    = f"LinearRegression (R²={lr['r2']})"
            projection    = lr["projection"]
        else:
            samples = [-d/dt for d, dt in zip(diffs, tdh) if d < 0 and dt and dt > 0]
            rate_per_hour = round(float(np.mean(samples)), 4) if samples else 0.0
            rate_model    = "simple average"
            projection    = None

        vd  = [d for d in tdh if d is not None and d > 0]
        avg = round(float(np.mean(vd)), 4) if vd else None
        cur         = counts[-1]
        restock_qty = capacity - cur
        over_cap    = cur > capacity
        htl  = (cur - low_thr) / rate_per_hour if rate_per_hour > 0 and cur > low_thr else (0.0 if cur <= low_thr else None)
        hte  = cur / rate_per_hour              if rate_per_hour > 0 else None
        rfreq = round((capacity - low_thr) / rate_per_hour, 2) if rate_per_hour > 0 else None
        rpd   = round(24 / rfreq, 2) if rfreq and rfreq > 0 else None

        stats["prediction"] = {
            "rate_per_hour":       rate_per_hour,
            "rate_model":          rate_model,
            "r2":                  lr["r2"] if lr else None,
            "hours_to_low":        round(htl, 2)  if htl  is not None else None,
            "hours_to_empty":      round(hte, 2)  if hte  is not None else None,
            "eta_low":             eta_ts(htl),
            "eta_empty":           eta_ts(hte),
            "time_to_low_fmt":     fmt_duration(htl),
            "time_to_empty_fmt":   fmt_duration(hte),
            "restock_freq_hours":  rfreq,
            "restock_freq_fmt":    fmt_duration(rfreq),
            "restocks_per_day":    rpd,
            "avg_scan_interval_h": avg,
            "diffs":               diffs,
            "time_deltas_h":       [round(d, 3) if d is not None else None for d in tdh],
            "restock_qty":         restock_qty,
            "over_capacity":       over_cap,
            "cur":                 cur,
            "already_low":         cur <= low_thr,
        }

        stats["projection"] = projection if projection else [
            {"label": f"+{i} scans", "hour": None,
             "count": float(cur),
             "fill":  round(cur / max(capacity, 1) * 100, 1),
             "status": classify_shelf(cur, low_thr)}
            for i in range(1, 16)
        ]

    if len(counts) >= 3:
        arr    = np.array(counts, dtype=float)
        mu, sd = arr.mean(), arr.std()
        if sd > 0:
            zs = list(np.abs((arr - mu) / sd).round(3).tolist())
            ai = [i for i, z in enumerate(zs) if z > zscore_thr]
        else:
            zs, ai = [0.0] * len(counts), []
        stats["zscores"]         = zs
        stats["anomaly_indices"] = ai

    return stats


# ══════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════

@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "version": "4.0-DB"}


@app.post("/api/detect")
async def detect(
    image:            UploadFile = File(...),
    conf:             float      = Form(0.25),
    iou:              float      = Form(0.45),
    capacity:         int        = Form(CAPACITY_DEF),
    low_thr:          int        = Form(LOW_THR_DEF),
    source:           str        = Form("upload"),
    custom_timestamp: str        = Form(""),
    db:               Session    = Depends(get_db),
):
    data = await image.read()
    img  = Image.open(io.BytesIO(data)).convert("RGB")
    ow, oh = img.size

    mdl = get_model()
    t0  = time.perf_counter()
    results = mdl.predict(source=img, conf=conf, iou=iou, verbose=False)
    ms  = round((time.perf_counter() - t0) * 1000, 1)

    result = results[0]
    count  = len(result.boxes)
    status = classify_shelf(count, low_thr)
    ann    = annotate(img.copy(), result)

    if custom_timestamp:
        try:
            ts     = datetime.strptime(custom_timestamp, "%Y-%m-%dT%H:%M")
            ts_src = "manual"
        except:
            ts     = datetime.now()
            ts_src = "auto"
    else:
        ts     = datetime.now()
        ts_src = "auto"

    tss = ts.strftime("%Y-%m-%d %H:%M:%S")

    scan = Scan(
        timestamp      = ts,
        ts_source      = ts_src,
        source         = source,
        count          = count,
        status         = status,
        fill_pct       = round(count / max(capacity, 1) * 100, 1),
        inference_ms   = ms,
        conf_threshold = conf,
        iou_threshold  = iou,
    )
    db.add(scan)
    db.commit()

    return {
        "image":        img_to_b64(ann),
        "count":        count,
        "status":       status,
        "inference_ms": ms,
        "detections":   [{"label": "product", "confidence": round(float(b.conf[0]), 4), "bbox": [round(float(v)) for v in b.xyxy[0]]} for b in result.boxes],
        "image_size":   [ow, oh],
        "fill_pct":     round(count / max(capacity, 1) * 100, 1),
        "timestamp":    tss,
        "ts_source":    ts_src,
        "scan_id":      scan.id,
    }


@app.get("/api/logs")
def get_logs(db: Session = Depends(get_db)):
    scans = db.execute(select(Scan).order_by(Scan.timestamp)).scalars().all()
    return scans_to_log(scans)


@app.delete("/api/logs")
def clear_logs(db: Session = Depends(get_db)):
    db.execute(delete(Scan))
    db.commit()
    return {"cleared": True}


@app.delete("/api/logs/{index}")
def delete_log(index: int, db: Session = Depends(get_db)):
    scan = db.execute(select(Scan).where(Scan.id == index)).scalar_one_or_none()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")
    db.delete(scan)
    db.commit()
    return {"deleted": True}


@app.get("/api/analytics")
def analytics(
    capacity:   int   = CAPACITY_DEF,
    low_thr:    int   = LOW_THR_DEF,
    zscore_thr: float = ZSCORE_DEF,
    db:         Session = Depends(get_db),
):
    scans = db.execute(select(Scan).order_by(Scan.timestamp)).scalars().all()
    log   = scans_to_log(scans)
    return {"log": log, "analytics": compute_analytics(log, capacity, low_thr, zscore_thr)}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
