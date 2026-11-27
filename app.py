import os
import base64
import threading
import cv2
import numpy as np
import requests
from flask import Flask, request, render_template_string, redirect, url_for

app = Flask(__name__)

SCRIPT_URL = "https://script.google.com/macros/s/AKfycby2B06NdXpPVYU76Nzj7EOkrZUtpYegBbbsc4uQvoKBLsF87HLQy4tuLoGBhsm8oquZ2A/exec"
DB_DIR = "known_faces"
LAST_CAPTURE_PATH = "last_capture.jpg"
os.makedirs(DB_DIR, exist_ok=True)

last_debug_info = "Henüz tarama yapılmadı."

HTML_PAGE = """
<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ESP32-CAM Yüz Tanıma Paneli</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 520px; margin: 24px auto; padding: 0 16px; background: #f4f6f8; }
    .card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 18px; }
    input, button { width: 100%; padding: 12px; margin-top: 10px; border-radius: 8px; border: 1px solid #ccc; box-sizing: border-box; font-size: 15px; }
    button { background: #1a73e8; color: white; border: none; font-weight: bold; cursor: pointer; }
    .green-btn { background: #188038; }
    .del-btn { background: #d93025; width: auto; padding: 6px 12px; font-size: 13px; margin-top: 0; }
    .person-item { display: flex; justify-content: space-between; align-items: center; padding: 10px 0; border-bottom: 1px solid #eee; }
    .msg { padding: 10px; background: #e8f0fe; color: #1967d2; border-radius: 8px; margin-bottom: 15px; }
    .debug { padding: 10px; background: #fef7e0; color: #b06000; border-radius: 8px; margin-bottom: 12px; font-size: 14px; }
    img.preview { width: 100%; max-height: 260px; object-fit: contain; border-radius: 8px; border: 1px solid #ddd; margin-top: 10px; background: #000; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Kameradan Son Gelen Kare</h2>
    <div class="debug"><strong>Son Analiz:</strong> {{ debug_info }}</div>
    {% if message %}<div class="msg">{{ message }}</div>{% endif %}
    {% if last_img_b64 %}
      <img class="preview" src="data:image/jpeg;base64,{{ last_img_b64 }}" alt="Son Kare">
      <form method="post" action="/save_last">
        <input type="text" name="name" placeholder="Bu Kişinin Adı (Örn: Umut Yeliz)" required>
        <button type="submit" class="green-btn">Bu Görüntüyü Kişi Olarak Kaydet</button>
      </form>
    {% else %}
      <p style="color:#666;">Henüz kameradan görüntü gelmedi. Kameraya baktıktan sonra sayfayı yenileyin.</p>
    {% endif %}
  </div>

  <div class="card">
    <h3>Galeriden Fotoğraf Yükle</h3>
    <form method="post" action="/add" enctype="multipart/form-data">
      <input type="text" name="name" placeholder="Kişinin Adı Soyadı" required>
      <input type="file" name="photo" accept="image/*" required>
      <button type="submit">Dosyadan Kaydet</button>
    </form>
  </div>

  <div class="card">
    <h3>Kayıtlı Kişiler ({{ people|length }})</h3>
    {% for person in people %}
      <div class="person-item">
        <span>{{ person }}</span>
        <form method="post" action="/delete" style="margin:0;">
          <input type="hidden" name="name" value="{{ person }}">
          <button type="submit" class="del-btn">Sil</button>
        </form>
      </div>
    {% else %}
      <p style="color:#666;">Henüz kayıtlı kişi eklenmedi.</p>
    {% endfor %}
  </div>
</body>
</html>
"""

def auto_crop_face(img_bgr):
    h, w = img_bgr.shape[:2]
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > (h * w * 0.04):
            x, y, bw, bh = cv2.boundingRect(largest)
            pad_x = int(bw * 0.1)
            pad_y = int(bh * 0.1)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + bw + pad_x)
            y2 = min(h, y + bh + pad_y)
            return img_bgr[y1:y2, x1:x2]

    cy, cx = h // 2, w // 2
    size = int(min(h, w) * 0.55)
    return img_bgr[max(0, cy - size // 2):min(h, cy + size // 2), max(0, cx - size // 2):min(w, cx + size // 2)]

def get_embedding(img_bgr):
    face = auto_crop_face(img_bgr)
    face = cv2.resize(face, (64, 64))
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    lab = cv2.merge((l, a, b))

    feats = []
    for r in range(4):
        for c in range(4):
            patch = lab[r*16:(r+1)*16, c*16:(c+1)*16]
            for ch in range(3):
                hist = cv2.calcHist([patch], [ch], None, [8], [0, 256])
                cv2.normalize(hist, hist)
                feats.append(hist.flatten())

    small_gray = cv2.resize(l, (16, 16)).astype(np.float32).flatten()
    small_gray -= np.mean(small_gray)
    s_norm = np.linalg.norm(small_gray)
    if s_norm > 0:
        small_gray /= s_norm
    feats.append(small_gray * 1.5)

    vec = np.concatenate(feats).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec

def log_to_sheets_async(person_name):
    try:
        requests.get(SCRIPT_URL, params={"person": person_name}, timeout=8)
    except Exception:
        pass

@app.route("/", methods=["GET"])
def index():
    msg = request.args.get("msg", "")
    people = [os.path.splitext(f)[0].replace("_", " ") for f in sorted(os.listdir(DB_DIR)) if f.endswith(".jpg")]
    last_img_b64 = None
    if os.path.exists(LAST_CAPTURE_PATH):
        with open(LAST_CAPTURE_PATH, "rb") as f:
            last_img_b64 = base64.b64encode(f.read()).decode("utf-8")
    return render_template_string(HTML_PAGE, people=people, message=msg, last_img_b64=last_img_b64, debug_info=last_debug_info)

@app.route("/save_last", methods=["POST"])
def save_last():
    name = request.form.get("name", "").strip()
    if not name or not os.path.exists(LAST_CAPTURE_PATH):
        return redirect(url_for("index", msg="Kayıt için önce kameradan görüntü alınmalıdır."))
    img = cv2.imread(LAST_CAPTURE_PATH)
    safe_name = name.replace(" ", "_") + ".jpg"
    cv2.imwrite(os.path.join(DB_DIR, safe_name), img)
    return redirect(url_for("index", msg=f"'{name}' kamera karesiyle kaydedildi!"))

@app.route("/add", methods=["POST"])
def add_person():
    name = request.form.get("name", "").strip()
    file = request.files.get("photo")
    if not name or not file:
        return redirect(url_for("index", msg="İsim ve fotoğraf zorunludur."))
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return redirect(url_for("index", msg="Geçersiz fotoğraf formatı."))
    safe_name = name.replace(" ", "_") + ".jpg"
    cv2.imwrite(os.path.join(DB_DIR, safe_name), img)
    return redirect(url_for("index", msg=f"'{name}' başarıyla kaydedildi!"))

@app.route("/delete", methods=["POST"])
def delete_person():
    name = request.form.get("name", "").strip()
    safe_name = name.replace(" ", "_") + ".jpg"
    path = os.path.join(DB_DIR, safe_name)
    if os.path.exists(path):
        os.remove(path)
    return redirect(url_for("index", msg=f"'{name}' silindi."))

@app.route("/recognize", methods=["POST"])
def recognize():
    global last_debug_info
    raw_data = request.data
    if not raw_data:
        return "NO_IMAGE", 400

    img_arr = np.frombuffer(raw_data, np.uint8)
    frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return "BAD_IMAGE", 400

    cv2.imwrite(LAST_CAPTURE_PATH, frame)

    vec_normal = get_embedding(frame)
    vec_flip = get_embedding(cv2.flip(frame, 1))

    best_score = -1.0
    best_candidate = "Yok"
    matched_name = "Tanimsiz Kisi"

    for fname in os.listdir(DB_DIR):
        if not fname.endswith(".jpg"):
            continue
        ref_img = cv2.imread(os.path.join(DB_DIR, fname))
        if ref_img is None:
            continue
        ref_vec = get_embedding(ref_img)
        score = max(float(np.dot(vec_normal, ref_vec)), float(np.dot(vec_flip, ref_vec)))
        person_label = os.path.splitext(fname)[0].replace("_", " ")
        if score > best_score:
            best_score = score
            best_candidate = person_label
            if score > 0.70:
                matched_name = person_label

    last_debug_info = f"Sonuç: {matched_name} (En yakın: {best_candidate} | Skor: {best_score:.2f})"
    threading.Thread(target=log_to_sheets_async, args=(matched_name,), daemon=True).start()
    return matched_name, 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
