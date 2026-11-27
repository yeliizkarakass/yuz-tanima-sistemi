import os
import cv2
import numpy as np
import requests
from flask import Flask, request, render_template_string, redirect, url_for

app = Flask(__name__)

SCRIPT_URL = "https://script.google.com/macros/s/AKfycby2B06NdXpPVYU76Nzj7EOkrZUtpYegBbbsc4uQvoKBLsF87HLQy4tuLoGBhsm8oquZ2A/exec"
DB_DIR = "known_faces"
os.makedirs(DB_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

HTML_PAGE = """
<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ESP32-CAM Yüz Tanıma Paneli</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 520px; margin: 30px auto; padding: 0 16px; background: #f4f6f8; }
    .card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 20px; }
    input, button { width: 100%; padding: 12px; margin-top: 10px; border-radius: 8px; border: 1px solid #ccc; box-sizing: border-box; font-size: 15px; }
    button { background: #1a73e8; color: white; border: none; font-weight: bold; cursor: pointer; }
    .del-btn { background: #d93025; width: auto; padding: 6px 12px; font-size: 13px; margin-top: 0; }
    .person-item { display: flex; justify-content: space-between; align-items: center; padding: 10px 0; border-bottom: 1px solid #eee; }
    .msg { padding: 10px; background: #e8f0fe; color: #1967d2; border-radius: 8px; margin-bottom: 15px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Yeni Kişi Tanımla</h2>
    {% if message %}<div class="msg">{{ message }}</div>{% endif %}
    <form method="post" action="/add" enctype="multipart/form-data">
      <input type="text" name="name" placeholder="Kişinin Adı Soyadı (Örn: Umut Yeliz)" required>
      <input type="file" name="photo" accept="image/*" required>
      <button type="submit">Kişiyi Sisteme Kaydet</button>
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

def extract_face_hist(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi = gray[y:y+h, x:x+w]
    else:
        roi = gray
    roi = cv2.resize(roi, (128, 128))
    roi = cv2.equalizeHist(roi)
    hist = cv2.calcHist([roi], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist

@app.route("/", methods=["GET"])
def index():
    msg = request.args.get("msg", "")
    people = [os.path.splitext(f)[0].replace("_", " ") for f in sorted(os.listdir(DB_DIR)) if f.endswith(".jpg")]
    return render_template_string(HTML_PAGE, people=people, message=msg)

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
    raw_data = request.data
    if not raw_data:
        return "NO_IMAGE", 400

    img_arr = np.frombuffer(raw_data, np.uint8)
    frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return "BAD_IMAGE", 400

    target_hist = extract_face_hist(frame)
    best_score = -1.0
    matched_name = "Tanimsiz Kisi"

    for fname in os.listdir(DB_DIR):
        if not fname.endswith(".jpg"):
            continue
        ref_img = cv2.imread(os.path.join(DB_DIR, fname))
        if ref_img is None:
            continue
        ref_hist = extract_face_hist(ref_img)
        score = cv2.compareHist(target_hist, ref_hist, cv2.HISTCMP_CORREL)
        if score > best_score:
            best_score = score
            if score > 0.55:
                matched_name = os.path.splitext(fname)[0].replace("_", " ")

    try:
        requests.get(SCRIPT_URL, params={"person": matched_name}, timeout=10)
    except Exception:
        pass

    return matched_name, 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
