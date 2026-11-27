import os
import base64
import threading
import urllib.request
import cv2
import numpy as np
import requests
from flask import Flask, request, render_template_string, redirect, url_for

app = Flask(__name__)

SCRIPT_URL = "https://script.google.com/macros/s/AKfycby2B06NdXpPVYU76Nzj7EOkrZUtpYegBbbsc4uQvoKBLsF87HLQy4tuLoGBhsm8oquZ2A/exec"
LAST_CAPTURE_PATH = "last_capture.jpg"
YUNET_PATH = "face_detection_yunet_2023mar.onnx"
SFACE_PATH = "face_recognition_sface_2021dec.onnx"

def ensure_models():
    if not os.path.exists(YUNET_PATH):
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            YUNET_PATH
        )
    if not os.path.exists(SFACE_PATH):
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            SFACE_PATH
        )

ensure_models()
detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.6, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

face_db = []
last_debug_info = "Henüz tarama yapılmadı."

def load_db_from_sheets():
    global face_db
    try:
        r = requests.get(SCRIPT_URL, params={"action": "get_faces"}, timeout=15)
        if r.status_code == 200:
            items = r.json()
            loaded = []
            for it in items:
                vec = np.array(it["vec"], dtype=np.float32).reshape(1, -1)
                loaded.append({"name": it["name"], "angle": it["angle"], "vec": vec})
            face_db = loaded
    except Exception as e:
        print("DB yukleme hatasi:", e, flush=True)

load_db_from_sheets()

HTML_PAGE = """
<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>3 Açılı Biyometrik Yüz Tanıma</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 540px; margin: 20px auto; padding: 0 16px; background: #f4f6f8; }
    .card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 16px; }
    input, select, button { width: 100%; padding: 12px; margin-top: 10px; border-radius: 8px; border: 1px solid #ccc; box-sizing: border-box; font-size: 15px; }
    button { background: #1a73e8; color: white; border: none; font-weight: bold; cursor: pointer; }
    .green-btn { background: #188038; }
    .del-btn { background: #d93025; width: auto; padding: 6px 12px; font-size: 13px; margin-top: 0; }
    .person-item { display: flex; justify-content: space-between; align-items: center; padding: 10px 0; border-bottom: 1px solid #eee; }
    .msg { padding: 10px; background: #e8f0fe; color: #1967d2; border-radius: 8px; margin-bottom: 12px; }
    .debug { padding: 10px; background: #fef7e0; color: #b06000; border-radius: 8px; margin-bottom: 12px; font-size: 14px; }
    img.preview { width: 100%; max-height: 250px; object-fit: contain; border-radius: 8px; border: 1px solid #ddd; margin-top: 10px; background: #000; }
    .badge { background: #e6f4ea; color: #137333; padding: 3px 8px; border-radius: 6px; font-size: 12px; margin-left: 6px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>3 Açılı Biyometrik Yüz Kaydı</h2>
    <div class="debug"><strong>Canlı Analiz:</strong> {{ debug_info }}</div>
    {% if message %}<div class="msg">{{ message }}</div>{% endif %}
    {% if last_img_b64 %}
      <img class="preview" src="data:image/jpeg;base64,{{ last_img_b64 }}" alt="Son Kare">
      <form method="post" action="/save_angle">
        <input type="text" name="name" placeholder="Kişi Adı (Örn: Yeliz Karakaş)" required>
        <select name="angle">
          <option value="Düz">1. Aşama: Düz Bakış</option>
          <option value="Sağ">2. Aşama: Hafif Sağa Bakış</option>
          <option value="Sol">3. Aşama: Hafif Sola Bakış</option>
        </select>
        <button type="submit" class="green-btn">Bu Açının Biyometrik Verisini Kaydet</button>
      </form>
    {% else %}
      <p style="color:#666;">Kameraya önce düz, sonra hafif sağa, sonra hafif sola bakıp her seferinde sayfayı yenileyerek kaydedin.</p>
    {% endif %}
  </div>

  <div class="card">
    <h3>Kayıtlı Kişiler ({{ grouped|length }})</h3>
    {% for person, angles in grouped.items() %}
      <div class="person-item">
        <div>
          <strong>{{ person }}</strong>
          <span class="badge">{{ angles|join(', ') }} ({{ angles|length }}/3)</span>
        </div>
        <form method="post" action="/delete" style="margin:0;">
          <input type="hidden" name="name" value="{{ person }}">
          <button type="submit" class="del-btn">Sil</button>
        </form>
      </div>
    {% else %}
      <p style="color:#666;">Henüz kayıtlı kişi yok.</p>
    {% endfor %}
  </div>
</body>
</html>
"""

def extract_biometric_vector(img_bgr):
    h, w = img_bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return None
    # En büyük yüzü seç ve göz-burun-ağız noktalarına göre hizala
    face = max(faces, key=lambda f: f[2] * f[3])
    aligned = recognizer.alignCrop(img_bgr, face)
    feature = recognizer.feature(aligned)
    return feature

def log_to_sheets_async(person_name):
    try:
        requests.get(SCRIPT_URL, params={"person": person_name}, timeout=8)
    except Exception:
        pass

@app.route("/", methods=["GET"])
def index():
    msg = request.args.get("msg", "")
    grouped = {}
    for item in face_db:
        grouped.setdefault(item["name"], []).append(item["angle"])
    last_img_b64 = None
    if os.path.exists(LAST_CAPTURE_PATH):
        with open(LAST_CAPTURE_PATH, "rb") as f:
            last_img_b64 = base64.b64encode(f.read()).decode("utf-8")
    return render_template_string(HTML_PAGE, grouped=grouped, message=msg, last_img_b64=last_img_b64, debug_info=last_debug_info)

@app.route("/save_angle", methods=["POST"])
def save_angle():
    name = request.form.get("name", "").strip()
    angle = request.form.get("angle", "Düz").strip()
    if not name or not os.path.exists(LAST_CAPTURE_PATH):
        return redirect(url_for("index", msg="Önce kameradan görüntü alınmalıdır."))

    img = cv2.imread(LAST_CAPTURE_PATH)
    vec = extract_biometric_vector(img)
    if vec is None:
        return redirect(url_for("index", msg="Bu karede net yüz noktaları bulunamadı, daha aydınlık tekrar bakın."))

    face_db.append({"name": name, "angle": angle, "vec": vec})
    try:
        requests.post(
            SCRIPT_URL,
            json={"action": "save_face", "name": name, "angle": angle, "vec": vec.flatten().tolist()},
            timeout=10
        )
    except Exception:
        pass

    return redirect(url_for("index", msg=f"'{name}' için [{angle}] biyometrik noktaları Google Sheets'e kaydedildi!"))

@app.route("/delete", methods=["POST"])
def delete_person():
    global face_db
    name = request.form.get("name", "").strip()
    face_db = [x for x in face_db if x["name"] != name]
    try:
        requests.post(SCRIPT_URL, json={"action": "delete_person", "name": name}, timeout=10)
    except Exception:
        pass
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

    query_vec = extract_biometric_vector(frame)
    if query_vec is None:
        last_debug_info = "Karede biyometrik yüz noktası tespit edilemedi."
        threading.Thread(target=log_to_sheets_async, args=("Tanimsiz Kisi",), daemon=True).start()
        return "Tanimsiz Kisi", 200

    best_score = -1.0
    best_candidate = "Yok"
    matched_name = "Tanimsiz Kisi"

    # SFace Cosine Similarity: Aynı kişi genelde 0.42 - 0.85 arası, farklı kişi 0.05 - 0.30 arası çıkar
    for item in face_db:
        score = float(recognizer.match(query_vec, item["vec"], cv2.FaceRecognizerSF_FR_COSINE))
        if score > best_score:
            best_score = score
            best_candidate = f"{item['name']} ({item['angle']})"
            if score >= 0.42:
                matched_name = item["name"]

    last_debug_info = f"Sonuç: {matched_name} (En yakın: {best_candidate} | Biyometrik Skor: {best_score:.2f})"
    threading.Thread(target=log_to_sheets_async, args=(matched_name,), daemon=True).start()
    return matched_name, 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
