import os
import time
import threading
import urllib.request
import cv2
import numpy as np
import requests
from flask import Flask, request, render_template_string, redirect, url_for, jsonify, send_file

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
last_debug_info = "Kamera bekleniyor..."
frame_counter = 0

auto_reg = {
    "active": False,
    "name": "",
    "count": 0,
    "target": 3,
    "expires": 0.0
}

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
  <title>Canlı Biyometrik Yüz Tanıma</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 540px; margin: 20px auto; padding: 0 16px; background: #f4f6f8; }
    .card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 16px; }
    input, button { width: 100%; padding: 12px; margin-top: 10px; border-radius: 8px; border: 1px solid #ccc; box-sizing: border-box; font-size: 15px; }
    button { background: #1a73e8; color: white; border: none; font-weight: bold; cursor: pointer; }
    .green-btn { background: #188038; }
    .del-btn { background: #d93025; width: auto; padding: 6px 12px; font-size: 13px; margin-top: 0; }
    .person-item { display: flex; justify-content: space-between; align-items: center; padding: 10px 0; border-bottom: 1px solid #eee; }
    .msg { padding: 10px; background: #e8f0fe; color: #1967d2; border-radius: 8px; margin-bottom: 12px; }
    .debug { padding: 10px; background: #fef7e0; color: #b06000; border-radius: 8px; margin-bottom: 12px; font-size: 14px; }
    .reg-banner { padding: 12px; background: #e6f4ea; color: #137333; border: 2px solid #188038; border-radius: 8px; margin-bottom: 12px; font-weight: bold; display: none; }
    img.preview { width: 100%; height: 260px; object-fit: contain; border-radius: 8px; border: 2px solid #222; margin-top: 10px; background: #111; }
    .badge { background: #e6f4ea; color: #137333; padding: 3px 8px; border-radius: 6px; font-size: 12px; margin-left: 6px; }
    .live-dot { display: inline-block; width: 10px; height: 10px; background: #d93025; border-radius: 50%; margin-right: 6px; animation: blink 1s infinite; }
    @keyframes blink { 50% { opacity: 0.2; } }
  </style>
</head>
<body>
  <div class="card">
    <h2><span class="live-dot"></span>Canlı Kamera Ekranı ve Hızlı Kayıt</h2>
    <div id="debugBox" class="debug"><strong>Canlı Durum:</strong> {{ debug_info }}</div>
    <div id="regBanner" class="reg-banner"></div>
    {% if message %}<div class="msg">{{ message }}</div>{% endif %}

    <img id="liveFeed" class="preview" src="/latest.jpg?t=0" alt="Canlı Kamera Görüntüsü" onerror="this.style.opacity=0.4">

    <div style="margin-top: 12px;">
      <input type="text" id="regNameInput" placeholder="Kişi Adı (Örn: Buse)" required>
      <button type="button" class="green-btn" onclick="startLiveReg()">Canlı Kaydı Başlat (Düz → Sağ → Sol)</button>
    </div>
  </div>

  <div class="card">
    <h2>Galeriden Tek Tıkla Kayıt</h2>
    <form method="post" action="/upload_photos" enctype="multipart/form-data">
      <input type="text" name="name" placeholder="Kişi Adı (Örn: Yeliz Karakaş)" required>
      <input type="file" name="photos" accept="image/*" multiple required>
      <button type="submit">Fotoğraflardan Biyometrik Profil Oluştur</button>
    </form>
  </div>

  <div class="card">
    <h3>Kayıtlı Kişiler ({{ grouped|length }})</h3>
    {% for person, count in grouped.items() %}
      <div class="person-item">
        <div>
          <strong>{{ person }}</strong>
          <span class="badge">{{ count }} biyometrik vektör</span>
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

  <script>
    let lastFrameId = -1;
    let wasRegActive = false;

    function startLiveReg() {
      const name = document.getElementById("regNameInput").value.trim();
      if (!name) {
        alert("Lütfen önce kişi adını yazın.");
        return;
      }
      fetch("/api/start_reg", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name })
      })
      .then(r => r.json())
      .then(data => {
        wasRegActive = true;
        updateStatus();
      });
    }

    function updateStatus() {
      fetch("/api/status")
        .then(r => r.json())
        .then(data => {
          document.getElementById("debugBox").innerHTML = "<strong>Canlı Durum:</strong> " + data.debug;

          if (data.frame_id !== lastFrameId && data.has_image) {
            lastFrameId = data.frame_id;
            const img = document.getElementById("liveFeed");
            img.style.opacity = 1;
            img.src = "/latest.jpg?t=" + data.frame_id + "_" + Date.now();
          }

          const banner = document.getElementById("regBanner");
          if (data.reg_active) {
            wasRegActive = true;
            banner.style.display = "block";
            const steps = ["1/3: Düz bakın", "2/3: Hafif sağa dönün", "3/3: Hafif sola dönün"];
            const stepText = steps[data.reg_count] || "Tamamlanıyor...";
            banner.innerText = "KAYIT AKTİF (" + data.reg_name + ") — " + stepText + " (" + data.reg_count + "/3)";
          } else {
            banner.style.display = "none";
            if (wasRegActive) {
              wasRegActive = false;
              location.reload();
            }
          }
        })
        .catch(() => {});
    }

    setInterval(updateStatus, 450);
  </script>
</body>
</html>
"""

def extract_biometric_vector(img_bgr):
    h, w = img_bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    aligned = recognizer.alignCrop(img_bgr, face)
    return recognizer.feature(aligned)

def save_vector_async(name, angle, vec):
    try:
        requests.post(
            SCRIPT_URL,
            json={"action": "save_face", "name": name, "angle": angle, "vec": vec.flatten().tolist()},
            timeout=10
        )
    except Exception:
        pass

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
        grouped[item["name"]] = grouped.get(item["name"], 0) + 1
    return render_template_string(HTML_PAGE, grouped=grouped, message=msg, debug_info=last_debug_info)

@app.route("/latest.jpg")
def latest_jpg():
    if os.path.exists(LAST_CAPTURE_PATH):
        return send_file(LAST_CAPTURE_PATH, mimetype="image/jpeg")
    return "", 404

@app.route("/api/start_reg", methods=["POST"])
def api_start_reg():
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"ok": False}), 400
    auto_reg["active"] = True
    auto_reg["name"] = name
    auto_reg["count"] = 0
    auto_reg["expires"] = time.time() + 25.0
    return jsonify({"ok": True})

@app.route("/api/status")
def api_status():
    is_active = auto_reg["active"] and (time.time() < auto_reg["expires"])
    if not is_active:
        auto_reg["active"] = False
    return jsonify({
        "debug": last_debug_info,
        "frame_id": frame_counter,
        "has_image": os.path.exists(LAST_CAPTURE_PATH),
        "reg_active": is_active,
        "reg_name": auto_reg["name"],
        "reg_count": auto_reg["count"]
    })

@app.route("/upload_photos", methods=["POST"])
def upload_photos():
    name = request.form.get("name", "").strip()
    files = request.files.getlist("photos")
    if not name or not files:
        return redirect(url_for("index", msg="İsim ve en az 1 fotoğraf seçmelisiniz."))

    added = 0
    for idx, f in enumerate(files):
        file_bytes = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            continue

        vec_orig = extract_biometric_vector(img)
        if vec_orig is not None:
            label = f"Foto-{idx+1}"
            face_db.append({"name": name, "angle": label, "vec": vec_orig})
            threading.Thread(target=save_vector_async, args=(name, label, vec_orig), daemon=True).start()
            added += 1

        vec_flip = extract_biometric_vector(cv2.flip(img, 1))
        if vec_flip is not None:
            label_f = f"Ayna-{idx+1}"
            face_db.append({"name": name, "angle": label_f, "vec": vec_flip})
            threading.Thread(target=save_vector_async, args=(name, label_f, vec_flip), daemon=True).start()
            added += 1

    if added == 0:
        return redirect(url_for("index", msg="Fotoğraflarda net yüz tespit edilemedi."))
    return redirect(url_for("index", msg=f"'{name}' için {added} biyometrik açı vektörü kaydedildi!"))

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
    global last_debug_info, frame_counter
    raw_data = request.data
    if not raw_data:
        return "NO_IMAGE", 400

    img_arr = np.frombuffer(raw_data, np.uint8)
    frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return "BAD_IMAGE", 400

    cv2.imwrite(LAST_CAPTURE_PATH, frame)
    frame_counter += 1

    query_vec = extract_biometric_vector(frame)
    if query_vec is None:
        last_debug_info = "Kamerada yüz noktası bekleniyor..."
        return "Tanimsiz Kisi", 200

    if auto_reg["active"] and time.time() < auto_reg["expires"] and auto_reg["count"] < auto_reg["target"]:
        auto_reg["count"] += 1
        c = auto_reg["count"]
        person_name = auto_reg["name"]
        label = f"Kamera-{c}"
        face_db.append({"name": person_name, "angle": label, "vec": query_vec})
        threading.Thread(target=save_vector_async, args=(person_name, label, query_vec), daemon=True).start()

        if c >= auto_reg["target"]:
            auto_reg["active"] = False
            last_debug_info = f"'{person_name}' kaydı tamamlandı (3/3)!"
        else:
            last_debug_info = f"'{person_name}' kaydediliyor ({c}/3)..."
        return person_name, 200

    best_score = -1.0
    best_candidate = "Yok"
    matched_name = "Tanimsiz Kisi"

    for item in face_db:
        score = float(recognizer.match(query_vec, item["vec"], cv2.FaceRecognizerSF_FR_COSINE))
        if score > best_score:
            best_score = score
            best_candidate = f"{item['name']} ({item['angle']})"
            if score >= 0.42:
                matched_name = item["name"]

    last_debug_info = f"Sonuç: {matched_name} (En yakın: {best_candidate} | Skor: {best_score:.2f})"
    threading.Thread(target=log_to_sheets_async, args=(matched_name,), daemon=True).start()
    return matched_name, 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
