import os
import time
import base64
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
detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.65, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

face_db = []
db_loaded = False
db_lock = threading.Lock()
last_debug_info = "ESP32-CAM bağlantısı bekleniyor..."
esp_frame_id = 0

def load_db_from_sheets(force=False):
    global face_db, db_loaded
    if db_loaded and not force:
        return
    with db_lock:
        if db_loaded and not force:
            return
        try:
            r = requests.get(SCRIPT_URL, params={"action": "get_faces"}, timeout=15)
            if r.status_code == 200:
                items = r.json()
                loaded = []
                for it in items:
                    vec = np.array(it["vec"], dtype=np.float32).reshape(1, -1)
                    loaded.append({"name": it["name"], "angle": it["angle"], "vec": vec})
                face_db = loaded
                db_loaded = True
                print(f"Sheets DB yuklendi: {len(face_db)} vektor", flush=True)
        except Exception as e:
            print("DB yukleme hatasi:", e, flush=True)

load_db_from_sheets()

HTML_PAGE = """
<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Biyometrik Yüz Tanıma Merkezi</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --card-border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --primary: #3b82f6;
      --primary-hover: #2563eb;
      --success: #10b981;
      --danger: #ef4444;
      --warning-bg: rgba(245, 158, 11, 0.15);
      --warning-text: #fbbf24;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 16px;
      max-width: 560px;
      margin: 0 auto;
      line-height: 1.5;
    }
    header {
      text-align: center;
      padding: 12px 0 20px;
    }
    header h1 { font-size: 22px; font-weight: 700; letter-spacing: -0.3px; }
    header p { font-size: 13px; color: var(--muted); margin-top: 4px; }
    .card {
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 20px;
      margin-bottom: 16px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.25);
    }
    .card-title {
      font-size: 16px;
      font-weight: 600;
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .status-pill {
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.15);
      color: #34d399;
      font-weight: 600;
    }
    .video-wrap {
      position: relative;
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #020617;
      border-radius: 12px;
      overflow: hidden;
      border: 2px solid var(--card-border);
    }
    video, img.esp-img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    video { transform: scaleX(-1); }
    .face-guide {
      position: absolute;
      inset: 14% 24%;
      border: 2px dashed rgba(59, 130, 246, 0.75);
      border-radius: 50%;
      pointer-events: none;
      transition: border-color 0.2s;
    }
    .face-guide.active {
      border-color: #10b981;
      border-style: solid;
      box-shadow: 0 0 0 9999px rgba(2, 6, 23, 0.45);
    }
    .overlay-instruction {
      position: absolute;
      bottom: 10px;
      left: 10px;
      right: 10px;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(6px);
      padding: 8px 12px;
      border-radius: 10px;
      font-size: 13px;
      text-align: center;
      font-weight: 600;
      color: #e2e8f0;
    }
    .progress-bar {
      width: 100%;
      height: 8px;
      background: #0f172a;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 12px;
      display: none;
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #3b82f6, #10b981);
      transition: width 0.25s ease;
    }
    input[type="text"], input[type="file"] {
      width: 100%;
      padding: 12px 14px;
      margin-top: 12px;
      border-radius: 10px;
      border: 1px solid var(--card-border);
      background: #0f172a;
      color: var(--text);
      font-size: 15px;
      outline: none;
    }
    input[type="text"]:focus { border-color: var(--primary); }
    .btn-row { display: flex; gap: 10px; margin-top: 12px; }
    button {
      width: 100%;
      padding: 12px 16px;
      border-radius: 10px;
      border: none;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      color: white;
      background: var(--primary);
      transition: opacity 0.2s, transform 0.1s;
    }
    button:active { transform: scale(0.99); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-success { background: var(--success); }
    .btn-outline { background: transparent; border: 1px solid var(--card-border); color: var(--muted); }
    .btn-sm { width: auto; padding: 6px 12px; font-size: 12px; border-radius: 8px; }
    .btn-danger { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    .debug-box {
      background: var(--warning-bg);
      color: var(--warning-text);
      padding: 10px 12px;
      border-radius: 10px;
      font-size: 13px;
      margin-bottom: 12px;
      font-weight: 500;
    }
    .msg-box {
      background: rgba(59, 130, 246, 0.15);
      color: #60a5fa;
      padding: 10px 12px;
      border-radius: 10px;
      font-size: 13px;
      margin-bottom: 12px;
    }
    .person-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 0;
      border-bottom: 1px solid var(--card-border);
    }
    .person-row:last-child { border-bottom: none; }
    .badge {
      display: inline-block;
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 6px;
      background: rgba(59, 130, 246, 0.2);
      color: #93c5fd;
      margin-left: 8px;
    }
  </style>
</head>
<body>
  <header>
    <h1>Biyometrik Yüz Tanıma Paneli</h1>
    <p>Telefon Kamerasıyla Geometrik Profil Oluştur • ESP32-CAM ile Anlık Tanı</p>
  </header>

  {% if message %}
    <div class="msg-box">{{ message }}</div>
  {% endif %}

  <!-- 1. TELEFON KAMERASI İLE KESİNTİSİZ BİYOMETRİK KAYIT -->
  <div class="card">
    <div class="card-title">
      <span>1. Telefon Kamerasıyla Hızlı Kayıt</span>
      <span class="status-pill" id="camBadge">Kamera Kapalı</span>
    </div>

    <div class="video-wrap">
      <video id="phoneVideo" autoplay playsinline muted></video>
      <div class="face-guide" id="faceGuide"></div>
      <div class="overlay-instruction" id="guideText">Kamerayı açıp yüzünüzü çerçevenin içine hizalayın</div>
    </div>

    <div class="progress-bar" id="progressBar">
      <div class="progress-fill" id="progressFill"></div>
    </div>

    <input type="text" id="personName" placeholder="Kişinin Adı Soyadı (Örn: Yeliz Karakaş)">

    <div class="btn-row">
      <button type="button" class="btn-outline" id="openCamBtn" onclick="initPhoneCamera()">Kamerayı Aç</button>
      <button type="button" class="btn-success" id="startScanBtn" onclick="startBiometricScan()" disabled>3 Açılı Kaydı Başlat</button>
    </div>
  </div>

  <!-- 2. ESP32-CAM CANLI TANIMA MONİTÖRÜ -->
  <div class="card">
    <div class="card-title">
      <span>2. ESP32-CAM Canlı Tanıma Akışı</span>
      <span class="status-pill">Bulut Aktif</span>
    </div>
    <div class="debug-box" id="espDebug">{{ debug_info }}</div>
    <div class="video-wrap" style="aspect-ratio: 4/3;">
      <img id="espPreview" class="esp-img" src="/latest.jpg?t=0" alt="ESP32 Son Kare" onerror="this.style.opacity=0.25">
    </div>
  </div>

  <!-- 3. GALERİDEN YÜKLEME ALTERNATİFİ -->
  <div class="card">
    <div class="card-title"><span>3. Galeriden Fotoğraf Yükle</span></div>
    <form method="post" action="/upload_photos" enctype="multipart/form-data">
      <input type="text" name="name" placeholder="Kişinin Adı Soyadı" required>
      <input type="file" name="photos" accept="image/*" multiple required>
      <button type="submit" style="margin-top: 12px;">Fotoğraflardan Biyometrik Veri Çıkar</button>
    </form>
  </div>

  <!-- 4. KALICI BULUT VERİTABANI -->
  <div class="card">
    <div class="card-title">
      <span>Kayıtlı Profiller ({{ grouped|length }})</span>
      <form method="post" action="/sync_db" style="margin:0;">
        <button type="submit" class="btn-outline btn-sm">Sheets Senkronize Et</button>
      </form>
    </div>
    {% for person, count in grouped.items() %}
      <div class="person-row">
        <div>
          <strong>{{ person }}</strong>
          <span class="badge">{{ count }} biyometrik nokta</span>
        </div>
        <form method="post" action="/delete" style="margin:0;">
          <input type="hidden" name="name" value="{{ person }}">
          <button type="submit" class="btn-danger btn-sm">Sil</button>
        </form>
      </div>
    {% else %}
      <p style="color: var(--muted); font-size: 13px;">Henüz kayıtlı kişi bulunmuyor.</p>
    {% endfor %}
  </div>

  <canvas id="captureCanvas" style="display:none;"></canvas>

  <script>
    let stream = null;
    let scanning = false;

    async function initPhoneCamera() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false
        });
        const video = document.getElementById("phoneVideo");
        video.srcObject = stream;
        document.getElementById("camBadge").innerText = "Canlı 30 FPS";
        document.getElementById("startScanBtn").disabled = false;
        document.getElementById("openCamBtn").innerText = "Kamera Açık";
        document.getElementById("guideText").innerText = "İsmi yazın ve '3 Açılı Kaydı Başlat' butonuna basın";
      } catch (err) {
        alert("Kamera izni alınamadı. Tarayıcı ayarlarından kamera izni verin veya HTTPS kullandığınızdan emin olun.");
      }
    }

    function captureFrameBase64() {
      const video = document.getElementById("phoneVideo");
      const canvas = document.getElementById("captureCanvas");
      canvas.width = video.videoWidth || 480;
      canvas.height = video.videoHeight || 360;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL("image/jpeg", 0.88);
    }

    const sleep = ms => new Promise(r => setTimeout(r, ms));

    async function startBiometricScan() {
      if (scanning) return;
      const name = document.getElementById("personName").value.trim();
      if (!name) {
        alert("Lütfen önce kişinin adını yazın.");
        return;
      }
      if (!stream) {
        await initPhoneCamera();
        if (!stream) return;
      }

      scanning = true;
      const btn = document.getElementById("startScanBtn");
      const guide = document.getElementById("faceGuide");
      const text = document.getElementById("guideText");
      const pBar = document.getElementById("progressBar");
      const pFill = document.getElementById("progressFill");

      btn.disabled = true;
      guide.classList.add("active");
      pBar.style.display = "block";

      const steps = [
        { label: "Düz", msg: "1/3: Kameraya DÜZ bakın...", pct: 33 },
        { label: "Sağ", msg: "2/3: Başınızı hafif SAĞA çevirin...", pct: 66 },
        { label: "Sol", msg: "3/3: Başınızı hafif SOLA çevirin...", pct: 100 }
      ];

      let successCount = 0;

      for (let i = 0; i < steps.length; i++) {
        text.innerText = steps[i].msg;
        await sleep(1400);

        for (let attempt = 0; attempt < 3; attempt++) {
          const imgB64 = captureFrameBase64();
          const res = await fetch("/api/register_frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: name, angle: steps[i].label, image: imgB64 })
          });
          const data = await res.json();
          if (data.ok) {
            successCount++;
            pFill.style.width = steps[i].pct + "%";
            break;
          }
          await sleep(400);
        }
      }

      guide.classList.remove("active");
      scanning = false;
      btn.disabled = false;

      if (successCount > 0) {
        text.innerText = "Tamamlandı! Biyometrik harita Google Sheets'e işlendi.";
        await sleep(800);
        location.reload();
      } else {
        text.innerText = "Yüz noktaları algılanamadı. Daha aydınlık ortamda tekrar deneyin.";
        pBar.style.display = "none";
      }
    }

    let lastEspId = -1;
    setInterval(() => {
      fetch("/api/esp_status")
        .then(r => r.json())
        .then(d => {
          document.getElementById("espDebug").innerText = d.debug;
          if (d.frame_id !== lastEspId && d.has_image) {
            lastEspId = d.frame_id;
            const img = document.getElementById("espPreview");
            img.style.opacity = 1;
            img.src = "/latest.jpg?t=" + d.frame_id + "_" + Date.now();
          }
        })
        .catch(() => {});
    }, 1000);
  </script>
</body>
</html>
"""

def extract_biometric_vector(img_bgr):
    h, w = img_bgr.shape[:2]
    # Büyük telefon fotoğraflarını hız ve doğruluk için ölçekle
    max_dim = max(h, w)
    if max_dim > 640:
        scale = 640.0 / max_dim
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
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
            timeout=12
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
    load_db_from_sheets()
    msg = request.args.get("msg", "")
    grouped = {}
    for item in face_db:
        grouped[item["name"]] = grouped.get(item["name"], 0) + 1
    return render_template_string(HTML_PAGE, grouped=grouped, message=msg, debug_info=last_debug_info)

@app.route("/sync_db", methods=["POST"])
def sync_db():
    load_db_from_sheets(force=True)
    return redirect(url_for("index", msg=f"Google Sheets veritabanı senkronize edildi ({len(face_db)} vektör)."))

@app.route("/latest.jpg")
def latest_jpg():
    if os.path.exists(LAST_CAPTURE_PATH):
        return send_file(LAST_CAPTURE_PATH, mimetype="image/jpeg")
    return "", 404

@app.route("/api/esp_status")
def api_esp_status():
    return jsonify({
        "debug": last_debug_info,
        "frame_id": esp_frame_id,
        "has_image": os.path.exists(LAST_CAPTURE_PATH)
    })

@app.route("/api/register_frame", methods=["POST"])
def api_register_frame():
    load_db_from_sheets()
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    angle = data.get("angle", "Düz").strip()
    img_b64 = data.get("image", "")

    if not name or "," not in img_b64:
        return jsonify({"ok": False}), 400

    raw = base64.b64decode(img_b64.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"ok": False}), 400

    vec_orig = extract_biometric_vector(img)
    if vec_orig is None:
        return jsonify({"ok": False, "reason": "no_face"})

    face_db.append({"name": name, "angle": angle, "vec": vec_orig})
    threading.Thread(target=save_vector_async, args=(name, angle, vec_orig), daemon=True).start()

    # Yatay aynalanmış biyometrik vektörü de otomatik çıkar
    vec_flip = extract_biometric_vector(cv2.flip(img, 1))
    if vec_flip is not None:
        face_db.append({"name": name, "angle": f"{angle}-Ayna", "vec": vec_flip})
        threading.Thread(target=save_vector_async, args=(name, f"{angle}-Ayna", vec_flip), daemon=True).start()

    return jsonify({"ok": True})

@app.route("/upload_photos", methods=["POST"])
def upload_photos():
    load_db_from_sheets()
    name = request.form.get("name", "").strip()
    files = request.files.getlist("photos")
    if not name or not files:
        return redirect(url_for("index", msg="İsim ve en az 1 fotoğraf seçmelisiniz."))

    added = 0
    for idx, f in enumerate(files):
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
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
    return redirect(url_for("index", msg=f"'{name}' için {added} biyometrik nokta Google Sheets'e kaydedildi!"))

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
    global last_debug_info, esp_frame_id
    load_db_from_sheets()
    raw_data = request.data
    if not raw_data:
        return "NO_IMAGE", 400

    frame = cv2.imdecode(np.frombuffer(raw_data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return "BAD_IMAGE", 400

    cv2.imwrite(LAST_CAPTURE_PATH, frame)
    esp_frame_id += 1

    query_vec = extract_biometric_vector(frame)
    if query_vec is None:
        last_debug_info = "Karede biyometrik yüz noktası tespit edilemedi."
        threading.Thread(target=log_to_sheets_async, args=("Tanimsiz Kisi",), daemon=True).start()
        return "Tanimsiz Kisi", 200

    # Kişi bazlı çoklu açı skorlaması
    person_scores = {}
    for item in face_db:
        score = float(recognizer.match(query_vec, item["vec"], cv2.FaceRecognizerSF_FR_COSINE))
        person_scores.setdefault(item["name"], []).append(score)

    best_person = None
    best_final_score = -1.0
    best_peak = -1.0

    for pname, scores in person_scores.items():
        scores_sorted = sorted(scores, reverse=True)
        peak = scores_sorted[0]
        top_avg = float(np.mean(scores_sorted[:3]))
        # En iyi eşleşme ile en iyi 3 açının ortalamasını birleştir
        combined = (peak * 0.7) + (top_avg * 0.3)
        if combined > best_final_score:
            best_final_score = combined
            best_peak = peak
            best_person = pname

    # Hem en yüksek açı >= 0.45 hem birleşik skor >= 0.41 olmalı
    if best_person and best_peak >= 0.45 and best_final_score >= 0.41:
        matched_name = best_person
    else:
        matched_name = "Tanimsiz Kisi"

    last_debug_info = f"Sonuç: {matched_name} | En Yakın: {best_person or 'Yok'} (Tepe: {best_peak:.2f} / Ort: {best_final_score:.2f})"
    threading.Thread(target=log_to_sheets_async, args=(matched_name,), daemon=True).start()
    return matched_name, 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
