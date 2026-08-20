import os
import re
import sys
import uuid
import subprocess
from pathlib import Path
from flask import abort, Flask, jsonify, render_template_string, request, send_from_directory
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

INFER_SCRIPT = Path(os.environ.get("SSR_INFER_SCRIPT", PROJECT_ROOT / "inference.py")).expanduser()
if not INFER_SCRIPT.is_absolute():
    INFER_SCRIPT = PROJECT_ROOT / INFER_SCRIPT
WEB_ROOT = Path(os.environ.get("SSR_WEB_ROOT", PROJECT_ROOT / ".runtime")).expanduser()
if not WEB_ROOT.is_absolute():
    WEB_ROOT = PROJECT_ROOT / WEB_ROOT
UPLOAD_ROOT = WEB_ROOT / "uploads"
OUTPUT_ROOT = WEB_ROOT / "outputs"

MODEL_PATH = os.environ.get("SSR_MODEL_PATH", str(PROJECT_ROOT / "models" / "sd2_base"))
UNET_PATH = os.environ.get("SSR_UNET_PATH", str(PROJECT_ROOT / "models" / "stage_one_unet" / "unet"))
VAE_PATH = os.environ.get(
    "SSR_VAE_PATH", str(PROJECT_ROOT / "models" / "stage_two_vae" / "checkpoint-26600")
)
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

for p in [WEB_ROOT, UPLOAD_ROOT, OUTPUT_ROOT]:
    p.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("SSR_MAX_UPLOAD_MB", "32")) * 1024 * 1024

HTML = r'''
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>影落无痕 · 图像去影演示平台</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: rgba(15, 23, 42, 0.72);
      --panel-strong: rgba(15, 23, 42, 0.92);
      --border: rgba(255,255,255,0.10);
      --text: #e5eefc;
      --sub: #9fb0d0;
      --brand: #6ea8ff;
      --brand-2: #8b5cf6;
      --shadow: 0 20px 60px rgba(0,0,0,.35);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(110,168,255,.18), transparent 28%),
        radial-gradient(circle at top right, rgba(139,92,246,.16), transparent 24%),
        linear-gradient(180deg, #0b1020 0%, #111827 100%);
      min-height: 100vh;
    }
    .wrap { max-width: 1320px; margin: 0 auto; padding: 28px 20px 42px; }
    .hero {
      position: relative; overflow: hidden; border: 1px solid var(--border);
      background: linear-gradient(135deg, rgba(17,24,39,.92) 0%, rgba(15,23,42,.84) 56%, rgba(30,41,59,.90) 100%);
      border-radius: 28px; padding: 28px 30px 26px; box-shadow: var(--shadow); backdrop-filter: blur(18px);
    }
    .hero:before {
      content: ""; position: absolute; right: -90px; top: -90px; width: 280px; height: 280px; border-radius: 50%;
      background: radial-gradient(circle, rgba(110,168,255,.26), transparent 64%);
    }
    .eyebrow {
      display: inline-flex; align-items: center; gap: 8px; padding: 8px 14px; border-radius: 999px;
      background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.08); font-size: 13px; color: #d8e6ff;
      margin-bottom: 14px;
    }
    h1 { margin: 0; font-size: 36px; line-height: 1.15; letter-spacing: .2px; }
    .hero p { margin: 12px 0 0; color: var(--sub); font-size: 15px; line-height: 1.75; max-width: 860px; }
    .stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 22px; }
    .stat { border: 1px solid var(--border); background: rgba(255,255,255,.04); border-radius: 20px; padding: 18px; }
    .stat .label { color: var(--sub); font-size: 12px; margin-bottom: 8px; }
    .stat .value { font-size: 22px; font-weight: 700; color: #f5f8ff; }
    .grid { display: grid; grid-template-columns: 420px 1fr; gap: 18px; margin-top: 20px; }
    .panel {
      border: 1px solid var(--border); background: var(--panel); border-radius: 24px; box-shadow: var(--shadow); backdrop-filter: blur(14px);
      padding: 18px;
    }
    .section-title { margin: 0 0 14px; font-size: 18px; font-weight: 700; color: #f2f7ff; }
    .section-sub { color: var(--sub); font-size: 13px; margin-bottom: 16px; line-height: 1.7; }
    .dropzone {
      width: 100%; min-height: 290px; border-radius: 20px; border: 1px dashed rgba(255,255,255,.16); background: rgba(255,255,255,.03);
      display: flex; align-items: center; justify-content: center; overflow: hidden; position: relative;
    }
    .dropzone img, .preview-card img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
    .upload-input { margin-top: 14px; width: 100%; }
    .btn {
      margin-top: 14px; width: 100%; min-height: 50px; border: none; border-radius: 16px; cursor: pointer;
      color: white; font-size: 15px; font-weight: 700; background: linear-gradient(135deg, var(--brand) 0%, var(--brand-2) 100%);
      box-shadow: 0 10px 30px rgba(110,168,255,.30);
    }
    .btn:disabled { opacity: .6; cursor: not-allowed; }
    .preview-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .preview-card {
      min-height: 360px; border-radius: 20px; overflow: hidden; border: 1px solid rgba(255,255,255,.10); background: rgba(255,255,255,.03);
      display: flex; align-items: center; justify-content: center; position: relative;
    }
    .preview-card .tag {
      position: absolute; left: 14px; top: 14px; padding: 6px 10px; border-radius: 999px; background: rgba(0,0,0,.36); font-size: 12px; color: #dce7ff;
      border: 1px solid rgba(255,255,255,.10);
    }
    .actions { display: flex; gap: 12px; margin-top: 16px; align-items: center; }
    .download {
      display: inline-flex; align-items: center; justify-content: center; min-height: 44px; padding: 0 18px; border-radius: 14px;
      text-decoration: none; color: white; background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.10);
    }
    pre {
      margin: 0; padding: 16px; border-radius: 18px; border: 1px solid rgba(255,255,255,.10); background: rgba(0,0,0,.25);
      color: #dbe7ff; min-height: 240px; white-space: pre-wrap; word-break: break-word; font-size: 12px; line-height: 1.65;
    }
    .footer-note { margin-top: 10px; color: var(--sub); font-size: 12px; }
    .hidden { display: none; }
    @media (max-width: 980px) {
      .grid { grid-template-columns: 1fr; }
      .preview-grid { grid-template-columns: 1fr; }
      h1 { font-size: 28px; }
      .stats { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div class="eyebrow">影落无痕 · Shadow Removal Platform</div>
      <h1>基于潜空间扩散与细节注入的<br>高质量图像去影演示平台</h1>
      <p>面向项目结项展示与算法演示场景构建。平台支持单张图片上传、自动去影推理、结果下载与日志查看，能够直观展示模型在复杂阴影场景下的恢复效果。</p>
      <div class="stats">
        <div class="stat"><div class="label">核心能力</div><div class="value">自动图像去影</div></div>
        <div class="stat"><div class="label">推理方式</div><div class="value">StableShadowRemoval</div></div>
        <div class="stat"><div class="label">展示定位</div><div class="value">项目结项与答辩演示</div></div>
      </div>
    </section>

    <section class="grid">
      <div>
        <div class="panel">
          <div class="section-title">上传待处理图片</div>
          <div class="section-sub">建议上传含明显阴影区域的 JPG / PNG 图片，单张展示效果最佳。为了保证演示稳定性，建议先使用中等分辨率图片测试。</div>
          <div class="dropzone" id="uploadPreviewWrap"><span id="uploadPlaceholder">请选择一张待处理图片</span><img id="uploadPreview" class="hidden"></div>
          <input class="upload-input" id="fileInput" type="file" accept="image/*">
          <button class="btn" id="runBtn">开始去影</button>
          <div class="footer-note">当前网页采用本地稳定推理脚本进行封装，优先保证答辩演示的完整性与可用性。</div>
        </div>
      </div>

      <div>
        <div class="panel">
          <div class="section-title">结果预览</div>
          <div class="section-sub">左侧为原图，右侧为去影结果。处理完成后可直接下载结果图，用于结项答辩、项目汇报与论文展示。</div>
          <div class="preview-grid">
            <div class="preview-card"><span class="tag">原图</span><img id="originPreview" class="hidden"></div>
            <div class="preview-card"><span class="tag">去影结果</span><img id="resultPreview" class="hidden"></div>
          </div>
          <div class="actions">
            <a id="downloadBtn" class="download hidden" href="#" download>下载结果图</a>
          </div>
        </div>

        <div class="panel" style="margin-top: 18px;">
          <div class="section-title">运行日志</div>
          <div class="section-sub">这里会显示推理执行状态，便于展示模型的实际运行过程与错误排查信息。</div>
          <pre id="logBox">等待上传图片并启动推理…</pre>
        </div>
      </div>
    </section>
  </div>

<script>
const fileInput = document.getElementById('fileInput');
const runBtn = document.getElementById('runBtn');
const logBox = document.getElementById('logBox');
const uploadPreview = document.getElementById('uploadPreview');
const originPreview = document.getElementById('originPreview');
const resultPreview = document.getElementById('resultPreview');
const uploadPlaceholder = document.getElementById('uploadPlaceholder');
const downloadBtn = document.getElementById('downloadBtn');

let currentFile = null;

fileInput.addEventListener('change', () => {
  const f = fileInput.files && fileInput.files[0];
  if (!f) return;
  currentFile = f;
  const url = URL.createObjectURL(f);
  uploadPreview.src = url;
  uploadPreview.classList.remove('hidden');
  originPreview.src = url;
  originPreview.classList.remove('hidden');
  uploadPlaceholder.classList.add('hidden');
  logBox.textContent = '图片已载入，点击“开始去影”即可启动推理。';
  resultPreview.classList.add('hidden');
  resultPreview.removeAttribute('src');
  downloadBtn.classList.add('hidden');
  downloadBtn.removeAttribute('href');
});

runBtn.addEventListener('click', async () => {
  if (!currentFile) {
    alert('请先上传图片。');
    return;
  }
  runBtn.disabled = true;
  runBtn.textContent = '处理中…';
  logBox.textContent = '正在启动推理，请稍候…';

  const formData = new FormData();
  formData.append('image', currentFile);

  try {
    const resp = await fetch('/api/run', { method: 'POST', body: formData });
    const data = await resp.json();

    if (!resp.ok || !data.ok) {
      logBox.textContent = data.log || data.error || '推理失败。';
      runBtn.disabled = false;
      runBtn.textContent = '开始去影';
      return;
    }

    if (data.origin_url) {
      originPreview.src = data.origin_url + '?t=' + Date.now();
      originPreview.classList.remove('hidden');
    }
    if (data.result_url) {
      resultPreview.src = data.result_url + '?t=' + Date.now();
      resultPreview.classList.remove('hidden');
      downloadBtn.href = data.download_url;
      downloadBtn.classList.remove('hidden');
    }
    logBox.textContent = data.log || '推理完成。';
  } catch (e) {
    logBox.textContent = '请求失败：' + String(e);
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = '开始去影';
  }
});
</script>
</body>
</html>
'''


def _find_result_file(result_dir: Path) -> Path | None:
    candidates = [
        path
        for path in result_dir.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]


def _request_directory(root: Path, req_id: str) -> Path:
    if re.fullmatch(r"[0-9a-f]{12}", req_id) is None:
        abort(404)
    return root / req_id


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/files/<req_id>/<kind>/<filename>")
def serve_file(req_id, kind, filename):
    if kind not in {"origin", "result"}:
        abort(404)
    base = UPLOAD_ROOT if kind == "origin" else OUTPUT_ROOT
    return send_from_directory(_request_directory(base, req_id), filename)


@app.route("/download/<req_id>/<filename>")
def download_file(req_id, filename):
    return send_from_directory(_request_directory(OUTPUT_ROOT, req_id), filename, as_attachment=True)


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True})


@app.route("/api/run", methods=["POST"])
def api_run():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"ok": False, "error": "请先上传图片。"}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        return jsonify({"ok": False, "error": "仅支持 JPG、PNG、WEBP 或 BMP 图片。"}), 400
    if not INFER_SCRIPT.is_file():
        return jsonify({"ok": False, "error": f"未找到推理脚本：{INFER_SCRIPT}"}), 500

    req_id = uuid.uuid4().hex[:12]
    req_upload_dir = UPLOAD_ROOT / req_id
    req_output_dir = OUTPUT_ROOT / req_id
    req_upload_dir.mkdir(parents=True, exist_ok=True)
    req_output_dir.mkdir(parents=True, exist_ok=True)

    safe_name = secure_filename(Path(file.filename).name) or f"input{suffix}"
    dst = req_upload_dir / safe_name
    file.save(dst)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    env.pop("OMP_NUM_THREADS", None)
    env["SSR_IMAGE_FOLDER"] = str(req_upload_dir)
    env["SSR_RESULT_DIR"] = str(req_output_dir)
    env["SSR_MODEL_PATH"] = MODEL_PATH
    env["SSR_UNET_PATH"] = UNET_PATH
    env["SSR_VAE_PATH"] = VAE_PATH

    cmd = [sys.executable, str(INFER_SCRIPT)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(INFER_SCRIPT.parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=int(os.environ.get("SSR_INFER_TIMEOUT", "1800")),
        )
    except subprocess.TimeoutExpired as exc:
        timeout_output = exc.stdout or b""
        if isinstance(timeout_output, bytes):
            timeout_output = timeout_output.decode("utf-8", errors="replace")
        log_text = timeout_output[-6000:]
        return jsonify({"ok": False, "error": "推理超时", "log": log_text}), 504
    log_text = proc.stdout[-6000:]

    if proc.returncode != 0:
        return jsonify({"ok": False, "error": "推理失败", "log": log_text}), 500

    result_file = _find_result_file(req_output_dir)
    if result_file is None:
        return jsonify({"ok": False, "error": "推理完成，但没有找到输出图片", "log": log_text}), 500

    return jsonify({
        "ok": True,
        "origin_url": f"/files/{req_id}/origin/{safe_name}",
        "result_url": f"/files/{req_id}/result/{result_file.name}",
        "download_url": f"/download/{req_id}/{result_file.name}",
        "log": log_text,
    })


if __name__ == "__main__":
    app.run(
        host=os.environ.get("SSR_HOST", "127.0.0.1"),
        port=int(os.environ.get("SSR_PORT", "6006")),
        debug=False,
    )
