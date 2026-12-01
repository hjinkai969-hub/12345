const MODEL_URL =
  "https://huggingface.co/onnxmodelzoo/squeezenet1.1-7/resolve/main/squeezenet1.1-7.onnx";

let imagenetClasses = null;
const sessionCache = {};

const previewImg = document.getElementById("previewImg");
const fileNameLabel = document.getElementById("fileNameLabel");
const statusBanner = document.getElementById("statusBanner");
const predictionsContainer = document.getElementById("predictionsContainer");
const runBtn = document.getElementById("runBtn");

// 產生本地內建範例圖 Data URL（避免外部圖床連線失敗導致 broken state）
function generateSampleDataUrl(type) {
  const c = document.createElement("canvas");
  c.width = 224;
  c.height = 224;
  const ctx = c.getContext("2d");

  if (type === "samoyed") {
    // 淺藍背景 + 白色薩摩耶犬輪廓與微笑臉部示意圖
    ctx.fillStyle = "#dcebf7";
    ctx.fillRect(0, 0, 224, 224);

    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(112, 122, 62, 0, Math.PI * 2);
    ctx.fill();

    // 耳朵
    ctx.beginPath();
    ctx.moveTo(66, 82);
    ctx.lineTo(54, 42);
    ctx.lineTo(92, 66);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(158, 82);
    ctx.lineTo(170, 42);
    ctx.lineTo(132, 66);
    ctx.closePath();
    ctx.fill();

    // 眼睛與鼻子
    ctx.fillStyle = "#1f2328";
    ctx.beginPath();
    ctx.arc(90, 114, 6, 0, Math.PI * 2);
    ctx.arc(134, 114, 6, 0, Math.PI * 2);
    ctx.arc(112, 130, 7, 0, Math.PI * 2);
    ctx.fill();
  } else {
    // 海天背景 + 鵜鶘鳥身與大鳥喙示意圖
    ctx.fillStyle = "#8ecae6";
    ctx.fillRect(0, 0, 224, 145);
    ctx.fillStyle = "#219ebc";
    ctx.fillRect(0, 145, 224, 79);

    ctx.fillStyle = "#f8f9fa";
    ctx.beginPath();
    ctx.ellipse(115, 136, 52, 34, -0.15, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#ffb703";
    ctx.beginPath();
    ctx.moveTo(74, 112);
    ctx.lineTo(24, 136);
    ctx.lineTo(84, 132);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#1f2328";
    ctx.beginPath();
    ctx.arc(96, 112, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  return c.toDataURL("image/png");
}

window.addEventListener("DOMContentLoaded", () => {
  loadSample("pelican");
});

function loadSample(key) {
  const isSamoyed = key === "samoyed";
  previewImg.src = generateSampleDataUrl(isSamoyed ? "samoyed" : "pelican");
  fileNameLabel.textContent = isSamoyed ? "sample-samoyed.png" : "sample-pelican.png";
  predictionsContainer.innerHTML = "";
  setStatus(`已載入內建範例圖片：${fileNameLabel.textContent}，請點擊「Run SqueezeNet Inference」。`, "warn");
}

document.getElementById("imageUpload").addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const objectUrl = URL.createObjectURL(file);
  previewImg.src = objectUrl;
  fileNameLabel.textContent = file.name;
  predictionsContainer.innerHTML = "";
  setStatus(`已選擇本機檔案：${file.name}，請點擊「Run SqueezeNet Inference」。`, "warn");
});

function setStatus(message, type = "warn") {
  statusBanner.className = `status-line status-${type}`;
  statusBanner.textContent = message;
}

async function getImageNetLabels() {
  if (imagenetClasses) return imagenetClasses;
  const resp = await fetch(
    "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
  );
  imagenetClasses = await resp.json();
  return imagenetClasses;
}

function preprocessImageToTensor(imgElement) {
  if (!imgElement.complete || imgElement.naturalWidth === 0) {
    throw new Error("圖片尚未載入完成或圖片已損壞，請重新選擇範例或上傳圖片。");
  }

  const width = 224;
  const height = 224;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, width, height);

  const { data } = ctx.getImageData(0, 0, width, height);
  const float32Data = new Float32Array(1 * 3 * height * width);

  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const channelSize = width * height;

  for (let i = 0; i < channelSize; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;

    float32Data[i] = (r - mean[0]) / std[0];
    float32Data[channelSize + i] = (g - mean[1]) / std[1];
    float32Data[channelSize * 2 + i] = (b - mean[2]) / std[2];
  }

  return new ort.Tensor("float32", float32Data, [1, 3, height, width]);
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits).map((v) => Math.exp(v - maxLogit));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sumExps);
}

async function getOrCreateSession(preferredBackend) {
  if (sessionCache[preferredBackend]) {
    return { session: sessionCache[preferredBackend], usedBackend: preferredBackend, fallbackMsg: "" };
  }

  try {
    const session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: [preferredBackend]
    });
    sessionCache[preferredBackend] = session;
    return { session, usedBackend: preferredBackend, fallbackMsg: "" };
  } catch (err) {
    if (preferredBackend === "webgl") {
      const fallbackSession = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ["wasm"]
      });
      sessionCache["wasm"] = fallbackSession;
      return {
        session: fallbackSession,
        usedBackend: "wasm",
        fallbackMsg: `偵測到 ${err.message}，已自動切換為 WASM 後端完成推論。`
      };
    }
    throw err;
  }
}

async function runSqueezeNetInference() {
  runBtn.disabled = true;
  predictionsContainer.innerHTML = "";

  try {
    const preferredBackend = document.getElementById("backendSelect").value;
    setStatus(`正在初始化 ONNX Runtime (${preferredBackend.toUpperCase()}) 並載入 SqueezeNet 模型...`, "warn");

    const t0 = performance.now();
    const [{ session, usedBackend, fallbackMsg }, labels] = await Promise.all([
      getOrCreateSession(preferredBackend),
      getImageNetLabels()
    ]);

    const inputTensor = preprocessImageToTensor(previewImg);
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    const tInferStart = performance.now();
    const results = await session.run({ [inputName]: inputTensor });
    const tInferEnd = performance.now();

    const outputData = results[outputName].data;
    const probabilities = softmax(outputData);

    const top5 = probabilities
      .map((prob, index) => ({
        index,
        label: labels[index] || `Class #${index}`,
        prob
      }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 5);

    const inferTimeMs = (tInferEnd - tInferStart).toFixed(1);
    const totalTimeMs = (tInferEnd - t0).toFixed(1);

    const statusText = fallbackMsg
      ? `${fallbackMsg} 推論耗時：${inferTimeMs} ms`
      : `推論完成！執行後端：${usedBackend.toUpperCase()} ｜ 模型推論耗時：${inferTimeMs} ms（總耗時：${totalTimeMs} ms）`;

    setStatus(statusText, "ok");

    predictionsContainer.innerHTML = top5
      .map((item, rank) => {
        const pct = (item.prob * 100).toFixed(2);
        return `
          <div class="result-bar">
            <div class="result-label">
              <span><strong>#${rank + 1} ${item.label}</strong> (ID: ${item.index})</span>
              <span>${pct}%</span>
            </div>
            <div class="bar-bg">
              <div class="bar-fill" style="width: ${Math.max(pct, 2)}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
  } catch (error) {
    console.error(error);
    setStatus(`推論發生錯誤：${error.message}`, "err");
  } finally {
    runBtn.disabled = false;
  }
}