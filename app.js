"use strict";
const METHODS = ["qutcc", "im2im", "deepensemble", "mcdropout"],
  NAMES = { dps_lm: "DPS-LM", qutcc: "QUTCC", im2im: "Im2im", deepensemble: "Deep ensemble", mcdropout: "MC dropout" },
  COLORS = { dps_lm: "#a8cf80", qutcc: "#63dbce", im2im: "#f2b76a", deepensemble: "#a78bfa", mcdropout: "#f87171" };
const MIR_NAMES = { ...NAMES, deepensemble: "MSE ensemble" };
const $ = (s) => document.querySelector(s);
let data, assets, index = 0, example = null, busy = false,
  point = { x: 240, y: 135 }, requestSerial = 0;
const CACHE = new Map();
const exportVersion = { dps_lm: "?v=whole-pixel-90", mcdropout: "?v=mc-grid-44", deepensemble: "?v=mse-ensemble-47" };

function controls(disabled) {
  window.exampleBrowser?.setBusy(disabled);
  for (const id of ["example", "previous", "next", "random"])
    $("#" + id).disabled = disabled;
}

async function unpack(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(`HTTP ${response.status}`);
  const decompressed = new Response(response.body.pipeThrough(new DecompressionStream("gzip"))),
    buffer = await decompressed.arrayBuffer(),
    view = new DataView(buffer),
    length = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))),
    start = 4 + length,
    arrays = {};
  for (const d of header.arrays) {
    const bytes = new Uint8Array(buffer, start + d.offset, d.length);
    if (d.encoding === "uint8") {
      arrays[d.name] = Uint8Array.from(bytes);
    } else if (d.encoding === "float16") {
      // byte-shuffled float16: 2 planes of N bytes (low-byte plane, high-byte plane)
      const size = bytes.length / 2, out = new Float32Array(size);
      for (let i = 0; i < size; i++) {
        const h = bytes[i] | (bytes[size + i] << 8);
        const s = (h >> 15) & 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
        if (e === 0) out[i] = s ? -0 : 0;
        else if (e === 31) out[i] = f ? NaN : (s ? -Infinity : Infinity);
        else out[i] = (s ? -1 : 1) * (1 + f * (1 / 1024)) * Math.pow(2, e - 15);
      }
      arrays[d.name] = out;
    } else {
      // byte-shuffled float32: 4 planes
      const size = bytes.length / 4, ordered = new Uint8Array(bytes.length);
      for (let byte = 0; byte < 4; byte++)
        for (let i = 0; i < size; i++)
          ordered[4 * i + byte] = bytes[byte * size + i];
      arrays[d.name] = new Float32Array(ordered.buffer);
    }
  }
  return { ...header, ...arrays };
}

function heat(v) {
  const t = Math.min(1, Math.max(0, v)),
    stops = [[20,35,60],[34,95,157],[35,185,172],[243,203,85],[250,112,82]],
    i = Math.min(3, Math.floor(t * 4)), f = t * 4 - i;
  return stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f));
}

// Applies a separable Gaussian blur to a scalar map. Kernel radius is 3σ; boundary pixels are replicated.
function smoothMap(values, sigma, width, height) {
  const radius = Math.max(1, Math.round(3 * sigma));
  const weights = Array.from({length: 2 * radius + 1}, (_, i) => Math.exp(-((i - radius) ** 2) / (2 * sigma ** 2)));
  const sum = weights.reduce((a, b) => a + b, 0);
  const horizontal = new Float32Array(values.length);
  const result = new Float32Array(values.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let total = 0;
      for (let dx = -radius; dx <= radius; dx++) {
        const xx = Math.max(0, Math.min(width - 1, x + dx));
        total += weights[dx + radius] * values[y * width + xx];
      }
      horizontal[y * width + x] = total / sum;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let total = 0;
      for (let dy = -radius; dy <= radius; dy++) {
        const yy = Math.max(0, Math.min(height - 1, y + dy));
        total += weights[dy + radius] * horizontal[yy * width + x];
      }
      result[y * width + x] = total / sum;
    }
  }
  return result;
}

function spearmanCorr(a, b) {
  const n = a.length;
  const rank = arr => {
    const idx = Array.from({length: n}, (_, i) => i).sort((x, y) => arr[x] - arr[y]);
    const r = new Float32Array(n);
    for (let i = 0; i < n;) {
      let end = i + 1;
      while (end < n && arr[idx[end]] === arr[idx[i]]) end++;
      const averageRank = (i + end - 1) / 2;
      for (let j = i; j < end; j++) r[idx[j]] = averageRank;
      i = end;
    }
    return r;
  };
  const rA = rank(a), rB = rank(b), m = (n - 1) / 2;
  let num = 0, dA = 0, dB = 0;
  for (let i = 0; i < n; i++) {
    const ea = rA[i] - m, eb = rB[i] - m;
    num += ea * eb; dA += ea * ea; dB += eb * eb;
  }
  return num / Math.sqrt(dA * dB);
}

function computeAUSE(error, width) {
  const n = error.length;
  const idxU = Array.from({length: n}, (_, i) => i).sort((a, b) => width[b] - width[a]);
  const idxO = Array.from({length: n}, (_, i) => i).sort((a, b) => error[b] - error[a]);
  const steps = 100;
  let sArea = 0, oArea = 0, sPrev = 0, oPrev = 0;
  for (let s = 0; s <= steps; s++) {
    const keep = Math.max(1, Math.floor(n * (1 - s / steps)));
    let sSum = 0, oSum = 0;
    for (let i = n - keep; i < n; i++) { sSum += error[idxU[i]]; oSum += error[idxO[i]]; }
    const sMean = sSum / keep, oMean = oSum / keep;
    if (s > 0) { sArea += (sPrev + sMean) / 2; oArea += (oPrev + oMean) / 2; }
    sPrev = sMean; oPrev = oMean;
  }
  return (sArea - oArea) / steps;
}

function widthKey(model, kind, ex) {
  ex ??= example;
  return kind === "width" && model === ex.models.qutcc && !$("#signedWidth").checked
    ? "absoluteWidth" : kind;
}

function rawMap(model, kind, ex) {
  ex ??= example;
  kind = widthKey(model, kind, ex);
  if (model[kind]) return model[kind];
  const {width, height, target} = ex;
  const count = width * height;
  const values = new Float32Array(count);
  for (let i = 0; i < values.length; i++) {
    for (let c = 0; c < 3; c++) {
      const k = c * count + i;
      values[i] += (kind === "error" ? Math.abs(target[k] / 255 - model.prediction[k])
        : kind === "absoluteWidth" ? Math.abs(model.upper[k] - model.lower[k])
        : model.upper[k] - model.lower[k]) / 3;
    }
  }
  model[kind] = values;
  return values;
}

function medianFilter(arr, width, height) {
  const out = new Float32Array(arr.length);
  const buf = new Float32Array(100);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let n = 0;
      for (let dy = -5; dy <= 4; dy++)
        for (let dx = -5; dx <= 4; dx++) {
          buf[n++] = arr[Math.max(0, Math.min(height - 1, y + dy)) * width + Math.max(0, Math.min(width - 1, x + dx))];
        }
      buf.subarray(0, 100).sort();
      out[y * width + x] = buf[50];
    }
  }
  return out;
}

function displayMap(model, kind, ex, blurEl) {
  ex ??= example;
  const raw = rawMap(model, kind, ex);
  const sigma = Number((blurEl ?? $("#blur")).value);
  const median = document.getElementById("medianFilter")?.checked;
  if (!sigma && !median) return raw;
  const cacheKey = `${median ? "m" : ""}${sigma}`;
  model.smoothed ??= {};
  model.smoothed[cacheKey] ??= {};
  const wk = widthKey(model, kind, ex);
  if (model.smoothed[cacheKey][wk]) return model.smoothed[cacheKey][wk];
  let arr = median ? medianFilter(raw, ex.width, ex.height) : raw;
  if (sigma) arr = smoothMap(arr, sigma, ex.width, ex.height);
  return model.smoothed[cacheKey][wk] = arr;
}

// Each scene, model, and blur setting has its own cached error map.
const metricsByErrorMap = new WeakMap();
function uncertaintyMetrics(model, ex, blurEl) {
  const error = displayMap(model, "error", ex, blurEl);
  if (!metricsByErrorMap.has(error)) {
    const width = displayMap(model, "absoluteWidth", ex, blurEl);
    metricsByErrorMap.set(error, {
      spearman: spearmanCorr(error, width),
      ause: computeAUSE(error, width),
    });
  }
  return metricsByErrorMap.get(error);
}

function staticMapColumn(buttonId) {
  return document.getElementById(buttonId).getAttribute("aria-pressed") === "true"
    ? ["uncovered", "Uncovered pixels"] : ["width", "Uncertainty"];
}

function bindUncoveredToggle(buttonId, redraw) {
  const button = document.getElementById(buttonId);
  button.onclick = () => {
    const on = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(on));
    button.textContent = on ? "Show uncertainty" : "Show uncovered pixels";
    redraw();
  };
}

function pixelOutsideBounds(target, model, pixel, count) {
  for (let channel = 0; channel < 3; channel++) {
    const i = channel * count + pixel;
    const truth = Math.fround(target[i] / 255);
    if (truth < model.lower[i] || truth > model.upper[i]) return true;
  }
  return false;
}

function paint(canvas, kind, model, pctx, scale = 1) {
  const ex = pctx?.ex ?? example;
  const blurEl = pctx?.blurEl ?? null;
  const thresholdEl = pctx?.thresholdEl ?? document.getElementById("widthThreshold");
  const inspectorEl = pctx?.inspectorEl ?? $("#pixelInspector");
  const pt = pctx?.pt ?? point;
  const { width: w, height: h } = ex, N = w * h;
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(w, h);
  let arr;
  if (kind === "measurement" || kind === "target") arr = ex[kind];
  else if (kind === "error" || kind === "width") {
    arr = displayMap(ex.models[model], kind, ex, blurEl);
  }
  else arr = ex.models[model][kind === "uncovered" ? "prediction" : kind];
  const markCrossing = kind === "width" && model === "qutcc" && $("#signedWidth").checked;
  const qModel = ex.models.qutcc;
  const threshold = kind === "width" ? Number(thresholdEl?.value ?? 0) : 0;
  for (let i = 0; i < N; i++) {
    let rgb;
    if (kind === "error" || kind === "width") {
      const v = arr[i] / scale;
      rgb = (threshold > 0 && v < threshold) ? [0, 0, 0] : heat(v);
      if (markCrossing && (qModel.lower[i] > qModel.upper[i] ||
          qModel.lower[N+i] > qModel.upper[N+i] || qModel.lower[2*N+i] > qModel.upper[2*N+i]))
        rgb = [227,32,201];
    } else if (kind === "uncovered" && !pixelOutsideBounds(ex.target, ex.models[model], i, N)) {
      rgb = [255, 255, 255];
    } else {
      rgb = [0, 1, 2].map((c) => Math.max(0, Math.min(255,
        arr[c * N + i] * (arr instanceof Uint8Array ? 1 : 255))));
    }
    for (let c = 0; c < 3; c++) img.data[4 * i + c] = rgb[c];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  if (kind !== "measurement" && inspectorEl.open) HeatmapPixels.drawCanvas(canvas, pt.x + 0.5, pt.y + 0.5);
  if (kind === "measurement") { canvas.onclick = null; return; }
  if (pctx?.onPixelClick) {
    canvas.onclick = pctx.onPixelClick(canvas);
  } else {
    canvas.onclick = (e) => {
      const r = canvas.getBoundingClientRect();
      point = {
        x: Math.max(0, Math.min(w - 1, Math.floor(((e.clientX - r.left) / r.width) * w))),
        y: Math.max(0, Math.min(h - 1, Math.floor(((e.clientY - r.top) / r.height) * h))),
      };
      $("#pixelInspector").open = true;
      drawImages();
    };
  }
}

function renderPixel() {
  if (!example) return;
  const N = example.width * example.height, p = point.y * example.width + point.x,
    ch = $("#channel").value, channels = ch === "rgb" ? [0, 1, 2] : [Number(ch)];
  const read = (a, byte = false) =>
    channels.reduce((sum, c) => sum + a[c * N + p] / (byte ? 255 : 1), 0) / channels.length;
  const target = read(example.target, true);
  $("#pixelTitle").textContent = `Selected pixel (${point.x}, ${point.y})`;
  $("#pixelTruth").textContent =
    `Ground truth: ${target.toFixed(6)} · ${ch === "rgb" ? "RGB average" : ["Red", "Green", "Blue"][Number(ch)]}`;
  $("#pixelSpread").textContent = "MC dropout SD across 50 passes (RGB mean): " + example.models.mcdropout.spread[p].toFixed(6);
  $("#pixelRows").innerHTML = Object.keys(example.models).map((method) => {
    const m = example.models[method];
    if (!m) return `<tr><td>${MIR_NAMES[method]}</td><td colspan="5">Inference pending</td></tr>`;
    const pred = read(m.prediction), lo = read(m.lower), hi = read(m.upper);
    const err = channels.reduce((s, c) => s + Math.abs(example.target[c * N + p] / 255 - m.prediction[c * N + p]), 0) / channels.length;
    const width = method === "qutcc" && !$("#signedWidth").checked
      ? channels.reduce((sum, c) => sum + Math.abs(m.upper[c*N+p] - m.lower[c*N+p]), 0) / channels.length
      : hi - lo;
    return `<tr><td>${MIR_NAMES[method]}</td>${[pred, lo, hi, err, width].map((v) => `<td>${v.toFixed(6)}</td>`).join("")}</tr>`;
  }).join("");
}

function methodScale(method) {
  const arrMax = arr => arr.reduce((m, v) => v > m ? v : m, 0);
  const m = example?.models[method];
  if (!m) return 1e-9;
  return Math.max(1e-9, arrMax(displayMap(m, "error")), arrMax(displayMap(m, "width")));
}

function mirflickrScale() {
  const arrMax = arr => arr.reduce((m, v) => v > m ? v : m, 0);
  const exclude = document.getElementById("excludeEnsemble")?.checked;
  let s = 1e-9;
  for (const method of Object.keys(example.models)) {
    if (exclude && method === "deepensemble") continue;
    const m = example?.models[method];
    if (!m) continue;
    s = Math.max(s, arrMax(displayMap(m, "error")), arrMax(displayMap(m, "width")));
  }
  return s;
}

function drawImages() {
  if (!example) return;
  const indiv = document.getElementById("individualScale")?.checked;
  const sharedScale = indiv ? null : mirflickrScale();
  const eEl = document.getElementById("scaleE");
  const wEl = document.getElementById("scaleW");
  if (eEl) eEl.textContent = indiv ? "per-model" : sharedScale.toFixed(3);
  if (wEl) wEl.textContent = indiv ? "per-model" : sharedScale.toFixed(3);
  paint($("#measurement"), "measurement");
  paint($("#target"), "target");
  const scales = indiv ? Object.fromEntries(Object.keys(example.models).map(m => [m, methodScale(m)])) : null;
  for (const c of document.querySelectorAll("#matrix canvas"))
    paint(c, c.dataset.kind, c.dataset.method, null, indiv ? scales[c.dataset.method] : sharedScale);
  for (const method of Object.keys(example.models)) {
    const barEl = document.getElementById(`indiv-scale-${method}`);
    if (!barEl) continue;
    if (indiv && example?.models[method]) {
      barEl.style.display = "";
      barEl.querySelector(".indiv-scale-val").textContent = scales[method].toFixed(3);
    } else {
      barEl.style.display = "none";
    }
  }
  renderPixel();
}

function renderExample() {
  window.exampleBrowser?.update(index);
  const cols = [
    ["prediction", "Reconstruction"], ["error", "Absolute error"], staticMapColumn("uncovered"),
    ["lower", "Lower bound (LB)"], ["upper", "Upper bound (UB)"],
  ];
  const isBound = (kind) => kind === "lower" || kind === "upper";
  let html = `<div class="method-row col-headers"><div class="method-label"></div>` +
    cols.map(([kind, label]) => `<div class="${isBound(kind) ? "bound-image" : ""}">${label}</div>`).join("") +
    `</div>`;
  for (const method of Object.keys(example.models)) {
    const m = example.models[method];
    let widthLabel = "";
    if (m) {
      const widths = rawMap(m, "width");
      const mean = widths.reduce((sum, width) => sum + width, 0) / widths.length;
      widthLabel = `<small class="mean-width" title="Mean width across all pixels and RGB channels">Mean width ${mean.toFixed(4)}</small>`;
      const { ssim, psnr, lpips, wholePixelCoverage } = data.scenes[index].metrics[method];
      if (method === "dps_lm") {
        widthLabel = '<small class="mean-width">100 draws · fit on this image</small>' + widthLabel +
          `<small class="mean-width" title="All three RGB values inside their bounds">Whole-pixel coverage ${(100 * wholePixelCoverage).toFixed(2)}%</small>`;
      }
      const { spearman, ause } = uncertaintyMetrics(m, example, $("#blur"));
      widthLabel += `<small class="mean-width">SSIM ${ssim.toFixed(4)}</small>` +
        `<small class="mean-width">PSNR ${psnr.toFixed(2)} dB</small>` +
        `<small class="mean-width">LPIPS ${lpips.toFixed(4)}</small>` +
        `<small class="mean-width metric-gap">Spearman ${spearman.toFixed(4)}</small>` +
        `<small class="mean-width">AUSE ${ause.toFixed(4)}</small>`;
    }
    const nameDiv = `<div class="method-label" style="color:${COLORS[method]}">${MIR_NAMES[method]}${widthLabel}<div class="map-key indiv-scale-bar" id="indiv-scale-${method}" style="display:none"><span class="gradient" style="width:50px" aria-hidden="true"></span><span class="scale-tick indiv-scale-val">…</span></div></div>`;
    if (!m) {
      html += `<div class="method-row">${nameDiv}<p class="pending-method">Inference pending.</p></div>`;
      continue;
    }
    const figures = cols.map(([kind, label]) => {
      const dropoutBound = method === "mcdropout" && isBound(kind);
      return `<figure class="${isBound(kind) ? "bound-image" : ""}"><figcaption class="panel-title${dropoutBound ? " dropout-bound" : ""}">${label}</figcaption><canvas class="image" aria-label="${MIR_NAMES[method]} ${label}" data-kind="${kind}" data-method="${method}"></canvas></figure>`;
    }).join("");
    html += `<div class="method-row">${nameDiv}${figures}</div>`;
  }
  $("#matrix").innerHTML = html;
  drawImages();
  $("#status").textContent = `${index + 1} / ${data.scenes.length} · ${example.id} · Im2im SSIM ${data.scenes[index].ssim.toFixed(3)}`;
}

async function loadExample() {
  const serial = ++requestSerial;
  busy = true; controls(true);
  $("#status").textContent = "Loading…";
  const key = String(index);
  try {
    let item = CACHE.get(key);
    if (!item) {
      const methods = data.scenes[index].metrics.dps_lm ? [...METHODS, "dps_lm"] : METHODS;
      const loaded = await Promise.all(methods.map((m) =>
        unpack(`${assets.base}/${m}/example_${String(index).padStart(2, "0")}.bin.gz${exportVersion[m] ?? ""}`)));
      for (let i = 1; i < loaded.length; i++)
        if (String(loaded[i].id) !== String(loaded[0].id) || loaded[i].prediction.length !== loaded[0].target.length)
          throw Error("Example pairing mismatch");
      if (loaded[0].id !== data.scenes[index].id) throw Error("Scene ID differs from label");
      const shape = loaded[0].arrays.find((d) => d.name === "target").shape;
      item = {
        id: loaded[0].id, width: shape[2], height: shape[1],
        measurement: loaded[0].measurement, target: loaded[0].target,
        models: Object.fromEntries(methods.map((m, i) => [m, loaded[i]])),
      };
      if (CACHE.size > 5) CACHE.delete(CACHE.keys().next().value);
      CACHE.set(key, item);
    }
    if (serial !== requestSerial) return;
    example = item;
    point.x = Math.min(point.x, item.width - 1);
    point.y = Math.min(point.y, item.height - 1);
    renderExample();
    const u = new URL(location.href);
    u.searchParams.set("example", index);
    history.replaceState(null, "", u);
  } catch (e) {
    if (serial === requestSerial)
      $("#status").textContent = "Could not load example: " + e.message;
    console.error(e);
  } finally {
    if (serial === requestSerial) { busy = false; controls(false); }
  }
}

function initWGTPictures() {
  const rows = [["qutcc", "im2im"], ["deepensemble", "mcdropout"]];
  $("#wgt-grid").innerHTML = rows.map(pair =>
    `<div class="wgt-row">${pair.map(method => `
      <div class="wgt-method">
        <div class="wgt-method-header">
          <span class="wgt-method-name" style="color:${COLORS[method]}">${MIR_NAMES[method]}</span>
          <span class="wgt-avg-width">(avg width: N/A)</span>
          <span class="wgt-max-width" style="display:none"></span>
        </div>
        <div class="wgt-pair">
          <figure><figcaption>Reconstruction</figcaption><canvas data-kind="prediction" data-method="${method}" width="480" height="270"></canvas></figure>
          <figure><figcaption>Uncertainty</figcaption><canvas data-kind="width" data-method="${method}" width="480" height="270"></canvas></figure>
          <figure class="bound-figure"><figcaption>Upper bound (UB)</figcaption><canvas data-kind="upper" data-method="${method}" width="480" height="270"></canvas></figure>
          <figure class="bound-figure"><figcaption>Lower bound (LB)</figcaption><canvas data-kind="lower" data-method="${method}" width="480" height="270"></canvas></figure>
        </div>
      </div>`).join("")}</div>`
  ).join("");
}

function initVideoLayout() {
  const rows = [["qutcc", "im2im"], ["deepensemble", "mcdropout"]];
  $("#vid-layout").innerHTML =
    `<section class="wgt-input-section">
      <figure><figcaption>Camera input</figcaption><canvas id="vid-measurement" width="480" height="270"></canvas></figure>
    </section>
    <div class="vid-scrubber">
      <input type="range" id="vid-frame" min="0" max="0" value="0" disabled>
      <span id="vid-frame-label">– / –</span>
    </div>
    <div class="wgt-grid">` +
    rows.map(pair =>
      `<div class="wgt-row">${pair.map(method => `
        <div class="wgt-method">
          <div class="wgt-method-header">
            <span class="wgt-method-name" style="color:${COLORS[method]}">${MIR_NAMES[method]}</span>
            <span class="wgt-avg-width">(avg width: N/A)</span>
            <span class="wgt-max-width" style="display:none"></span>
          </div>
          <div class="wgt-pair">
            <figure><figcaption>Reconstruction</figcaption><canvas data-kind="prediction" data-method="${method}" width="480" height="270"></canvas></figure>
            <figure><figcaption>Uncertainty</figcaption><canvas data-kind="width" data-method="${method}" width="480" height="270"></canvas></figure>
            <figure class="bound-figure"><figcaption>Upper bound (UB)</figcaption><canvas data-kind="upper" data-method="${method}" width="480" height="270"></canvas></figure>
            <figure class="bound-figure"><figcaption>Lower bound (LB)</figcaption><canvas data-kind="lower" data-method="${method}" width="480" height="270"></canvas></figure>
          </div>
        </div>`).join("")}</div>`
    ).join("") +
    `</div>`;
}

(async () => {
  try {
    [data, assets] = await Promise.all(
      ["data.json", "assets.json"].map(async (file) => {
        const r = await fetch(file, { cache: "no-store" });
        if (!r.ok) throw Error(file + " HTTP " + r.status);
        return r.json();
      })
    );
    const params = new URLSearchParams(location.search);
    index = Math.max(0, Math.min(data.scenes.length - 1, Math.trunc(Number(params.get("example"))) || 0));
    $("#example").innerHTML = Array.from({ length: data.scenes.length }, (_, i) =>
      `<option value="${i}">${data.scenes[i].objects}</option>`).join("");
    $("#example").value = index;
    $("#example").onchange = () => { index = Number($("#example").value); loadExample(); };
    $("#next").onclick = () => { index = (index + 1) % data.scenes.length; $("#example").value = index; loadExample(); };
    $("#previous").onclick = () => { index = (index + data.scenes.length - 1) % data.scenes.length; $("#example").value = index; loadExample(); };
    $("#random").onclick = () => { index = Math.floor(Math.random() * data.scenes.length); $("#example").value = index; loadExample(); };
    $("#channel").onchange = renderPixel;
    $("#pixelInspector").ontoggle = drawImages;
    $("#blur").onchange = () => { if (example) renderExample(); };
    bindUncoveredToggle("uncovered", () => { if (example) renderExample(); });
    $("#showBounds").onclick = () => { const on = $("#matrix").classList.toggle("show-bounds"); $("#showBounds").setAttribute("aria-expanded", on); $("#showBounds").textContent = on ? "Hide bounds" : "Show bounds"; };

    function rememberTab(key, value) {
      const url = new URL(location.href);
      url.searchParams.set(key, value);
      history.replaceState(history.state, "", url);
    }

    // Dataset tab switching
    document.querySelectorAll(".dataset-tab").forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll(".dataset-tab").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".dataset-panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("dataset-" + btn.dataset.dataset).classList.add("active");
        rememberTab("dataset", btn.dataset.dataset);
      };
    });

    // Page tab switching
    document.querySelectorAll(".page-tab").forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll(".page-tab").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.tab).classList.add("active");
        rememberTab("tab", btn.dataset.tab);
      };
    });

    // Subtab switching
    document.querySelectorAll(".subtab").forEach(btn => {
      btn.onclick = () => {
        const c = btn.closest(".subtab-container");
        c.querySelectorAll(".subtab").forEach(b => b.classList.remove("active"));
        c.querySelectorAll(".subtab-panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.subtab).classList.add("active");
        rememberTab("subtab", btn.dataset.subtab);
      };
    });

    // W/o GT toggle buttons
    $("#wgt-show-bounds").onclick = () => {
      const on = $("#wgt-grid").classList.toggle("show-bounds");
      $("#wgt-show-bounds").textContent = on ? "Hide UB / LB" : "Show UB / LB";
      $("#wgt-show-bounds").setAttribute("aria-expanded", on);
    };
    $("#vid-show-bounds").onclick = () => {
      const on = $("#vid-layout").classList.toggle("show-bounds");
      $("#vid-show-bounds").textContent = on ? "Hide UB / LB" : "Show UB / LB";
      $("#vid-show-bounds").setAttribute("aria-expanded", on);
    };

    initWGTPictures();
    initVideoLayout();
    initUnpaired();
    document.getElementById("excludeEnsemble").addEventListener("change", () => {
      if (example) drawImages();
    });
    document.getElementById("medianFilter")?.addEventListener("change", () => {
      if (example) renderExample();
    });
    document.getElementById("individualScale")?.addEventListener("change", () => {
      if (example) drawImages();
    });
    document.getElementById("widthThreshold")?.addEventListener("change", () => {
      if (example) drawImages();
    });
    $("#signedWidth").addEventListener("change", () => {
      const formula = $("#signedWidth").checked ? "upper − lower" : "|upper − lower|";
      $("#widthFormula").textContent = formula;
      const dcFormula = document.getElementById("dc-widthFormula");
      if (dcFormula) dcFormula.textContent = formula;
      if (example) renderExample();
    });
    for (const key of ["dataset", "subtab", "tab"]) {
      const saved = params.get(key);
      if (saved) Array.from(document.querySelectorAll(`[data-${key}]`))
        .find(button => button.dataset[key] === saved)?.click();
    }
    loadExample();
  } catch (e) {
    $("#status").textContent = "Could not load results: " + e.message;
    console.error(e);
  }
})();
