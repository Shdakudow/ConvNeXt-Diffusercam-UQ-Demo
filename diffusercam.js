"use strict";

let dcData, dcAssets, dcIndex = 0, dcExample = null, dcBusy = false,
  dcPoint = { x: 240, y: 150 }, dcRequestSerial = 0;
const DC_CACHE = new Map();
const DC_EXPORT_VERSION = { dps_lm: "?v=bridge100" };
const DC_NAMES = { ...NAMES, dps_lm: "DPS-LM" };
const DC_COLORS = { ...COLORS, dps_lm: "#a8cf80" };

// Paint context: routes shared paint/rawMap/displayMap to the DC example and controls.
const DC_CTX = {
  get ex() { return dcExample; },
  get blurEl() { return document.getElementById("dc-blur"); },
  get thresholdEl() { return document.getElementById("dc-threshold"); },
  get inspectorEl() { return document.getElementById("dc-pixelInspector"); },
  get pt() { return dcPoint; },
  onPixelClick(canvas) {
    return (e) => {
      const { width: w, height: h } = dcExample;
      const r = canvas.getBoundingClientRect();
      dcPoint = {
        x: Math.max(0, Math.min(w - 1, Math.floor(((e.clientX - r.left) / r.width) * w))),
        y: Math.max(0, Math.min(h - 1, Math.floor(((e.clientY - r.top) / r.height) * h))),
      };
      document.getElementById("dc-pixelInspector").open = true;
      dcDrawImages();
    };
  },
};

function dcControls(disabled) {
  for (const id of ["dc-example", "dc-previous", "dc-next", "dc-random"])
    document.getElementById(id).disabled = disabled;
}

function dcSharedScale() {
  const arrMax = arr => arr.reduce((m, v) => v > m ? v : m, 0);
  const exclude = document.getElementById("excludeEnsemble")?.checked;
  let s = 1e-9;
  for (const method of Object.keys(dcExample.models)) {
    if (exclude && method === "deepensemble") continue;
    const m = dcExample?.models[method];
    if (!m) continue;
    s = Math.max(s, arrMax(displayMap(m, "error", dcExample, DC_CTX.blurEl)), arrMax(displayMap(m, "width", dcExample, DC_CTX.blurEl)));
  }
  return s;
}

function dcMethodScale(method) {
  const arrMax = arr => arr.reduce((m, v) => v > m ? v : m, 0);
  const m = dcExample?.models[method];
  if (!m) return 1e-9;
  return Math.max(1e-9, arrMax(displayMap(m, "error", dcExample, DC_CTX.blurEl)), arrMax(displayMap(m, "width", dcExample, DC_CTX.blurEl)));
}

function dcDrawImages() {
  if (!dcExample) return;
  const indiv = document.getElementById("individualScale")?.checked;
  const sharedScale = indiv ? null : dcSharedScale();
  const eEl = document.getElementById("dc-scaleE");
  const wEl = document.getElementById("dc-scaleW");
  if (eEl) eEl.textContent = indiv ? "per-model" : sharedScale.toFixed(3);
  if (wEl) wEl.textContent = indiv ? "per-model" : sharedScale.toFixed(3);
  paint(document.getElementById("dc-measurement"), "measurement", null, DC_CTX);
  paint(document.getElementById("dc-target"), "target", null, DC_CTX);
  const scales = indiv ? Object.fromEntries(Object.keys(dcExample.models).map(m => [m, dcMethodScale(m)])) : null;
  for (const c of document.querySelectorAll("#dc-matrix canvas"))
    paint(c, c.dataset.kind, c.dataset.method, DC_CTX, indiv ? scales[c.dataset.method] : sharedScale);
  for (const method of Object.keys(dcExample.models)) {
    const barEl = document.getElementById(`dc-indiv-scale-${method}`);
    if (!barEl) continue;
    if (indiv && dcExample?.models[method]) {
      barEl.style.display = "";
      barEl.querySelector(".indiv-scale-val").textContent = scales[method].toFixed(3);
    } else {
      barEl.style.display = "none";
    }
  }
  dcRenderPixel();
}

function dcRenderPixel() {
  if (!dcExample) return;
  const N = dcExample.width * dcExample.height, p = dcPoint.y * dcExample.width + dcPoint.x,
    ch = document.getElementById("dc-channel").value,
    channels = ch === "rgb" ? [0, 1, 2] : [Number(ch)];
  const read = (a, byte = false) =>
    channels.reduce((sum, c) => sum + a[c * N + p] / (byte ? 255 : 1), 0) / channels.length;
  const target = read(dcExample.target, true);
  document.getElementById("dc-pixelTitle").textContent = `Selected pixel (${dcPoint.x}, ${dcPoint.y})`;
  document.getElementById("dc-pixelTruth").textContent =
    `Ground truth: ${target.toFixed(6)} · ${ch === "rgb" ? "RGB average" : ["Red", "Green", "Blue"][Number(ch)]}`;
  document.getElementById("dc-pixelRows").innerHTML = Object.keys(dcExample.models).map((method) => {
    const m = dcExample.models[method];
    const pred = read(m.prediction), lo = read(m.lower), hi = read(m.upper);
    const err = channels.reduce((s, c) => s + Math.abs(dcExample.target[c * N + p] / 255 - m.prediction[c * N + p]), 0) / channels.length;
    const width = method === "qutcc" && !document.getElementById("signedWidth").checked
      ? channels.reduce((sum, c) => sum + Math.abs(m.upper[c * N + p] - m.lower[c * N + p]), 0) / channels.length
      : hi - lo;
    return `<tr><td>${DC_NAMES[method]}</td>${[pred, lo, hi, err, width].map((v) => `<td>${v.toFixed(6)}</td>`).join("")}</tr>`;
  }).join("");
}

function dcRenderExample() {
  const cols = [
    ["prediction", "Reconstruction"], ["error", "Absolute error"], staticMapColumn("dc-uncovered"),
    ["lower", "Lower bound (LB)"], ["upper", "Upper bound (UB)"],
  ];
  const isBound = (kind) => kind === "lower" || kind === "upper";
  let dpsColumn = "";
  let html = `<div class="method-row col-headers"><div class="method-label"></div>` +
    cols.map(([kind, label]) => `<div class="${isBound(kind) ? "bound-image" : ""}">${label}</div>`).join("") +
    `</div>`;
  for (const method of Object.keys(dcExample.models)) {
    const m = dcExample.models[method];
    let widthLabel = "";
    if (m) {
      const widths = rawMap(m, "width", dcExample);
      const mean = widths.reduce((s, v) => s + v, 0) / widths.length;
      widthLabel = `<small class="mean-width" title="Mean width across all pixels and RGB channels">Mean width ${mean.toFixed(4)}</small>`;
      const metrics = dcData.scenes[dcIndex].metrics?.[method];
      if (metrics) widthLabel +=
        `<small class="mean-width">SSIM ${metrics.ssim.toFixed(4)}</small>` +
        `<small class="mean-width">PSNR ${metrics.psnr.toFixed(2)} dB</small>` +
        `<small class="mean-width">LPIPS ${metrics.lpips.toFixed(4)}</small>`;
      if (method === "dps_lm") {
        widthLabel += `<small class="mean-width">100 draws · same-scene calibration</small>` +
          `<small class="mean-width">Whole-pixel coverage ${(100 * metrics.wholePixelCoverage).toFixed(2)}%</small>`;
      }
      const { spearman, ause } = uncertaintyMetrics(m, dcExample, DC_CTX.blurEl);
      widthLabel += `<small class="mean-width metric-gap">Spearman ${spearman.toFixed(4)}</small>` +
        `<small class="mean-width">AUSE ${ause.toFixed(4)}</small>`;
    }
    const nameDiv = `<div class="method-label" style="color:${DC_COLORS[method]}">${DC_NAMES[method]}${widthLabel}<div class="map-key indiv-scale-bar" id="dc-indiv-scale-${method}" style="display:none"><span class="gradient" style="width:50px" aria-hidden="true"></span><span class="scale-tick indiv-scale-val">…</span></div></div>`;
    if (!m) {
      html += `<div class="method-row">${nameDiv}<p class="pending-method">Inference pending.</p></div>`;
      continue;
    }
    const figures = cols.map(([kind, label]) => {
      const dropoutBound = method === "mcdropout" && isBound(kind);
      return `<figure class="${isBound(kind) ? "bound-image" : ""}"><figcaption class="panel-title${dropoutBound ? " dropout-bound" : ""}">${label}</figcaption><canvas class="image" aria-label="${DC_NAMES[method]} ${label}" data-kind="${kind}" data-method="${method}"></canvas></figure>`;
    }).join("");
    if (method === "dps_lm") {
      dpsColumn = `<aside class="dc-dps-column" aria-label="DPS-LM results">${nameDiv}${figures}</aside>`;
    } else {
      html += `<div class="method-row">${nameDiv}${figures}</div>`;
    }
  }
  document.getElementById("dc-matrix").innerHTML = dpsColumn
    ? `<div class="dc-bridge-comparison"><div class="dc-baselines">${html}</div>${dpsColumn}</div>`
    : html;
  dcDrawImages();
  document.getElementById("dc-status").textContent =
    `${dcIndex + 1} / ${dcData.scenes.length} · ${dcExample.id} · Im2im SSIM ${dcData.scenes[dcIndex].ssim.toFixed(3)}`;
}

async function dcLoadExample() {
  const serial = ++dcRequestSerial;
  dcBusy = true; dcControls(true);
  document.getElementById("dc-status").textContent = "Loading…";
  const key = String(dcIndex);
  try {
    let item = DC_CACHE.get(key);
    if (!item) {
      const methods = dcData.scenes[dcIndex].metrics?.dps_lm ? [...dcData.models, "dps_lm"] : dcData.models;
      const loaded = await Promise.all(methods.map((m) =>
        unpack(`${dcAssets.base}/${m}/example_${String(dcIndex).padStart(2, "0")}.bin.gz${DC_EXPORT_VERSION[m] ?? ""}`)));
      for (let i = 1; i < loaded.length; i++)
        if (String(loaded[i].id) !== String(loaded[0].id) || loaded[i].prediction.length !== loaded[0].target.length)
          throw Error("Example pairing mismatch");
      if (loaded[0].id !== dcData.scenes[dcIndex].id) throw Error("Scene ID differs from label");
      const shape = loaded[0].arrays.find((d) => d.name === "target").shape;
      item = {
        id: loaded[0].id, width: shape[2], height: shape[1],
        measurement: loaded[0].measurement, target: loaded[0].target,
        models: Object.fromEntries(methods.map((m, i) => [m, loaded[i]])),
      };
      if (DC_CACHE.size > 5) DC_CACHE.delete(DC_CACHE.keys().next().value);
      DC_CACHE.set(key, item);
    }
    if (serial !== dcRequestSerial) return;
    dcExample = item;
    dcPoint.x = Math.min(dcPoint.x, item.width - 1);
    dcPoint.y = Math.min(dcPoint.y, item.height - 1);
    dcRenderExample();
    const u = new URL(location.href);
    u.searchParams.set("dc-example", dcIndex);
    history.replaceState(null, "", u);
  } catch (e) {
    if (serial === dcRequestSerial)
      document.getElementById("dc-status").textContent = "Could not load example: " + e.message;
    console.error(e);
  } finally {
    if (serial === dcRequestSerial) { dcBusy = false; dcControls(false); }
  }
}

(async function initDiffuserCam() {
  try {
    [dcData, dcAssets] = await Promise.all(
      ["data-dc.json", "assets-dc.json"].map(async (file) => {
        const r = await fetch(file, { cache: "no-store" });
        if (!r.ok) throw Error(file + " HTTP " + r.status);
        return r.json();
      })
    );
    const test = dcData.test;
    document.getElementById("dc-calibration-result").textContent =
      `Epoch ${dcData.checkpoint_epoch} · Test pixel coverage ${(100 * test.coverage).toFixed(2)}% across ${test.n_images.toLocaleString("en-US")} images.`;
    const params = new URLSearchParams(location.search);
    const defaultIndex = dcData.scenes.findIndex(scene => scene.id === dcData.default_scene);
    const requested = params.get("dc-example");
    const explicitIndex = requested !== null && /^\d+$/.test(requested) ? Number(requested) : -1;
    let firstOpen = true;
    const initialIndex = params.get("dataset") === "pld" && explicitIndex >= 0 && explicitIndex < dcData.scenes.length
      ? explicitIndex : defaultIndex;
    dcIndex = initialIndex;
    const dcSel = document.getElementById("dc-example");
    dcSel.innerHTML = Array.from({ length: dcData.scenes.length }, (_, i) =>
      `<option value="${i}">${dcData.scenes[i].objects}</option>`).join("");
    dcSel.value = dcIndex;
    dcSel.onchange = () => { dcIndex = Number(dcSel.value); dcLoadExample(); };
    document.getElementById("dc-next").onclick = () => { dcIndex = (dcIndex + 1) % dcData.scenes.length; dcSel.value = dcIndex; dcLoadExample(); };
    document.getElementById("dc-previous").onclick = () => { dcIndex = (dcIndex + dcData.scenes.length - 1) % dcData.scenes.length; dcSel.value = dcIndex; dcLoadExample(); };
    document.getElementById("dc-random").onclick = () => { dcIndex = Math.floor(Math.random() * dcData.scenes.length); dcSel.value = dcIndex; dcLoadExample(); };
    document.getElementById("dc-channel").onchange = dcRenderPixel;
    document.getElementById("dc-pixelInspector").ontoggle = dcDrawImages;
    document.getElementById("dc-blur").onchange = () => { if (dcExample) dcRenderExample(); };
    document.getElementById("excludeEnsemble")?.addEventListener("change", () => {
      if (dcExample) dcDrawImages();
    });
    document.getElementById("medianFilter")?.addEventListener("change", () => {
      if (dcExample) dcRenderExample();
    });
    document.getElementById("individualScale")?.addEventListener("change", () => {
      if (dcExample) dcDrawImages();
    });
    document.getElementById("dc-threshold")?.addEventListener("change", () => {
      if (dcExample) dcDrawImages();
    });
    bindUncoveredToggle("dc-uncovered", () => { if (dcExample) dcRenderExample(); });
    document.getElementById("dc-showBounds").onclick = () => {
      const on = document.getElementById("dc-matrix").classList.toggle("show-bounds");
      document.getElementById("dc-showBounds").setAttribute("aria-expanded", on);
      document.getElementById("dc-showBounds").textContent = on ? "Hide bounds" : "Show bounds";
    };
    const loadOnOpen = () => {
      const next = firstOpen ? initialIndex : defaultIndex;
      firstOpen = false;
      if (dcIndex === next && (dcExample?.id === dcData.scenes[next].id || dcBusy)) return;
      dcIndex = next;
      dcSel.value = next;
      dcLoadExample();
    };
    document.querySelector('[data-dataset="pld"]').addEventListener("click", loadOnOpen);
    if (document.getElementById("dataset-pld").classList.contains("active")) loadOnOpen();
  } catch (e) {
    document.getElementById("dc-status").textContent = "Could not load DiffuserCam results: " + e.message;
    console.error(e);
  }
})();
