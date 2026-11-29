"use strict";

function initUnpaired() {
  const base = "./exports/unpaired";
  const pictures = document.querySelector("#wgt-pictures");
  const videos = document.querySelector("#wgt-video");
  const capture = pictures.querySelector("#capture-select");
  const nextPicture = pictures.querySelector("#capture-next");
  const pictSigma = pictures.querySelector("#wgt-blur");
  const pictThreshold = pictures.querySelector("#wgt-threshold");
  const sequence = videos.querySelector("#sequence-select");
  const nextVideo = videos.querySelector("#sequence-next");
  const play = videos.querySelector("#vid-play");
  const slider = videos.querySelector("#vid-frame");
  const label = videos.querySelector("#vid-frame-label");
  const pictureStatus = pictures.querySelector("[role=status]");
  const videoStatus = videos.querySelector("[role=status]");
  const signed = document.querySelector("#signedWidth");
  const excludeEnsemble = document.querySelector("#excludeEnsemble");
  const indivScaleEl = document.querySelector("#individualScale");
  const medianEl = document.querySelector("#medianFilter");

  let redrawVideo, stills, player, currentVideoMeta = null, pictureRequest = 0, videoRequest = 0;
  const stillsRawCache = new Map(); // name → parsed item or null

  // --- helpers ---

  function meanWidth(meta, index, modelIdx) {
    return meta.models[modelIdx] === "qutcc" && !signed.checked
      ? meta.qutccAbsWidths[index] : meta.widths[index][modelIdx];
  }

  function showWidths(panel, meta, index) {
    panel.querySelectorAll(".wgt-method").forEach(card => {
      const model = card.querySelector("canvas").dataset.method;
      const width = meanWidth(meta, index, meta.models.indexOf(model));
      card.querySelector(".wgt-avg-width").textContent = "Mean width " + width.toFixed(4);
    });
  }

  async function manifest(name) {
    const response = await fetch(base + "/" + name + ".json?v=q-width-1");
    if (!response.ok) throw Error("Could not load " + name);
    return response.json();
  }

  // --- video scale ---

  function updateVideoScale() {
    if (!currentVideoMeta) return;
    const meta = currentVideoMeta;
    const indiv = indivScaleEl?.checked;
    const scaleEl = videos.querySelector("#vid-scale-max");

    if (indiv) {
      if (scaleEl) scaleEl.textContent = "per-model";
      meta.models.forEach((model, mi) => {
        const maxW = Math.max(...meta.widths.map((w, f) =>
          model === "qutcc" && !signed.checked ? (meta.qutccAbsWidths?.[f] ?? w[mi]) : w[mi]
        ));
        videos.querySelectorAll("#vid-layout .wgt-method").forEach(card => {
          if (card.querySelector("[data-method]")?.dataset.method !== model) return;
          const el = card.querySelector(".wgt-max-width");
          if (el) { el.style.display = ""; el.textContent = `Max width (all frames) ${maxW.toFixed(4)}`; }
        });
      });
    } else {
      let globalMax = 0;
      for (let f = 0; f < meta.names.length; f++)
        for (let mi = 0; mi < meta.models.length; mi++) {
          if (excludeEnsemble?.checked && meta.models[mi] === "deepensemble") continue;
          globalMax = Math.max(globalMax, meanWidth(meta, f, mi));
        }
      if (scaleEl) scaleEl.textContent = globalMax.toFixed(4);
      videos.querySelectorAll("#vid-layout .wgt-max-width").forEach(el => {
        el.style.display = "none"; el.textContent = "";
      });
    }
  }

  // --- stills raw rendering ---

  // Try to load per-model bin.gz for a capture. Returns item compatible with paint(), or null.
  async function tryRawStills(name) {
    if (stillsRawCache.has(name)) return stillsRawCache.get(name);
    try {
      const loaded = await Promise.all(stills.models.map(m =>
        unpack(`${base}/stills/${name}/${m}.bin.gz`)
      ));
      const shape = loaded[0].arrays.find(d => d.name === "lower").shape;
      const item = {
        width: shape[2], height: shape[1],
        measurement: loaded[0].measurement,
        models: Object.fromEntries(stills.models.map((m, i) => [m, loaded[i]])),
      };
      stillsRawCache.set(name, item);
      return item;
    } catch {
      stillsRawCache.set(name, null);
      return null;
    }
  }

  function wgtPictureScale(item) {
    const arrMax = arr => arr.reduce((m, v) => v > m ? v : m, 0);
    const excl = excludeEnsemble?.checked;
    let s = 1e-9;
    for (const method of stills.models) {
      if (excl && method === "deepensemble") continue;
      const m = item.models[method];
      if (!m) continue;
      s = Math.max(s, arrMax(displayMap(m, "width", item, pictSigma)));
    }
    return s;
  }

  function renderRawStills(item) {
    const pctx = {
      get ex() { return item; },
      get blurEl() { return pictSigma; },
      get thresholdEl() { return pictThreshold; },
      get inspectorEl() { return { open: false }; },
      get pt() { return { x: 0, y: 0 }; },
      onPixelClick(canvas) { return null; },
    };

    // Paint measurement
    paint(pictures.querySelector("#wgt-measurement"), "measurement", null, pctx);

    const indiv = indivScaleEl?.checked;
    const arrMax = arr => arr.reduce((m, v) => v > m ? v : m, 0);
    const sharedScale = indiv ? null : wgtPictureScale(item);

    pictures.querySelectorAll(".wgt-method").forEach(card => {
      const method = card.querySelector("[data-method]")?.dataset.method;
      if (!method || !item.models[method]) return;
      const scale = indiv
        ? Math.max(1e-9, arrMax(displayMap(item.models[method], "width", item, pictSigma)))
        : sharedScale;
      card.querySelectorAll("canvas[data-kind]").forEach(canvas => {
        paint(canvas, canvas.dataset.kind, canvas.dataset.method, pctx, scale);
      });
      const maxEl = card.querySelector(".wgt-max-width");
      if (maxEl) {
        if (indiv) { maxEl.style.display = ""; maxEl.textContent = `Scale ${scale.toFixed(4)}`; }
        else { maxEl.style.display = "none"; maxEl.textContent = ""; }
      }
    });
  }

  // --- showPicture ---

  async function showPicture() {
    const request = ++pictureRequest;
    pictureStatus.textContent = "Loading picture…";
    try {
      if (!stills) {
        const meta = await manifest("stills");
        if (request !== pictureRequest) return;
        stills = meta;
        capture.replaceChildren(...meta.names.map(n => new Option(n.replaceAll("_", " "), n)));
        nextPicture.disabled = capture.length < 2;
      }
      const name = capture.value;

      // Try raw float data first (enables full blur/median/threshold/individual scale)
      const rawItem = await tryRawStills(name);
      if (request !== pictureRequest) return;

      if (rawItem) {
        renderRawStills(rawItem);
      } else {
        // Fallback: pre-rendered PNGs. Clamp sigma to available values.
        const folder = base + "/stills/" + name + "/";
        const availSigmas = [0, 1, 1.5, 2, 2.5];
        const sigmaVal = Number(pictSigma.value);
        const effSigma = availSigmas.reduce((p, c) =>
          Math.abs(c - sigmaVal) < Math.abs(p - sigmaVal) ? c : p);
        const canvases = [...pictures.querySelectorAll("canvas")];
        const images = await Promise.all(canvases.map(async canvas => {
          const { method, kind } = canvas.dataset;
          const prefix = method === "qutcc" && !signed.checked ? "abs-width-" : "width-";
          const key = kind === "width" ? prefix + effSigma : kind;
          const modelFolder = method === "deepensemble" ? "ensemble" : method;
          const image = new Image();
          image.src = folder + (method ? modelFolder + "/" + key + ".png" : "input.png");
          await image.decode();
          return image;
        }));
        if (request !== pictureRequest) return;
        canvases.forEach((c, i) => c.getContext("2d").drawImage(images[i], 0, 0));
        // Clear any per-model scale labels (not computable from PNGs)
        pictures.querySelectorAll(".wgt-max-width").forEach(el => {
          el.style.display = "none"; el.textContent = "";
        });
      }

      showWidths(pictures, stills, stills.names.indexOf(name));
      pictureStatus.textContent = "";
    } catch (error) {
      if (request === pictureRequest) pictureStatus.textContent = "Could not load picture.";
    }
  }

  // --- showVideo ---

  async function showVideo() {
    const request = ++videoRequest;
    if (player) {
      player.pause();
      player.removeAttribute("src");
      player.load();
    }
    const video = document.createElement("video");
    player = video;
    video.muted = true;
    video.playsInline = true;
    play.disabled = slider.disabled = true;
    label.textContent = "– / –";
    videoStatus.textContent = "Loading sequence…";
    try {
      const id = sequence.value;
      const meta = await manifest(id);
      if (request !== videoRequest) return;
      currentVideoMeta = meta;
      updateVideoScale();
      const tiles = [...videos.querySelectorAll("canvas")].map(canvas => {
        const { method, kind } = canvas.dataset;
        const column = method ? ["prediction", "width", "upper", "lower"].indexOf(kind) : 0;
        const row = method ? meta.models.indexOf(method) + 1 : 0;
        return { ctx: canvas.getContext("2d"), x: 480 * column, y: 270 * row, canvas };
      });
      const widthNodes = [...videos.querySelectorAll("#vid-layout .wgt-method")].map(card => ({
        node: card.querySelector(".wgt-avg-width"),
        modelIdx: meta.models.indexOf(card.querySelector("[data-method]").dataset.method),
      }));
      function draw(time) {
        if (request !== videoRequest || video.readyState < 2) return;
        const frame = Math.min(meta.names.length - 1, Math.floor(time * meta.fps + 0.0001));
        tiles.forEach(({ ctx, x, y, canvas }) => {
          if (canvas.offsetParent === null) return;
          ctx.drawImage(video, x, y, 480, 270, 0, 0, 480, 270);
        });
        slider.value = frame;
        label.textContent = (frame + 1) + " / " + meta.names.length;
        widthNodes.forEach(({ node, modelIdx }) => {
          node.textContent = "Mean width " + meanWidth(meta, frame, modelIdx).toFixed(4);
        });
      }
      redrawVideo = () => draw((Number(slider.value) + 0.25) / meta.fps);
      function tick() {
        if (request !== videoRequest) return;
        video.requestVideoFrameCallback((_, info) => { draw(info.mediaTime); tick(); });
      }
      if (video.requestVideoFrameCallback) tick();
      else video.ontimeupdate = () => draw(video.currentTime);
      video.onloadeddata = () => {
        if (request !== videoRequest) return;
        play.disabled = slider.disabled = false;
        videoStatus.textContent = "";
        draw(0);
      };
      video.onseeked = () => draw(video.currentTime);
      video.onplay = () => { play.textContent = "Pause"; };
      video.onpause = () => { if (request === videoRequest) play.textContent = "Play"; };
      video.onerror = () => { if (request === videoRequest) videoStatus.textContent = "Could not load video."; };
      play.textContent = "Play";
      play.onclick = async () => {
        if (video.paused) {
          try { await video.play(); } catch { videoStatus.textContent = "Playback unavailable."; }
        } else video.pause();
      };
      slider.max = meta.names.length - 1;
      slider.oninput = () => { video.pause(); video.currentTime = (Number(slider.value) + 0.25) / meta.fps; };
      video.preload = "auto";
      video.src = base + "/" + id + ".mp4?v=q-width-1";
    } catch {
      if (request === videoRequest) videoStatus.textContent = "Could not load sequence.";
    }
  }

  // --- activation / event wiring ---

  function activate() {
    const visible = document.querySelector("#tab-without-gt").classList.contains("active");
    if (visible && videos.classList.contains("active")) {
      if (!player) showVideo();
      else redrawVideo?.();
    } else {
      player?.pause();
      if (visible && !stills) showPicture();
    }
  }

  nextPicture.onclick = () => {
    capture.selectedIndex = (capture.selectedIndex + 1) % capture.length;
    showPicture();
  };
  nextVideo.onclick = () => {
    sequence.selectedIndex = (sequence.selectedIndex + 1) % sequence.length;
    showVideo();
  };

  signed.addEventListener("change", () => {
    if (stills || pictureRequest) showPicture();
    redrawVideo?.();
    updateVideoScale(); // FIX: update scale display when signed mode changes
  });
  excludeEnsemble?.addEventListener("change", () => {
    updateVideoScale();
  });
  indivScaleEl?.addEventListener("change", () => {
    updateVideoScale();
    if (stills) showPicture();
  });
  medianEl?.addEventListener("change", () => {
    if (stills) showPicture();
  });
  document.getElementById("widthThreshold")?.addEventListener("change", () => {
    if (stills) showPicture();
  });
  if (pictThreshold) pictThreshold.onchange = showPicture;

  capture.onchange = pictSigma.onchange = showPicture;
  videos.querySelector("#vid-show-bounds").addEventListener("click", () => redrawVideo?.());
  sequence.onchange = showVideo;
  document.querySelectorAll(".page-tab, .subtab").forEach(btn => btn.addEventListener("click", activate));
}
