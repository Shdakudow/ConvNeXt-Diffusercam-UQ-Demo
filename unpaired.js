"use strict";

function initUnpaired() {
  const base = "./exports/unpaired";
  // Video width arrays (~30-60 MB each, 40 total) live on a separate `data`
  // branch and are fetched via raw.githubusercontent.com (sets CORS headers;
  // Release-asset URLs do not). The branch isn't served by Pages.
  const videoWidthsBase = "https://raw.githubusercontent.com/Shdakudow/ConvNeXt-Diffusercam-UQ-Demo/4163f0d9e032d32cdfdbe34ec7c5252833e9db14";
  const pictures = document.querySelector("#wgt-pictures");
  const videos = document.querySelector("#wgt-video");
  const capture = pictures.querySelector("#capture-select");
  const nextPicture = pictures.querySelector("#capture-next");
  const pictSigma = pictures.querySelector("#wgt-blur");
  const pictThreshold = pictures.querySelector("#wgt-threshold");
  const vidThreshold = videos.querySelector("#vid-threshold");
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
  let redrawVideo, stills, player, currentVideoMeta = null, pictureRequest = 0, videoRequest = 0;
  let videoWidthsData = null; // model → Float32Array[n_frames * H * W]
  let videoWidthsLoading = null; // sequence id currently fetching
  const stillsRawCache = new Map();
  const videoWidthsCache = new Map(); // "video1" → {model: Float32Array}; LRU ≤ 2
  const videoScalesCache = new Map(); // same keys → {model: max value}; memoized to skip O(n) max per draw

  function anyVideoFeatureActive() {
    // Individual scale and threshold need per-pixel data; without them the
    // sprite is cheaper to show.
    return !!indivScaleEl?.checked
        || (Number(vidThreshold?.value ?? 0) > 0);
  }

  async function prefetchVideoWidths(id) {
    // Background: decode & cache; if this is the current sequence when done,
    // promote to videoWidthsData so the next draw uses it immediately.
    if (videoWidthsCache.has(id) || videoWidthsLoading === id) return;
    videoWidthsLoading = id;
    const freshData = {};
    try {
      const meta = await manifest(id);
      if (videoWidthsLoading !== id) return;
      console.log(`[widths] prefetch starting ${id}`);
      const t0 = performance.now();
      await Promise.all(meta.models.map(async m => {
        try {
          const d = await unpack(`${videoWidthsBase}/${id}_${m}_widths_s3.bin.gz`);
          if (videoWidthsLoading === id) freshData[m] = d.widths;
        } catch (e) { console.error(`[widths] prefetch FAILED ${id}/${m}`, e); }
      }));
      if (videoWidthsLoading !== id) return;
      videoWidthsCache.set(id, freshData);
      if (videoWidthsCache.size > 2) {
        const oldest = videoWidthsCache.keys().next().value;
        videoWidthsCache.delete(oldest);
      }
      console.log(`[widths] prefetch done ${id} in ${((performance.now()-t0)/1000).toFixed(1)}s`);
      // If the user is now on this sequence, promote to visible data
      if (sequence.value === id && currentVideoMeta) {
        videoWidthsData = freshData;
        updateVideoScale();
        redrawVideo?.();
        if (player?.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
          videoStatus.textContent = Object.keys(freshData).length === meta.models.length
            ? "" : "Uncertainty maps partially loaded.";
        }
      }
    } catch (e) {
      console.error(`[widths] prefetch error ${id}`, e);
    } finally {
      if (videoWidthsLoading === id) videoWidthsLoading = null;
    }
  }

  async function ensureVideoWidths(id, meta, request) {
    const cacheKey = id;
    if (videoWidthsCache.has(cacheKey)) {
      videoWidthsData = videoWidthsCache.get(cacheKey);
      updateVideoScale();
      redrawVideo?.();
      return;
    }
    if (videoWidthsLoading === cacheKey) return;
    videoWidthsLoading = cacheKey;
    const hadPrevious = !!videoWidthsData;
    const freshData = {};
    let done = 0;
    const update = () => {
      if (request !== videoRequest) return;
      videoStatus.textContent = `Loading uncertainty maps for ${id} (${done}/${meta.models.length})…`;
    };
    update();
    const t0 = performance.now();
    console.log(`[widths] starting ${id} (${meta.models.length} models)`);
    await Promise.all(meta.models.map(async m => {
      const ts = performance.now();
      try {
        const d = await unpack(`${videoWidthsBase}/${id}_${m}_widths_s3.bin.gz`);
        if (request !== videoRequest || videoWidthsLoading !== cacheKey) {
          console.log(`[widths] ${id}/${m} superseded after ${((performance.now()-ts)/1000).toFixed(1)}s`);
          return;
        }
        freshData[m] = d.widths;
        done++;
        update();
        console.log(`[widths] ${id}/${m} ready in ${((performance.now()-ts)/1000).toFixed(1)}s (${(d.widths.length*4/1048576).toFixed(0)}MB in RAM)`);
        if (!hadPrevious) {
          if (!videoWidthsData) videoWidthsData = {};
          videoWidthsData[m] = d.widths;
          updateVideoScale();
          redrawVideo?.();
        }
      } catch (e) {
        console.error(`[widths] FAILED ${id}/${m} after ${((performance.now()-ts)/1000).toFixed(1)}s:`, e);
      }
    }));
    console.log(`[widths] done ${id} in ${((performance.now()-t0)/1000).toFixed(1)}s (${done}/${meta.models.length} models)`);
    if (request !== videoRequest || videoWidthsLoading !== cacheKey) {
      if (videoWidthsLoading === cacheKey) videoWidthsLoading = null;
      return;
    }
    videoWidthsCache.set(cacheKey, freshData);
    if (videoWidthsCache.size > 2) {
      const oldest = videoWidthsCache.keys().next().value;
      videoWidthsCache.delete(oldest);
    }
    videoWidthsData = freshData;
    videoWidthsLoading = null;
    videoStatus.textContent = Object.keys(freshData).length < meta.models.length
      ? "Uncertainty maps partially loaded." : "";
    updateVideoScale();
    redrawVideo?.();
  }

  function triggerVideoWidthsIfNeeded() {
    if (!currentVideoMeta || !player) return;
    if (!anyVideoFeatureActive()) {
      videoWidthsData = null;
      redrawVideo?.();
      return;
    }
    ensureVideoWidths(sequence.value, currentVideoMeta, videoRequest);
  }

  // --- helpers ---

  function arrMax(arr) {
    let m = 0;
    for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    return m;
  }

  function arrMaxAbs(arr) {
    let m = 0;
    for (let i = 0; i < arr.length; i++) { const v = Math.abs(arr[i]); if (v > m) m = v; }
    return m;
  }

  function frameMean(rawArr, frameIdx, N, useAbs) {
    let s = 0;
    const base = frameIdx * N;
    if (useAbs) {
      for (let i = 0; i < N; i++) s += Math.abs(rawArr[base + i]);
    } else {
      for (let i = 0; i < N; i++) s += rawArr[base + i];
    }
    return s / N;
  }

  function meanWidth(meta, index, modelIdx) {
    const model = meta.models[modelIdx];
    // Prefer raw-data-derived mean when available (QUTCC abs is baked into the precomputed data)
    if (videoWidthsData?.[model]) {
      const N = 480 * 270;
      return frameMean(videoWidthsData[model], index, N, false);
    }
    // Manifest fallback: video is always absolute for QUTCC, regardless of signed toggle
    return model === "qutcc"
      ? (meta.qutccAbsWidths?.[index] ?? meta.widths[index][modelIdx])
      : meta.widths[index][modelIdx];
  }

  function showWidths(panel, meta, index) {
    panel.querySelectorAll(".wgt-method").forEach(card => {
      const model = card.querySelector("canvas").dataset.method;
      const width = meanWidth(meta, index, meta.models.indexOf(model));
      card.querySelector(".wgt-avg-width").textContent = "Mean width " + width.toFixed(4);
    });
  }

  async function manifest(name) {
    const response = await fetch(base + "/" + name + ".json?v=mse-ensemble-47");
    if (!response.ok) throw Error("Could not load " + name);
    return response.json();
  }

  // --- video scale ---

  function vidModelMax(model, mi) {
    const meta = currentVideoMeta;
    if (videoWidthsData?.[model]) {
      const key = sequence.value;
      let scales = videoScalesCache.get(key);
      if (!scales) { scales = {}; videoScalesCache.set(key, scales); }
      if (scales[model] == null) scales[model] = arrMax(videoWidthsData[model]);
      return scales[model];
    }
    return Math.max(...meta.widths.map((w, f) =>
      model === "qutcc" ? (meta.qutccAbsWidths?.[f] ?? w[mi]) : w[mi]
    ));
  }

  function updateVideoScale() {
    if (!currentVideoMeta) return;
    const meta = currentVideoMeta;
    const indiv = indivScaleEl?.checked;
    const scaleEl = videos.querySelector("#vid-scale-max");

    if (indiv) {
      if (scaleEl) scaleEl.textContent = "per-model";
      meta.models.forEach((model, mi) => {
        const maxW = vidModelMax(model, mi);
        videos.querySelectorAll("#vid-layout .wgt-method").forEach(card => {
          if (card.querySelector("[data-method]")?.dataset.method !== model) return;
          const el = card.querySelector(".wgt-max-width");
          if (el) { el.style.display = ""; el.textContent = `Max width (all frames) ${maxW.toFixed(4)}`; }
        });
      });
    } else {
      let globalMax = 0;
      meta.models.forEach((model, mi) => {
        if (excludeEnsemble?.checked && model === "deepensemble") return;
        globalMax = Math.max(globalMax, vidModelMax(model, mi));
      });
      if (scaleEl) scaleEl.textContent = globalMax.toFixed(4);
      videos.querySelectorAll("#vid-layout .wgt-max-width").forEach(el => {
        el.style.display = "none"; el.textContent = "";
      });
    }
  }

  // --- stills raw rendering ---

  async function tryRawStills(name) {
    if (stillsRawCache.has(name)) return stillsRawCache.get(name);
    try {
      const loaded = await Promise.all(stills.models.map(m =>
        unpack(`${base}/stills/${name}/${m}.bin.gz${exportVersion[m] ?? ""}`)
      ));
      const shape = loaded[0].arrays.find(d => d.name === "lower").shape;
      // measurement is only in im2im.bin.gz; find it
      const withMeas = loaded.find(d => d.measurement);
      const item = {
        width: shape[2], height: shape[1],
        measurement: withMeas?.measurement,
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

    if (item.measurement)
      paint(pictures.querySelector("#wgt-measurement"), "measurement", null, pctx);

    const indiv = indivScaleEl?.checked;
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

      const rawItem = await tryRawStills(name);
      if (request !== pictureRequest) return;

      if (rawItem) {
        renderRawStills(rawItem);
      } else {
        const folder = "https://raw.githubusercontent.com/Shdakudow/ConvRML-Uncertainty-Demo/71fe482b67afb0c047e19971181578fb932e42ca/mirflickr-demo/exports/unpaired/stills/" + name + "/";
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
          image.crossOrigin = "anonymous";
          image.src = folder + (method ? modelFolder + "/" + key + ".png" : "input.png");
          await image.decode();
          return image;
        }));
        if (request !== pictureRequest) return;
        canvases.forEach((c, i) => c.getContext("2d").drawImage(images[i], 0, 0));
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

  // --- raw video width canvas rendering ---

  function renderRawVideoWidthCanvas(canvas, model, frameIdx, W, H, scale) {
    const rawArr = videoWidthsData?.[model];
    if (!rawArr) return false;
    const N = W * H;
    // Data is precomputed (σ=3, optional median, QUTCC abs baked in)
    const frame = rawArr.subarray(frameIdx * N, (frameIdx + 1) * N);
    const threshold = Number(vidThreshold?.value ?? 0);
    const ctx = canvas.getContext("2d");
    const imageData = ctx.createImageData(W, H);
    const data = imageData.data;
    // heat() returns integer [r, g, b] already in 0-255 range; do NOT multiply.
    for (let i = 0; i < N; i++) {
      const v = scale > 0 ? frame[i] / scale : 0;
      const [r, g, b] = (threshold > 0 && v < threshold) ? [0, 0, 0] : heat(v);
      data[4 * i]     = r;
      data[4 * i + 1] = g;
      data[4 * i + 2] = b;
      data[4 * i + 3] = 255;
    }
    ctx.putImageData(imageData, 0, 0);
    return true;
  }

  // --- showVideo ---

  async function showVideo() {
    const request = ++videoRequest;
    videoWidthsData = null;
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
      // Always load widths so the width tile uses the precomputed abs/σ=3 data
      // (the sprite has signed QUTCC with crossings).
      if (videoWidthsCache.has(id)) videoWidthsData = videoWidthsCache.get(id);
      else videoWidthsData = null;
      updateVideoScale();
      if (!videoWidthsCache.has(id))
        ensureVideoWidths(id, meta, request);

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

      function getVideoScale(model, mi) {
        if (indivScaleEl?.checked) return Math.max(1e-9, vidModelMax(model, mi));
        let globalMax = 1e-9;
        meta.models.forEach((m, i) => {
          if (excludeEnsemble?.checked && m === "deepensemble") return;
          globalMax = Math.max(globalMax, vidModelMax(m, i));
        });
        return globalMax;
      }

      function draw(time) {
        if (request !== videoRequest || video.readyState < 2) return;
        const frame = Math.min(meta.names.length - 1, Math.floor(time * meta.fps + 0.0001));
        tiles.forEach(({ ctx, x, y, canvas }) => {
          if (canvas.offsetParent === null) return;
          const { method, kind } = canvas.dataset;
          if (kind === "width" && method) {
            const mi = meta.models.indexOf(method);
            const scale = getVideoScale(method, mi);
            if (!renderRawVideoWidthCanvas(canvas, method, frame, 480, 270, scale)) {
              ctx.drawImage(video, x, y, 480, 270, 0, 0, 480, 270);
            }
          } else {
            ctx.drawImage(video, x, y, 480, 270, 0, 0, 480, 270);
          }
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
        // Only clear status if widths finished loading too; otherwise leave
        // the "Loading uncertainty maps…" message visible.
        if (!videoWidthsLoading) videoStatus.textContent = "";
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
      video.src = base + "/" + id + ".mp4?v=mse-ensemble-47";
    } catch {
      if (request === videoRequest) videoStatus.textContent = "Could not load sequence.";
    }
  }

  // --- activation / event wiring ---

  function activate() {
    const visible = document.querySelector("#tab-without-gt").classList.contains("active");
    // Preload current sequence's widths as soon as W/o GT is open, so by the
    // time the user clicks the Video subtab much of the download is done.
    if (visible) prefetchVideoWidths(sequence.value);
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
    // Preload the one after this so repeat-clicks feel fast
    const nextIdx = (sequence.selectedIndex + 1) % sequence.length;
    prefetchVideoWidths(sequence.options[nextIdx].value);
  };

  signed.addEventListener("change", () => {
    // Stills still honor the signed toggle; video is always absolute (baked in).
    if (stills || pictureRequest) showPicture();
  });
  excludeEnsemble?.addEventListener("change", () => {
    updateVideoScale();
    redrawVideo?.();
  });
  indivScaleEl?.addEventListener("change", () => {
    updateVideoScale();
    if (stills) showPicture();
    triggerVideoWidthsIfNeeded();
    redrawVideo?.();
  });
  document.getElementById("widthThreshold")?.addEventListener("change", () => {
    if (stills) showPicture();
  });
  if (pictThreshold) pictThreshold.onchange = showPicture;
  if (vidThreshold) vidThreshold.onchange = () => { triggerVideoWidthsIfNeeded(); redrawVideo?.(); };

  capture.onchange = pictSigma.onchange = showPicture;
  videos.querySelector("#vid-show-bounds").addEventListener("click", () => redrawVideo?.());
  sequence.onchange = () => {
    showVideo();
    // Opportunistically prefetch the following sequence
    const nextIdx = (sequence.selectedIndex + 1) % sequence.length;
    prefetchVideoWidths(sequence.options[nextIdx].value);
  };
  // Preload on hover too — mouse approaching the dropdown is a strong signal
  sequence.addEventListener("mouseenter", () => prefetchVideoWidths(sequence.value));
  nextVideo.addEventListener("mouseenter", () => {
    const nextIdx = (sequence.selectedIndex + 1) % sequence.length;
    prefetchVideoWidths(sequence.options[nextIdx].value);
  });
  document.querySelectorAll(".page-tab, .subtab").forEach(btn => btn.addEventListener("click", activate));

  // Spacebar toggles play/pause when the video subtab is on screen.
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space" && e.key !== " ") return;
    if (!videos.classList.contains("active")) return;
    if (!document.querySelector("#tab-without-gt").classList.contains("active")) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (!player || play.disabled) return;
    e.preventDefault();
    play.click();
  });
}
