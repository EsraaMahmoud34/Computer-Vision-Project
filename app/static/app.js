/* Warm-Terra 4-Screen Animal Recognition Studio */
(() => {
  "use strict";

  const state = {
    activeTab: "pipeline",
    pipelineMode: "single",

    // Shared model config (synced between Single image & Full dataset)
    stage1_model: "convnext",
    detector_model: "yolo11m",
    seg_arch: "segformer",
    bird_det_model: "resnet34",
    bird_seg_model: "frn",
    cat_dog_arch: "ensemble",
    cat_dog_seg: true,

    // Single image state
    singleFile: null,
    singleDemoName: "bird_demo.jpg",
    singlePreviewUrl: "/static/samples/bird_demo.jpg",
    singleOutputDir: "",
    singleDownloadUrl: "",
    singleRunning: false,

    // Dataset state
    dsPath: "",
    dsSubset: "val",
    dsValCount: 0,
    dsTotalCount: 0,
    dsRunId: null,
    dsOutputDir: "",
    dsDownloadUrl: "",
    dsRunning: false,
    dsFilter: "all",
    dsRowsOffset: 0,
    dsRowsTotal: 0,
    dsLiveRows: [],
    lastRunAnalytics: null,
    lastRunId: null,

    // Matcher state
    anchorFile: null,
    anchorSamplePath: "",
    anchorName: "anchor.jpg",
    anchorUrl: "/static/samples/matcher/anchor.jpg",
    candidates: [], // { id, name, url, file?, samplePath? }
    matchBranch: "both",
    matchDetector: "yolo11m",
    matchDetModel: "resnet18",
    matchSegArch: "segformer",
    matchSegModel: "frn",
    matchThreshold: 0.55,
    matchOutputDir: "",
    matchResult: null,

    // Metrics state
    benchmarks: null,
    metricsSource: "report", // "report" | "run"
    metricsTask: "classification",
    metricsSubModel: {},
    cdAnimal: "Cats",
    cdMode: "segmented",
    cdArch: "ensemble",
    currentExport: null, // { csvRows: [...], title, subtitle, kpis, bars, table?, cm? }
  };

  const $ = (id) => document.getElementById(id);

  function fmtNum(n) {
    return Number(n || 0).toLocaleString("en-US");
  }

  function pretty(s) {
    if (!s) return "—";
    return String(s).replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(msg, isErr = false) {
    const el = document.createElement("div");
    el.className = "toast" + (isErr ? " err" : "");
    el.textContent = msg;
    $("toast-stack").appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  function openLightbox(src, caption = "") {
    if (!src) return;
    $("lightbox-img").src = src;
    $("lightbox-caption").textContent = caption;
    $("lightbox").classList.remove("hidden");
  }

  function closeLightbox() {
    $("lightbox").classList.add("hidden");
    $("lightbox-img").src = "";
  }

  /* ==================== TAB & PILL SYNC ==================== */
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".top-tab").forEach((b) => {
      const on = b.dataset.tab === tabName;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
    if (tabName === "metrics" && state.benchmarks) {
      renderMetrics();
    }
  }

  function switchPipelineMode(mode) {
    state.pipelineMode = mode;
    document.querySelectorAll(".sub-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.pmode === mode);
    });
    document.querySelectorAll(".pmode-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `pmode-${mode}`);
    });
  }

  function setGroupValue(group, val) {
    document.querySelectorAll(`.pill-bar[data-group="${group}"] .choice-pill`).forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.val === val);
    });
  }

  function bindPillGroups() {
    document.querySelectorAll(".pill-bar[data-group]").forEach((bar) => {
      const group = bar.dataset.group;
      bar.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".choice-pill");
        if (!btn) return;
        const val = btn.dataset.val;
        setGroupValue(group, val);

        if (group === "stage1_model") state.stage1_model = val;
        else if (group === "detector_model") state.detector_model = val;
        else if (group === "seg_arch") state.seg_arch = val;
        else if (group === "bird_det_model") state.bird_det_model = val;
        else if (group === "bird_seg_model") state.bird_seg_model = val;
        else if (group === "cat_dog_arch") state.cat_dog_arch = val;
        else if (group === "ds_subset") state.dsSubset = val;
        else if (group === "match_branch") {
          state.matchBranch = val;
          if (state.matchResult) renderMatchResult();
        } else if (group === "match_detector") state.matchDetector = val;
        else if (group === "match_det_model") {
          state.matchDetModel = val;
          updateCalibratedHint();
        } else if (group === "match_seg_arch") state.matchSegArch = val;
        else if (group === "match_seg_model") state.matchSegModel = val;
        else if (group === "metrics_task") {
          state.metricsTask = val;
          renderMetrics();
        }
      });
    });
  }

  /* ==================== SSE STREAM HELPER ==================== */
  async function consumeSSE(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const chunk of parts) {
        for (const line of chunk.split("\n")) {
          if (line.startsWith("data: ")) {
            try {
              const payload = JSON.parse(line.slice(6));
              onEvent(payload);
            } catch (_) {
              /* ignore partial frame */
            }
          }
        }
      }
    }
  }

  /* ==================== INIT & HEALTH ==================== */
  async function bootstrap() {
    try {
      const [hRes, sRes, bRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/samples"),
        fetch("/api/benchmarks"),
      ]);
      const health = await hRes.json();
      const samples = await sRes.json();
      const benches = await bRes.json();

      state.benchmarks = benches;
      const gpuLabel = health.gpu_name ? health.gpu_name.replace("NVIDIA GeForce ", "") : health.device.toUpperCase();
      $("server-status").textContent = `Local server · ${gpuLabel} · ${health.models_ready}/${health.models_total} models`;

      state.singleOutputDir = health.default_output_dir || "";
      state.matchOutputDir = health.default_match_output_dir || "";
      if (health.default_bird_support_dir) {
        $("support-dir-input").value = health.default_bird_support_dir;
      }
      if (health.default_bird_shots) {
        $("support-shots-input").value = String(health.default_bird_shots);
      }
      if (health.default_dataset_dir) {
        state.dsPath = health.default_dataset_dir;
        $("ds-path-input").value = health.default_dataset_dir;
        scanDatasetFolder(true);
      }

      // Matcher demo samples
      if (samples.matcher) {
        state.anchorSamplePath = samples.matcher.anchor.path;
        state.anchorUrl = samples.matcher.anchor.url;
        state.anchorName = samples.matcher.anchor.filename;
        $("anchor-preview-img").src = state.anchorUrl;
        state._demoMatcher = samples.matcher;
        loadDemoCandidates();
      }

      renderMetrics();
    } catch (err) {
      $("server-status").textContent = "Local server · connection error";
      toast(`Startup error: ${err.message}`, true);
    }
  }

  /* ==================== SINGLE IMAGE PIPELINE ==================== */
  function selectDemoPhoto(demoName) {
    state.singleFile = null;
    state.singleDemoName = demoName;
    state.singlePreviewUrl = `/static/samples/${demoName}`;
    $("single-preview-img").src = state.singlePreviewUrl;
    $("single-filename").textContent = demoName;
    $("s1-thumb").src = state.singlePreviewUrl;
    resetSingleCards();
  }

  function selectLocalFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      toast("Please choose a valid image file.", true);
      return;
    }
    state.singleFile = file;
    state.singleDemoName = null;
    if (state.singlePreviewUrl.startsWith("blob:")) URL.revokeObjectURL(state.singlePreviewUrl);
    state.singlePreviewUrl = URL.createObjectURL(file);
    $("single-preview-img").src = state.singlePreviewUrl;
    $("single-filename").textContent = file.name;
    $("s1-thumb").src = state.singlePreviewUrl;
    resetSingleCards();
  }

  function resetSingleCards() {
    ["card-s1", "card-s2a", "card-s2b", "card-s3a", "card-s3b", "card-s3c"].forEach((id) => {
      $(id).classList.remove("stage-running", "dimmed");
    });
    $("s1-status").textContent = "";
    $("s2a-status").textContent = "";
    $("s2b-status").textContent = "";
    $("s1-pred-text").textContent = "Ready to classify";
    $("s1-probs-text").textContent = "Click Run pipeline to detect bird, cat, or dog automatically.";
    $("s1-conf-bar").style.width = "0%";
    $("s1-latency").textContent = "—";
    ["s2a-vis-img", "s2a-crop-img", "s2b-sil-img", "s2b-mask-img", "s3a-thumb", "s3b-thumb", "s3c-thumb"].forEach((id) => {
      $(id).classList.add("hidden");
      $(id).src = "";
    });
    $("s2a-copy").innerHTML = `<div class="strip-main">Awaiting run</div><div class="strip-sub">Bounding box + crop</div>`;
    $("s2b-copy").innerHTML = `<div class="strip-main">Awaiting run</div><div class="strip-sub">Class mask + foreground %</div>`;
    $("s3a-copy").innerHTML = `<div class="strip-main">—</div><div class="strip-sub">Similarity</div>`;
    $("s3b-copy").innerHTML = `<div class="strip-main">—</div><div class="strip-sub">Confidence</div>`;
    $("s3c-copy").innerHTML = `<div class="strip-main">—</div><div class="strip-sub">Active for cats &amp; dogs</div>`;
    $("s3a-top5-wrap").classList.add("hidden");
    $("s3b-top5-wrap").classList.add("hidden");
  }

  async function runSinglePipeline() {
    if (state.singleRunning) return;
    state.singleRunning = true;
    const btn = $("btn-run-single");
    btn.disabled = true;
    btn.textContent = "Running…";
    resetSingleCards();
    $("card-s1").classList.add("stage-running");
    $("s1-status").textContent = "Running…";

    try {
      const fd = new FormData();
      if (state.singleFile) {
        fd.append("files", state.singleFile, state.singleFile.name);
      } else {
        const resp = await fetch(`/static/samples/${state.singleDemoName || "bird_demo.jpg"}`);
        const blob = await resp.blob();
        fd.append("files", blob, state.singleDemoName || "bird_demo.jpg");
      }
      fd.append("stage1_model", state.stage1_model);
      fd.append("detector_model", state.detector_model === "off" ? "yolo11m" : state.detector_model);
      fd.append("bird_det_enabled", state.detector_model === "off" ? "false" : "true");
      fd.append("seg_arch", state.seg_arch === "off" ? "segformer" : state.seg_arch);
      fd.append("bird_seg_enabled", state.seg_arch === "off" ? "false" : "true");
      fd.append("bird_primary", state.seg_arch === "off" ? "det" : "seg");
      fd.append("bird_det_model", state.bird_det_model);
      fd.append("bird_seg_model", state.bird_seg_model);
      fd.append("bird_support_dir", $("support-dir-input").value.trim());
      fd.append("bird_shots", $("support-shots-input").value.trim() || "5");
      fd.append("cat_dog_seg_enabled", state.cat_dog_seg && state.seg_arch !== "off" ? "true" : "false");
      fd.append("cat_dog_arch", state.cat_dog_arch);

      const res = await fetch("/api/run-stream", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Pipeline request failed");
      }

      let runId = null;
      await consumeSSE(res, (ev) => {
        if (ev.event === "stage1") {
          const p = ev.data;
          $("card-s1").classList.remove("stage-running");
          $("s1-status").textContent = "Done";
          $("s1-pred-text").textContent = `${pretty(p.label)} · ${Number(p.confidence || 0).toFixed(2)}%`;
          const probs = p.probs || {};
          const others = Object.entries(probs)
            .filter(([k]) => k !== p.label)
            .map(([k, v]) => `${pretty(k)} ${Number(v).toFixed(2)}%`)
            .join(" · ");
          $("s1-probs-text").textContent = others || p.model_used || "";
          $("s1-conf-bar").style.width = `${Math.min(100, Math.max(0, Number(p.confidence || 0)))}%`;
          $("s1-latency").textContent = `${Math.round(p.latency_ms || 0)} ms`;
          $("card-s2a").classList.add("stage-running");
          $("card-s2b").classList.add("stage-running");
        } else if (ev.event === "stage2") {
          $("card-s2a").classList.remove("stage-running");
          $("card-s2b").classList.remove("stage-running");
          $("card-s3a").classList.add("stage-running");
          $("card-s3b").classList.add("stage-running");
          $("card-s3c").classList.add("stage-running");
        } else if (ev.event === "stage3") {
          ["card-s3a", "card-s3b", "card-s3c"].forEach((id) => $(id).classList.remove("stage-running"));
        } else if (ev.event === "image_error") {
          toast(`Error on ${ev.filename}: ${ev.error}`, true);
        } else if (ev.event === "run_complete") {
          runId = ev.run_id;
          state.singleOutputDir = ev.output_dir;
          state.singleDownloadUrl = ev.download_url;
        }
      });

      if (runId) {
        const detail = await (await fetch(`/api/runs/${runId}`)).json();
        const rec = detail.records && detail.records[0];
        if (rec && rec.status === "ok") {
          renderSingleResult(rec, detail.output_dir);
        }
        $("btn-open-folder").disabled = !state.singleOutputDir;
        $("btn-download-single").disabled = !state.singleDownloadUrl;
      }
    } catch (err) {
      toast(err.message, true);
      ["card-s1", "card-s2a", "card-s2b", "card-s3a", "card-s3b", "card-s3c"].forEach((id) =>
        $(id).classList.remove("stage-running")
      );
    } finally {
      state.singleRunning = false;
      btn.disabled = false;
      btn.textContent = "Run pipeline";
    }
  }

  function renderTop5(containerId, items, isSim = false) {
    const el = $(containerId);
    if (!items || !items.length) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    el.textContent =
      "Top: " +
      items
        .slice(0, 3)
        .map((t) =>
          isSim && t.similarity !== undefined
            ? `${pretty(t.species)} (${Number(t.similarity).toFixed(2)})`
            : `${pretty(t.species || t.breed)} (${Number(t.confidence).toFixed(1)}%)`
        )
        .join(" · ");
  }

  function renderSingleResult(rec, outDir) {
    const pLabel = (rec.pred_parent || "").toLowerCase();
    const s2 = rec.stage2 || {};
    const s3 = rec.stage3 || {};

    // 02A Detection
    const d = s2.detection;
    if (d && d.status === "ok") {
      $("card-s2a").classList.remove("dimmed");
      $("s2a-status").textContent = `${Math.round(d.latency_ms || 0)} ms`;
      if (d.vis_b64) {
        $("s2a-vis-img").src = d.vis_b64;
        $("s2a-vis-img").classList.remove("hidden");
      }
      if (d.crop_b64) {
        $("s2a-crop-img").src = d.crop_b64;
        $("s2a-crop-img").classList.remove("hidden");
      }
      const b0 = d.boxes && d.boxes[0];
      const confTxt = b0 ? Number(b0.confidence).toFixed(2) : "—";
      const boxTxt = b0 ? `Box ${b0.xyxy.join(", ")}` : d.strategy;
      $("s2a-copy").innerHTML = `<div class="strip-main">${(d.boxes || []).length} bird · ${confTxt}</div><div class="strip-sub">${escHtml(boxTxt)}</div>`;
    } else {
      $("card-s2a").classList.add("dimmed");
      $("s2a-status").textContent = "Skipped";
      const reason = pLabel === "bird" ? "Detection turned off" : `Skipped: this photo is a ${pLabel || "non-bird"}`;
      $("s2a-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">${escHtml(reason)}</div>`;
    }

    // 02B Segmentation
    const sg = s2.segmentation;
    if (sg && sg.status !== "skipped") {
      $("card-s2b").classList.remove("dimmed");
      $("s2b-status").textContent = `${Math.round(sg.latency_ms || 0)} ms`;
      if (sg.silhouette_b64) {
        $("s2b-sil-img").src = sg.silhouette_b64;
        $("s2b-sil-img").classList.remove("hidden");
      }
      if (sg.masked_b64) {
        $("s2b-mask-img").src = sg.masked_b64;
        $("s2b-mask-img").classList.remove("hidden");
      }
      $("s2b-copy").innerHTML = `<div class="strip-main">Class: ${escHtml(sg.dominant_class || pLabel)}</div><div class="strip-sub">Foreground ${Number(sg.fg_ratio || 0).toFixed(1)}%</div>`;
    } else {
      $("card-s2b").classList.add("dimmed");
      $("s2b-status").textContent = "Skipped";
      $("s2b-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">Skipped: original-image mode</div>`;
    }

    // Stage 3 cards
    if (s3.type === "bird") {
      const da = s3.detection_branch || {};
      if (da.status === "ok") {
        $("card-s3a").classList.remove("dimmed");
        if (d && d.crop_b64) {
          $("s3a-thumb").src = d.crop_b64;
          $("s3a-thumb").classList.remove("hidden");
        }
        $("s3a-copy").innerHTML = `<div class="strip-main">${escHtml(pretty(da.species))}</div><div class="strip-sub">Similarity ${Number(da.similarity || 0).toFixed(2)}</div>`;
        renderTop5("s3a-top5-wrap", da.top5, true);
      } else {
        $("card-s3a").classList.add("dimmed");
        $("s3a-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">${escHtml(da.status === "skipped" ? "Skipped" : (da.note || "Unavailable"))}</div>`;
      }

      const db = s3.segmentation_branch || {};
      if (db.status === "ok") {
        $("card-s3b").classList.remove("dimmed");
        if (sg && sg.masked_b64) {
          $("s3b-thumb").src = sg.masked_b64;
          $("s3b-thumb").classList.remove("hidden");
        }
        $("s3b-copy").innerHTML = `<div class="strip-main">${escHtml(pretty(db.species))}</div><div class="strip-sub">Confidence ${Number(db.confidence || 0).toFixed(1)}%</div>`;
        renderTop5("s3b-top5-wrap", db.top5, false);
      } else {
        $("card-s3b").classList.add("dimmed");
        $("s3b-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">${escHtml(db.status === "skipped" ? "Skipped" : (db.note || "Unavailable"))}</div>`;
      }

      $("card-s3c").classList.add("dimmed");
      $("s3c-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">Skipped: this photo is a bird</div>`;

      if (rec.bird_branches_agree === true) {
        $("output-agreement").textContent = "Both bird models agree";
      } else if (rec.bird_branches_agree === false) {
        $("output-agreement").textContent = "Det & Seg predictions differ";
      } else {
        $("output-agreement").textContent = "Bird species recognized";
      }
    } else if (s3.type === "cat_dog") {
      $("card-s3a").classList.add("dimmed");
      $("s3a-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">Skipped: this photo is a ${escHtml(pLabel)}</div>`;
      $("card-s3b").classList.add("dimmed");
      $("s3b-copy").innerHTML = `<div class="strip-main" style="font-weight:500;color:var(--ink-muted);">Skipped: this photo is a ${escHtml(pLabel)}</div>`;

      const r3 = s3.recognition || {};
      if (r3.status === "ok") {
        $("card-s3c").classList.remove("dimmed");
        const thumbSrc = sg && sg.masked_b64 ? sg.masked_b64 : rec.original_b64;
        if (thumbSrc) {
          $("s3c-thumb").src = thumbSrc;
          $("s3c-thumb").classList.remove("hidden");
        }
        $("s3c-copy").innerHTML = `<div class="strip-main">${escHtml(pretty(r3.breed))}</div><div class="strip-sub">Confidence ${Number(r3.confidence || 0).toFixed(1)}% · ${escHtml(r3.mode_used || "")}</div>`;
        $("output-agreement").textContent = `Breed recognized (${r3.mode_used || "segmented"})`;
      } else {
        $("card-s3c").classList.add("dimmed");
        $("s3c-copy").innerHTML = `<div class="strip-main">${escHtml(r3.note || "Unavailable")}</div>`;
      }
    }

    // Output boxes
    const folder = rec.folder_name || "image";
    const files = rec.archive_files || [`${folder}.txt`];
    const cleanDir = `${outDir.replace(/\\/g, "/")}/${folder}/`;
    $("output-tree").textContent = `${cleanDir}\n` + files.map((f) => `  ${f}`).join("\n");
    $("output-txt").textContent = `${folder}.txt\n\n${(rec.txt_content || "").trim()}`;
  }

  /* ==================== FULL DATASET MODE ==================== */
  async function scanDatasetFolder(silent = false) {
    const p = $("ds-path-input").value.trim();
    if (!p) {
      if (!silent) toast("Enter a local dataset folder path.", true);
      return;
    }
    state.dsPath = p;
    $("btn-ds-scan").disabled = true;
    $("btn-ds-scan").textContent = "Scanning…";
    try {
      const res = await fetch("/api/inspect-path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: p }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Scan failed");
      }
      const info = await res.json();
      const fam = info.families || {};
      const fmtFam = (f, label) => {
        if (!f) return { count: "0", sub: "not found" };
        const assets = ["images", f.has_masks ? "masks" : null, f.has_bboxes ? "bboxes" : null].filter(Boolean).join(", ");
        return { count: fmtNum(f.images), sub: `${f.subclasses} ${label} · ${assets}` };
      };
      const b = fmtFam(fam.birds, "species");
      const c = fmtFam(fam.cats, "breeds");
      const d = fmtFam(fam.dogs, "breeds");
      $("ds-birds-count").textContent = b.count;
      $("ds-birds-sub").textContent = b.sub;
      $("ds-cats-count").textContent = c.count;
      $("ds-cats-sub").textContent = c.sub;
      $("ds-dogs-count").textContent = d.count;
      $("ds-dogs-sub").textContent = d.sub;

      state.dsTotalCount = info.count || 0;
      state.dsValCount = info.val_count || 0;
      $("pill-ds-val").textContent = info.val_available ? `Validation only (${fmtNum(info.val_count)})` : "Validation only";
      $("pill-ds-all").textContent = `All images (${fmtNum(info.count)})`;
      $("ds-scan-note").textContent = info.val_available
        ? `Matched official split: ${info.val_source} · ${fmtNum(info.val_count)} validation images.`
        : `Found ${fmtNum(info.count)} images (${info.mode}). Validation uses deterministic 20% split.`;
    } catch (err) {
      if (!silent) toast(err.message, true);
      $("ds-scan-note").textContent = err.message;
    } finally {
      $("btn-ds-scan").disabled = false;
      $("btn-ds-scan").textContent = "Scan folder";
    }
  }

  function renderDatasetRows(rows, append = false) {
    const body = $("ds-rows-body");
    if (!append) body.innerHTML = "";
    if (!rows.length && !append) {
      body.innerHTML = `<tr class="empty-row"><td colspan="5">No matching rows to display.</td></tr>`;
      return;
    }
    const frag = document.createDocumentFragment();
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      const thumbSrc = r.thumb_url || "";
      const imgHtml = thumbSrc
        ? `<img src="${escHtml(thumbSrc)}" class="row-thumb clickable-img" alt="" loading="lazy" />`
        : `<span class="row-thumb"></span>`;
      const pText = pretty(r.pred_parent || (r.verdict && r.verdict.parent) || "—");
      const tSub = r.true_subclass ? pretty(r.true_subclass) : "—";
      const predSub = pretty(r.pred_subclass_pretty || r.pred_subclass || (r.verdict && r.verdict.subclass_pretty) || "—");
      let badge = `<span class="res-badge na">—</span>`;
      if (r.correct === true) badge = `<span class="res-badge ok">Correct</span>`;
      else if (r.correct === false) badge = `<span class="res-badge wrong">Wrong</span>`;

      tr.innerHTML = `
        <td><div class="img-cell">${imgHtml}<span>${escHtml(r.filename)}</span></div></td>
        <td>${escHtml(pText)}</td>
        <td>${escHtml(tSub)}</td>
        <td>${escHtml(predSub)}</td>
        <td class="col-result">${badge}</td>
      `;
      const imgEl = tr.querySelector("img");
      if (imgEl) imgEl.addEventListener("click", () => openLightbox(thumbSrc, r.filename));
      frag.appendChild(tr);
    });
    body.appendChild(frag);
  }

  async function runDatasetPipeline() {
    if (state.dsRunning) return;
    const p = $("ds-path-input").value.trim();
    if (!p) {
      toast("Enter a local dataset folder path first.", true);
      return;
    }

    state.dsRunning = true;
    state.dsLiveRows = [];
    state.dsRowsOffset = 0;
    $("btn-run-dataset").disabled = true;
    $("btn-ds-cancel").disabled = false;
    $("btn-ds-download").disabled = true;
    $("ds-rows-body").innerHTML = `<tr class="empty-row"><td colspan="5">Starting evaluation…</td></tr>`;
    $("ds-progress-fill").style.width = "0%";
    $("ds-progress-count").textContent = "Preparing…";
    $("ds-progress-sub").textContent = "Resolving image list";

    try {
      const fd = new FormData();
      fd.append("local_path", p);
      fd.append("subset", state.dsSubset);
      const lim = $("ds-limit-input").value.trim();
      if (lim) fd.append("max_images", lim);
      fd.append("stage1_model", state.stage1_model);
      fd.append("detector_model", state.detector_model === "off" ? "yolo11m" : state.detector_model);
      fd.append("bird_det_enabled", state.detector_model === "off" ? "false" : "true");
      fd.append("seg_arch", state.seg_arch === "off" ? "segformer" : state.seg_arch);
      fd.append("bird_seg_enabled", state.seg_arch === "off" ? "false" : "true");
      fd.append("bird_primary", state.seg_arch === "off" ? "det" : "seg");
      fd.append("bird_det_model", state.bird_det_model);
      fd.append("bird_seg_model", state.bird_seg_model);
      fd.append("cat_dog_seg_enabled", state.cat_dog_seg && state.seg_arch !== "off" ? "true" : "false");
      fd.append("cat_dog_arch", state.cat_dog_arch);

      const res = await fetch("/api/run-stream", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Dataset run failed");
      }

      await consumeSSE(res, (ev) => {
        if (ev.event === "run_start") {
          state.dsRunId = ev.run_id;
          state.dsOutputDir = ev.output_dir;
          $("ds-progress-count").textContent = `0 of ${fmtNum(ev.total)} images`;
          $("ds-progress-sub").textContent = ev.subset_source ? `Split: ${ev.subset_source}` : "Starting…";
        } else if (ev.event === "image_start") {
          $("ds-progress-sub").textContent = `Now: ${ev.filename} · ${ev.failed_count || 0} failed`;
        } else if (ev.event === "image_done") {
          const pct = ev.total ? Math.round((ev.index / ev.total) * 100) : 0;
          $("ds-progress-fill").style.width = `${pct}%`;
          $("ds-progress-count").textContent = `${fmtNum(ev.index)} of ${fmtNum(ev.total)} images`;
          $("ds-progress-sub").textContent = `Now: ${ev.filename} · ${ev.failed_count || 0} failed`;
          const row = {
            filename: ev.filename,
            thumb_url: ev.thumb_url,
            pred_parent: ev.verdict ? ev.verdict.parent : "",
            true_subclass: ev.true_subclass,
            pred_subclass_pretty: ev.verdict ? ev.verdict.subclass_pretty : "",
            correct: ev.correct,
          };
          state.dsLiveRows.push(row);
          if (state.dsLiveRows.length <= 20) {
            renderDatasetRows(state.dsLiveRows.slice(0, 20), false);
          }
        } else if (ev.event === "image_error") {
          const pct = ev.total ? Math.round((ev.index / ev.total) * 100) : 0;
          $("ds-progress-fill").style.width = `${pct}%`;
          $("ds-progress-count").textContent = `${fmtNum(ev.index)} of ${fmtNum(ev.total)} images`;
          $("ds-progress-sub").textContent = `Error: ${ev.filename} · ${ev.failed_count || 0} failed`;
        } else if (ev.event === "run_complete") {
          state.lastRunId = ev.run_id;
          state.lastRunAnalytics = ev.analytics;
          state.dsDownloadUrl = ev.download_url;
          $("btn-ds-download").disabled = !ev.download_url;
          $("src-run-btn").classList.remove("hidden");
          const lbl = ev.canceled ? "Canceled" : "Complete";
          $("ds-progress-sub").textContent = `${lbl} · ${fmtNum(ev.count)} processed · ${ev.failed_count || 0} failed`;
          $("ds-results-meta").textContent = `${fmtNum(ev.count)} images`;
          loadDatasetRows(false);
          toast(ev.canceled ? "Dataset run canceled; partial results saved." : "Dataset run complete!");
        }
      });
    } catch (err) {
      toast(err.message, true);
      $("ds-progress-sub").textContent = `Error: ${err.message}`;
    } finally {
      state.dsRunning = false;
      $("btn-run-dataset").disabled = false;
      $("btn-ds-cancel").disabled = true;
    }
  }

  async function cancelDatasetRun() {
    if (!state.dsRunId) return;
    $("btn-ds-cancel").disabled = true;
    try {
      await fetch(`/api/runs/${state.dsRunId}/cancel`, { method: "POST" });
      toast("Stopping after current image…");
    } catch (err) {
      toast(err.message, true);
    }
  }

  async function loadDatasetRows(append = false) {
    if (!state.lastRunId) return;
    if (!append) state.dsRowsOffset = 0;
    const url = `/api/runs/${state.lastRunId}/rows?offset=${state.dsRowsOffset}&limit=25&filter=${state.dsFilter}`;
    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    state.dsRowsTotal = data.total;
    renderDatasetRows(data.rows, append);
    state.dsRowsOffset += data.rows.length;
    const foot = $("ds-table-footer");
    if (data.total > 25) {
      foot.classList.remove("hidden");
      $("ds-page-info").textContent = `Showing ${Math.min(state.dsRowsOffset, data.total)} of ${fmtNum(data.total)}`;
      $("btn-ds-more").classList.toggle("hidden", state.dsRowsOffset >= data.total);
    } else {
      foot.classList.add("hidden");
    }
  }

  /* ==================== TAB 2: UNSEEN BIRD MATCH ==================== */
  function loadDemoCandidates() {
    const dm = state._demoMatcher;
    if (!dm) return;
    state.candidates = dm.candidates.map((c, idx) => ({
      id: `demo-${idx}-${Date.now()}`,
      name: c.filename,
      url: c.url,
      sampleUrl: c.url,
    }));
    renderCandidateGrid();
  }

  function renderCandidateGrid() {
    const grid = $("cand-grid");
    grid.innerHTML = "";
    $("cand-count-label").textContent = `${state.candidates.length} image${state.candidates.length === 1 ? "" : "s"}`;
    state.candidates.forEach((c) => {
      const card = document.createElement("div");
      card.className = "cand-item";
      card.innerHTML = `
        <img src="${escHtml(c.url)}" alt="${escHtml(c.name)}" class="clickable-img" />
        <button type="button" class="cand-remove" title="Remove">×</button>
        <div class="cand-item-name" title="${escHtml(c.name)}">${escHtml(c.name)}</div>
      `;
      card.querySelector("img").addEventListener("click", () => openLightbox(c.url, c.name));
      card.querySelector(".cand-remove").addEventListener("click", () => {
        state.candidates = state.candidates.filter((x) => x.id !== c.id);
        renderCandidateGrid();
      });
      grid.appendChild(card);
    });
  }

  function updateSliderBg() {
    const sl = $("match-thr-slider");
    const min = parseFloat(sl.min || "0");
    const max = parseFloat(sl.max || "0.95");
    const val = parseFloat(sl.value || "0.55");
    const pct = ((val - min) / (max - min)) * 100;
    sl.style.setProperty("--pct", `${pct}%`);
    $("match-thr-val").textContent = val.toFixed(2);
  }

  function updateCalibratedHint() {
    const hint = $("btn-apply-calibrated");
    const show = state.matchBranch !== "segmentation" && state.matchDetModel === "resnet34";
    hint.classList.toggle("hidden", !show);
  }

  async function runBirdMatch() {
    if (!state.candidates.length) {
      toast("Add at least one candidate bird image.", true);
      return;
    }
    const btn = $("btn-find-match");
    btn.disabled = true;
    btn.textContent = "Matching…";
    try {
      const fd = new FormData();
      if (state.anchorFile) {
        fd.append("anchor", state.anchorFile, state.anchorFile.name);
      } else {
        const resp = await fetch(state.anchorUrl);
        const blob = await resp.blob();
        fd.append("anchor", blob, state.anchorName || "anchor.jpg");
      }

      for (const c of state.candidates) {
        if (c.file) {
          fd.append("candidates", c.file, c.name);
        } else {
          const resp = await fetch(c.url);
          const blob = await resp.blob();
          fd.append("candidates", blob, c.name);
        }
      }

      fd.append("branch", state.matchBranch);
      fd.append("detector_model", state.matchDetector);
      fd.append("det_model", state.matchDetModel);
      fd.append("seg_arch", state.matchSegArch);
      fd.append("seg_model", state.matchSegModel);
      fd.append("threshold", state.matchThreshold.toFixed(3));

      const res = await fetch("/api/match-bird-local", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Bird match failed");
      }
      state.matchResult = await res.json();
      renderMatchResult();
      $("btn-save-match").disabled = false;
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Find match";
    }
  }

  function renderMatchResult() {
    const res = state.matchResult;
    if (!res || !res.results) return;
    const thr = state.matchThreshold;
    const det = res.results.detection && res.results.detection.status === "ok" ? res.results.detection : null;
    const seg = res.results.segmentation && res.results.segmentation.status === "ok" ? res.results.segmentation : null;

    const primary = seg || det;
    if (!primary) {
      $("match-verdict-banner").textContent = "No branch returned a result.";
      $("match-ranked-grid").innerHTML = "";
      return;
    }

    // Build combined candidate map
    const map = {};
    if (det) {
      det.ranked.forEach((r) => {
        map[r.filename] = map[r.filename] || { filename: r.filename, category: r.category, orig: r.orig_preview_b64 };
        map[r.filename].detSim = r.similarity;
        map[r.filename].detImg = r.preview_b64;
      });
    }
    if (seg) {
      seg.ranked.forEach((r) => {
        map[r.filename] = map[r.filename] || { filename: r.filename, category: r.category, orig: r.orig_preview_b64 };
        map[r.filename].segSim = r.similarity;
        map[r.filename].segImg = r.preview_b64;
      });
    }

    const items = Object.values(map).map((it) => {
      const score = seg ? it.segSim : it.detSim;
      return { ...it, score: Number(score ?? 0) };
    });
    items.sort((a, b) => b.score - a.score);

    const best = items[0];
    const isMatch = best && best.score >= thr;
    $("match-verdict-banner").textContent = isMatch
      ? `Best match: ${pretty(best.category)} (${best.score.toFixed(2)})`
      : `No match found (best ${best ? best.score.toFixed(2) : "0.00"} < ${thr.toFixed(2)})`;

    const grid = $("match-ranked-grid");
    grid.innerHTML = "";
    items.forEach((it, idx) => {
      const win = isMatch && idx === 0;
      const thumb1 = it.detImg || it.orig || "";
      const thumb2 = it.segImg || it.detImg || "";
      let sub = win ? "Best match" : "Candidate score";
      if (it.detSim !== undefined && it.segSim !== undefined) {
        sub = `${win ? "Best match · " : ""}Det ${it.detSim.toFixed(2)} · Seg ${it.segSim.toFixed(2)}`;
      }
      const el = document.createElement("div");
      el.className = "ranked-card" + (win ? " winner" : "");
      el.innerHTML = `
        <div class="ranked-dual">
          ${thumb1 ? `<img src="${thumb1}" alt="Crop" class="clickable-img" />` : ""}
          ${thumb2 ? `<img src="${thumb2}" alt="Mask" class="clickable-img" />` : ""}
        </div>
        <div class="ranked-meta">
          <div class="ranked-name" title="${escHtml(it.filename)}">${escHtml(pretty(it.category))}</div>
          <div class="ranked-sub">${escHtml(sub)}</div>
        </div>
        <div class="ranked-score">${it.score.toFixed(2)}</div>
      `;
      el.querySelectorAll("img").forEach((im) =>
        im.addEventListener("click", () => openLightbox(im.src, `${pretty(it.category)} (${it.score.toFixed(3)})`))
      );
      grid.appendChild(el);
    });
  }

  async function saveBirdMatch() {
    if (!state.matchResult) return;
    $("btn-save-match").disabled = true;
    try {
      const res = await fetch("/api/match-bird-save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          output_dir: state.matchOutputDir || "outputs/bird_match",
          anchor_name: state.anchorName,
          threshold: state.matchThreshold,
          results: state.matchResult.results,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Save failed");
      toast(`Saved match result to ${data.path}`);
    } catch (err) {
      toast(err.message, true);
    } finally {
      $("btn-save-match").disabled = false;
    }
  }

  /* ==================== TAB 3: METRICS ==================== */
  function terraColor(ratio) {
    // Interpolate Soft Ivory (#F7EBDC) -> Soft Terracotta (#DF8D64)
    const r = Math.round(247 + (223 - 247) * ratio);
    const g = Math.round(235 + (141 - 235) * ratio);
    const b = Math.round(220 + (100 - 220) * ratio);
    return `rgb(${r}, ${g}, ${b})`;
  }

  function renderConfusionMatrix(container, cm) {
    const dense = cm.labels.length > 6;
    const maxV = Math.max(1, cm.max_val || 1);
    let html = `<div class="cm-scroll"><table class="cm-grid${dense ? " dense" : ""}"><thead><tr><th>${dense ? "" : "True / predicted"}</th>`;
    cm.labels.forEach((lbl) => {
      const short = dense && lbl.length > 10 ? lbl.slice(0, 9) + "…" : lbl;
      html += `<th title="${escHtml(lbl)}">${escHtml(short)}</th>`;
    });
    html += `</tr></thead><tbody>`;
    cm.counts.forEach((row, r) => {
      const lbl = cm.labels[r];
      const short = dense && lbl.length > 12 ? lbl.slice(0, 11) + "…" : lbl;
      html += `<tr><th class="cm-row-label" title="${escHtml(lbl)}">${escHtml(short)}</th>`;
      row.forEach((val, c) => {
        const pct = cm.row_pcts ? cm.row_pcts[r][c] : 0;
        const ratio = Math.sqrt(val / maxV);
        const bg = val === 0 ? "#FBF5EE" : terraColor(0.2 + 0.8 * ratio);
        const fg = ratio > 0.65 ? "#FFFFFF" : "#231F1C";
        html += `<td class="cm-cell" style="background:${bg};color:${fg}" title="${escHtml(lbl)} → ${escHtml(cm.labels[c])}: ${fmtNum(val)} (${pct}%)">${fmtNum(val)}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table></div>`;
    container.innerHTML = html;
  }

  function renderBars(container, bars) {
    const html = `<div class="bars-list">` +
      bars
        .map(
          (b) => `
        <div class="bar-row">
          <div class="bar-row-top">
            <span class="bar-row-lbl">${escHtml(b.label)}</span>
            <span class="bar-row-val">${escHtml(b.display || `${Number(b.value).toFixed(2)}%`)}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(2, Number(b.value)))}%"></div></div>
        </div>`
        )
        .join("") +
      `</div>`;
    container.innerHTML = html;
  }

  function renderBenchTable(container, table) {
    const head = table.headers.map((h) => `<th>${escHtml(h)}</th>`).join("");
    const rows = table.rows
      .map((r) => `<tr>${r.map((cell) => `<td>${escHtml(cell)}</td>`).join("")}</tr>`)
      .join("");
    container.innerHTML = `<div class="cm-scroll"><table class="bench-table"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function renderMetrics() {
    if (!state.benchmarks) return;

    $("src-report-btn").classList.toggle("active", state.metricsSource === "report");
    $("src-run-btn").classList.toggle("active", state.metricsSource === "run");

    // Live Dataset Run mode
    if (state.metricsSource === "run" && state.lastRunAnalytics) {
      const a = state.lastRunAnalytics;
      const pr = a.parent_report;
      const sr = a.subclass_report;
      $("metrics-model-title").textContent = "Last dataset run";
      $("metrics-model-sub").textContent = `${fmtNum(a.processed_ok)} processed images · live evaluation`;
      $("metrics-sub-pills").innerHTML = "";

      const kpis = [
        { label: "Parent accuracy", value: pr ? `${(pr.accuracy * 100).toFixed(2)}%` : "—" },
        { label: "Subclass accuracy", value: sr ? `${(sr.accuracy * 100).toFixed(2)}%` : "—" },
        { label: "Avg time per image", value: `${a.stage_timings.total.mean_ms} ms` },
      ];
      $("metrics-kpis").innerHTML = kpis
        .map((k) => `<div class="kpi-ivory lg"><div class="kpi-label">${escHtml(k.label)}</div><div class="kpi-val lg">${escHtml(k.value)}</div></div>`)
        .join("");

      if (a.parent_cm) {
        $("metrics-left-title").textContent = "Parent confusion matrix";
        renderConfusionMatrix($("metrics-left-body"), a.parent_cm);
      } else {
        $("metrics-left-title").textContent = "Parent distribution";
        const tot = Math.max(1, a.processed_ok);
        renderBars($("metrics-left-body"), [
          { label: "Bird", value: (a.parent_counts.bird / tot) * 100, display: `${a.parent_counts.bird}` },
          { label: "Cat", value: (a.parent_counts.cat / tot) * 100, display: `${a.parent_counts.cat}` },
          { label: "Dog", value: (a.parent_counts.dog / tot) * 100, display: `${a.parent_counts.dog}` },
        ]);
      }

      const rightBars = pr
        ? pr.rows.map((r) => ({ label: pretty(r.label), value: r.recall * 100, display: `${(r.recall * 100).toFixed(1)}%` }))
        : a.subclass_counts.slice(0, 8).map((s) => ({
            label: pretty(s.label),
            value: (s.count / Math.max(1, a.processed_ok)) * 100,
            display: `${s.count}`,
          }));
      $("metrics-right-title").textContent = pr ? "Accuracy per class" : "Top predicted subclasses";
      renderBars($("metrics-right-body"), rightBars);

      state.currentExport = {
        title: "Last dataset run",
        subtitle: `${a.processed_ok} images`,
        kpis,
        bars: rightBars,
        cm: a.parent_cm || null,
        csvName: "dataset_run_metrics.csv",
      };
      return;
    }

    // Training report mode
    const taskKey = state.metricsTask;
    const subWrap = $("metrics-sub-pills");
    subWrap.innerHTML = "";

    if (taskKey === "cat_dog") {
      const reports = (state.benchmarks.tasks.cat_dog && state.benchmarks.tasks.cat_dog.reports) || {};
      const runKey = `${state.cdAnimal}_${state.cdMode}`;
      const entry = reports[runKey] && reports[runKey][state.cdArch];
      if (!entry) return;

      // Sub-selectors: Animal, Mode, Arch
      const mkPill = (label, active, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "choice-pill sm" + (active ? " active" : "");
        b.textContent = label;
        b.addEventListener("click", onClick);
        return b;
      };
      subWrap.appendChild(mkPill("Cats", state.cdAnimal === "Cats", () => { state.cdAnimal = "Cats"; renderMetrics(); }));
      subWrap.appendChild(mkPill("Dogs", state.cdAnimal === "Dogs", () => { state.cdAnimal = "Dogs"; renderMetrics(); }));
      subWrap.appendChild(mkPill("Segmented", state.cdMode === "segmented", () => { state.cdMode = "segmented"; renderMetrics(); }));
      subWrap.appendChild(mkPill("Original", state.cdMode === "original", () => { state.cdMode = "original"; renderMetrics(); }));
      subWrap.appendChild(mkPill("Ensemble", state.cdArch === "ensemble", () => { state.cdArch = "ensemble"; renderMetrics(); }));
      subWrap.appendChild(mkPill("ConvNeXt V2", state.cdArch === "convnext", () => { state.cdArch = "convnext"; renderMetrics(); }));
      subWrap.appendChild(mkPill("EVA-02", state.cdArch === "eva", () => { state.cdArch = "eva"; renderMetrics(); }));

      $("metrics-model-title").textContent = entry.title;
      $("metrics-model-sub").textContent = entry.subtitle;
      $("metrics-kpis").innerHTML = entry.kpis
        .map((k) => `<div class="kpi-ivory lg"><div class="kpi-label">${escHtml(k.label)}</div><div class="kpi-val lg">${escHtml(k.value)}</div></div>`)
        .join("");
      $("metrics-left-title").textContent = "Confusion matrix";
      renderConfusionMatrix($("metrics-left-body"), entry.confusion_matrix);

      const bars = entry.per_class.map((pc) => ({ label: pc.label, value: pc.value, display: `${pc.value.toFixed(1)}%` }));
      $("metrics-right-title").textContent = "Accuracy per breed";
      renderBars($("metrics-right-body"), bars);

      state.currentExport = {
        title: entry.title,
        subtitle: entry.subtitle,
        kpis: entry.kpis,
        bars,
        cm: entry.confusion_matrix,
        csvName: `${runKey}_${state.cdArch}_metrics.csv`,
      };
      return;
    }

    const task = state.benchmarks.tasks[taskKey];
    if (!task) return;
    const activeModelKey = state.metricsSubModel[taskKey] || task.default_model;
    const m = task.models[activeModelKey];
    if (!m) return;

    Object.entries(task.models).forEach(([k, obj]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "choice-pill sm" + (k === activeModelKey ? " active" : "");
      b.textContent = obj.pill;
      b.addEventListener("click", () => {
        state.metricsSubModel[taskKey] = k;
        renderMetrics();
      });
      subWrap.appendChild(b);
    });

    $("metrics-model-title").textContent = m.title;
    $("metrics-model-sub").textContent = m.subtitle;
    $("metrics-kpis").innerHTML = m.kpis
      .map((k) => `<div class="kpi-ivory lg"><div class="kpi-label">${escHtml(k.label)}</div><div class="kpi-val lg">${escHtml(k.value)}</div></div>`)
      .join("");
    $("metrics-left-title").textContent = m.left_title;
    if (m.left_kind === "confusion_matrix") {
      renderConfusionMatrix($("metrics-left-body"), m.confusion_matrix);
    } else if (m.left_kind === "table") {
      renderBenchTable($("metrics-left-body"), m.table);
    }
    $("metrics-right-title").textContent = m.right_title;
    renderBars($("metrics-right-body"), m.bars);

    state.currentExport = {
      title: m.title,
      subtitle: m.subtitle,
      kpis: m.kpis,
      bars: m.bars,
      table: m.table || null,
      cm: m.confusion_matrix || null,
      csvName: `${taskKey}_${activeModelKey}_metrics.csv`,
    };
  }

  function exportMetricsCSV() {
    const ex = state.currentExport;
    if (!ex) return;
    const lines = [`"Model","${ex.title}"`, `"Split","${ex.subtitle}"`, ""];
    lines.push("KPI,Value");
    ex.kpis.forEach((k) => lines.push(`"${k.label}","${k.value}"`));
    lines.push("");
    if (ex.bars && ex.bars.length) {
      lines.push("Class / Metric,Value");
      ex.bars.forEach((b) => lines.push(`"${b.label}","${b.display || b.value}"`));
    }
    if (ex.cm) {
      lines.push("", "Confusion Matrix");
      lines.push("," + ex.cm.labels.map((l) => `"${l}"`).join(","));
      ex.cm.counts.forEach((row, i) => lines.push(`"${ex.cm.labels[i]}",` + row.join(",")));
    }
    if (ex.table) {
      lines.push("", ex.table.headers.map((h) => `"${h}"`).join(","));
      ex.table.rows.forEach((r) => lines.push(r.map((c) => `"${c}"`).join(",")));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = ex.csvName || "metrics.csv";
    a.click();
    toast(`Exported ${a.download}`);
  }

  function exportMetricsPNG() {
    const ex = state.currentExport;
    if (!ex) return;
    const W = 1200, H = 640;
    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#FAF3E8";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#231F1C";
    ctx.font = "bold 32px Inter, Segoe UI, sans-serif";
    ctx.fillText(ex.title, 44, 62);
    ctx.fillStyle = "#84776B";
    ctx.font = "16px Inter, Segoe UI, sans-serif";
    ctx.fillText(ex.subtitle, 44, 88);

    // 3 KPI boxes
    const kw = (W - 88 - 32) / 3;
    ex.kpis.forEach((k, i) => {
      const x = 44 + i * (kw + 16);
      ctx.fillStyle = "#F6E6D1";
      ctx.beginPath();
      ctx.roundRect(x, 114, kw, 94, 14);
      ctx.fill();
      ctx.fillStyle = "#5B5047";
      ctx.font = "500 14px Inter, Segoe UI, sans-serif";
      ctx.fillText(k.label, x + 20, 146);
      ctx.fillStyle = "#231F1C";
      ctx.font = "bold 34px Inter, Segoe UI, sans-serif";
      ctx.fillText(k.value, x + 20, 188);
    });

    // Bars card
    const bx = 44, by = 236, bw = W - 88, bh = 360;
    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, 16);
    ctx.fill();
    ctx.fillStyle = "#231F1C";
    ctx.font = "bold 18px Inter, Segoe UI, sans-serif";
    ctx.fillText($("metrics-right-title").textContent, bx + 26, by + 36);

    const bars = (ex.bars || []).slice(0, 8);
    bars.forEach((b, i) => {
      const y = by + 68 + i * 34;
      ctx.fillStyle = "#5B5047";
      ctx.font = "500 14px Inter, Segoe UI, sans-serif";
      ctx.fillText(b.label, bx + 26, y);
      ctx.fillStyle = "#231F1C";
      ctx.font = "bold 14px Inter, Segoe UI, sans-serif";
      const valTxt = b.display || `${Number(b.value).toFixed(1)}%`;
      ctx.fillText(valTxt, bx + bw - 90, y);
      ctx.fillStyle = "#F6E6D1";
      ctx.beginPath();
      ctx.roundRect(bx + 26, y + 8, bw - 52, 9, 5);
      ctx.fill();
      ctx.fillStyle = "#DF8D64";
      ctx.beginPath();
      ctx.roundRect(bx + 26, y + 8, ((bw - 52) * Math.min(100, Number(b.value))) / 100, 9, 5);
      ctx.fill();
    });

    const a = document.createElement("a");
    a.href = canvas.toDataURL("image/png");
    a.download = (ex.csvName || "metrics").replace(".csv", ".png");
    a.click();
    toast(`Exported ${a.download}`);
  }

  /* ==================== EVENT BINDINGS ==================== */
  document.addEventListener("DOMContentLoaded", () => {
    bindPillGroups();
    updateSliderBg();

    // Top tabs
    document.querySelectorAll(".top-tab").forEach((b) =>
      b.addEventListener("click", () => switchTab(b.dataset.tab))
    );
    document.querySelectorAll(".sub-pill").forEach((b) =>
      b.addEventListener("click", () => switchPipelineMode(b.dataset.pmode))
    );

    // Single image controls
    document.querySelectorAll("[data-demo]").forEach((b) =>
      b.addEventListener("click", () => selectDemoPhoto(b.dataset.demo))
    );
    $("btn-choose-photo").addEventListener("click", () => $("single-file-input").click());
    $("single-file-input").addEventListener("change", (e) => selectLocalFile(e.target.files[0]));
    $("btn-run-single").addEventListener("click", runSinglePipeline);
    $("chk-catdog-seg").addEventListener("change", (e) => {
      state.cat_dog_seg = e.target.checked;
    });

    // Dropzone drag & drop
    const dz = $("single-dropzone");
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag-over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      if (e.dataTransfer.files[0]) selectLocalFile(e.dataTransfer.files[0]);
    });

    // Browse buttons
    $("btn-browse-support").addEventListener("click", async () => {
      const res = await fetch("/api/browse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind: "folder" }),
      });
      const data = await res.json();
      if (!data.canceled && data.path) $("support-dir-input").value = data.path;
    });

    $("btn-ds-browse").addEventListener("click", async () => {
      const res = await fetch("/api/browse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind: "folder" }),
      });
      const data = await res.json();
      if (!data.canceled && data.path) {
        $("ds-path-input").value = data.path;
        scanDatasetFolder();
      }
    });

    // Output buttons
    $("btn-open-folder").addEventListener("click", async () => {
      if (!state.singleOutputDir) return;
      const res = await fetch("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: state.singleOutputDir }),
      });
      if (!res.ok) toast("Folder not found on disk yet.", true);
    });
    $("btn-download-single").addEventListener("click", () => {
      if (state.singleDownloadUrl) window.location.href = state.singleDownloadUrl;
    });

    // Dataset controls
    $("btn-ds-scan").addEventListener("click", () => scanDatasetFolder(false));
    $("btn-run-dataset").addEventListener("click", runDatasetPipeline);
    $("btn-ds-cancel").addEventListener("click", cancelDatasetRun);
    $("btn-ds-download").addEventListener("click", () => {
      if (state.dsDownloadUrl) window.location.href = state.dsDownloadUrl;
    });
    $("btn-ds-view-metrics").addEventListener("click", () => {
      if (state.lastRunAnalytics) state.metricsSource = "run";
      switchTab("metrics");
    });
    document.querySelectorAll("#ds-filter-pills .mini-pill").forEach((btn) =>
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ds-filter-pills .mini-pill").forEach((x) => x.classList.remove("active"));
        btn.classList.add("active");
        state.dsFilter = btn.dataset.flt;
        loadDatasetRows(false);
      })
    );
    $("btn-ds-more").addEventListener("click", () => loadDatasetRows(true));

    // Matcher controls
    $("btn-change-anchor").addEventListener("click", () => $("anchor-file-input").click());
    $("anchor-file-input").addEventListener("change", (e) => {
      const f = e.target.files[0];
      if (!f) return;
      state.anchorFile = f;
      state.anchorName = f.name;
      state.anchorUrl = URL.createObjectURL(f);
      $("anchor-preview-img").src = state.anchorUrl;
    });
    $("btn-add-cands").addEventListener("click", () => $("cand-file-input").click());
    $("cand-file-input").addEventListener("change", (e) => {
      Array.from(e.target.files).forEach((f, idx) => {
        state.candidates.push({
          id: `up-${Date.now()}-${idx}`,
          name: f.name,
          url: URL.createObjectURL(f),
          file: f,
        });
      });
      renderCandidateGrid();
      e.target.value = "";
    });
    $("btn-load-demo-cands").addEventListener("click", loadDemoCandidates);

    $("match-thr-slider").addEventListener("input", (e) => {
      state.matchThreshold = parseFloat(e.target.value);
      updateSliderBg();
      if (state.matchResult) renderMatchResult();
    });
    $("btn-apply-calibrated").addEventListener("click", () => {
      state.matchThreshold = 0.11;
      $("match-thr-slider").value = "0.11";
      updateSliderBg();
      if (state.matchResult) renderMatchResult();
    });
    $("btn-find-match").addEventListener("click", runBirdMatch);
    $("btn-save-match").addEventListener("click", saveBirdMatch);

    // Metrics controls
    $("src-report-btn").addEventListener("click", () => { state.metricsSource = "report"; renderMetrics(); });
    $("src-run-btn").addEventListener("click", () => { state.metricsSource = "run"; renderMetrics(); });
    $("btn-export-csv").addEventListener("click", exportMetricsCSV);
    $("btn-export-png").addEventListener("click", exportMetricsPNG);

    // Lightbox click binding
    document.querySelectorAll(".clickable-img").forEach((img) =>
      img.addEventListener("click", () => openLightbox(img.src, img.alt || ""))
    );
    $("lightbox-close").addEventListener("click", closeLightbox);
    $("lightbox-close-bg").addEventListener("click", closeLightbox);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLightbox();
    });

    bootstrap();
  });
})();
