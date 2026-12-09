(function () {
  "use strict";

  const ALL_METRICS = ["SAM", "MdAD", "SID", "SCM"];
  const METRIC_LABELS = {
    SAM: "SAM (°)",
    MdAD: "MdAD (Medyan |ΔR|)",
    SID: "SID",
    SCM: "SCM (r)",
  };
  const CURVE_PALETTE = [
    "#94a3b8",
    "#64748b",
    "#0d9488",
    "#8b5cf6",
    "#ea580c",
    "#65a30d",
    "#0891b2",
    "#db2777",
  ];

  const state = {
    currentStep: 1,
    maxCompletedStep: 0,
    activeSubtab: "curves", // "curves" | "heatmap" | "splice" | "satellite"
    mode: "general", // "olive" | "general"
    analysisId: null,
    activeSheet: "",
    scenarioSheets: [],
    sheets: {},
    profile: null,
    profilesData: { summaries: [], profiles: {} },
    uploadedFiles: [], // [{ filename, content_base64 }]
    samplePath: null,
    isInspecting: false,
    inspectSeq: 0,
    step1Ready: false,
    inspect: null,
    inspectSource: null, // { sample_path } | { files, ... }
    recordsDraft: [],
    colA: "",
    colB: "",
    visibleCols: new Set(),
    showRaw: false,
    selectedMetrics: new Set(["SAM"]),
    wvMin: 350,
    wvMax: 2500,
    xMin: 350,
    xMax: 2500,
    dragStartPx: null,
    dragCurPx: null,
    isPanning: false,
    panLastPx: null,
    heatmapLayout: null,
    lastSatellite: null,
    pairsTableLimit: 200,
    recordsTableLimit: 100,
    modalMode: "inspect",
    modalLimit: 100,
    modalManageDirty: false,
    statusClickHandler: null,
  };

  function arrayMinMax(arr) {
    let min = Infinity;
    let max = -Infinity;
    let count = 0;
    for (let i = 0; i < arr.length; i++) {
      const v = Number(arr[i]);
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
      count++;
    }
    return count > 0 ? { min, max, count } : { min: 0, max: 1, count: 0 };
  }

  // DOM Yardımcıları
  const $ = (id) => document.getElementById(id);

  function showStepError(message) {
    const el = $("step-error-banner");
    if (!el) return;
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = message;
    el.classList.remove("hidden");
  }

  function clearStepError() {
    showStepError("");
  }

  function showStatus(message, type = "info", options = null) {
    const el = $("status-banner");
    if (!el) return;
    state.statusClickHandler = options && typeof options.onClick === "function" ? options.onClick : null;
    if (!message) {
      el.classList.add("hidden");
      el.classList.remove("clickable");
      el.innerHTML = "";
      clearStepError();
      return;
    }
    el.className = "status-banner " + type + (state.statusClickHandler ? " clickable" : "");
    el.innerHTML = "";
    const textSpan = document.createElement("span");
    textSpan.textContent = message;
    el.appendChild(textSpan);

    if (state.statusClickHandler) {
      const actionBtn = document.createElement("button");
      actionBtn.type = "button";
      actionBtn.className = "status-action-link";
      actionBtn.textContent = (options && options.actionLabel) || "Ayrıntıları gör";
      el.appendChild(actionBtn);
    }

    if (type === "error") {
      showStepError(message);
    } else if (type === "success") {
      clearStepError();
    }
  }

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_) {
      throw new Error("Sunucudan geçersiz JSON yanıtı alındı.");
    }
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status} hatası`);
    }
    return data;
  }

  function activeSheetData() {
    if (!state.activeSheet || !state.sheets[state.activeSheet]) {
      const keys = Object.keys(state.sheets);
      return keys.length ? state.sheets[keys[0]] : null;
    }
    return state.sheets[state.activeSheet];
  }

  function curveLabel(sheet, col) {
    if (!sheet || !sheet.labels) return col;
    return sheet.labels[col] || col;
  }

  function getSelectedSpliceMode() {
    const checked = document.querySelector('input[name="splice-mode-radio"]:checked');
    return checked ? checked.value : "none";
  }

  function setSpliceModeUI(mode) {
    const valid = ["none", "additive", "multiplicative"].includes(mode) ? mode : "none";
    const step3Radio = document.querySelector(`input[name="splice-mode-radio"][value="${valid}"]`);
    if (step3Radio) step3Radio.checked = true;
    const tabRadio = document.querySelector(`input[name="splice-mode-tab-radio"][value="${valid}"]`);
    if (tabRadio) tabRadio.checked = true;
  }

  function setSpliceThresholdUI(val) {
    const num = Number(val);
    const safeVal = Number.isFinite(num) && num >= 0 ? num : 0.002;
    if ($("splice-threshold-input")) $("splice-threshold-input").value = safeVal;
    if ($("tab-splice-threshold-input")) $("tab-splice-threshold-input").value = safeVal;
  }

  function syncMetricCheckboxesFromState() {
    ALL_METRICS.forEach((m) => {
      const cbStep3 = $(`metric-chk-${m}`);
      if (cbStep3) cbStep3.checked = state.selectedMetrics.has(m);
      const cbLive = $(`live-metric-chk-${m}`);
      if (cbLive) cbLive.checked = state.selectedMetrics.has(m);
    });
  }

  function getCheckedMetricsList() {
    const out = ALL_METRICS.filter((m) => state.selectedMetrics.has(m));
    return out.length ? out : ["SAM"];
  }

  function parseCsvList(text) {
    return String(text || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }

  /**
   * Dışlanan dalga boyu aralıklarını ("1350-1460, 1790-1960, 2365-2500")
   * güvenli şekilde `[[min, max], ...]` dizisine dönüştürür.
   */
  function parseExcludedRangesText(text) {
    const trimmed = String(text || "").trim();
    if (!trimmed) return [];
    const rangeRe = /^\s*(\d+(?:[.,]\d+)?)\s*(?:[-–—:]|\.\.)\s*(\d+(?:[.,]\d+)?)\s*$/;
    const ranges = [];
    const tryPush = (part) => {
      const m = String(part || "").match(rangeRe);
      if (!m) return false;
      const a = parseFloat(m[1].replace(",", "."));
      const b = parseFloat(m[2].replace(",", "."));
      if (Number.isFinite(a) && Number.isFinite(b)) {
        ranges.push([Math.min(a, b), Math.max(a, b)]);
        return true;
      }
      return false;
    };
    trimmed.split(/[;\n]+/).forEach((chunk) => {
      const c = chunk.trim();
      if (!c) return;
      if (!tryPush(c)) {
        c.split(",").forEach((sub) => {
          tryPush(sub);
        });
      }
    });
    return ranges;
  }

  // =========================================================================
  // 5 ADIMLI SİHİRBAZ YÖNETİMİ
  // =========================================================================
  function canAccessStep(stepNum) {
    if (state.isInspecting && stepNum > 1) return false;
    if (stepNum === 1) return true;
    if (stepNum === 2) {
      return state.mode !== "olive" && Boolean(state.inspect) && state.step1Ready;
    }
    if (stepNum === 3) {
      if (state.mode === "olive" && state.analysisId) return true;
      return Boolean(state.inspect) && state.step1Ready && getSelectedSpectrumColumns().length >= 2;
    }
    if (stepNum === 4 || stepNum === 5) {
      return Boolean(state.analysisId);
    }
    return false;
  }

  function updateWizardControls() {
    // Adım 1 İleri butonu
    const step1Next = $("btn-step1-next");
    if (step1Next) {
      step1Next.disabled = state.isInspecting || !state.inspect || !state.step1Ready;
    }
    // Adım 1 yükleme butonları kilidi
    if ($("sheet-select") && state.isInspecting) {
      $("sheet-select").disabled = true;
    } else if ($("sheet-select") && state.inspect) {
      const sheets = state.inspect.sheet_names || [];
      $("sheet-select").disabled = sheets.length === 0;
    }

    // Adım 2 seçili spektrum sayısı & İleri butonu
    const specCount = getSelectedSpectrumColumns().length;
    if ($("selected-spec-count")) {
      $("selected-spec-count").textContent = `${specCount} seçili`;
    }
    if ($("step2-spec-hint")) {
      $("step2-spec-hint").classList.toggle("hidden", specCount >= 2 || !state.inspect);
    }
    if ($("btn-step2-next")) {
      $("btn-step2-next").disabled = specCount < 2;
    }

    // Adım 3 geri butonu (Zeytin modunda Adım 2 atlandığı için Adım 1'e döner)
    const step3Prev = $("btn-step3-prev");
    if (step3Prev) {
      if (state.mode === "olive" && !state.inspectSource) {
        step3Prev.textContent = "← 1. Adıma Dön";
      } else {
        step3Prev.textContent = "← 2. Adıma Dön";
      }
    }
    if ($("step3-olive-notice")) {
      $("step3-olive-notice").classList.toggle(
        "hidden",
        !(state.mode === "olive" && !state.inspectSource)
      );
    }

    // Stepper çubuğu güncelleme
    for (let s = 1; s <= 5; s++) {
      const btn = $(`stepper-btn-${s}`);
      if (!btn) continue;
      const numEl = btn.querySelector(".step-num");
      const isActive = state.currentStep === s;
      const isCompleted =
        !isActive &&
        ((s <= state.maxCompletedStep && canAccessStep(s)) ||
          (state.mode === "olive" && state.analysisId && s === 1));
      btn.classList.toggle("active", isActive);
      btn.classList.toggle("completed", isCompleted);
      btn.disabled = !canAccessStep(s);
      if (numEl) {
        numEl.textContent = isCompleted ? "✓" : String(s);
      }
    }
  }

  function goToStep(stepNum) {
    if (state.isInspecting && stepNum !== 1) {
      showStepError("Dosya inceleme işlemi devam ediyor, lütfen tamamlanmasını bekleyin.");
      return;
    }
    if (!canAccessStep(stepNum)) {
      return;
    }
    clearStepError();
    if (stepNum > 1 && state.maxCompletedStep < stepNum - 1) {
      state.maxCompletedStep = stepNum - 1;
    }
    state.currentStep = stepNum;
    for (let s = 1; s <= 5; s++) {
      const panel = $(`wizard-step-${s}`);
      if (panel) panel.classList.toggle("hidden", s !== stepNum);
    }
    updateWizardControls();

    if (stepNum === 4) {
      requestAnimationFrame(() => redrawVisibleSubtabCanvases());
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function activateStep4Subtab(subtab) {
    const valid = ["curves", "heatmap", "splice", "satellite"].includes(subtab) ? subtab : "curves";
    state.activeSubtab = valid;

    document.querySelectorAll(".subtab-btn").forEach((btn) => {
      const active = btn.dataset.subtab === valid;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    ["curves", "heatmap", "splice", "satellite"].forEach((key) => {
      const panel = $(`subtab-${key}`);
      if (panel) panel.classList.toggle("hidden", key !== valid);
    });

    if (valid === "satellite" && state.analysisId) {
      const stale =
        !state.lastSatellite ||
        state.lastSatellite.col_a !== state.colA ||
        state.lastSatellite.col_b !== state.colB ||
        state.lastSatellite.sheet_name !== state.activeSheet;
      if (stale) {
        runSatellitePreview();
      }
    }

    requestAnimationFrame(() => redrawVisibleSubtabCanvases());
  }

  function redrawVisibleSubtabCanvases() {
    if (state.currentStep !== 4) return;
    const sheet = activeSheetData();
    if (!sheet) return;
    if (state.activeSubtab === "curves") {
      renderSpectraAndDiff();
    } else if (state.activeSubtab === "heatmap") {
      renderHeatmap();
    } else if (state.activeSubtab === "splice") {
      if (sheet.splice_preview) renderSplicePreview(sheet.splice_preview);
    } else if (state.activeSubtab === "satellite") {
      if (state.lastSatellite) drawSatelliteCanvas($("canvas-satellite"), state.lastSatellite);
    }
  }

  function resetToNewAnalysisWizard() {
    state.mode = "general";
    state.analysisId = null;
    state.activeSheet = "";
    state.scenarioSheets = [];
    state.sheets = {};
    state.profile = null;
    state.lastSatellite = null;
    state.uploadedFiles = [];
    state.samplePath = null;
    state.inspect = null;
    state.inspectSource = null;
    state.step1Ready = false;
    state.maxCompletedStep = 0;
    state.recordsDraft = [];
    state.activeSubtab = "curves";

    setSpliceModeUI("none");
    setSpliceThresholdUI(0.002);
    state.selectedMetrics = new Set(["SAM"]);
    syncMetricCheckboxesFromState();
    if ($("chk-savgol")) $("chk-savgol").checked = false;
    if ($("region-mode-select")) $("region-mode-select").value = "iki_bolgeli";
    if ($("excluded-ranges-input")) $("excluded-ranges-input").value = "";
    if ($("file-input")) $("file-input").value = "";
    if ($("file-add-input")) $("file-add-input").value = "";

    $("olive-scenario-bar").classList.add("hidden");
    $("step1-inspect-panel").classList.add("hidden");
    $("step1-inspect-loading").classList.add("hidden");
    $("single-spectrum-hint").classList.add("hidden");
    $("sheet-select-row").classList.add("hidden");
    $("sheet-select").disabled = true;
    $("sheet-select").innerHTML = '<option value="">— Dosya bekleniyor —</option>';
    $("inspect-summary-badges").innerHTML = "";
    if ($("inspect-filename-badge")) $("inspect-filename-badge").textContent = "";
    if ($("btn-inspect-show-files")) $("btn-inspect-show-files").classList.add("hidden");
    if ($("preview-truncation-note")) $("preview-truncation-note").classList.add("hidden");
    $("preview-table").querySelector("thead").innerHTML =
      "<tr><th>Önizleme için dosya yükleyin veya Örnek CSV'ye tıklayın</th></tr>";
    $("preview-table").querySelector("tbody").innerHTML = "";
    if ($("preview-details")) $("preview-details").open = false;

    renderUploadedFilesList();
    showStatus("");
    goToStep(1);
  }

  // =========================================================================
  // PROFİLLER
  // =========================================================================
  async function loadProfiles() {
    try {
      const data = await apiJson("/api/profiles");
      state.profilesData = data;
      const sel = $("profile-select");
      sel.innerHTML = '<option value="">— Profil Seç —</option>';
      (data.summaries || []).forEach((item) => {
        const opt = document.createElement("option");
        opt.value = item.filename;
        opt.textContent = item.profil_adi || item.filename;
        sel.appendChild(opt);
      });
    } catch (err) {
      showStatus("Profiller yüklenemedi: " + err.message, "error");
    }
  }

  function applyProfileToSetupForm(prof) {
    if (!prof) return;
    $("wv-unit-select").value = prof.dalga_boyu_birimi || "nm";
    $("reflectance-scale-select").value = prof.yansitim_olcegi || "oran";
    const ranges = prof.dislanan_araliklar_nm || [];
    $("excluded-ranges-input").value = ranges.map((r) => `${r[0]}-${r[1]}`).join(", ");
    $("comparison-mode-select").value = prof.karsilastirma_modu || "all_pairs";
    if (prof.karsilastirma_modu === "matched_conditions" && $("optional-metadata-details")) {
      $("optional-metadata-details").open = true;
    }
    $("region-mode-select").value = prof.bolge_modu || "iki_bolgeli";
    $("chk-savgol").checked = Boolean(prof.apply_savgol);
    $("chk-olive-parse").checked = Boolean(prof.zeytin_sutun_ayristir);
    $("group-keys-input").value = (prof.grup_anahtarlari || []).join(", ");
    $("condition-field-input").value = prof.kosul_alani || "";
    $("condition-values-input").value = (prof.kosul_degerleri || []).join(", ");
    setSpliceThresholdUI(prof.splice_esigi ?? 0.002);
    setSpliceModeUI(prof.splice_modu || "none");

    if (prof.cihaz_profili) {
      $("device-brand").value = prof.cihaz_profili.marka || "Genel";
      $("device-model").value = prof.cihaz_profili.model || "";
      $("device-warmup-warning").value = prof.cihaz_profili.kullanim_uyarisi || "";
    }
    if (Array.isArray(prof.secili_metrikler) && prof.secili_metrikler.length) {
      state.selectedMetrics = new Set(prof.secili_metrikler);
      syncMetricCheckboxesFromState();
    }
    showStatus(`Profil yüklendi: ${prof.profil_adi}`, "info");
  }

  async function saveCurrentProfile() {
    const rawName =
      $("profile-name-input").value.trim() ||
      window.prompt("Kaydedilecek profil adını girin:", "Özel Spektral Profil");
    if (!rawName || !rawName.trim()) return;
    const payload = buildProfilePayloadFromForm(rawName.trim());
    try {
      const res = await apiJson("/api/profiles/save", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      $("profile-name-input").value = "";
      await loadProfiles();
      $("profile-select").value = res.filename || "";
      showStatus(`Profil kaydedildi: ${res.filename}`, "success");
    } catch (err) {
      showStatus("Profil kaydedilemedi: " + err.message, "error");
    }
  }

  function buildProfilePayloadFromForm(profileName = "Özel Analiz Profili") {
    const excludedText = $("excluded-ranges-input").value.trim();
    const excludedRanges = parseExcludedRangesText(excludedText);
    const thr = parseFloat($("splice-threshold-input").value);
    return {
      profil_adi: profileName,
      aciklama: "Web arayüzünden oluşturulan analiz profili",
      cihaz_profili: {
        profil_id: "custom_device",
        marka: $("device-brand").value.trim() || "Genel",
        model: $("device-model").value.trim() || "Spektroradyometre",
        dalga_boyu_birimi: $("wv-unit-select").value,
        yansitim_olcegi: $("reflectance-scale-select").value,
        dedektor_gecisleri_nm: [1000.0, 1800.0],
        kullanim_uyarisi: $("device-warmup-warning").value.trim(),
      },
      dalga_boyu_birimi: $("wv-unit-select").value,
      yansitim_olcegi: $("reflectance-scale-select").value,
      dislanan_araliklar_nm: excludedRanges,
      splice_modu: getSelectedSpliceMode(),
      splice_esigi: Number.isFinite(thr) ? thr : 0.002,
      junction_nm: 1000.0,
      apply_savgol: $("chk-savgol").checked,
      secili_metrikler: getCheckedMetricsList(),
      bolge_modu: $("region-mode-select").value,
      karsilastirma_modu: $("comparison-mode-select").value,
      grup_anahtarlari: parseCsvList($("group-keys-input").value),
      kosul_alani: $("condition-field-input").value.trim(),
      kosul_degerleri: parseCsvList($("condition-values-input").value),
      zeytin_sutun_ayristir: $("chk-olive-parse").checked,
    };
  }

  // =========================================================================
  // ÇOKLU DOSYA YÜKLEME, VERİ İNCELEME & 3 SEVİYELİ METAVERİ
  // =========================================================================
  function readFileAsBase64Obj(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const resultStr = String(reader.result || "");
        const b64 = resultStr.includes(",") ? resultStr.split(",", 2)[1] : resultStr;
        resolve({ filename: file.name, content_base64: b64 });
      };
      reader.onerror = () => reject(new Error(`Dosya okunamadı: ${file.name}`));
      reader.readAsDataURL(file);
    });
  }

  function buildSourcePayloadFromState() {
    if (state.uploadedFiles.length === 1) {
      return {
        files: state.uploadedFiles.slice(),
        filename: state.uploadedFiles[0].filename,
        content_base64: state.uploadedFiles[0].content_base64,
      };
    }
    if (state.uploadedFiles.length > 1) {
      return {
        files: state.uploadedFiles.slice(),
      };
    }
    if (state.samplePath) {
      return { sample_path: state.samplePath };
    }
    return null;
  }

  function renderUploadedFilesList() {
    const listEl = $("uploaded-files-list");
    const clearBtn = $("btn-clear-files");
    if (!listEl) return;

    if (!state.uploadedFiles.length && !state.samplePath) {
      listEl.classList.add("hidden");
      listEl.innerHTML = "";
      if (clearBtn) clearBtn.classList.add("hidden");
      return;
    }

    listEl.classList.remove("hidden");
    if (clearBtn) clearBtn.classList.toggle("hidden", state.uploadedFiles.length === 0);

    if (state.samplePath && !state.uploadedFiles.length) {
      listEl.innerHTML = `
        <div class="uploaded-file-item">
          <span class="uploaded-file-name">Örnek Veri: ${escapeHtml(state.samplePath)}</span>
          <span class="badge badge-info">Hazır Örnek</span>
        </div>
      `;
      return;
    }

    const total = state.uploadedFiles.length;
    const previewLimit = 6;
    const shown = state.uploadedFiles.slice(0, previewLimit);
    const remaining = total - shown.length;

    const headerHtml = `
      <div class="uploaded-files-header">
        <span class="badge ${total > 1 ? "badge-ok" : "badge-info"}">${total} dosya seçildi${total > 1 ? " · dalga boyuna göre birleştirilecek" : ""}</span>
        ${
          total > 1
            ? `<button type="button" id="btn-open-manage-files-modal" class="btn btn-xs btn-secondary">Tümünü Gör / Yönet (${total})</button>`
            : ""
        }
      </div>
    `;

    const itemsHtml = shown
      .map(
        (f, idx) => `
        <div class="uploaded-file-item">
          <span class="uploaded-file-name">${escapeHtml(f.filename)}</span>
          <button type="button" class="btn-remove-file" data-remove-idx="${idx}" title="Dosyayı kaldır">Kaldır ×</button>
        </div>
      `
      )
      .join("");

    const moreHtml =
      remaining > 0
        ? `<button type="button" id="btn-uploaded-more-modal" class="uploaded-more-link">+ ${remaining} dosya daha — tüm listeyi görüntülemek için tıklayın</button>`
        : "";

    listEl.innerHTML = `${headerHtml}<div class="uploaded-files-scroll">${itemsHtml}</div>${moreHtml}`;

    const manageBtn = $("btn-open-manage-files-modal");
    if (manageBtn) {
      manageBtn.addEventListener("click", () => openFileListModal("manage"));
    }
    const moreBtn = $("btn-uploaded-more-modal");
    if (moreBtn) {
      moreBtn.addEventListener("click", () => openFileListModal("manage"));
    }

    listEl.querySelectorAll(".btn-remove-file").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (state.isInspecting) return;
        const idx = Number(btn.dataset.removeIdx);
        await removeUploadedFileAtIndex(idx, true);
      });
    });
  }

  async function removeUploadedFileAtIndex(idx, triggerInspect = true) {
    if (idx < 0 || idx >= state.uploadedFiles.length) return;
    state.uploadedFiles.splice(idx, 1);
    renderUploadedFilesList();
    if (state.uploadedFiles.length === 0) {
      state.inspect = null;
      state.inspectSource = null;
      state.step1Ready = false;
      state.maxCompletedStep = 0;
      state.modalManageDirty = false;
      $("step1-inspect-panel").classList.add("hidden");
      $("single-spectrum-hint").classList.add("hidden");
      if ($("file-input")) $("file-input").value = "";
      showStatus("");
      updateWizardControls();
      return;
    }
    if (triggerInspect) {
      await inspectCurrentSource();
    } else {
      state.modalManageDirty = true;
    }
  }

  function getInspectSourceFilesList() {
    if (state.inspect && Array.isArray(state.inspect.source_files) && state.inspect.source_files.length) {
      return state.inspect.source_files;
    }
    if (state.uploadedFiles.length) {
      return state.uploadedFiles.map((f) => f.filename);
    }
    if (state.inspect && state.inspect.filename) {
      return [state.inspect.filename];
    }
    return [];
  }

  function openFileListModal(mode = "inspect") {
    const modal = $("file-list-modal");
    if (!modal) return;
    state.modalMode = mode === "manage" ? "manage" : "inspect";
    state.modalLimit = 100;
    state.modalManageDirty = false;
    if ($("file-modal-search")) $("file-modal-search").value = "";
    modal.classList.remove("hidden");
    renderFileListModal();
    if ($("file-modal-search")) $("file-modal-search").focus();
  }

  async function closeFileListModal() {
    const modal = $("file-list-modal");
    if (!modal || modal.classList.contains("hidden")) return;
    modal.classList.add("hidden");
    if (state.modalManageDirty && state.uploadedFiles.length > 0 && !state.isInspecting) {
      state.modalManageDirty = false;
      await inspectCurrentSource();
    }
  }

  function renderFileListModal() {
    const modal = $("file-list-modal");
    if (!modal || modal.classList.contains("hidden")) return;
    const isManage = state.modalMode === "manage";
    const titleEl = $("file-modal-title");
    const summaryEl = $("file-modal-summary");
    const listEl = $("file-modal-list");
    const moreWrap = $("file-modal-more-wrap");
    const clearBtn = $("btn-file-modal-clear");
    const q = ($("file-modal-search") ? $("file-modal-search").value : "").trim().toLowerCase();

    if (clearBtn) clearBtn.classList.toggle("hidden", !isManage || state.uploadedFiles.length === 0);

    if (isManage) {
      const total = state.uploadedFiles.length;
      titleEl.textContent = "Yüklenen Dosyalar";
      const indexed = state.uploadedFiles
        .map((f, idx) => ({ filename: f.filename, idx }))
        .filter((item) => !q || item.filename.toLowerCase().includes(q));
      const shown = indexed.slice(0, state.modalLimit);
      summaryEl.textContent = `${total} dosya yüklü · ${indexed.length} eşleşen gösteriliyor`;

      if (!shown.length) {
        listEl.innerHTML = '<div class="muted-cell">Eşleşen dosya bulunamadı.</div>';
      } else {
        listEl.innerHTML = shown
          .map(
            (item) => `
            <div class="modal-file-row">
              <span class="modal-file-index">#${item.idx + 1}</span>
              <span class="modal-file-label" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</span>
              <button type="button" class="btn-remove-file modal-remove-btn" data-remove-idx="${item.idx}">Kaldır ×</button>
            </div>
          `
          )
          .join("");
      }
      moreWrap.classList.toggle("hidden", shown.length >= indexed.length);
      if ($("btn-file-modal-more")) {
        $("btn-file-modal-more").textContent = `Daha Fazla Göster (+100 · kalan ${indexed.length - shown.length})`;
      }
    } else {
      const files = getInspectSourceFilesList();
      const specCount = state.inspect && state.inspect.suggested_spectrum_columns ? state.inspect.suggested_spectrum_columns.length : 0;
      const bandCount = (state.inspect && state.inspect.band_count) || 0;
      titleEl.textContent = "İncelenen Dosyalar ve Veri Ayrıntıları";
      const indexed = files
        .map((name, idx) => ({ filename: name, idx }))
        .filter((item) => !q || item.filename.toLowerCase().includes(q));
      const shown = indexed.slice(0, state.modalLimit);
      summaryEl.textContent = `${files.length} dosya · ${bandCount} bant · ${specCount} spektrum adayı`;

      if (!shown.length) {
        listEl.innerHTML = '<div class="muted-cell">Listelenecek dosya bulunamadı.</div>';
      } else {
        listEl.innerHTML = shown
          .map(
            (item) => `
            <div class="modal-file-row">
              <span class="modal-file-index">#${item.idx + 1}</span>
              <span class="modal-file-label" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</span>
            </div>
          `
          )
          .join("");
      }
      moreWrap.classList.toggle("hidden", shown.length >= indexed.length);
      if ($("btn-file-modal-more")) {
        $("btn-file-modal-more").textContent = `Daha Fazla Göster (+100 · kalan ${indexed.length - shown.length})`;
      }
    }
  }

  async function handleUploadedFileList(fileList, append = false) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    clearStepError();
    state.samplePath = null;
    try {
      const readItems = await Promise.all(files.map(readFileAsBase64Obj));
      if (append && state.uploadedFiles.length > 0) {
        readItems.forEach((item) => {
          const dup = state.uploadedFiles.some(
            (ex) => ex.filename === item.filename && ex.content_base64 === item.content_base64
          );
          if (!dup) state.uploadedFiles.push(item);
        });
      } else {
        state.uploadedFiles = readItems;
      }
      renderUploadedFilesList();
      await inspectCurrentSource();
    } catch (err) {
      showStatus("Dosya okuma hatası: " + err.message, "error");
    }
  }

  async function inspectCurrentSource(sheetName = null) {
    const sourcePayload = buildSourcePayloadFromState();
    if (!sourcePayload) return;

    const seq = ++state.inspectSeq;
    state.isInspecting = true;
    state.step1Ready = false;
    clearStepError();
    $("step1-inspect-loading").classList.remove("hidden");
    showStatus("Veri dosyası inceleniyor...", "info");
    updateWizardControls();

    try {
      const reqBody = { ...sourcePayload };
      if (sheetName) reqBody.sheet_name = sheetName;
      const data = await apiJson("/api/inspect", {
        method: "POST",
        body: JSON.stringify(reqBody),
      });
      if (seq !== state.inspectSeq) return;

      state.mode = "general";
      state.inspect = data;
      state.inspectSource = sourcePayload;
      renderInspectResults(data);

      const specCount = (data.suggested_spectrum_columns || []).length;
      const canCompare = typeof data.can_compare === "boolean" ? data.can_compare : specCount >= 2;
      state.step1Ready = canCompare;
      if (canCompare) {
        state.maxCompletedStep = Math.max(state.maxCompletedStep, 1);
      } else {
        state.maxCompletedStep = 0;
      }

      const sourceFiles = getInspectSourceFilesList();
      const fileCount = data.source_files_count || sourceFiles.length || 1;
      const shortSourceLabel = fileCount > 1 ? `${fileCount} dosya` : (data.filename || "Veri");
      const statusMsg = canCompare
        ? `${shortSourceLabel} incelendi · ${data.band_count} bant · ${specCount} spektrum adayı`
        : `${shortSourceLabel} incelendi: Yalnızca ${specCount} spektrum bulundu. Karşılaştırma için başka bir dosya daha ekleyin.`;

      showStatus(statusMsg, canCompare ? "success" : "info", {
        actionLabel: "Ayrıntıları gör",
        onClick: () => openFileListModal("inspect"),
      });
    } catch (err) {
      if (seq !== state.inspectSeq) return;
      state.inspect = null;
      state.step1Ready = false;
      state.maxCompletedStep = 0;
      $("step1-inspect-panel").classList.add("hidden");
      showStatus("Dosya inceleme hatası: " + err.message, "error");
    } finally {
      if (seq === state.inspectSeq) {
        state.isInspecting = false;
        $("step1-inspect-loading").classList.add("hidden");
        updateWizardControls();
      }
    }
  }

  function renderInspectResults(data) {
    $("step1-inspect-panel").classList.remove("hidden");
    const sourceFiles = getInspectSourceFilesList();
    const fileCount = data.source_files_count || sourceFiles.length || 1;
    $("inspect-filename-badge").textContent =
      fileCount > 1 ? `${fileCount} dosya (birleştirilmiş)` : (data.filename || "Yüklü Veri");

    const showFilesBtn = $("btn-inspect-show-files");
    if (showFilesBtn) {
      showFilesBtn.classList.remove("hidden");
      showFilesBtn.textContent = `Dosya Listesini Gör (${fileCount})`;
    }

    // Sayfa seçici (Excel ise göster)
    const sheetRow = $("sheet-select-row");
    const sheetSel = $("sheet-select");
    sheetSel.innerHTML = "";
    const sheets = data.sheet_names || [];
    if (sheets.length) {
      sheetRow.classList.remove("hidden");
      sheetSel.disabled = false;
      sheets.forEach((sh) => {
        const opt = document.createElement("option");
        opt.value = sh;
        opt.textContent = sh;
        sheetSel.appendChild(opt);
      });
      sheetSel.value = data.selected_sheet || sheets[0];
    } else {
      sheetRow.classList.add("hidden");
      sheetSel.disabled = true;
      sheetSel.innerHTML = '<option value="">— Tek Tablo (CSV/TXT) —</option>';
    }

    // Özet rozetleri
    const badges = $("inspect-summary-badges");
    const minTxt = data.detected_wv_min != null ? data.detected_wv_min : "?";
    const maxTxt = data.detected_wv_max != null ? data.detected_wv_max : "?";
    const stepTxt = data.detected_step_nm != null ? `${data.detected_step_nm} ${data.suggested_wv_unit}` : "—";
    const specCandidates = data.suggested_spectrum_columns || [];
    const canCompare = typeof data.can_compare === "boolean" ? data.can_compare : specCandidates.length >= 2;

    badges.innerHTML = `
      <span class="badge badge-info">Dosya: ${escapeHtml(fileCount)}</span>
      <span class="badge ${canCompare ? "badge-ok" : "badge-warn"}">Spektrum: ${specCandidates.length}</span>
      <span class="badge badge-ok">Bant: ${escapeHtml(data.band_count)}</span>
      <span class="badge badge-info">Aralık: ${escapeHtml(minTxt)}–${escapeHtml(maxTxt)} ${escapeHtml(data.suggested_wv_unit)}</span>
      <span class="badge badge-info">Adım: ${escapeHtml(stepTxt)}</span>
      <span class="badge">Ölçek: ${data.suggested_reflectance_scale === "yuzde" ? "Yüzde (0–100)" : "Oran (0–1)"}</span>
    `;

    // Tek spektrum uyarısı
    const hintEl = $("single-spectrum-hint");
    hintEl.classList.toggle("hidden", canCompare);
    if (!canCompare) {
      const baseHint =
        data.single_spectrum_hint ||
        "Bu dosyada karşılaştırma için yeterli spektrum bulunamadı (en az 2 spektrum gerekir).";
      hintEl.innerHTML = `${escapeHtml(baseHint)} İkinci bir dosya eklemek için <strong>"+ Başka Dosya Ekle"</strong> butonunu kullanın veya sürükleyip bırakın.`;
    }

    // Önizleme tablosu (15 satır, en fazla 12 sütun)
    const tbl = $("preview-table");
    const allCols = data.columns || [];
    const previewCols = allCols.slice(0, 12);
    const truncNote = $("preview-truncation-note");
    if (truncNote) {
      if (allCols.length > previewCols.length) {
        truncNote.textContent = `İlk ${previewCols.length} sütun gösteriliyor (toplam ${allCols.length} sütun).`;
        truncNote.classList.remove("hidden");
      } else {
        truncNote.textContent = "";
        truncNote.classList.add("hidden");
      }
    }
    const rows = data.preview_rows || [];
    const thead = "<tr>" + previewCols.map((c) => `<th>${escapeHtml(c)}</th>`).join("") + "</tr>";
    let tbody = "";
    if (!rows.length) {
      tbody = `<tr><td colspan="${Math.max(1, previewCols.length)}" class="muted-cell">Satır bulunamadı.</td></tr>`;
    } else {
      tbody = rows
        .map(
          (r) =>
            "<tr>" +
            previewCols
              .map((c) => {
                const v = r[c];
                const txt =
                  typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : (v ?? "");
                return `<td>${escapeHtml(txt)}</td>`;
              })
              .join("") +
            "</tr>"
        )
        .join("");
    }
    tbl.querySelector("thead").innerHTML = thead;
    tbl.querySelector("tbody").innerHTML = tbody;

    // Adım 2 & Adım 3 alanlarını doldur
    const wvSel = $("wv-col-select");
    wvSel.innerHTML = allCols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
    if (data.suggested_wv_column) wvSel.value = data.suggested_wv_column;

    $("wv-unit-select").value = data.suggested_wv_unit || "nm";
    $("reflectance-scale-select").value = data.suggested_reflectance_scale || "oran";
    const sugRanges = data.suggested_excluded_ranges_nm || [];
    $("excluded-ranges-input").value = sugRanges.map((r) => `${r[0]}-${r[1]}`).join(", ");

    renderSpectrumCheckboxes(allCols, data.suggested_wv_column, specCandidates);
  }

  function renderSpectrumCheckboxes(allCols, wvCol, suggestedSpecs) {
    const box = $("spectrum-cols-list");
    const suggestedSet = new Set(suggestedSpecs);
    const frag = document.createDocumentFragment();
    box.innerHTML = "";
    allCols.forEach((col) => {
      if (col === wvCol) return;
      const lbl = document.createElement("label");
      lbl.className = "check-label";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = col;
      cb.checked = suggestedSet.has(col);
      cb.addEventListener("change", () => {
        rebuildRecordsEditor();
        updateWizardControls();
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(col));
      frag.appendChild(lbl);
    });
    box.appendChild(frag);
    rebuildRecordsEditor();
    updateWizardControls();
  }

  function getSelectedSpectrumColumns() {
    const box = $("spectrum-cols-list");
    if (!box) return [];
    return Array.from(box.querySelectorAll('input[type="checkbox"]:checked')).map((cb) => cb.value);
  }

  function rebuildRecordsEditor() {
    const selectedCols = getSelectedSpectrumColumns();
    const prevByCol = {};
    state.recordsDraft.forEach((r) => {
      prevByCol[r.kaynak_sutun] = r;
    });
    const defaultSessionId = $("session-id").value.trim() || "oturum_1";

    state.recordsDraft = selectedCols.map((col) => {
      if (prevByCol[col]) return prevByCol[col];
      return {
        spektrum_id: col,
        kaynak_sutun: col,
        etiket: col,
        oturum_id: defaultSessionId,
        tur_cesit: "",
        lokasyon_bahce_parsel: "",
        agac_id: "",
        tekrar_no: "",
        fenolojik_donem: "",
        olcum_hedefi: "agac_taci",
      };
    });
    state.recordsTableLimit = 100;
    renderRecordsMetadataTable();
    updateLiveSamplingSummary();
  }

  function renderRecordsMetadataTable() {
    const tbody = $("records-metadata-table").querySelector("tbody");
    const footerEl = $("records-metadata-footer");
    const detailsEl = $("optional-metadata-details");

    if (!state.recordsDraft.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="muted-cell">En az 2 spektrum sütunu seçin.</td></tr>';
      if (footerEl) {
        footerEl.classList.add("hidden");
        footerEl.innerHTML = "";
      }
      return;
    }

    if (detailsEl && !detailsEl.open) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted-cell">Ayrıntılar açıldığında ${state.recordsDraft.length} kayıt yüklenir.</td></tr>`;
      if (footerEl) {
        footerEl.classList.add("hidden");
        footerEl.innerHTML = "";
      }
      return;
    }

    const total = state.recordsDraft.length;
    const shown = state.recordsDraft.slice(0, state.recordsTableLimit);
    tbody.innerHTML = shown
      .map(
        (rec, idx) => `
      <tr>
        <td><strong>${escapeHtml(rec.kaynak_sutun)}</strong></td>
        <td><input type="text" data-idx="${idx}" data-field="tur_cesit" value="${escapeHtml(rec.tur_cesit)}" placeholder="Örn: Gemlik" /></td>
        <td><input type="text" data-idx="${idx}" data-field="lokasyon_bahce_parsel" value="${escapeHtml(rec.lokasyon_bahce_parsel)}" placeholder="Bahçe A" /></td>
        <td><input type="text" data-idx="${idx}" data-field="agac_id" value="${escapeHtml(rec.agac_id)}" placeholder="Ağaç 1" /></td>
        <td><input type="text" data-idx="${idx}" data-field="tekrar_no" value="${escapeHtml(rec.tekrar_no)}" placeholder="T1" /></td>
        <td><input type="text" data-idx="${idx}" data-field="fenolojik_donem" value="${escapeHtml(rec.fenolojik_donem)}" placeholder="d1 / d2" /></td>
        <td>
          <select data-idx="${idx}" data-field="olcum_hedefi">
            <option value="agac_taci" ${rec.olcum_hedefi === "agac_taci" ? "selected" : ""}>Ağaç Tacı</option>
            <option value="kontrol_paneli" ${rec.olcum_hedefi === "kontrol_paneli" ? "selected" : ""}>Kontrol Paneli</option>
          </select>
        </td>
        <td><input type="text" data-idx="${idx}" data-field="oturum_id" value="${escapeHtml(rec.oturum_id)}" /></td>
      </tr>
    `
      )
      .join("");

    if (footerEl) {
      if (total > shown.length) {
        footerEl.classList.remove("hidden");
        footerEl.innerHTML = `
          <span>Toplam ${total} kayıttan ilk ${shown.length} gösteriliyor.</span>
          <button type="button" id="btn-records-show-more" class="btn btn-xs btn-secondary">Daha Fazla Göster (+100)</button>
        `;
      } else {
        footerEl.classList.add("hidden");
        footerEl.innerHTML = "";
      }
    }
  }

  function updateLiveSamplingSummary(serverSummary = null, serverWarnings = null) {
    const counterEl = $("sampling-counters");
    const warnEl = $("session-warnings");
    if (serverSummary) {
      counterEl.textContent = serverSummary.sampling_summary || "";
      const warns = serverWarnings || serverSummary.warnings || [];
      warnEl.innerHTML = warns.map((w) => `<div class="alert-box">${escapeHtml(w)}</div>`).join("");
      return;
    }

    const recs = state.recordsDraft;
    const locs = new Set(recs.map((r) => r.lokasyon_bahce_parsel.trim()).filter(Boolean));
    const trees = new Set(recs.map((r) => r.agac_id.trim()).filter(Boolean));
    const repeats = new Set(
      recs
        .filter((r) => r.tekrar_no.trim())
        .map((r) => `${r.lokasyon_bahce_parsel.trim()}|${r.tur_cesit.trim()}|${r.agac_id.trim()}|${r.tekrar_no.trim()}`)
    );
    const total = recs.length;
    counterEl.textContent = `${locs.size} bahçe/lokasyon, ${trees.size} ağaç, ${repeats.size} tekrar (${total} toplam spektrum)`;

    const warns = [];
    const sessId = $("session-id").value.trim();
    const whiteRefs = $("session-white-ref-times").value.trim();
    if (!sessId || !whiteRefs) {
      warns.push("Sıçrama incelenebilir, oturumlar arası karşılaştırma sınırlı (oturum veya beyaz referans bilgisi eksik).");
    }
    if (total > 1 && trees.size === 1) {
      const onlyTree = Array.from(trees)[0];
      warns.push(`Tek ağaçtan çoklu tekrar uyarısı: Tüm ölçümler '${onlyTree}' ağacına ait; ağaçlar arası biyolojik çeşitlilik yerine ağaç içi tekrarı temsil eder.`);
    } else if (total > 1 && trees.size === 0) {
      warns.push("Ağaç kimliği eksik: Farklı ağaçlar ile aynı ağacın çoklu tekrarları ayırt edilemiyor.");
    }
    warnEl.innerHTML = warns.map((w) => `<div class="alert-box">${escapeHtml(w)}</div>`).join("");
  }

  // =========================================================================
  // ANALİZ ÇALIŞTIRMA (ZEYTİN & YENİ ANALİZ)
  // =========================================================================
  async function runOliveAnalysis(overrideOptions = {}, targetSubtab = "curves") {
    const btnOlive = $("btn-run-olive");
    if (btnOlive) btnOlive.disabled = true;
    showStatus("Zeytin referans analizi (4 senaryo) çalıştırılıyor...", "info");
    try {
      const body = {
        splice_modu: overrideOptions.splice_modu || "multiplicative",
        splice_esigi: overrideOptions.splice_esigi ?? 0.002,
        selected_metrics: overrideOptions.selected_metrics || ["SAM", "MdAD", "SID", "SCM"],
        bolge_modu: overrideOptions.bolge_modu || "iki_bolgeli",
        apply_savgol: Boolean(overrideOptions.apply_savgol ?? false),
        sheet_name: overrideOptions.sheet_name || "S1_Cesitler_Arasi",
      };
      const data = await apiJson("/api/olive/run", {
        method: "POST",
        body: JSON.stringify(body),
      });

      state.mode = "olive";
      state.inspectSource = null;
      state.analysisId = data.analysis_id;
      state.activeSheet = data.active_sheet;
      state.scenarioSheets = data.scenario_sheets || [];
      state.sheets = data.sheets || {};
      state.profile = data.profile;
      state.selectedMetrics = new Set(data.selected_metrics || ["SAM", "MdAD", "SID", "SCM"]);
      state.maxCompletedStep = 3;

      syncMetricCheckboxesFromState();
      setSpliceModeUI(body.splice_modu);
      setSpliceThresholdUI(body.splice_esigi);
      if ($("region-mode-select")) $("region-mode-select").value = body.bolge_modu;
      if ($("chk-savgol")) $("chk-savgol").checked = body.apply_savgol;
      if ($("excluded-ranges-input")) {
        $("excluded-ranges-input").value = "1350-1460, 1790-1960, 2365-2500";
      }

      $("olive-scenario-bar").classList.remove("hidden");
      updateScenarioTabsUI();
      goToStep(4);
      activateStep4Subtab(targetSubtab);
      await activateSheet(state.activeSheet, false);
      showStatus("Zeytin analizi tamamlandı (4 izole senaryo hazır).", "success");
    } catch (err) {
      showStatus("Zeytin analizi hatası: " + err.message, "error");
    } finally {
      if (btnOlive) btnOlive.disabled = false;
      updateWizardControls();
    }
  }

  function buildNewAnalysisRequestBody(overrideSpliceMode = null, overrideMetrics = null) {
    const sourcePayload = buildSourcePayloadFromState() || state.inspectSource;
    if (!sourcePayload) {
      throw new Error("Önce 1. Adım'da bir spektral veri dosyası yükleyin veya 'Örnek CSV ile Dene' butonuna tıklayın.");
    }
    const specCols = getSelectedSpectrumColumns();
    if (specCols.length < 2) {
      throw new Error("Karşılaştırma için en az 2 spektrum sütunu seçilmelidir.");
    }
    const profPayload = buildProfilePayloadFromForm("Yeni Analiz");
    const spliceMode = overrideSpliceMode !== null ? overrideSpliceMode : getSelectedSpliceMode();
    const metricsList = overrideMetrics !== null ? overrideMetrics : getCheckedMetricsList();

    const sessionObj = {
      oturum_id: $("session-id").value.trim() || "oturum_1",
      tarih: $("session-date").value.trim(),
      acilis_saati: $("session-open-time").value.trim(),
      beyaz_referans_saatleri: parseCsvList($("session-white-ref-times").value),
      kontrol_paneli_var_mi: $("session-has-panel").checked,
      isik_kosullari_notu: $("session-panel-notes").value.trim(),
      kontrol_panelleri: [],
    };
    const panelNote = $("session-panel-notes").value.trim();
    if ($("session-has-panel").checked && panelNote && specCols.includes(panelNote)) {
      sessionObj.kontrol_panelleri.push({ sutun: panelNote });
    }

    return {
      ...sourcePayload,
      sheet_name: $("sheet-select").disabled ? null : ($("sheet-select").value || null),
      wv_column: $("wv-col-select").value,
      spectrum_columns: specCols,
      wv_unit: $("wv-unit-select").value,
      reflectance_scale: $("reflectance-scale-select").value,
      excluded_ranges_nm: profPayload.dislanan_araliklar_nm,
      cihaz_profili: profPayload.cihaz_profili,
      oturumlar: [sessionObj],
      kayitlar: state.recordsDraft,
      splice_modu: spliceMode,
      splice_esigi: profPayload.splice_esigi,
      junction_nm: 1000.0,
      apply_savgol: profPayload.apply_savgol,
      selected_metrics: metricsList,
      bolge_modu: profPayload.bolge_modu,
      karsilastirma_modu: profPayload.karsilastirma_modu,
      grup_anahtarlari: profPayload.grup_anahtarlari,
      kosul_alani: profPayload.kosul_alani,
      kosul_degerleri: profPayload.kosul_degerleri,
      zeytin_sutun_ayristir: profPayload.zeytin_sutun_ayristir,
    };
  }

  async function runNewAnalysis(overrideSpliceMode = null, overrideMetrics = null, targetSubtab = "curves") {
    const runBtn = $("btn-run-new-analysis");
    if (runBtn) runBtn.disabled = true;
    showStatus("Esnek spektral analiz çalıştırılıyor...", "info");
    try {
      const reqBody = buildNewAnalysisRequestBody(overrideSpliceMode, overrideMetrics);
      const data = await apiJson("/api/analyze", {
        method: "POST",
        body: JSON.stringify(reqBody),
      });

      state.mode = "general";
      state.analysisId = data.analysis_id;
      state.activeSheet = data.active_sheet || "Genel";
      state.scenarioSheets = [];
      state.sheets = { [state.activeSheet]: data };
      state.profile = data.profile;
      state.selectedMetrics = new Set(data.selected_metrics || ["SAM"]);
      state.maxCompletedStep = 3;

      syncMetricCheckboxesFromState();
      setSpliceModeUI(reqBody.splice_modu);
      setSpliceThresholdUI(reqBody.splice_esigi);

      updateLiveSamplingSummary(data.sampling_summary, data.warnings);
      $("olive-scenario-bar").classList.add("hidden");
      goToStep(4);
      activateStep4Subtab(targetSubtab);
      await activateSheet(state.activeSheet, false);
      showStatus("Yeni analiz tamamlandı.", "success");
    } catch (err) {
      showStatus("Analiz hatası: " + err.message, "error");
    } finally {
      if (runBtn) runBtn.disabled = false;
      updateWizardControls();
    }
  }

  function updateScenarioTabsUI() {
    document.querySelectorAll("#olive-scenario-tabs .pill-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sheet === state.activeSheet);
    });
  }

  async function activateSheet(sheetName, refreshSpliceFromServer = true) {
    state.activeSheet = sheetName;
    updateScenarioTabsUI();
    const sheet = activeSheetData();
    if (!sheet) return;

    const cols = sheet.columns || [];
    state.colA = sheet.default_a && cols.includes(sheet.default_a) ? sheet.default_a : (cols[0] || "");
    state.colB = sheet.default_b && cols.includes(sheet.default_b) ? sheet.default_b : (cols[1] || cols[0] || "");
    state.visibleCols = cols.length > 25 ? new Set([state.colA, state.colB].filter(Boolean)) : new Set(cols);
    state.pairsTableLimit = 200;

    const finWv = (sheet.wavelengths || []).filter((x) => x !== null && Number.isFinite(Number(x))).map(Number);
    const wvBounds = arrayMinMax(finWv);
    state.wvMin = wvBounds.count ? wvBounds.min : 350;
    state.wvMax = wvBounds.count ? wvBounds.max : 2500;
    state.xMin = state.wvMin;
    state.xMax = state.wvMax;
    $("subrange-min-nm").value = Math.round(state.wvMin);
    $("subrange-max-nm").value = Math.round(state.wvMax);
    $("subrange-results").innerHTML = "";

    populateCurveControls(sheet);
    populateSpliceSampleSelect(sheet);
    populateHeatmapMetricSelect(sheet);
    $("methodological-note-box").textContent =
      "Metodolojik Not: SAM, SID ve SCM şekil benzerliğini ölçer; parlaklık farkı için MdAD (Medyan |ΔR|) ile birlikte yorumlanmalıdır.";

    if (refreshSpliceFromServer || !sheet.splice_preview || !sheet.diagnostics) {
      await fetchSplicePreview();
    } else {
      renderDiagnostics(sheet.diagnostics);
      renderSplicePreview(sheet.splice_preview);
    }

    refreshVisualizationAndMetrics();
    await runSatellitePreview();
    requestAnimationFrame(() => redrawVisibleSubtabCanvases());
  }

  // =========================================================================
  // SPLİCE TANI & 3'LÜ ÖNİZLEME
  // =========================================================================
  function populateSpliceSampleSelect(sheet) {
    const sel = $("splice-sample-select");
    const cols = sheet.columns || [];
    sel.innerHTML = cols
      .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(curveLabel(sheet, c))}</option>`)
      .join("");
    const def = sheet.default_sample && cols.includes(sheet.default_sample) ? sheet.default_sample : state.colA;
    if (def) sel.value = def;
  }

  async function fetchSplicePreview() {
    const sheet = activeSheetData();
    if (!sheet || !state.analysisId) return;
    try {
      const deadband = parseFloat($("splice-threshold-input").value);
      const data = await apiJson("/api/splice-preview", {
        method: "POST",
        body: JSON.stringify({
          analysis_id: state.analysisId,
          sheet_name: state.activeSheet,
          sample_col: $("splice-sample-select").value || state.colA,
          pair_cols: [state.colA, state.colB],
          junction_nm: 1000.0,
          deadband: Number.isFinite(deadband) ? deadband : 0.002,
        }),
      });
      sheet.splice_preview = data;
      if (data.diagnostics) sheet.diagnostics = data.diagnostics;
      renderDiagnostics(sheet.diagnostics);
      renderSplicePreview(data);
    } catch (err) {
      showStatus("Splice önizleme hatası: " + err.message, "error");
    }
  }

  function renderDiagnostics(diag) {
    const box = $("splice-diagnostics-findings");
    if (!diag) {
      box.innerHTML = "";
      return;
    }

    const cards = [];
    (diag.gecis_ozetleri || []).forEach((g) => {
      let detail = "";
      if (g.degerlendirilemedi_sayisi === g.toplam_spektrum) {
        detail = `Durum: Degerlendirilemedi (${g.degerlendirilemedi_sayisi}/${g.toplam_spektrum} spektrum — eksik veya su buharı boşluğu)`;
      } else {
        detail = `+Yön: ${g.pozitif_sayisi}, −Yön: ${g.negatif_sayisi}, Eşik Altı: ${g.esik_altinda_sayisi}, Medyan |Δ|: ${(g.medyan_abs_sicrama || 0).toFixed(4)}`;
      }
      cards.push(`<div class="diag-card"><strong>${g.gecis_nm} nm Dedektör Geçişi</strong>${escapeHtml(detail)}</div>`);
    });

    const cvTxt =
      diag.tekrar_grubu_sayisi > 0
        ? `~${Math.round(diag.cv_800_bant_nm || 800)} nm %CV: %${(diag.tekrar_cv_800_once_yuzde || 0).toFixed(2)} → %${(diag.tekrar_cv_800_sonra_yuzde || 0).toFixed(2)} (Fark: ${(diag.tekrar_cv_800_fark_yuzde || 0) >= 0 ? "+" : ""}${(diag.tekrar_cv_800_fark_yuzde || 0).toFixed(2)} puan)`
        : "Tekrar grubu tanımlı değil.";
    cards.push(
      `<div class="diag-card"><strong>Tekrar Tutarlılığı &amp; Yön</strong>${escapeHtml(cvTxt)}${
        diag.yon_degisimi_var ? '<br/><span class="badge badge-warn" style="margin-top:4px;">Tekrarlarda yön değişimi var</span>' : ""
      }</div>`
    );

    const outlierNote =
      diag.inceleme_adayi_sayisi > 0
        ? `<span class="badge badge-warn">inceleme_adayi: ${diag.inceleme_adayi_sayisi} spektrum</span>`
        : "Geçiş dışı aykırı aday yok.";
    cards.push(`<div class="diag-card"><strong>Geçiş Dışı İnceleme Adayları</strong>${outlierNote}</div>`);
    cards.push(
      `<div class="diag-card"><strong>Kontrol Paneli / Öneri</strong>${escapeHtml(diag.onerilen_durum_mesaji || "")}</div>`
    );

    const tanilar = (diag.tanilar || []).filter((t) => t !== diag.onerilen_durum_mesaji);
    if (tanilar.length) {
      cards.push(
        `<div class="diag-card" style="grid-column: 1 / -1;"><strong>Tanısal Bulgular</strong>${tanilar
          .map((t) => `<div>• ${escapeHtml(t)}</div>`)
          .join("")}</div>`
      );
    }

    box.innerHTML = cards.join("");
  }

  function renderSplicePreview(preview) {
    if (!preview) return;
    const curves = preview.curves || {};
    const full = curves.full || {};
    const zoom = curves.zoom || {};

    drawThreeWayCanvas($("canvas-splice-full"), full, preview.junction_nm || 1000, false);
    drawThreeWayCanvas($("canvas-splice-zoom"), zoom, preview.junction_nm || 1000, true);

    const summaryRows = preview.method_summary_df || [];
    const negRow = summaryRows.find((r) => Number(r.toplam_negatif_bant_sayisi) > 0);
    const negBox = $("splice-negative-alert");
    if (negRow || preview.eslesme_mesaji) {
      const msgs = [];
      if (negRow) {
        msgs.push(
          `Negatif yansıtım uyarısı (${negRow.mod_etiketi}): ${negRow.negatif_bant_olan_ornek_sayisi} örnekte toplam ${negRow.toplam_negatif_bant_sayisi} negatif bant (${negRow.negatif_aralik_nm || "VNIR"}).`
        );
      }
      if (preview.eslesme_mesaji) msgs.push(preview.eslesme_mesaji);
      negBox.textContent = msgs.join("  |  ");
      negBox.className = preview.splice_duyarli || negRow ? "alert-box danger" : "alert-box info";
    } else {
      negBox.classList.add("hidden");
    }

    const pairRows = preview.pair_metrics_df || [];
    const pairByMode = {};
    pairRows.forEach((r) => {
      pairByMode[r.mod] = r;
    });

    const insufficientWarnings = [];
    const tbody = $("splice-comparison-table").querySelector("tbody");
    tbody.innerHTML = summaryRows
      .map((s) => {
        const p = pairByMode[s.mod] || {};
        const hasEnough = p.yeterli_bant !== false;
        if (!hasEnough && p.uyari) insufficientWarnings.push(`${s.mod_etiketi}: ${p.uyari}`);
        const fmt = (v, d = 4) => {
          if (v == null || !Number.isFinite(Number(v))) return hasEnough ? "—" : "Hesaplanamadı";
          return Number(v).toFixed(d);
        };
        const fmt800 = (v) =>
          v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(5);
        return `
          <tr>
            <td><strong>${escapeHtml(s.mod_etiketi)}</strong></td>
            <td>${s.splice_uygulanan_sayisi} / ${s.toplam_ornek}</td>
            <td>${s.medyan_duzeltme_degeri != null && Number.isFinite(Number(s.medyan_duzeltme_degeri)) ? Number(s.medyan_duzeltme_degeri).toFixed(5) : "—"}</td>
            <td>${fmt(p.sam_deg, 4)}</td>
            <td>${fmt(p.mdad, 5)}</td>
            <td>${fmt(p.sid, 5)}</td>
            <td>${fmt(p.scm, 4)}</td>
            <td>${fmt800(p.abs_delta_r_800)}</td>
            <td>${s.toplam_negatif_bant_sayisi > 0 ? `<span class="badge badge-danger">${s.toplam_negatif_bant_sayisi} (${escapeHtml(s.negatif_aralik_nm)})</span>` : "0"}</td>
          </tr>
        `;
      })
      .join("");

    if (insufficientWarnings.length) {
      const prevText = negBox.classList.contains("hidden") ? "" : negBox.textContent + "  |  ";
      negBox.textContent = prevText + insufficientWarnings[0];
      negBox.className = "alert-box";
    }
  }

  function setupHiDpiCanvas(canvas, defaultH = 260) {
    if (!canvas) return null;
    const dpr = window.devicePixelRatio || 1;
    const measuredW = canvas.clientWidth || canvas.getBoundingClientRect().width || 0;
    const w = Math.max(300, Math.round(measuredW || 640));
    const h = Number(canvas.getAttribute("height")) || defaultH;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function niceTicks(minV, maxV, count) {
    const span = maxV - minV;
    if (!Number.isFinite(span) || span <= 0) return [minV];
    const rough = span / Math.max(1, count);
    const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
    const frac = rough / pow10;
    const step = (frac <= 1.5 ? 1 : frac <= 3 ? 2 : frac <= 7 ? 5 : 10) * pow10;
    const start = Math.ceil(minV / step) * step;
    const ticks = [];
    for (let t = start; t <= maxV + 1e-9; t += step) ticks.push(Number(t.toFixed(6)));
    return ticks;
  }

  function drawThreeWayCanvas(canvas, curveObj, junctionNm, drawMarkers) {
    const setup = setupHiDpiCanvas(canvas, 240);
    if (!setup) return;
    const { ctx, w, h } = setup;
    ctx.clearRect(0, 0, w, h);
    const wv = (curveObj.wv || []).map(Number);
    if (!wv.length) return;

    const specs = [
      { key: "none", label: "Düzeltmesiz", color: "#475569", dash: [5, 4], width: 1.8 },
      { key: "additive", label: "Toplamsal", color: "#d97706", dash: [], width: 2.0 },
      { key: "multiplicative", label: "Çarpımsal", color: "#0284c7", dash: [], width: 2.1 },
    ];

    const finX = wv.filter(Number.isFinite);
    const xBounds = arrayMinMax(finX);
    const xMin = xBounds.min;
    const xMax = xBounds.max;
    let yMin = Infinity;
    let yMax = -Infinity;
    specs.forEach((sp) => {
      (curveObj[sp.key] || []).forEach((v) => {
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          const fv = Number(v);
          if (fv < yMin) yMin = fv;
          if (fv > yMax) yMax = fv;
        }
      });
    });
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = 0;
      yMax = 1;
    }
    const ySpan = Math.max(1e-4, yMax - yMin);
    yMin -= ySpan * 0.08;
    yMax += ySpan * 0.08;

    const pad = { left: 54, right: 16, top: 22, bottom: 28 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const xToPx = (x) => pad.left + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
    const yToPx = (y) => pad.top + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#334155";
    niceTicks(xMin, xMax, 6).forEach((tx) => {
      const px = xToPx(tx);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + ph);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(Math.round(tx)), px, pad.top + ph + 15);
    });
    niceTicks(yMin, yMax, 4).forEach((ty) => {
      const py = yToPx(ty);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(ty.toFixed(3), pad.left - 5, py + 4);
    });

    if (junctionNm >= xMin && junctionNm <= xMax) {
      const jx = xToPx(junctionNm);
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(jx, pad.top);
      ctx.lineTo(jx, pad.top + ph);
      ctx.stroke();
      ctx.restore();
    }

    specs.forEach((sp) => {
      const arr = curveObj[sp.key] || [];
      ctx.save();
      ctx.setLineDash(sp.dash);
      ctx.strokeStyle = sp.color;
      ctx.lineWidth = sp.width;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < wv.length; i++) {
        const y = arr[i];
        if (!Number.isFinite(wv[i]) || y === null || y === undefined || !Number.isFinite(Number(y))) {
          started = false;
          continue;
        }
        const px = xToPx(wv[i]);
        const py = yToPx(Number(y));
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.restore();

      if (drawMarkers) {
        ctx.fillStyle = sp.color;
        for (let i = 0; i < wv.length; i++) {
          const y = arr[i];
          if (!Number.isFinite(wv[i]) || y === null || y === undefined || !Number.isFinite(Number(y))) continue;
          ctx.beginPath();
          ctx.arc(xToPx(wv[i]), yToPx(Number(y)), 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    });

    let lx = pad.left + 8;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    specs.forEach((sp) => {
      ctx.fillStyle = sp.color;
      ctx.fillRect(lx, 7, 12, 3);
      ctx.fillStyle = "#0f172a";
      ctx.fillText(sp.label, lx + 16, 12);
      lx += 92;
    });

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top + ph);
    ctx.stroke();
  }

  // =========================================================================
  // ÇOKLU SPEKTRUM & SENKRONİZE (A - B) FARK GRAFİĞİ
  // =========================================================================
  function populateCurveControls(sheet) {
    const cols = sheet.columns || [];
    const selA = $("select-col-a");
    const selB = $("select-col-b");
    const opts = cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(curveLabel(sheet, c))}</option>`).join("");
    selA.innerHTML = opts;
    selB.innerHTML = opts;
    selA.value = state.colA;
    selB.value = state.colB;
    renderCurveChips();
  }

  function renderCurveChips() {
    const sheet = activeSheetData();
    const box = $("curve-chips");
    if (!sheet) {
      box.innerHTML = "";
      return;
    }
    const filter = ($("curve-filter-input").value || "").trim().toLowerCase();
    const allCols = sheet.columns || [];
    const matching = allCols.filter((col) => {
      if (!filter) return true;
      const lbl = curveLabel(sheet, col);
      return lbl.toLowerCase().includes(filter) || col.toLowerCase().includes(filter);
    });

    const prioritized = [];
    if (matching.includes(state.colA)) prioritized.push(state.colA);
    if (state.colB !== state.colA && matching.includes(state.colB)) prioritized.push(state.colB);
    matching.forEach((c) => {
      if (c !== state.colA && c !== state.colB) prioritized.push(c);
    });

    const MAX_CHIPS = 60;
    const shown = prioritized.slice(0, MAX_CHIPS);
    const remaining = prioritized.length - shown.length;

    const frag = document.createDocumentFragment();
    box.innerHTML = "";
    shown.forEach((col) => {
      const lbl = curveLabel(sheet, col);
      const btn = document.createElement("button");
      btn.type = "button";
      const isVis = state.visibleCols.has(col);
      let cls = "curve-chip" + (isVis ? " active" : "");
      if (col === state.colA) cls += " chip-a";
      else if (col === state.colB) cls += " chip-b";
      btn.className = cls;
      btn.textContent = (col === state.colA ? "A: " : col === state.colB ? "B: " : "") + lbl;
      btn.addEventListener("click", () => {
        if (state.visibleCols.has(col)) state.visibleCols.delete(col);
        else state.visibleCols.add(col);
        renderCurveChips();
        renderSpectraAndDiff();
      });
      frag.appendChild(btn);
    });
    if (remaining > 0) {
      const infoSpan = document.createElement("span");
      infoSpan.className = "badge";
      infoSpan.textContent = `+${remaining} eğri daha (filtreleyin)`;
      frag.appendChild(infoSpan);
    }
    box.appendChild(frag);
  }

  function renderSpectraAndDiff() {
    const sheet = activeSheetData();
    if (!sheet) return;
    const wv = (sheet.wavelengths || []).map(Number);
    const sMap = state.showRaw ? (sheet.raw_series || sheet.proc_series || {}) : (sheet.proc_series || sheet.raw_series || {});
    const excluded = sheet.excluded_ranges_nm || [];

    const lines = [];
    let pIdx = 0;
    (sheet.columns || []).forEach((col) => {
      if (!state.visibleCols.has(col) || col === state.colA || col === state.colB) return;
      lines.push({
        data: sMap[col] || [],
        color: CURVE_PALETTE[pIdx++ % CURVE_PALETTE.length],
        width: 1.15,
        alpha: 0.65,
      });
    });
    if (state.visibleCols.has(state.colA) && sMap[state.colA]) {
      lines.push({ data: sMap[state.colA], color: "#1d4ed8", width: 2.4, alpha: 1 });
    }
    if (state.visibleCols.has(state.colB) && sMap[state.colB]) {
      lines.push({ data: sMap[state.colB], color: "#dc2626", width: 2.4, alpha: 1 });
    }

    const arrA = sMap[state.colA] || [];
    const arrB = sMap[state.colB] || [];
    const diffArr = wv.map((_, i) => {
      const a = arrA[i];
      const b = arrB[i];
      if (a === null || b === null || a === undefined || b === undefined) return null;
      const fa = Number(a);
      const fb = Number(b);
      return Number.isFinite(fa) && Number.isFinite(fb) ? fa - fb : null;
    });

    const modeTag = state.showRaw ? "Ham" : "İşlenmiş";
    drawSynchronizedPlot(
      $("canvas-spectra"),
      wv,
      lines,
      excluded,
      `Spektral Eğriler (${modeTag}) — A: ${curveLabel(sheet, state.colA)} | B: ${curveLabel(sheet, state.colB)}`,
      "Yansıtım",
      false
    );
    drawSynchronizedPlot(
      $("canvas-diff"),
      wv,
      [{ data: diffArr, color: "#0f172a", width: 1.7, alpha: 1 }],
      excluded,
      `Senkronize Fark Eğrisi (A − B)`,
      "ΔR (A − B)",
      true
    );
  }

  const PLOT_PAD = { left: 60, right: 18, top: 24, bottom: 30 };

  function drawSynchronizedPlot(canvas, wv, linesSpec, excluded, title, yLabel, includeZero) {
    const setup = setupHiDpiCanvas(canvas, includeZero ? 210 : 320);
    if (!setup) return;
    const { ctx, w, h } = setup;
    const pw = w - PLOT_PAD.left - PLOT_PAD.right;
    const ph = h - PLOT_PAD.top - PLOT_PAD.bottom;
    ctx.clearRect(0, 0, w, h);

    const xToPx = (x) => PLOT_PAD.left + ((x - state.xMin) / Math.max(1e-9, state.xMax - state.xMin)) * pw;

    let yMin = includeZero ? 0 : Infinity;
    let yMax = includeZero ? 0 : -Infinity;
    linesSpec.forEach((ln) => {
      for (let i = 0; i < wv.length; i++) {
        const x = wv[i];
        const y = ln.data[i];
        if (!Number.isFinite(x) || x < state.xMin || x > state.xMax) continue;
        if (y !== null && y !== undefined && Number.isFinite(Number(y))) {
          const fy = Number(y);
          if (fy < yMin) yMin = fy;
          if (fy > yMax) yMax = fy;
        }
      }
    });
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = 0;
      yMax = 1;
    }
    const ySpan = Math.max(1e-4, yMax - yMin);
    yMin -= ySpan * 0.08;
    yMax += ySpan * 0.08;
    const yToPx = (y) => PLOT_PAD.top + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

    ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
    excluded.forEach((rng) => {
      const a = Math.max(state.xMin, Math.min(rng[0], rng[1]));
      const b = Math.min(state.xMax, Math.max(rng[0], rng[1]));
      if (b > a) ctx.fillRect(xToPx(a), PLOT_PAD.top, xToPx(b) - xToPx(a), ph);
    });

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#334155";
    niceTicks(state.xMin, state.xMax, 8).forEach((tx) => {
      const px = xToPx(tx);
      ctx.beginPath();
      ctx.moveTo(px, PLOT_PAD.top);
      ctx.lineTo(px, PLOT_PAD.top + ph);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(Math.round(tx)), px, PLOT_PAD.top + ph + 16);
    });
    niceTicks(yMin, yMax, 5).forEach((ty) => {
      const py = yToPx(ty);
      ctx.beginPath();
      ctx.moveTo(PLOT_PAD.left, py);
      ctx.lineTo(PLOT_PAD.left + pw, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(ty.toFixed(3), PLOT_PAD.left - 6, py + 4);
    });

    if (includeZero && yMin <= 0 && yMax >= 0) {
      const py0 = yToPx(0);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#64748b";
      ctx.beginPath();
      ctx.moveTo(PLOT_PAD.left, py0);
      ctx.lineTo(PLOT_PAD.left + pw, py0);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(PLOT_PAD.left, PLOT_PAD.top, pw, ph);
    ctx.clip();
    linesSpec.forEach((ln) => {
      ctx.strokeStyle = ln.color;
      ctx.lineWidth = ln.width;
      ctx.globalAlpha = ln.alpha ?? 1;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < wv.length; i++) {
        const x = wv[i];
        const y = ln.data[i];
        if (!Number.isFinite(x) || x < state.xMin - 5 || x > state.xMax + 5 || y === null || y === undefined || !Number.isFinite(Number(y))) {
          started = false;
          continue;
        }
        const px = xToPx(x);
        const py = yToPx(Number(y));
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    });
    ctx.restore();
    ctx.globalAlpha = 1;

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PLOT_PAD.left, PLOT_PAD.top);
    ctx.lineTo(PLOT_PAD.left, PLOT_PAD.top + ph);
    ctx.lineTo(PLOT_PAD.left + pw, PLOT_PAD.top + ph);
    ctx.stroke();

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(title, PLOT_PAD.left, 16);

    ctx.save();
    ctx.translate(14, PLOT_PAD.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.font = "11px sans-serif";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    if (state.dragStartPx !== null && state.dragCurPx !== null) {
      const rx = Math.min(state.dragStartPx, state.dragCurPx);
      const rw = Math.abs(state.dragCurPx - state.dragStartPx);
      ctx.fillStyle = "rgba(29, 78, 216, 0.14)";
      ctx.strokeStyle = "#1d4ed8";
      ctx.fillRect(rx, PLOT_PAD.top, rw, ph);
      ctx.strokeRect(rx, PLOT_PAD.top, rw, ph);
    }
  }

  function attachSynchronizedPlotEvents(canvas) {
    const pxToWv = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      const px = clientX - rect.left;
      const pw = Math.max(1, rect.width - PLOT_PAD.left - PLOT_PAD.right);
      const frac = Math.max(0, Math.min(1, (px - PLOT_PAD.left) / pw));
      return { px, wvVal: state.xMin + frac * (state.xMax - state.xMin), rect };
    };

    canvas.addEventListener("mousedown", (e) => {
      const info = pxToWv(e.clientX);
      if (e.shiftKey || e.button === 1) {
        state.isPanning = true;
        state.panLastPx = info.px;
      } else if (e.button === 0) {
        state.dragStartPx = Math.max(PLOT_PAD.left, Math.min(info.rect.width - PLOT_PAD.right, info.px));
        state.dragCurPx = state.dragStartPx;
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (!state.isPanning && state.dragStartPx === null) return;
      if (state.currentStep !== 4 || state.activeSubtab !== "curves") return;
      const info = pxToWv(e.clientX);
      if (state.isPanning && state.panLastPx !== null) {
        const pw = Math.max(1, info.rect.width - PLOT_PAD.left - PLOT_PAD.right);
        const dxWv = -((info.px - state.panLastPx) / pw) * (state.xMax - state.xMin);
        state.panLastPx = info.px;
        const span = state.xMax - state.xMin;
        state.xMin = Math.max(state.wvMin, Math.min(state.wvMax - span, state.xMin + dxWv));
        state.xMax = state.xMin + span;
        renderSpectraAndDiff();
        return;
      }
      if (state.dragStartPx !== null) {
        state.dragCurPx = Math.max(PLOT_PAD.left, Math.min(info.rect.width - PLOT_PAD.right, info.px));
        renderSpectraAndDiff();
      }
    });

    window.addEventListener("mouseup", () => {
      if (state.isPanning) {
        state.isPanning = false;
        state.panLastPx = null;
        return;
      }
      if (state.dragStartPx !== null && state.dragCurPx !== null) {
        const pw = Math.max(1, canvas.clientWidth - PLOT_PAD.left - PLOT_PAD.right);
        if (Math.abs(state.dragCurPx - state.dragStartPx) > 10) {
          const x1 = state.xMin + ((Math.min(state.dragStartPx, state.dragCurPx) - PLOT_PAD.left) / pw) * (state.xMax - state.xMin);
          const x2 = state.xMin + ((Math.max(state.dragStartPx, state.dragCurPx) - PLOT_PAD.left) / pw) * (state.xMax - state.xMin);
          if (x2 - x1 >= 2) {
            state.xMin = Math.max(state.wvMin, x1);
            state.xMax = Math.min(state.wvMax, x2);
          }
        }
        state.dragStartPx = null;
        state.dragCurPx = null;
        if (state.currentStep === 4 && state.activeSubtab === "curves") {
          renderSpectraAndDiff();
        }
      }
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const info = pxToWv(e.clientX);
        const factor = e.deltaY < 0 ? 0.8 : 1.25;
        const span = state.xMax - state.xMin;
        const newSpan = Math.max(4, Math.min(state.wvMax - state.wvMin, span * factor));
        const ratio = (info.wvVal - state.xMin) / Math.max(1e-9, span);
        state.xMin = Math.max(state.wvMin, info.wvVal - ratio * newSpan);
        state.xMax = Math.min(state.wvMax, state.xMin + newSpan);
        if (state.xMax - state.xMin < newSpan) state.xMin = Math.max(state.wvMin, state.xMax - newSpan);
        renderSpectraAndDiff();
      },
      { passive: false }
    );

    canvas.addEventListener("mousemove", (e) => {
      const sheet = activeSheetData();
      if (!sheet || !sheet.wavelengths || !sheet.wavelengths.length) return;
      const wv = sheet.wavelengths;
      const info = pxToWv(e.clientX);
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < wv.length; i++) {
        const d = Math.abs(wv[i] - info.wvVal);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      const sMap = state.showRaw ? (sheet.raw_series || {}) : (sheet.proc_series || {});
      const va = (sMap[state.colA] || [])[bestIdx];
      const vb = (sMap[state.colB] || [])[bestIdx];
      const fmtV = (v) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? "NaN" : Number(v).toFixed(4));
      const diffTxt =
        va !== null && vb !== null && Number.isFinite(Number(va)) && Number.isFinite(Number(vb))
          ? (Number(va) - Number(vb)).toFixed(4)
          : "NaN";
      const tip = $("spectra-hover-tooltip");
      tip.classList.remove("hidden");
      tip.style.left = Math.min(Math.max(10, canvas.clientWidth - 190), Math.max(10, info.px + 12)) + "px";
      tip.style.top = canvas.offsetTop + 14 + "px";
      tip.innerHTML = `<strong>${wv[bestIdx]} nm</strong><br/>A: ${fmtV(va)}<br/>B: ${fmtV(vb)}<br/>A − B: ${diffTxt}`;
    });

    canvas.addEventListener("mouseleave", () => {
      $("spectra-hover-tooltip").classList.add("hidden");
    });
  }

  // =========================================================================
  // METRİK HESAPLAMA & KARŞILAŞTIRMA SONUÇLARI YAN PANELİ
  // =========================================================================
  function computePairMetricsJS(wv, arrA, arrB, lowNm, highNm, metricsSet) {
    const va = [];
    const vb = [];
    for (let i = 0; i < wv.length; i++) {
      const x = wv[i];
      const a = arrA[i];
      const b = arrB[i];
      if (!Number.isFinite(x) || x < lowNm || x > highNm) continue;
      if (a === null || b === null || a === undefined || b === undefined) continue;
      const fa = Number(a);
      const fb = Number(b);
      if (Number.isFinite(fa) && Number.isFinite(fb)) {
        va.push(fa);
        vb.push(fb);
      }
    }
    const n = va.length;
    const out = { n, warning: "" };
    if (n < 2) {
      out.warning = "Bu bölgede SAM için yeterli bant yok (en az 2 geçerli bant gerekir)";
      return out;
    }

    if (metricsSet.has("SAM")) {
      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let i = 0; i < n; i++) {
        dot += va[i] * vb[i];
        na += va[i] * va[i];
        nb += vb[i] * vb[i];
      }
      na = Math.sqrt(na);
      nb = Math.sqrt(nb);
      if (na > 0 && nb > 0) {
        const cosT = Math.max(-1, Math.min(1, dot / (na * nb)));
        let rad;
        if (1 - cosT < 1e-12) {
          let d2 = 0;
          let s2 = 0;
          for (let i = 0; i < n; i++) {
            const ua = va[i] / na;
            const ub = vb[i] / nb;
            d2 += (ua - ub) * (ua - ub);
            s2 += (ua + ub) * (ua + ub);
          }
          rad = 2 * Math.atan2(Math.sqrt(d2), Math.sqrt(s2));
        } else {
          rad = Math.acos(cosT);
        }
        out.SAM = (rad * 180) / Math.PI;
      } else {
        out.SAM = null;
      }
    }

    if (metricsSet.has("MdAD")) {
      const diffs = va.map((v, i) => Math.abs(v - vb[i])).sort((x, y) => x - y);
      const mid = Math.floor(diffs.length / 2);
      out.MdAD = diffs.length % 2 === 1 ? diffs[mid] : 0.5 * (diffs[mid - 1] + diffs[mid]);
    }

    if (metricsSet.has("SID")) {
      const eps = 1e-10;
      let sumA = 0;
      let sumB = 0;
      const ca = va.map((v) => {
        const c = Math.max(eps, v);
        sumA += c;
        return c;
      });
      const cb = vb.map((v) => {
        const c = Math.max(eps, v);
        sumB += c;
        return c;
      });
      let sid = 0;
      for (let i = 0; i < n; i++) {
        const p = ca[i] / sumA;
        const q = cb[i] / sumB;
        sid += p * Math.log(p / q) + q * Math.log(q / p);
      }
      out.SID = Math.max(0, sid);
    }

    if (metricsSet.has("SCM")) {
      let ma = 0;
      let mb = 0;
      for (let i = 0; i < n; i++) {
        ma += va[i];
        mb += vb[i];
      }
      ma /= n;
      mb /= n;
      let num = 0;
      let da = 0;
      let db = 0;
      for (let i = 0; i < n; i++) {
        const xa = va[i] - ma;
        const xb = vb[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
      }
      out.SCM = da > 0 && db > 0 ? Math.max(-1, Math.min(1, num / Math.sqrt(da * db))) : null;
    }

    return out;
  }

  function formatMetricValue(metric, val) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "Hesaplanamadı";
    const num = Number(val);
    if (metric === "SAM") return num.toFixed(4) + "°";
    if (metric === "SCM") return num.toFixed(4);
    return num.toFixed(5);
  }

  function formatRegionDisplayName(regKey, bounds) {
    const names = {
      Tum_Gecerli_Bantlar: "Tüm Geçerli Bantlar",
      Bolge_1_VNIR: "Bölge 1: VNIR (350–1000 nm)",
      Bolge_2_SWIR: "Bölge 2: SWIR (1001–2364 nm)",
      VNIR_350_1000: "VNIR Detektörü (350–1000 nm)",
      SWIR1_1001_1789: "SWIR1 Detektörü (1001–1789 nm)",
      SWIR2_1961_2364: "SWIR2 Detektörü (1961–2364 nm)",
      SWIR_Birlesik_1001_2364: "SWIR Birleşik (1001–2364 nm)",
    };
    if (names[regKey]) return names[regKey];
    if (regKey === "Tum_Spektrum" && bounds) {
      return `Tüm Spektrum (${Math.round(bounds[0])}–${Math.round(bounds[1])} nm)`;
    }
    return bounds ? `${regKey} (${Math.round(bounds[0])}–${Math.round(bounds[1])} nm)` : regKey;
  }

  function renderComparisonSidePanel() {
    const sheet = activeSheetData();
    if (!sheet) return;
    const wv = (sheet.wavelengths || []).map(Number);
    const sMap = state.showRaw ? (sheet.raw_series || {}) : (sheet.proc_series || {});
    const arrA = sMap[state.colA] || [];
    const arrB = sMap[state.colB] || [];

    const fullStats = computePairMetricsJS(wv, arrA, arrB, state.wvMin, state.wvMax, state.selectedMetrics);

    const sensPairs = sheet.sensitive_pairs || [];
    const isSensitive = sensPairs.some(
      (p) => (p[0] === state.colA && p[1] === state.colB) || (p[0] === state.colB && p[1] === state.colA)
    );
    $("splice-sensitive-badge").classList.toggle("hidden", !isSensitive);

    $("pair-meta-summary").innerHTML = `
      <div><strong>A:</strong> ${escapeHtml(curveLabel(sheet, state.colA))}</div>
      <div><strong>B:</strong> ${escapeHtml(curveLabel(sheet, state.colB))}</div>
      <div><strong>Analiz Aralığı:</strong> ${Math.round(state.wvMin)}–${Math.round(state.wvMax)} nm</div>
      <div><strong>Ortak Geçerli Bant:</strong> ${fullStats.n}</div>
    `;

    const regions = sheet.regions || { Tum_Gecerli_Bantlar: [state.wvMin, state.wvMax] };
    const cardsHtml = [];
    Object.entries(regions).forEach(([regKey, bounds]) => {
      const res = computePairMetricsJS(wv, arrA, arrB, bounds[0], bounds[1], state.selectedMetrics);
      const metricLines = ALL_METRICS.filter((m) => state.selectedMetrics.has(m))
        .map(
          (m) =>
            `<div class="metric-kv"><span>${escapeHtml(METRIC_LABELS[m] || m)}</span><strong>${escapeHtml(
              formatMetricValue(m, res[m])
            )}</strong></div>`
        )
        .join("");
      cardsHtml.push(`
        <div class="region-card">
          <div class="region-card-title">
            <span>${escapeHtml(formatRegionDisplayName(regKey, bounds))}</span>
            <span class="badge">${res.n} bant</span>
          </div>
          ${metricLines}
          ${res.warning ? `<div class="alert-box" style="margin-top:5px;padding:4px 7px;font-size:11px;">${escapeHtml(res.warning)}</div>` : ""}
        </div>
      `);
    });
    $("regional-metrics-cards").innerHTML = cardsHtml.join("");
  }

  // =========================================================================
  // ALT ARALIK YENİDEN HESAPLAMA
  // =========================================================================
  async function calculateSubrange() {
    if (!state.analysisId) return;
    const low = parseFloat($("subrange-min-nm").value);
    const high = parseFloat($("subrange-max-nm").value);
    if (!Number.isFinite(low) || !Number.isFinite(high)) {
      showStatus("Geçerli minimum ve maksimum dalga boyu değerleri girin.", "error");
      return;
    }
    try {
      const data = await apiJson("/api/subrange", {
        method: "POST",
        body: JSON.stringify({
          analysis_id: state.analysisId,
          sheet_name: state.activeSheet,
          col_a: state.colA,
          col_b: state.colB,
          low_nm: low,
          high_nm: high,
          selected_metrics: getCheckedMetricsList(),
        }),
      });
      renderSubrangeResults(data);
    } catch (err) {
      showStatus("Alt aralık hesabı hatası: " + err.message, "error");
    }
  }

  function renderSubrangeResults(data) {
    const box = $("subrange-results");
    const metricKeyMap = {
      SAM: "sam_deg",
      MdAD: "medyan_mutlak_fark",
      SID: "sid",
      SCM: "scm",
    };
    const renderBox = (title, obj, count) => {
      const lines = (data.secili_metrikler || ["SAM"])
        .map((m) => {
          const val = obj[metricKeyMap[m]];
          return `<div class="metric-kv"><span>${escapeHtml(m)}</span><strong>${escapeHtml(formatMetricValue(m, val))}</strong></div>`;
        })
        .join("");
      return `
        <div class="region-card">
          <div class="region-card-title"><span>${escapeHtml(title)}</span><span class="badge">${count} bant</span></div>
          ${lines}
          ${obj.uyari ? `<div class="alert-box" style="margin-top:4px;padding:4px 7px;font-size:11px;">${escapeHtml(obj.uyari)}</div>` : ""}
        </div>
      `;
    };
    const rng = data.aralik_nm || [0, 0];
    box.innerHTML =
      renderBox("Tüm Spektrum", data.tam_spektrum || {}, data.tam_bant_sayisi ?? 0) +
      renderBox(`Seçilen Aralık (${Math.round(rng[0])}–${Math.round(rng[1])} nm)`, data.secili_aralik || {}, data.secili_aralik_bant_sayisi ?? 0);
  }

  // =========================================================================
  // ETKİLEŞİMLİ ISI HARİTASI & ÇİFT TABLOSU
  // =========================================================================
  function populateHeatmapMetricSelect(sheet) {
    const sel = $("heatmap-metric-select");
    const matrices = sheet.matrices || {};
    const keys = Object.keys(matrices);
    sel.innerHTML = keys
      .map((k) => `<option value="${escapeHtml(k)}">${escapeHtml(METRIC_LABELS[k] || k)}</option>`)
      .join("");
    if (keys.length) sel.value = keys[0];
  }

  function renderHeatmapSelectedPairBar() {
    const box = $("heatmap-selected-pair-info");
    const sheet = activeSheetData();
    if (!box || !sheet) return;
    const wv = (sheet.wavelengths || []).map(Number);
    const sMap = state.showRaw ? (sheet.raw_series || {}) : (sheet.proc_series || {});
    const stats = computePairMetricsJS(
      wv,
      sMap[state.colA] || [],
      sMap[state.colB] || [],
      state.wvMin,
      state.wvMax,
      state.selectedMetrics
    );
    const metricBadges = ALL_METRICS.filter((m) => state.selectedMetrics.has(m))
      .map((m) => `<span class="badge badge-info">${escapeHtml(m)}: ${escapeHtml(formatMetricValue(m, stats[m]))}</span>`)
      .join("");
    box.innerHTML = `
      <span><strong>Seçili Çift:</strong> A: ${escapeHtml(curveLabel(sheet, state.colA))} × B: ${escapeHtml(curveLabel(sheet, state.colB))}</span>
      ${metricBadges}
    `;
  }

  function renderPairsSummaryTable() {
    const tbl = $("pairs-summary-table");
    const sheet = activeSheetData();
    const footerEl = $("pairs-table-footer");
    if (!tbl || !sheet) return;
    const tbody = tbl.querySelector("tbody");
    const rows = sheet.full_results || [];
    const q = ($("pairs-table-search") ? $("pairs-table-search").value : "").trim().toLowerCase();

    const filtered = rows.filter((r) => {
      if (!q) return true;
      const lblA = (r.etiket_a || curveLabel(sheet, r.ornek_a || "")).toLowerCase();
      const lblB = (r.etiket_b || curveLabel(sheet, r.ornek_b || "")).toLowerCase();
      const grp = String(r.alt_grup || r.lokasyon || "").toLowerCase();
      const ca = String(r.ornek_a || "").toLowerCase();
      const cb = String(r.ornek_b || "").toLowerCase();
      return lblA.includes(q) || lblB.includes(q) || grp.includes(q) || ca.includes(q) || cb.includes(q);
    });

    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="muted-cell">Eşleşen karşılaştırma çifti bulunamadı.</td></tr>';
      if (footerEl) {
        footerEl.classList.add("hidden");
        footerEl.innerHTML = "";
      }
      return;
    }

    const total = filtered.length;
    const shown = filtered.slice(0, state.pairsTableLimit);
    const fmt = (v, d = 4) => (v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d));
    tbody.innerHTML = shown
      .map((r) => {
        const ca = String(r.ornek_a || "");
        const cb = String(r.ornek_b || "");
        const lblA = r.etiket_a || curveLabel(sheet, ca);
        const lblB = r.etiket_b || curveLabel(sheet, cb);
        const grp = r.alt_grup || r.lokasyon || "Genel";
        const isActive =
          (ca === state.colA && cb === state.colB) || (ca === state.colB && cb === state.colA);
        const sensBadge = r.splice_duyarli
          ? '<span class="badge badge-danger">Splice Duyarlı</span>'
          : '<span class="badge">Normal</span>';
        return `
          <tr class="pair-row${isActive ? " active-pair" : ""}" data-col-a="${escapeHtml(ca)}" data-col-b="${escapeHtml(cb)}">
            <td>${escapeHtml(lblA)}</td>
            <td>${escapeHtml(lblB)}</td>
            <td>${escapeHtml(grp)}</td>
            <td>${escapeHtml(r.gecerli_bant_sayisi ?? "—")}</td>
            <td>${r.sam_deg != null && Number.isFinite(Number(r.sam_deg)) ? fmt(r.sam_deg, 4) + "°" : "—"}</td>
            <td>${fmt(r.medyan_mutlak_fark, 5)}</td>
            <td>${fmt(r.sid, 5)}</td>
            <td>${fmt(r.scm, 4)}</td>
            <td>${sensBadge}</td>
          </tr>
        `;
      })
      .join("");

    if (footerEl) {
      const serverTotal = sheet.full_results_total_count || total;
      const isTruncated = Boolean(sheet.full_results_truncated);
      const summaryTxt = isTruncated
        ? `Toplam ${Number(serverTotal).toLocaleString("tr-TR")} çiftten en benzer ${rows.length.toLocaleString("tr-TR")} çift özetleniyor (${shown.length} gösteriliyor; tüm çiftler Excel/CSV dışa aktarımında yer alır).`
        : total > shown.length
        ? `Toplam ${total.toLocaleString("tr-TR")} çiftten ilk ${shown.length} gösteriliyor.`
        : `Toplam ${total.toLocaleString("tr-TR")} çift gösteriliyor.`;
      footerEl.classList.remove("hidden");
      footerEl.innerHTML =
        total > shown.length
          ? `<span>${escapeHtml(summaryTxt)}</span><button type="button" id="btn-pairs-show-more" class="btn btn-xs btn-secondary">Daha Fazla Göster (+200)</button>`
          : `<span>${escapeHtml(summaryTxt)}</span>`;
    }
  }

  function renderHeatmap() {
    const sheet = activeSheetData();
    const canvas = $("canvas-heatmap");
    if (!sheet || !canvas) return;
    const matrices = sheet.matrices || {};
    const metricKey = $("heatmap-metric-select").value || Object.keys(matrices)[0];
    const mat = matrices[metricKey];
    if (!mat || !mat.labels || !mat.labels.length) {
      const setup = setupHiDpiCanvas(canvas, 200);
      if (setup) {
        const { ctx, w, h } = setup;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = "#64748b";
        ctx.font = "13px sans-serif";
        ctx.fillText("Isı haritası için matris verisi bulunamadı.", 20, 40);
      }
      state.heatmapLayout = null;
      return;
    }

    const labels = mat.labels;
    const colKeys = mat.col_keys || labels;
    const vals = mat.values || [];
    const n = labels.length;

    const desiredHeight = Math.max(320, Math.min(640, n * 34 + 130));
    canvas.setAttribute("height", String(desiredHeight));
    const setup = setupHiDpiCanvas(canvas, desiredHeight);
    if (!setup) return;
    const { ctx, w, h } = setup;
    ctx.clearRect(0, 0, w, h);

    const pad = { left: Math.min(200, Math.max(115, w * 0.2)), right: 70, top: 26, bottom: 110 };
    const gw = Math.max(120, w - pad.left - pad.right);
    const gh = Math.max(120, h - pad.top - pad.bottom);
    const cellW = gw / n;
    const cellH = gh / n;

    let vmin = Infinity;
    let vmax = -Infinity;
    let hasFinite = false;
    for (let i = 0; i < n; i++) {
      const row = vals[i] || [];
      for (let j = 0; j < n; j++) {
        const rawV = row[j];
        if (rawV !== null && rawV !== undefined) {
          const fv = Number(rawV);
          if (Number.isFinite(fv)) {
            if (fv < vmin) vmin = fv;
            if (fv > vmax) vmax = fv;
            hasFinite = true;
          }
        }
      }
    }
    if (!hasFinite) {
      vmin = 0;
      vmax = 1;
    }
    const vspan = vmax > vmin ? vmax - vmin : 1;

    state.heatmapLayout = { pad, cellW, cellH, n, labels, colKeys, vals, metricKey };
    const drawCellBorders = cellW >= 5 && cellH >= 5;

    for (let i = 0; i < n; i++) {
      const row = vals[i] || [];
      for (let j = 0; j < n; j++) {
        const x = pad.left + j * cellW;
        const y = pad.top + i * cellH;
        const rawV = row[j];
        if (rawV === null || rawV === undefined || !Number.isFinite(Number(rawV))) {
          ctx.fillStyle = "#f1f5f9";
          ctx.fillRect(x, y, cellW, cellH);
          if (cellW >= 18 && cellH >= 14) {
            ctx.fillStyle = "#94a3b8";
            ctx.font = "11px sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("—", x + cellW / 2, y + cellH / 2);
          }
        } else {
          const fv = Number(rawV);
          const t = (fv - vmin) / vspan;
          const r = Math.round(240 - t * 212);
          const g = Math.round(249 - t * 170);
          const b = Math.round(232 - t * 65);
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          ctx.fillRect(x, y, cellW, cellH);

          if (cellW >= 28 && cellH >= 18) {
            ctx.fillStyle = t > 0.56 ? "#ffffff" : "#0f172a";
            ctx.font = n <= 10 ? "11px sans-serif" : "9.5px sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            const txt = Math.abs(fv) < 10 ? fv.toFixed(3) : fv.toFixed(2);
            ctx.fillText(txt, x + cellW / 2, y + cellH / 2);
          }
        }
        if (drawCellBorders) {
          ctx.strokeStyle = "#cbd5e1";
          ctx.lineWidth = 0.7;
          ctx.strokeRect(x, y, cellW, cellH);
        }

        const isActive =
          (colKeys[i] === state.colA && colKeys[j] === state.colB) ||
          (colKeys[i] === state.colB && colKeys[j] === state.colA);
        if (isActive) {
          ctx.strokeStyle = "#a63a3a";
          ctx.lineWidth = 2.2;
          ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
        }
      }
    }

    const labelStep = n > 40 ? Math.max(1, Math.ceil(n / 36)) : 1;
    ctx.fillStyle = "#18212b";
    ctx.font = n <= 12 ? "11px sans-serif" : "9.5px sans-serif";
    ctx.textBaseline = "middle";
    for (let i = 0; i < n; i += labelStep) {
      const y = pad.top + i * cellH + cellH / 2;
      ctx.textAlign = "right";
      const lbl = labels[i].length > 26 ? labels[i].slice(0, 24) + "…" : labels[i];
      ctx.fillText(lbl, pad.left - 6, y);

      const x = pad.left + i * cellW + cellW / 2;
      ctx.save();
      ctx.translate(x, pad.top + gh + 8);
      ctx.rotate(-Math.PI / 4);
      ctx.textAlign = "right";
      ctx.fillText(lbl, 0, 0);
      ctx.restore();
    }

    const cbX = pad.left + gw + 18;
    const cbW = 14;
    for (let py = 0; py < gh; py++) {
      const t = 1 - py / Math.max(1, gh);
      const r = Math.round(240 - t * 212);
      const g = Math.round(249 - t * 170);
      const b = Math.round(232 - t * 65);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(cbX, pad.top + py, cbW, 2);
    }
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1;
    ctx.strokeRect(cbX, pad.top, cbW, gh);
    ctx.fillStyle = "#18212b";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(vmax.toFixed(3), cbX + cbW + 5, pad.top + 6);
    ctx.fillText(vmin.toFixed(3), cbX + cbW + 5, pad.top + gh - 4);
  }

  function attachHeatmapEvents() {
    const canvas = $("canvas-heatmap");
    const tip = $("heatmap-hover-tooltip");

    const hitTest = (e) => {
      if (!state.heatmapLayout) return null;
      const { pad, cellW, cellH, n } = state.heatmapLayout;
      const rect = canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const j = Math.floor((px - pad.left) / cellW);
      const i = Math.floor((py - pad.top) / cellH);
      if (i < 0 || i >= n || j < 0 || j >= n) return null;
      return { i, j, px, py };
    };

    canvas.addEventListener("mousemove", (e) => {
      const hit = hitTest(e);
      if (!hit) {
        tip.classList.add("hidden");
        return;
      }
      const { labels, vals, metricKey } = state.heatmapLayout;
      const val = (vals[hit.i] || [])[hit.j];
      const valTxt = val === null || val === undefined || !Number.isFinite(Number(val)) ? "—" : Number(val).toFixed(4);
      tip.classList.remove("hidden");
      tip.style.left = Math.min(Math.max(10, canvas.clientWidth - 220), hit.px + 14) + "px";
      tip.style.top = Math.max(8, hit.py - 10) + "px";
      tip.innerHTML = `<strong>${escapeHtml(labels[hit.i])}</strong> × <strong>${escapeHtml(labels[hit.j])}</strong><br/>${escapeHtml(metricKey)}: ${valTxt}`;
    });

    canvas.addEventListener("mouseleave", () => tip.classList.add("hidden"));

    canvas.addEventListener("click", (e) => {
      const hit = hitTest(e);
      if (!hit) return;
      const { colKeys } = state.heatmapLayout;
      const sheet = activeSheetData();
      if (!sheet) return;
      const ka = colKeys[hit.i];
      const kb = colKeys[hit.j];
      const cols = sheet.columns || [];
      if (cols.includes(ka) && cols.includes(kb)) {
        state.colA = ka;
        state.colB = kb;
        state.visibleCols.add(ka);
        state.visibleCols.add(kb);
        $("select-col-a").value = ka;
        $("select-col-b").value = kb;
        renderCurveChips();
        refreshVisualizationAndMetrics();
      }
    });
  }

  function renderTreeCvCard() {
    const card = $("tree-cv-card");
    const badge = $("tree-cv-badge");
    const body = $("tree-cv-body");
    const sheet = activeSheetData();
    if (!card || !body || !badge) return;
    const tcv = sheet && sheet.tree_cv ? sheet.tree_cv : null;
    if (!tcv || !tcv.uygulanabilir) {
      badge.className = "badge";
      badge.textContent = "Devre Dışı";
      body.innerHTML = `<div class="muted-note">${escapeHtml((tcv && tcv.mesaj) || "Bağımsız ağaç çapraz doğrulaması için en az 2 çeşit ve çeşit başına 2+ bağımsız ağaç (tür/çeşit + ağaç ID) gereklidir.")}</div>`;
      return;
    }

    const treePct = (Number(tcv.agac_dogruluk_orani || 0) * 100).toFixed(1);
    const specPct = (Number(tcv.spektrum_dogruluk_orani || 0) * 100).toFixed(1);
    badge.className = "badge badge-ok";
    badge.textContent = `Ağaç Doğruluğu: %${treePct}`;

    const cm = tcv.karisiklik_matrisi || {};
    const labels = cm.labels || [];
    const values = cm.values || [];
    let matrixHtml = "";
    if (labels.length) {
      const thead =
        "<tr><th>Gerçek \\ Tahmin</th>" +
        labels.map((l) => `<th>${escapeHtml(l)}</th>`).join("") +
        "</tr>";
      const tbody = labels
        .map(
          (rowLbl, rIdx) =>
            `<tr><td><strong>${escapeHtml(rowLbl)}</strong></td>` +
            labels
              .map((_, cIdx) => {
                const v = (values[rIdx] || [])[cIdx] ?? 0;
                return `<td>${escapeHtml(v)}</td>`;
              })
              .join("") +
            "</tr>"
        )
        .join("");
      matrixHtml = `<div class="table-scroll" style="margin-top:8px;"><table><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>`;
    }

    const confused = tcv.karisan_ciftler || [];
    const confusedTxt = confused.length
      ? "Karışan çeşitler: " +
        confused.map((c) => `${c.gercek} → ${c.tahmin} (${c.adet})`).join(", ")
      : "Hiçbir ağaç farklı çeşitle karışmadı.";

    body.innerHTML = `
      <div class="badge-row">
        <span class="badge badge-ok">Ağaç Düzeyi: %${treePct} (${escapeHtml(tcv.degerlendirilen_agac_sayisi)} ağaç)</span>
        <span class="badge badge-info">Spektrum Düzeyi: %${specPct} (${escapeHtml(tcv.degerlendirilen_spektrum_sayisi)} spektrum)</span>
      </div>
      <div class="muted-note" style="margin-top:4px;">${escapeHtml(confusedTxt)}</div>
      ${matrixHtml}
    `;
  }

  function refreshVisualizationAndMetrics() {
    renderComparisonSidePanel();
    renderHeatmapSelectedPairBar();
    renderPairsSummaryTable();
    renderTreeCvCard();
    if (state.currentStep === 4) {
      if (state.activeSubtab === "curves") {
        renderSpectraAndDiff();
      } else if (state.activeSubtab === "heatmap") {
        renderHeatmap();
      }
    }
  }

  // =========================================================================
  // UYDU BANTLARINDA ÖNİZLEME
  // =========================================================================
  async function runSatellitePreview() {
    if (!state.analysisId) return;
    const sensorId = $("satellite-sensor-select").value || "sentinel2_msi";
    const customCsv = $("custom-sensor-csv-input").value || "";
    try {
      const deadband = parseFloat($("splice-threshold-input").value);
      const data = await apiJson("/api/satellite-preview", {
        method: "POST",
        body: JSON.stringify({
          analysis_id: state.analysisId,
          sheet_name: state.activeSheet,
          sensor_id: sensorId,
          custom_sensor_csv: sensorId === "custom_csv" ? customCsv : "",
          col_a: state.colA,
          col_b: state.colB,
          splice_modu: getSelectedSpliceMode(),
          deadband: Number.isFinite(deadband) ? deadband : 0.002,
          junction_nm: 1000.0,
        }),
      });
      data.sheet_name = state.activeSheet;
      state.lastSatellite = data;
      renderSatelliteResults(data);
    } catch (err) {
      showStatus("Uydu önizleme hatası: " + err.message, "error");
    }
  }

  function renderSatelliteResults(data) {
    const samGrid = $("satellite-sam-summary");
    const samRows = data.sam_table || [];
    const regionTitleMap = {
      Tum_Uydu_Bantlari: "Tüm Uydu Bantları",
      Bolge_1_VNIR: "Bölge 1: VNIR (≤1000 nm)",
      Bolge_2_SWIR: "Bölge 2: SWIR (>1000 nm)",
    };

    const sheetRef = activeSheetData();
    let refMatchHtml = "";
    const rm = data.reference_matching;
    if (rm) {
      const targetLbl = sheetRef ? curveLabel(sheetRef, rm.hedef_ornek) : rm.hedef_ornek;
      if (rm.aday_yok) {
        refMatchHtml = `
          <div class="region-card">
            <div class="region-card-title"><span>Referans Eşleşme (${escapeHtml(targetLbl)})</span><span class="badge badge-warn">Aday Yok</span></div>
            <div class="alert-box" style="margin:0;padding:5px 8px;font-size:11.5px;">${escapeHtml(rm.mesaj || "Geçerli referans adayı bulunamadı.")}</div>
          </div>
        `;
      } else {
        const rawLbl = sheetRef ? curveLabel(sheetRef, rm.en_yakin_ham) : rm.en_yakin_ham;
        const corrLbl = sheetRef ? curveLabel(sheetRef, rm.en_yakin_duzeltilmis) : rm.en_yakin_duzeltilmis;
        refMatchHtml = `
          <div class="region-card">
            <div class="region-card-title"><span>Referans Eşleşme (${escapeHtml(targetLbl)})</span><span class="badge ${rm.splice_duyarli ? "badge-danger" : "badge-ok"}">${rm.splice_duyarli ? "Değişti" : "Tutarlı"}</span></div>
            <div class="metric-kv"><span>Ham En Yakın</span><strong>${escapeHtml(rawLbl || "—")}</strong></div>
            <div class="metric-kv"><span>Düzeltilmiş En Yakın</span><strong>${escapeHtml(corrLbl || "—")}</strong></div>
          </div>
        `;
      }
    }

    samGrid.innerHTML =
      samRows
        .map((row) => {
          const title = regionTitleMap[row.bolge] || row.bolge;
          if (!row.yeterli_bant) {
            return `
              <div class="region-card">
                <div class="region-card-title"><span>${escapeHtml(title)}</span><span class="badge badge-warn">${row.gecerli_bant_sayisi} bant</span></div>
                <div class="alert-box" style="margin:0;padding:5px 8px;font-size:11.5px;">${escapeHtml(row.mesaj || "Bu bölgede SAM için yeterli bant yok")}</div>
              </div>
            `;
          }
          return `
            <div class="region-card">
              <div class="region-card-title"><span>${escapeHtml(title)}</span><span class="badge badge-ok">${row.gecerli_bant_sayisi} bant</span></div>
              <div class="metric-kv"><span>Ham SAM</span><strong>${Number(row.sam_deg_ham).toFixed(4)}°</strong></div>
              <div class="metric-kv"><span>Düzeltilmiş SAM</span><strong>${Number(row.sam_deg_duzeltilmis).toFixed(4)}°</strong></div>
              <div class="metric-kv"><span>Fark</span><strong>${Number(row.sam_deg_fark) >= 0 ? "+" : ""}${Number(row.sam_deg_fark).toFixed(4)}°</strong></div>
            </div>
          `;
        })
        .join("") + refMatchHtml;

    $("satellite-sensitivity-badge").classList.toggle("hidden", !data.splice_duyarli);

    const tbody = $("satellite-band-table").querySelector("tbody");
    const bands = data.band_table || [];
    const fmt = (v, d = 4) => (v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d));
    tbody.innerHTML = bands
      .map(
        (b) => `
        <tr>
          <td><strong>${escapeHtml(b.band_id)}</strong> (${escapeHtml(b.name)})</td>
          <td>${fmt(b.center_nm, 1)}</td>
          <td>${fmt(b.fwhm_nm, 1)}</td>
          <td>${escapeHtml(b.region_hint)}</td>
          <td><span class="badge ${b.gecerli ? "badge-ok" : "badge-warn"}">${escapeHtml(b.durum)}</span></td>
          <td>${fmt(b.a_ham)}</td>
          <td>${fmt(b.a_duzeltilmis)}</td>
          <td>${fmt(b.delta_r_a, 5)}</td>
          <td>${fmt(b.b_ham)}</td>
          <td>${fmt(b.b_duzeltilmis)}</td>
        </tr>
      `
      )
      .join("");

    drawSatelliteCanvas($("canvas-satellite"), data);
  }

  function drawSatelliteCanvas(canvas, data) {
    const setup = setupHiDpiCanvas(canvas, 300);
    if (!setup) return;
    const { ctx, w, h } = setup;
    ctx.clearRect(0, 0, w, h);
    const curves = data.curves || {};
    const wv = (curves.wavelengths || []).map(Number);
    const rawA = curves.raw_a || [];
    const corrA = curves.corr_a || [];
    const bands = data.band_table || [];
    if (!wv.length) return;

    const finX = wv.filter(Number.isFinite);
    const xBounds = arrayMinMax(finX);
    const xMin = xBounds.min;
    const xMax = xBounds.max;
    let yMin = Infinity;
    let yMax = -Infinity;
    [rawA, corrA].forEach((arr) =>
      arr.forEach((v) => {
        if (v !== null && Number.isFinite(Number(v))) {
          const fv = Number(v);
          if (fv < yMin) yMin = fv;
          if (fv > yMax) yMax = fv;
        }
      })
    );
    if (!Number.isFinite(yMin)) {
      yMin = 0;
      yMax = 1;
    }
    const ySpan = Math.max(1e-4, yMax - yMin);
    yMin -= ySpan * 0.08;
    yMax += ySpan * 0.1;

    const pad = { left: 54, right: 16, top: 26, bottom: 30 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const xToPx = (x) => pad.left + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
    const yToPx = (y) => pad.top + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

    bands.forEach((b) => {
      const c = Number(b.center_nm);
      const fw = Number(b.fwhm_nm);
      if (!Number.isFinite(c) || !Number.isFinite(fw)) return;
      const a = Math.max(xMin, c - 0.5 * fw);
      const z = Math.min(xMax, c + 0.5 * fw);
      if (z > a) {
        ctx.fillStyle = b.gecerli ? "rgba(186, 230, 253, 0.45)" : "rgba(254, 226, 226, 0.55)";
        ctx.fillRect(xToPx(a), pad.top, xToPx(z) - xToPx(a), ph);
      }
    });

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#334155";
    niceTicks(xMin, xMax, 7).forEach((tx) => {
      const px = xToPx(tx);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + ph);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(Math.round(tx)), px, pad.top + ph + 16);
    });
    niceTicks(yMin, yMax, 5).forEach((ty) => {
      const py = yToPx(ty);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(ty.toFixed(3), pad.left - 5, py + 4);
    });

    const plotLine = (arr, color, dash) => {
      ctx.save();
      ctx.setLineDash(dash);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < wv.length; i++) {
        const y = arr[i];
        if (!Number.isFinite(wv[i]) || y === null || y === undefined || !Number.isFinite(Number(y))) {
          started = false;
          continue;
        }
        const px = xToPx(wv[i]);
        const py = yToPx(Number(y));
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };
    plotLine(rawA, "#64748b", [4, 4]);
    plotLine(corrA, "#1d4ed8", []);

    bands.forEach((b) => {
      const c = Number(b.center_nm);
      if (c < xMin || c > xMax) return;
      if (b.a_ham !== null && Number.isFinite(Number(b.a_ham))) {
        ctx.fillStyle = "#475569";
        ctx.fillRect(xToPx(c) - 3.5, yToPx(Number(b.a_ham)) - 3.5, 7, 7);
      }
      if (b.a_duzeltilmis !== null && Number.isFinite(Number(b.a_duzeltilmis))) {
        ctx.fillStyle = "#dc2626";
        ctx.beginPath();
        ctx.arc(xToPx(c), yToPx(Number(b.a_duzeltilmis)), 4.2, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    ctx.strokeStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top + ph);
    ctx.stroke();

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`${data.sensor_name} — A (${curveLabel(activeSheetData(), data.col_a)}): Sürekli vs Bant Konvolüsyonu`, pad.left, 16);
  }

  // =========================================================================
  // DIŞA AKTARMA
  // =========================================================================
  async function exportArtifact(exportType, zoomed = false, figureKind = null) {
    if (!state.analysisId) {
      showStatus("Dışa aktarma için önce bir analiz çalıştırın.", "error");
      return;
    }
    const chosenFigureKind =
      figureKind ||
      ($("export-figure-kind-select") ? $("export-figure-kind-select").value : "multi_spectrum_and_diff") ||
      "multi_spectrum_and_diff";
    showStatus(`${exportType.toUpperCase()} dosyası hazırlanıyor...`, "info");
    try {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          analysis_id: state.analysisId,
          sheet_name: state.activeSheet,
          export_type: exportType,
          figure_kind: chosenFigureKind,
          xlim: zoomed ? [state.xMin, state.xMax] : null,
          col_a: state.colA,
          col_b: state.colB,
          visible_cols: Array.from(state.visibleCols),
          selected_metrics: getCheckedMetricsList(),
          heatmap_metric: $("heatmap-metric-select").value || "SAM",
          sensor_id: $("satellite-sensor-select").value || "sentinel2_msi",
          custom_sensor_csv: $("custom-sensor-csv-input").value || "",
          sample_col: $("splice-sample-select") ? $("splice-sample-select").value : state.colA,
          show_raw: state.showRaw,
        }),
      });
      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.error || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const disp = resp.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="([^"]+)"/);
      const filename = match ? match[1] : `spektral_cikti.${exportType}`;

      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showStatus(`İndirildi: ${filename}`, "success");
    } catch (err) {
      showStatus("Dışa aktarma hatası: " + err.message, "error");
    }
  }

  // =========================================================================
  // OLAY BAĞLANTILARI
  // =========================================================================
  function bindEvents() {
    // Üst çubuk & Stepper
    $("tab-new-analysis").addEventListener("click", resetToNewAnalysisWizard);

    $("status-banner").addEventListener("click", () => {
      if (typeof state.statusClickHandler === "function") {
        state.statusClickHandler();
      }
    });

    if ($("inspect-filename-badge")) {
      $("inspect-filename-badge").addEventListener("click", () => openFileListModal("inspect"));
    }
    if ($("btn-inspect-show-files")) {
      $("btn-inspect-show-files").addEventListener("click", () => openFileListModal("inspect"));
    }
    if ($("btn-close-file-modal")) {
      $("btn-close-file-modal").addEventListener("click", closeFileListModal);
    }
    if ($("btn-close-file-modal-x")) {
      $("btn-close-file-modal-x").addEventListener("click", closeFileListModal);
    }
    if ($("file-list-modal")) {
      $("file-list-modal").addEventListener("click", (e) => {
        if (e.target === $("file-list-modal")) closeFileListModal();
      });
    }
    if ($("file-modal-search")) {
      $("file-modal-search").addEventListener("input", () => {
        state.modalLimit = 100;
        renderFileListModal();
      });
    }
    if ($("btn-file-modal-more")) {
      $("btn-file-modal-more").addEventListener("click", () => {
        state.modalLimit += 100;
        renderFileListModal();
      });
    }
    if ($("file-modal-list")) {
      $("file-modal-list").addEventListener("click", async (e) => {
        const btn = e.target.closest(".modal-remove-btn");
        if (!btn || state.isInspecting) return;
        const idx = Number(btn.dataset.removeIdx);
        const autoReinspect = state.uploadedFiles.length <= 16;
        await removeUploadedFileAtIndex(idx, autoReinspect);
        if (state.uploadedFiles.length === 0) {
          closeFileListModal();
        } else {
          renderFileListModal();
        }
      });
    }
    if ($("btn-file-modal-clear")) {
      $("btn-file-modal-clear").addEventListener("click", () => {
        if (state.isInspecting) return;
        state.modalManageDirty = false;
        closeFileListModal();
        $("btn-clear-files").click();
      });
    }
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeFileListModal();
    });

    if ($("optional-metadata-details")) {
      $("optional-metadata-details").addEventListener("toggle", () => {
        if ($("optional-metadata-details").open) {
          renderRecordsMetadataTable();
        }
      });
    }
    const recordsTbody = $("records-metadata-table") && $("records-metadata-table").querySelector("tbody");
    if (recordsTbody) {
      const onRecordInput = (e) => {
        const el = e.target.closest("input, select");
        if (!el || el.dataset.idx === undefined) return;
        const i = Number(el.dataset.idx);
        const f = el.dataset.field;
        if (state.recordsDraft[i] && f) {
          state.recordsDraft[i][f] = el.value;
          updateLiveSamplingSummary();
        }
      };
      recordsTbody.addEventListener("input", onRecordInput);
      recordsTbody.addEventListener("change", onRecordInput);
    }
    if ($("records-metadata-footer")) {
      $("records-metadata-footer").addEventListener("click", (e) => {
        if (e.target.closest("#btn-records-show-more")) {
          state.recordsTableLimit += 100;
          renderRecordsMetadataTable();
        }
      });
    }
    const pairsTbody = $("pairs-summary-table") && $("pairs-summary-table").querySelector("tbody");
    if (pairsTbody) {
      pairsTbody.addEventListener("click", (e) => {
        const tr = e.target.closest("tr.pair-row");
        if (!tr) return;
        const sheet = activeSheetData();
        if (!sheet) return;
        const ca = tr.dataset.colA;
        const cb = tr.dataset.colB;
        const cols = sheet.columns || [];
        if (cols.includes(ca) && cols.includes(cb)) {
          state.colA = ca;
          state.colB = cb;
          state.visibleCols.add(ca);
          state.visibleCols.add(cb);
          $("select-col-a").value = ca;
          $("select-col-b").value = cb;
          renderCurveChips();
          refreshVisualizationAndMetrics();
        }
      });
    }
    if ($("pairs-table-footer")) {
      $("pairs-table-footer").addEventListener("click", (e) => {
        if (e.target.closest("#btn-pairs-show-more")) {
          state.pairsTableLimit += 200;
          renderPairsSummaryTable();
        }
      });
    }

    for (let s = 1; s <= 5; s++) {
      const btn = $(`stepper-btn-${s}`);
      if (btn) {
        btn.addEventListener("click", () => goToStep(s));
      }
    }

    $("profile-select").addEventListener("change", () => {
      const fname = $("profile-select").value;
      if (fname && state.profilesData.profiles && state.profilesData.profiles[fname]) {
        applyProfileToSetupForm(state.profilesData.profiles[fname]);
      }
    });

    // Adım 1: Hazır Zeytin Çalışması & Çoklu Dosya Yükleme & Örnek CSV
    $("btn-run-olive").addEventListener("click", () => runOliveAnalysis());

    $("btn-load-sample-csv").addEventListener("click", async () => {
      if (state.isInspecting) return;
      state.uploadedFiles = [];
      if ($("file-input")) $("file-input").value = "";
      state.samplePath = "data/ornek_vnir_5nm.csv";
      setSpliceModeUI("none");
      state.selectedMetrics = new Set(["SAM"]);
      syncMetricCheckboxesFromState();
      renderUploadedFilesList();
      await inspectCurrentSource();
    });

    $("file-input").addEventListener("change", (e) => {
      handleUploadedFileList(e.target.files, false);
    });

    $("btn-add-more-files").addEventListener("click", () => {
      if (state.isInspecting) return;
      $("file-add-input").click();
    });

    $("file-add-input").addEventListener("change", async (e) => {
      await handleUploadedFileList(e.target.files, true);
      e.target.value = "";
    });

    $("btn-clear-files").addEventListener("click", () => {
      if (state.isInspecting) return;
      state.uploadedFiles = [];
      state.samplePath = null;
      state.inspect = null;
      state.inspectSource = null;
      state.step1Ready = false;
      state.maxCompletedStep = 0;
      if ($("file-input")) $("file-input").value = "";
      $("step1-inspect-panel").classList.add("hidden");
      $("single-spectrum-hint").classList.add("hidden");
      renderUploadedFilesList();
      showStatus("");
      updateWizardControls();
    });

    // Sürükle & Bırak Dropzone
    const dropzone = $("file-dropzone");
    if (dropzone) {
      ["dragenter", "dragover"].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.add("dragover");
        });
      });
      ["dragleave", "drop"].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.remove("dragover");
        });
      });
      dropzone.addEventListener("drop", (e) => {
        if (state.isInspecting) return;
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length) {
          const shouldAppend = state.uploadedFiles.length > 0;
          handleUploadedFileList(files, shouldAppend);
        }
      });
    }

    $("sheet-select").addEventListener("change", async () => {
      if (!state.inspectSource || state.isInspecting) return;
      await inspectCurrentSource($("sheet-select").value);
    });

    $("btn-step1-next").addEventListener("click", () => {
      if (state.isInspecting) {
        showStepError("Dosya incelemesi sürüyor, lütfen bekleyin.");
        return;
      }
      if (!state.inspect || !state.step1Ready) {
        showStepError("Devam etmek için en az 2 spektrum içeren veri yükleyin.");
        return;
      }
      goToStep(2);
    });

    // Adım 2: Sütunlar, Karşılaştırma Modu, İsteğe Bağlı Metaveri
    $("wv-col-select").addEventListener("change", () => {
      if (!state.inspect) return;
      renderSpectrumCheckboxes(
        state.inspect.columns || [],
        $("wv-col-select").value,
        state.inspect.suggested_spectrum_columns || []
      );
    });

    $("comparison-mode-select").addEventListener("change", () => {
      if ($("comparison-mode-select").value === "matched_conditions" && $("optional-metadata-details")) {
        $("optional-metadata-details").open = true;
      }
    });

    $("btn-spec-select-all").addEventListener("click", () => {
      $("spectrum-cols-list").querySelectorAll('input[type="checkbox"]').forEach((cb) => (cb.checked = true));
      rebuildRecordsEditor();
      updateWizardControls();
    });
    $("btn-spec-select-none").addEventListener("click", () => {
      $("spectrum-cols-list").querySelectorAll('input[type="checkbox"]').forEach((cb) => (cb.checked = false));
      rebuildRecordsEditor();
      updateWizardControls();
    });

    ["session-id", "session-white-ref-times"].forEach((id) => {
      $(id).addEventListener("input", () => updateLiveSamplingSummary());
    });

    $("btn-step2-prev").addEventListener("click", () => goToStep(1));
    $("btn-step2-next").addEventListener("click", () => {
      if (getSelectedSpectrumColumns().length < 2) {
        showStepError("Karşılaştırma için en az 2 spektrum sütunu seçilmelidir.");
        return;
      }
      goToStep(3);
    });

    // Adım 3: Ön İşleme & Algoritmalar
    $("btn-fill-asd-water-vapor").addEventListener("click", () => {
      $("excluded-ranges-input").value = "1350-1460, 1790-1960, 2365-2500";
    });
    $("btn-clear-excluded-ranges").addEventListener("click", () => {
      $("excluded-ranges-input").value = "";
    });

    document.querySelectorAll('input[name="splice-mode-radio"]').forEach((r) => {
      r.addEventListener("change", () => {
        if (r.checked) setSpliceModeUI(r.value);
      });
    });
    document.querySelectorAll('input[name="splice-mode-tab-radio"]').forEach((r) => {
      r.addEventListener("change", () => {
        if (r.checked) setSpliceModeUI(r.value);
      });
    });

    $("splice-threshold-input").addEventListener("input", () => {
      if ($("tab-splice-threshold-input")) {
        $("tab-splice-threshold-input").value = $("splice-threshold-input").value;
      }
    });
    $("tab-splice-threshold-input").addEventListener("input", () => {
      $("splice-threshold-input").value = $("tab-splice-threshold-input").value;
    });

    // Metrik onay kutuları (Adım 3 & Adım 4 çift yönlü senkron)
    ALL_METRICS.forEach((m) => {
      const bindMetricCb = (cb) => {
        if (!cb) return;
        cb.addEventListener("change", () => {
          if (cb.checked) {
            state.selectedMetrics.add(m);
          } else if (state.selectedMetrics.size > 1) {
            state.selectedMetrics.delete(m);
          } else {
            cb.checked = true;
            return;
          }
          syncMetricCheckboxesFromState();
          if (state.currentStep === 4 && activeSheetData()) {
            renderComparisonSidePanel();
            renderHeatmapSelectedPairBar();
          }
        });
      };
      bindMetricCb($(`metric-chk-${m}`));
      bindMetricCb($(`live-metric-chk-${m}`));
    });

    $("btn-step3-prev").addEventListener("click", () => {
      if (state.mode === "olive" && !state.inspectSource) {
        goToStep(1);
      } else {
        goToStep(2);
      }
    });

    $("btn-run-new-analysis").addEventListener("click", () => {
      if (state.mode === "olive" && !state.inspectSource) {
        const thr = parseFloat($("splice-threshold-input").value);
        runOliveAnalysis({
          splice_modu: getSelectedSpliceMode(),
          splice_esigi: Number.isFinite(thr) ? thr : 0.002,
          selected_metrics: getCheckedMetricsList(),
          bolge_modu: $("region-mode-select").value || "iki_bolgeli",
          apply_savgol: $("chk-savgol").checked,
          sheet_name: state.activeSheet || "S1_Cesitler_Arasi",
        });
      } else {
        runNewAnalysis();
      }
    });

    // Adım 4: Üst Özet Çubuğu, Alt Sekmeler, Grafikler
    $("btn-back-to-settings").addEventListener("click", () => goToStep(3));
    $("btn-step4-next").addEventListener("click", () => goToStep(5));

    document.querySelectorAll(".subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateStep4Subtab(btn.dataset.subtab));
    });

    document.querySelectorAll("#olive-scenario-tabs .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateSheet(btn.dataset.sheet, true));
    });

    $("btn-compare-splice").addEventListener("click", fetchSplicePreview);
    $("splice-sample-select").addEventListener("change", fetchSplicePreview);
    $("btn-apply-splice").addEventListener("click", () => {
      const mode = getSelectedSpliceMode();
      const thr = parseFloat($("splice-threshold-input").value);
      const safeThr = Number.isFinite(thr) ? thr : 0.002;
      if (state.mode === "olive" && !state.inspectSource) {
        runOliveAnalysis(
          {
            splice_modu: mode,
            splice_esigi: safeThr,
            selected_metrics: getCheckedMetricsList(),
            bolge_modu: $("region-mode-select").value || "iki_bolgeli",
            apply_savgol: $("chk-savgol").checked,
            sheet_name: state.activeSheet || "S1_Cesitler_Arasi",
          },
          "splice"
        );
      } else {
        runNewAnalysis(mode, getCheckedMetricsList(), "splice");
      }
    });

    $("select-col-a").addEventListener("change", () => {
      state.colA = $("select-col-a").value;
      state.visibleCols.add(state.colA);
      renderCurveChips();
      refreshVisualizationAndMetrics();
      if (state.activeSubtab === "satellite") runSatellitePreview();
    });
    $("select-col-b").addEventListener("change", () => {
      state.colB = $("select-col-b").value;
      state.visibleCols.add(state.colB);
      renderCurveChips();
      refreshVisualizationAndMetrics();
      if (state.activeSubtab === "satellite") runSatellitePreview();
    });
    $("chk-show-raw").addEventListener("change", () => {
      state.showRaw = $("chk-show-raw").checked;
      refreshVisualizationAndMetrics();
    });
    $("btn-reset-zoom").addEventListener("click", () => {
      state.xMin = state.wvMin;
      state.xMax = state.wvMax;
      renderSpectraAndDiff();
    });
    $("curve-filter-input").addEventListener("input", renderCurveChips);
    $("btn-show-all-curves").addEventListener("click", () => {
      const sheet = activeSheetData();
      if (sheet) (sheet.columns || []).forEach((c) => state.visibleCols.add(c));
      renderCurveChips();
      renderSpectraAndDiff();
    });
    $("btn-hide-all-curves").addEventListener("click", () => {
      state.visibleCols = new Set([state.colA, state.colB].filter(Boolean));
      renderCurveChips();
      renderSpectraAndDiff();
    });

    $("btn-sync-visible-range").addEventListener("click", () => {
      $("subrange-min-nm").value = Math.round(state.xMin);
      $("subrange-max-nm").value = Math.round(state.xMax);
    });
    $("btn-calc-subrange").addEventListener("click", calculateSubrange);

    $("heatmap-metric-select").addEventListener("change", renderHeatmap);
    $("btn-open-pair-in-curves").addEventListener("click", () => activateStep4Subtab("curves"));
    $("pairs-table-search").addEventListener("input", () => {
      state.pairsTableLimit = 200;
      renderPairsSummaryTable();
    });

    $("satellite-sensor-select").addEventListener("change", () => {
      const isCustom = $("satellite-sensor-select").value === "custom_csv";
      $("custom-sensor-csv-box").classList.toggle("hidden", !isCustom);
    });
    $("btn-run-satellite").addEventListener("click", runSatellitePreview);

    // Adım 5: Dışa Aktarma & Profil Kaydetme
    $("btn-export-png-full").addEventListener("click", () => exportArtifact("png", false));
    $("btn-export-png-zoom").addEventListener("click", () => exportArtifact("png", true));
    $("btn-export-pdf-full").addEventListener("click", () => exportArtifact("pdf", false));
    $("btn-export-pdf-zoom").addEventListener("click", () => exportArtifact("pdf", true));
    $("btn-export-xlsx").addEventListener("click", () => exportArtifact("xlsx"));
    $("btn-export-csv").addEventListener("click", () => exportArtifact("csv"));
    $("btn-export-zip").addEventListener("click", () => exportArtifact("zip"));
    $("btn-export-html").addEventListener("click", () => exportArtifact("html"));
    $("btn-save-profile").addEventListener("click", saveCurrentProfile);
    $("btn-step5-prev").addEventListener("click", () => goToStep(4));
    $("btn-step5-new-analysis").addEventListener("click", resetToNewAnalysisWizard);

    attachSynchronizedPlotEvents($("canvas-spectra"));
    attachSynchronizedPlotEvents($("canvas-diff"));
    attachHeatmapEvents();

    window.addEventListener("resize", () => {
      if (state.currentStep === 4) {
        redrawVisibleSubtabCanvases();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadProfiles();
    updateWizardControls();
  });
})();
