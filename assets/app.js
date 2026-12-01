/* ML Lab Frontend Controller */
const state = {
  sessionId: "session-" + Math.random().toString(36).slice(2, 10),
  summary: null,
  datasetName: null,
};

const $ = (id) => document.getElementById(id);

function showError(msg) {
  const el = $("globalAlert");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function apiPost(url, payload) {
  showError(null);
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, session_id: state.sessionId }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function getPreprocessingConfig() {
  return {
    numeric_impute: $("prepNumImpute").value,
    categorical_impute: $("prepCatImpute").value,
    encoding: $("prepEncoding").value,
    scaling: $("prepScaling").value,
    test_size: parseFloat($("prepTestSize").value) || 0.2,
    random_state: parseInt($("prepSeed").value, 10) || 42,
    stratify: $("prepStratify").checked,
  };
}

function setLoading(btn, loading, label) {
  btn.disabled = loading;
  if (!btn.dataset.orig) btn.dataset.orig = btn.textContent;
  btn.textContent = loading ? label || "Running..." : btn.dataset.orig;
}

// Tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// Initialize built-in datasets list
async function initSampleDatasets() {
  const res = await fetch("/api/datasets");
  const data = await res.json();
  const sel = $("sampleSelect");
  sel.innerHTML = data.datasets
    .map((d) => `<option value="${d.filename}">${d.filename} — ${d.description}</option>`)
    .join("");
  if (data.datasets.length > 0) {
    await loadSampleDataset(data.datasets[0].filename);
  }
}

async function loadSampleDataset(filename) {
  try {
    const data = await apiPost("/api/datasets/load", { filename });
    state.summary = data.summary;
    state.datasetName = data.dataset_name;
    onDatasetLoaded();
  } catch (err) {
    showError(err.message);
  }
}

$("loadSampleBtn").addEventListener("click", async () => {
  const btn = $("loadSampleBtn");
  setLoading(btn, true, "Loading...");
  await loadSampleDataset($("sampleSelect").value);
  setLoading(btn, false);
});

$("uploadCsvBtn").addEventListener("click", async () => {
  const fileInput = $("csvUpload");
  if (!fileInput.files.length) {
    showError("Please choose a CSV file first.");
    return;
  }
  const btn = $("uploadCsvBtn");
  setLoading(btn, true, "Uploading...");
  showError(null);
  try {
    const form = new FormData();
    form.append("file", fileInput.files[0]);
    form.append("session_id", state.sessionId);
    const res = await fetch("/api/datasets/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");
    state.summary = data.summary;
    state.datasetName = data.dataset_name;
    onDatasetLoaded();
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

function populateSelectors() {
  const cols = state.summary.columns_meta;
  const colNames = cols.map((c) => c.name);
  const lastCol = colNames[colNames.length - 1];

  const clsCandidates = cols.filter((c) => c.suggested_task === "classification");
  const regCandidates = cols.filter((c) => c.suggested_task === "regression");

  const defaultClsTarget = clsCandidates.length ? clsCandidates[clsCandidates.length - 1].name : lastCol;
  const defaultRegTarget = regCandidates.length ? regCandidates[regCandidates.length - 1].name : lastCol;

  const setOpts = (selId, selectedVal, allowNone = false) => {
    const el = $(selId);
    el.innerHTML =
      (allowNone ? `<option value="">(None)</option>` : "") +
      colNames.map((n) => `<option value="${n}" ${n === selectedVal ? "selected" : ""}>${n}</option>`).join("");
  };

  setOpts("prepTarget", lastCol, true);
  setOpts("clfTarget", defaultClsTarget);
  setOpts("regTarget", defaultRegTarget);
  setOpts("logTarget", defaultClsTarget);
  setOpts("pcaColorCol", defaultClsTarget, true);
  setOpts("evalTarget", defaultClsTarget);

  refreshFeaturePills("clfFeatures", colNames, defaultClsTarget);
  refreshFeaturePills("regFeatures", colNames, defaultRegTarget);
  refreshFeaturePills("logFeatures", colNames, defaultClsTarget);
  refreshFeaturePills("cluFeatures", colNames, null);
  refreshFeaturePills("pcaFeatures", colNames, $("pcaColorCol").value || null);
  refreshFeaturePills("evalFeatures", colNames, defaultClsTarget);
}

function refreshFeaturePills(containerId, allCols, excludeCol) {
  const el = $(containerId);
  el.innerHTML = allCols
    .filter((c) => c !== excludeCol)
    .map(
      (c) => `
      <label class="pill-check">
        <input type="checkbox" value="${c}" checked />
        <span>${c}</span>
      </label>`
    )
    .join("");
}

function getCheckedFeatures(containerId) {
  return Array.from($(containerId).querySelectorAll("input:checked")).map((i) => i.value);
}

["clfTarget", "regTarget", "logTarget", "pcaColorCol", "evalTarget"].forEach((id) => {
  $(id).addEventListener("change", () => {
    if (!state.summary) return;
    const allCols = state.summary.columns_meta.map((c) => c.name);
    const map = {
      clfTarget: "clfFeatures",
      regTarget: "regFeatures",
      logTarget: "logFeatures",
      pcaColorCol: "pcaFeatures",
      evalTarget: "evalFeatures",
    };
    refreshFeaturePills(map[id], allCols, $(id).value || null);
  });
});

$("evalTask").addEventListener("change", () => {
  if (!state.summary) return;
  const cols = state.summary.columns_meta;
  const task = $("evalTask").value;
  const match = cols.filter((c) => c.suggested_task === task);
  if (match.length) {
    $("evalTarget").value = match[match.length - 1].name;
    $("evalTarget").dispatchEvent(new Event("change"));
  }
});

function onDatasetLoaded() {
  const s = state.summary;
  $("activeDatasetBadge").textContent = `${state.datasetName} (${s.rows} rows × ${s.columns} cols)`;
  populateSelectors();
  renderEDA(s);
  ["prepPreviewResult", "clfResults", "regResults", "logResults", "cluResults", "pcaResults", "evalResults"].forEach(
    (id) => ($(id).innerHTML = "")
  );
}

function renderEDA(s) {
  const colRows = s.columns_meta
    .map(
      (c) => `<tr>
        <td><strong>${c.name}</strong></td>
        <td>${c.kind} (${c.dtype})</td>
        <td>${c.missing} (${c.missing_pct}%)</td>
        <td>${c.unique}</td>
        <td>${c.suggested_task}</td>
      </tr>`
    )
    .join("");

  const previewCols = s.columns_meta.map((c) => c.name);
  const previewRows = s.preview
    .map((r) => `<tr>${previewCols.map((c) => `<td>${r[c] ?? "<em>NaN</em>"}</td>`).join("")}</tr>`)
    .join("");

  $("edaContent").innerHTML = `
    <h3>Dataset Overview — ${state.datasetName}</h3>
    <div class="metrics-grid">
      <div class="metric-box"><div class="m-label">Rows</div><div class="m-val">${s.rows}</div></div>
      <div class="metric-box"><div class="m-label">Columns</div><div class="m-val">${s.columns}</div></div>
      <div class="metric-box"><div class="m-label">Numeric Cols</div><div class="m-val">${s.numeric_columns.length}</div></div>
      <div class="metric-box"><div class="m-label">Categorical Cols</div><div class="m-val">${s.categorical_columns.length}</div></div>
      <div class="metric-box"><div class="m-label">Missing Cells</div><div class="m-val">${s.total_missing}</div></div>
      <div class="metric-box"><div class="m-label">Duplicate Rows</div><div class="m-val">${s.duplicate_rows}</div></div>
    </div>
    <h4>Column Profile</h4>
    <div class="table-wrap" style="margin-bottom:1rem;">
      <table>
        <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Suggested Task</th></tr></thead>
        <tbody>${colRows}</tbody>
      </table>
    </div>
    <h4>Data Preview (First 10 Rows)</h4>
    <div class="table-wrap">
      <table>
        <thead><tr>${previewCols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>${previewRows}</tbody>
      </table>
    </div>
  `;
}

// Dynamic Hyperparameter Forms
function renderClfParams() {
  const algo = $("clfAlgo").value;
  const map = {
    knn: `<div class="form-field"><label>n_neighbors (k)</label><input type="number" id="p_n_neighbors" value="5" min="1" max="50"/></div>
          <div class="form-field"><label>weights</label><select id="p_weights"><option value="uniform">uniform</option><option value="distance">distance</option></select></div>`,
    decision_tree: `<div class="form-field"><label>max_depth (0 = None)</label><input type="number" id="p_max_depth" value="5" min="0" max="30"/></div>
                    <div class="form-field"><label>criterion</label><select id="p_criterion"><option value="gini">gini</option><option value="entropy">entropy</option></select></div>`,
    random_forest: `<div class="form-field"><label>n_estimators</label><input type="number" id="p_n_estimators" value="100" min="10" max="500"/></div>
                    <div class="form-field"><label>max_depth (0 = None)</label><input type="number" id="p_max_depth" value="0" min="0" max="30"/></div>`,
    svm: `<div class="form-field"><label>C (Regularization)</label><input type="number" id="p_C" value="1.0" min="0.01" max="100" step="0.1"/></div>
          <div class="form-field"><label>kernel</label><select id="p_kernel"><option value="rbf">rbf</option><option value="linear">linear</option><option value="poly">poly</option></select></div>`,
    naive_bayes: `<div class="form-field"><label>var_smoothing</label><input type="number" id="p_var_smoothing" value="1e-9" step="1e-9"/></div>`,
    gradient_boosting: `<div class="form-field"><label>n_estimators</label><input type="number" id="p_n_estimators" value="100" min="10" max="400"/></div>
                        <div class="form-field"><label>learning_rate</label><input type="number" id="p_learning_rate" value="0.1" min="0.01" max="1.0" step="0.02"/></div>
                        <div class="form-field"><label>max_depth</label><input type="number" id="p_max_depth" value="3" min="1" max="10"/></div>`,
  };
  $("clfParamsArea").innerHTML = map[algo] || "";
}

function renderRegParams() {
  const algo = $("regAlgo").value;
  const map = {
    linear: `<div class="form-field"><label>Solver</label><input value="Ordinary Least Squares" disabled/></div>`,
    ridge: `<div class="form-field"><label>Alpha (L2)</label><input type="number" id="r_alpha" value="1.0" min="0.001" step="0.1"/></div>`,
    lasso: `<div class="form-field"><label>Alpha (L1)</label><input type="number" id="r_alpha" value="0.1" min="0.001" step="0.05"/></div>`,
    polynomial: `<div class="form-field"><label>Degree (2-4)</label><input type="number" id="r_degree" value="2" min="2" max="4"/></div>
                 <div class="form-field"><label>Ridge Alpha</label><input type="number" id="r_alpha" value="1.0" min="0.01" step="0.1"/></div>`,
    decision_tree: `<div class="form-field"><label>max_depth (0 = None)</label><input type="number" id="r_max_depth" value="5" min="0" max="30"/></div>`,
    random_forest: `<div class="form-field"><label>n_estimators</label><input type="number" id="r_n_estimators" value="100" min="10" max="500"/></div>
                    <div class="form-field"><label>max_depth (0 = None)</label><input type="number" id="r_max_depth" value="0" min="0" max="30"/></div>`,
    svr: `<div class="form-field"><label>C</label><input type="number" id="r_C" value="1.0" min="0.01" step="0.2"/></div>
          <div class="form-field"><label>kernel</label><select id="r_kernel"><option value="rbf">rbf</option><option value="linear">linear</option></select></div>
          <div class="form-field"><label>epsilon</label><input type="number" id="r_epsilon" value="0.1" min="0.01" step="0.05"/></div>`,
  };
  $("regParamsArea").innerHTML = map[algo] || "";
}

function renderCluParams() {
  const algo = $("cluAlgo").value;
  const map = {
    kmeans: `<div class="form-field"><label>Clusters (k)</label><input type="number" id="c_n_clusters" value="3" min="2" max="15"/></div>`,
    hierarchical: `<div class="form-field"><label>Clusters (k)</label><input type="number" id="c_n_clusters" value="3" min="2" max="15"/></div>
                   <div class="form-field"><label>Linkage</label><select id="c_linkage"><option value="ward">ward</option><option value="complete">complete</option><option value="average">average</option></select></div>`,
    dbscan: `<div class="form-field"><label>eps (Neighborhood Radius)</label><input type="number" id="c_eps" value="0.7" min="0.05" step="0.05"/></div>
             <div class="form-field"><label>min_samples</label><input type="number" id="c_min_samples" value="5" min="2" max="50"/></div>`,
  };
  $("cluParamsArea").innerHTML = map[algo] || "";
}

$("clfAlgo").addEventListener("change", renderClfParams);
$("regAlgo").addEventListener("change", renderRegParams);
$("cluAlgo").addEventListener("change", renderCluParams);
renderClfParams();
renderRegParams();
renderCluParams();

function collectPrefixedParams(prefix) {
  const out = {};
  document.querySelectorAll(`[id^="${prefix}"]`).forEach((el) => {
    const key = el.id.slice(prefix.length);
    out[key] = el.value;
  });
  return out;
}

function buildMetricsHtml(pairs) {
  return `<div class="metrics-grid">${pairs
    .map(([label, val]) => `<div class="metric-box"><div class="m-label">${label}</div><div class="m-val">${val ?? "N/A"}</div></div>`)
    .join("")}</div>`;
}

function buildPlotsHtml(plotPairs) {
  const valid = plotPairs.filter(([, src]) => !!src);
  if (!valid.length) return "";
  return `<div class="plot-grid">${valid
    .map(([title, src]) => `<div class="plot-card"><h4>${title}</h4><img src="${src}" alt="${title}" /></div>`)
    .join("")}</div>`;
}

function buildPredictionFormHtml(prefix, featureCols) {
  if (!state.summary) return "";
  const firstRow = state.summary.preview[0] || {};
  const fields = featureCols
    .map((f) => {
      const val = firstRow[f] ?? "";
      return `<div class="form-field"><label>${f}</label><input id="${prefix}_inp_${f}" value="${val}" /></div>`;
    })
    .join("");
  return `
    <div class="card">
      <h3>Live Single-Sample Inference</h3>
      <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">Enter custom feature values (pre-filled from row 1) to predict with the trained pipeline:</p>
      <div class="form-grid">${fields}</div>
      <button id="${prefix}PredictBtn" class="btn btn-secondary" style="margin-top:0.85rem;">Predict on Custom Input</button>
      <div id="${prefix}PredictOut" style="margin-top:0.75rem;"></div>
    </div>
  `;
}

function readSampleInputs(prefix, featureCols) {
  const sample = {};
  featureCols.forEach((f) => {
    sample[f] = $(`${prefix}_inp_${f}`).value;
  });
  return sample;
}

// Preprocessing Preview
$("previewPrepBtn").addEventListener("click", async () => {
  const btn = $("previewPrepBtn");
  setLoading(btn, true, "Running...");
  try {
    const data = await apiPost("/api/preprocessing/preview", {
      task: $("prepTask").value,
      target_col: $("prepTarget").value,
      preprocessing: getPreprocessingConfig(),
    });
    const rowsHtml = data.sample_transformed_rows
      .map((r) => `<tr>${r.slice(0, 12).map((v) => `<td>${v}</td>`).join("")}</tr>`)
      .join("");
    const headHtml = data.transformed_feature_names
      .slice(0, 12)
      .map((h) => `<th>${h}</th>`)
      .join("");

    $("prepPreviewResult").innerHTML = `
      <div class="alert alert-success">${data.leakage_note}</div>
      ${buildMetricsHtml([
        ["Train Rows", data.train_rows],
        ["Test Rows", data.test_rows],
        ["Raw Features", data.raw_feature_count],
        ["Transformed Features", data.transformed_feature_count],
      ])}
      <div class="table-wrap"><table><thead><tr>${headHtml}</tr></thead><tbody>${rowsHtml}</tbody></table></div>
    `;
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

// Supervised Classification
$("trainClfBtn").addEventListener("click", async () => {
  const btn = $("trainClfBtn");
  setLoading(btn, true, "Training...");
  try {
    const data = await apiPost("/api/supervised/train", {
      target_col: $("clfTarget").value,
      feature_cols: getCheckedFeatures("clfFeatures"),
      algorithm: $("clfAlgo").value,
      params: collectPrefixedParams("p_"),
      cv_folds: parseInt($("clfCvFolds").value, 10) || 5,
      preprocessing: getPreprocessingConfig(),
    });
    const m = data.metrics;
    const cvStr = m.cv_mean_accuracy !== null ? `${m.cv_mean_accuracy} ± ${m.cv_std_accuracy}` : "N/A";
    $("clfResults").innerHTML = `
      <div class="card">
        <h3>Evaluation Metrics (${data.train_rows} train / ${data.test_rows} test)</h3>
        ${buildMetricsHtml([
          ["Test Accuracy", m.accuracy],
          ["Precision", m.precision],
          ["Recall", m.recall],
          ["F1 Score", m.f1_score],
          ["ROC-AUC", m.roc_auc],
          [`CV Accuracy (${m.cv_folds_used}-fold)`, cvStr],
        ])}
        ${buildPlotsHtml([
          ["Confusion Matrix", data.plots.confusion_matrix],
          ["ROC Curve", data.plots.roc_curve],
          ["Feature Importance", data.plots.feature_importance],
        ])}
      </div>
      ${buildPredictionFormHtml("clf", data.feature_cols)}
    `;
    $("clfPredictBtn").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/supervised/predict", {
          sample: readSampleInputs("clf", data.feature_cols),
        });
        const probStr = Object.entries(res.probabilities || {})
          .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
          .join(" | ");
        $("clfPredictOut").innerHTML = `<div class="alert alert-info"><strong>Predicted Class:</strong> ${res.predicted_class}${probStr ? `<br/><small>Probabilities: ${probStr}</small>` : ""}</div>`;
      } catch (e) {
        showError(e.message);
      }
    });
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

// Regression
$("trainRegBtn").addEventListener("click", async () => {
  const btn = $("trainRegBtn");
  setLoading(btn, true, "Training...");
  try {
    const data = await apiPost("/api/regression/train", {
      target_col: $("regTarget").value,
      feature_cols: getCheckedFeatures("regFeatures"),
      algorithm: $("regAlgo").value,
      params: collectPrefixedParams("r_"),
      cv_folds: parseInt($("regCvFolds").value, 10) || 5,
      preprocessing: getPreprocessingConfig(),
    });
    const m = data.metrics;
    const cvStr = m.cv_mean_r2 !== null ? `${m.cv_mean_r2} ± ${m.cv_std_r2}` : "N/A";
    $("regResults").innerHTML = `
      <div class="card">
        <h3>Regression Diagnostics (${data.train_rows} train / ${data.test_rows} test)</h3>
        ${buildMetricsHtml([
          ["R² Score", m.r2],
          ["Adjusted R²", m.adjusted_r2],
          ["RMSE", m.rmse],
          ["MAE", m.mae],
          ["MSE", m.mse],
          [`CV R² (${m.cv_folds_used}-fold)`, cvStr],
        ])}
        ${buildPlotsHtml([
          ["Actual vs. Predicted", data.plots.actual_vs_predicted],
          ["Residual Plot", data.plots.residuals],
          ["Coefficients / Importance", data.plots.feature_importance],
        ])}
      </div>
      ${buildPredictionFormHtml("reg", data.feature_cols)}
    `;
    $("regPredictBtn").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/regression/predict", {
          sample: readSampleInputs("reg", data.feature_cols),
        });
        $("regPredictOut").innerHTML = `<div class="alert alert-info"><strong>Predicted ${res.target_col}:</strong> ${res.predicted_value}</div>`;
      } catch (e) {
        showError(e.message);
      }
    });
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

// Logistic Regression Lab
$("trainLogBtn").addEventListener("click", async () => {
  const btn = $("trainLogBtn");
  setLoading(btn, true, "Training...");
  try {
    const threshold = parseFloat($("logThreshold").value) || 0.5;
    const data = await apiPost("/api/logistic/train", {
      target_col: $("logTarget").value,
      feature_cols: getCheckedFeatures("logFeatures"),
      params: {
        C: parseFloat($("logC").value) || 1.0,
        penalty: $("logPenalty").value,
        threshold,
      },
      preprocessing: getPreprocessingConfig(),
    });
    const m = data.metrics;
    const oddsRows = (data.odds_table || [])
      .slice(0, 12)
      .map((r) => `<tr><td>${r.feature}</td><td>${r.coefficient}</td><td>${r.odds_ratio}</td></tr>`)
      .join("");

    const sliderHtml = m.is_binary
      ? `<div style="margin:0.8rem 0;padding:0.75rem;background:#f8fafc;border:1px solid var(--border);border-radius:8px;">
           <label for="liveThreshSlider" style="font-weight:600;font-size:0.86rem;">
             Interactive Decision Threshold: <span id="liveThreshVal">${threshold.toFixed(2)}</span>
           </label>
           <input type="range" id="liveThreshSlider" min="0.05" max="0.95" step="0.05" value="${threshold}" style="width:100%;" />
         </div>`
      : "";

    $("logResults").innerHTML = `
      <div class="card">
        <h3>Logistic Regression Results</h3>
        ${sliderHtml}
        <div id="logMetricsBox">
          ${buildMetricsHtml([
            ["Accuracy", m.accuracy],
            ["Precision", m.precision],
            ["Recall", m.recall],
            ["F1 Score", m.f1_score],
            ["ROC-AUC", m.roc_auc],
            ["Log-Loss", m.log_loss],
          ])}
        </div>
        <div class="plot-grid" id="logPlotsGrid">
          ${data.plots.confusion_matrix ? `<div class="plot-card"><h4>Confusion Matrix</h4><img id="logCmImg" src="${data.plots.confusion_matrix}"/></div>` : ""}
          ${data.plots.sigmoid_curve ? `<div class="plot-card"><h4>Sigmoid Probability Curve</h4><img id="logSigImg" src="${data.plots.sigmoid_curve}"/></div>` : ""}
          ${data.plots.roc_curve ? `<div class="plot-card"><h4>ROC Curve</h4><img src="${data.plots.roc_curve}"/></div>` : ""}
          ${data.plots.precision_recall ? `<div class="plot-card"><h4>Precision-Recall Curve</h4><img src="${data.plots.precision_recall}"/></div>` : ""}
          ${data.plots.coefficients ? `<div class="plot-card"><h4>Log-Odds Coefficients</h4><img src="${data.plots.coefficients}"/></div>` : ""}
        </div>
        ${oddsRows ? `<h4 style="margin-top:1rem;">Odds Ratios (Binary Interpretability)</h4><div class="table-wrap"><table><thead><tr><th>Feature</th><th>Log-Odds Coef</th><th>Odds Ratio e^w</th></tr></thead><tbody>${oddsRows}</tbody></table></div>` : ""}
      </div>
      ${buildPredictionFormHtml("log", data.feature_cols)}
    `;

    if ($("liveThreshSlider")) {
      $("liveThreshSlider").addEventListener("change", async (e) => {
        const val = parseFloat(e.target.value);
        $("liveThreshVal").textContent = val.toFixed(2);
        try {
          const upd = await apiPost("/api/logistic/threshold", { threshold: val });
          if ($("logCmImg")) $("logCmImg").src = upd.confusion_matrix_plot;
          if ($("logSigImg")) $("logSigImg").src = upd.sigmoid_plot;
          const um = upd.metrics;
          $("logMetricsBox").innerHTML = buildMetricsHtml([
            ["Accuracy", um.accuracy],
            ["Precision", um.precision],
            ["Recall", um.recall],
            ["F1 Score", um.f1_score],
            ["ROC-AUC", m.roc_auc],
            ["Threshold", um.threshold],
          ]);
        } catch (err) {
          showError(err.message);
        }
      });
    }

    $("logPredictBtn").addEventListener("click", async () => {
      try {
        const tVal = $("liveThreshSlider") ? parseFloat($("liveThreshSlider").value) : threshold;
        const res = await apiPost("/api/logistic/predict", {
          sample: readSampleInputs("log", data.feature_cols),
          threshold: tVal,
        });
        const probStr = Object.entries(res.probabilities || {})
          .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
          .join(" | ");
        $("logPredictOut").innerHTML = `<div class="alert alert-info"><strong>Predicted Class:</strong> ${res.predicted_class}<br/><small>Probabilities: ${probStr}</small></div>`;
      } catch (e) {
        showError(e.message);
      }
    });
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

// Clustering
$("runCluBtn").addEventListener("click", async () => {
  const btn = $("runCluBtn");
  setLoading(btn, true, "Clustering...");
  try {
    const data = await apiPost("/api/clustering/run", {
      feature_cols: getCheckedFeatures("cluFeatures"),
      algorithm: $("cluAlgo").value,
      params: collectPrefixedParams("c_"),
      preprocessing: getPreprocessingConfig(),
    });
    const m = data.metrics;
    const summaryCols = data.cluster_summary.length ? Object.keys(data.cluster_summary[0]) : [];
    const summaryRows = data.cluster_summary
      .map((r) => `<tr>${summaryCols.map((c) => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`)
      .join("");

    $("cluResults").innerHTML = `
      <div class="card">
        <h3>Clustering Results</h3>
        ${buildMetricsHtml([
          ["Clusters Found", m.clusters_found],
          ["Noise Points", m.noise_points],
          ["Silhouette Score", m.silhouette_score],
          ["Davies-Bouldin", m.davies_bouldin_index],
          ["Calinski-Harabasz", m.calinski_harabasz_index],
          ["Inertia", m.inertia],
        ])}
        ${buildPlotsHtml([
          ["2D PCA Cluster Projection", data.plots.scatter],
          ["Elbow & Silhouette Analysis", data.plots.elbow_silhouette],
          ["Hierarchical Dendrogram", data.plots.dendrogram],
        ])}
        ${summaryRows ? `<h4 style="margin-top:1rem;">Cluster Profile Summary</h4><div class="table-wrap"><table><thead><tr>${summaryCols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${summaryRows}</tbody></table></div>` : ""}
      </div>
    `;
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

// PCA
$("runPcaBtn").addEventListener("click", async () => {
  const btn = $("runPcaBtn");
  setLoading(btn, true, "Computing PCA...");
  try {
    const data = await apiPost("/api/pca/run", {
      feature_cols: getCheckedFeatures("pcaFeatures"),
      n_components: parseInt($("pcaComponents").value, 10) || 2,
      color_col: $("pcaColorCol").value || null,
      preprocessing: getPreprocessingConfig(),
    });
    const m = data.metrics;
    const varRows = data.variance_table
      .map(
        (r) =>
          `<tr><td>${r.component}</td><td>${r.eigenvalue}</td><td>${r.explained_variance_pct}%</td><td>${r.cumulative_variance_pct}%</td></tr>`
      )
      .join("");

    $("pcaResults").innerHTML = `
      <div class="card">
        <h3>PCA Diagnostics</h3>
        ${buildMetricsHtml([
          ["Components Selected", m.n_components_selected],
          ["Original Dimensions", m.original_dimensions],
          ["Variance Retained", m.total_variance_retained_pct + "%"],
          ["Reconstruction MSE", m.reconstruction_mse],
        ])}
        ${buildPlotsHtml([
          ["Scree & Cumulative Variance", data.plots.scree],
          ["2D PCA Projection", data.plots.scatter],
          ["Component Loadings Heatmap", data.plots.loadings],
        ])}
        <h4 style="margin-top:1rem;">Variance Explained Table</h4>
        <div class="table-wrap">
          <table><thead><tr><th>Component</th><th>Eigenvalue</th><th>Explained (%)</th><th>Cumulative (%)</th></tr></thead><tbody>${varRows}</tbody></table>
        </div>
      </div>
    `;
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

// Model Comparison
$("runEvalBtn").addEventListener("click", async () => {
  const btn = $("runEvalBtn");
  setLoading(btn, true, "Benchmarking...");
  try {
    const data = await apiPost("/api/evaluation/compare", {
      task: $("evalTask").value,
      target_col: $("evalTarget").value,
      feature_cols: getCheckedFeatures("evalFeatures"),
      cv_folds: parseInt($("evalCvFolds").value, 10) || 5,
      preprocessing: getPreprocessingConfig(),
    });
    const cols = data.results.length ? Object.keys(data.results[0]).filter((k) => k !== "key") : [];
    const rows = data.results
      .map((r) => `<tr>${cols.map((c) => `<td>${r[c] ?? "N/A"}</td>`).join("")}</tr>`)
      .join("");

    $("evalResults").innerHTML = `
      <div class="card">
        <h3>Benchmark Leaderboard (${data.train_rows} train / ${data.test_rows} test)</h3>
        <div class="alert alert-success">Top Ranked Model: <strong>${data.best_model}</strong></div>
        <div class="table-wrap" style="margin-bottom:1rem;">
          <table><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>
        </div>
        ${buildPlotsHtml([["Model Performance Comparison", data.comparison_plot]])}
      </div>
    `;
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(btn, false);
  }
});

initSampleDatasets();
