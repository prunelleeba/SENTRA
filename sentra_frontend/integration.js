/* Runs one real, parameterized SENTRA pipeline and shares its stages across pages. */
(() => {
  const predictButton = document.getElementById("demoPredict");
  if (!predictButton) return;

  const valueNames = {
    "500": "500 FCFA",
    "1000": "1 000 FCFA",
    "2000": "2 000 FCFA",
    "5000": "5 000 FCFA",
    "10000": "10 000 FCFA",
    "billet non reconnu": "Billet non reconnu",
  };
  const controls = {
    max_image_side: "paramMaxSide",
    orb_nfeatures: "paramFeatures",
    orb_scale_factor: "paramScale",
    orb_nlevels: "paramLevels",
    ratio_test: "paramRatio",
    min_matches: "paramMinMatches",
    ransac_reprojection_threshold: "paramRansac",
    rejection_threshold: "paramThreshold",
  };
  const outputIds = {
    paramMaxSide: "valueMaxSide",
    paramFeatures: "valueFeatures",
    paramScale: "valueScale",
    paramLevels: "valueLevels",
    paramRatio: "valueRatio",
    paramMinMatches: "valueMinMatches",
    paramRansac: "valueRansac",
    paramThreshold: "valueThreshold",
  };
  const session = { count: 0, accepted: 0, rejected: 0, totalMs: 0 };
  let benchmark = null;
  const fileInput = document.getElementById("fileInput");
  const dropZone = document.getElementById("dropZone");
  const resultBox = document.getElementById("resultBox");
  let selectedFile = null;
  let hasRun = false;
  let debounceTimer = null;
  let analysisRunId = 0;

  function readParameters() {
    const result = {};
    for (const [name, id] of Object.entries(controls)) {
      const element = document.getElementById(id);
      result[name] = name.includes("ratio") || name.includes("scale") || name.includes("reprojection")
        ? Number(element.value) : Number.parseInt(element.value, 10);
    }
    return result;
  }

  function updateParameterLabels() {
    for (const [controlId, outputId] of Object.entries(outputIds)) {
      const control = document.getElementById(controlId);
      const output = document.getElementById(outputId);
      if (!control || !output) continue;
      const value = Number(control.value);
      const formatted = controlId === "paramMaxSide" ? `${value.toLocaleString("fr-FR")} px`
        : controlId === "paramFeatures" ? value.toLocaleString("fr-FR")
        : controlId === "paramScale" || controlId === "paramRatio" ? value.toFixed(2).replace(".", ",")
        : controlId === "paramRansac" ? `${value.toLocaleString("fr-FR")} px`
        : controlId === "paramThreshold" ? `${value.toLocaleString("fr-FR")} inliers`
        : String(value);
      output.textContent = formatted;
    }
    const p = readParameters();
    document.getElementById("orbFeaturesSetting").textContent = p.orb_nfeatures.toLocaleString("fr-FR");
    document.getElementById("orbRatioSetting").textContent = p.ratio_test.toFixed(2).replace(".", ",");
    document.getElementById("orbRansacSetting").textContent = `${p.ransac_reprojection_threshold} px`;
    document.getElementById("orbThreshold").textContent = p.rejection_threshold;
  }

  function setImage(containerId, src, alt) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const image = document.createElement("img");
    image.src = src;
    image.alt = alt;
    container.replaceChildren(image);
  }

  function showMessage(message, isError = false) {
    resultBox.replaceChildren();
    const heading = document.createElement("div");
    heading.className = "eyebrow";
    heading.textContent = isError ? "Analyse impossible" : "Résultat de reconnaissance";
    const body = document.createElement("p");
    body.className = "muted";
    body.textContent = message;
    resultBox.append(heading, body);
  }

  function updateSession(data) {
    session.count += 1;
    if (data.value === "billet non reconnu") session.rejected += 1;
    else session.accepted += 1;
    session.totalMs += data.time_ms;
    document.getElementById("sessionCount").textContent = session.count;
    document.getElementById("sessionAccepted").textContent = session.accepted;
    document.getElementById("sessionRejected").textContent = session.rejected;
    document.getElementById("sessionMeanTime").textContent = `${(session.totalMs / session.count).toFixed(0)} ms`;
  }

  const percent = value => value == null ? "—" : `${(100 * value).toFixed(1).replace(".", ",")} %`;
  const countFor = (metric, count) => metric == null ? 0 : Math.round(metric * count);
  const put = (id, text) => {
    const node = document.getElementById(id);
    if (node) node.textContent = text;
  };

  function drawConfusion(matrix) {
    const host = document.getElementById("confusionHeatmap");
    const actualLabels = [["500", "500"], ["1000", "1 000"], ["2000", "2 000"],
      ["5000", "5 000"], ["10000", "10 000"], ["autres", "Aucun"]];
    const predictedLabels = [["500", "500"], ["1000", "1k"], ["2000", "2k"],
      ["5000", "5k"], ["10000", "10k"], ["billet non reconnu", "Non reconnu"]];
    host.replaceChildren();
    const add = (text, className) => {
      const cell = document.createElement("div");
      cell.textContent = text;
      if (className) cell.className = className;
      host.appendChild(cell);
    };
    add("Réel ↓ / Prédit →", "head");
    predictedLabels.forEach(([, label]) => add(label, "head"));
    for (const [actual, label] of actualLabels) {
      add(label, "rowhead");
      for (const [predicted] of predictedLabels) {
        const value = matrix?.[actual]?.[predicted] || 0;
        add(String(value), value ? "" : "na");
      }
    }
  }

  function applyBenchmark(data) {
    benchmark = data;
    const val = data.metrics.validation;
    const test = data.metrics.test;
    const testCorrect = countFor(test.global_accuracy, test.count);
    const testBillsCorrect = countFor(test.bill_accuracy, test.bill_count);
    const valNegativeRejects = countFor(val.correct_rejection_rate, val.negative_count);
    const testNegativeRejects = countFor(test.correct_rejection_rate, test.negative_count);
    const testBillRejects = countFor(test.false_rejection_rate, test.bill_count);
    const testBillConfusions = Math.max(0, test.bill_count - testBillsCorrect - testBillRejects);
    const testFalseAccepts = Math.max(0, test.negative_count - testNegativeRejects);
    const threshold = test.rejection_threshold_inliers;

    put("overviewGlobal", percent(test.global_accuracy));
    put("overviewGlobalCount", `${testCorrect} prédictions correctes / ${test.count} photos`);
    put("overviewReject", percent(test.correct_rejection_rate));
    put("overviewRejectCount", `${testNegativeRejects} images sans billet rejetées / ${test.negative_count}`);
    put("overviewTime", `${(test.mean_time_ms / 1000).toFixed(3).replace(".", ",")} s`);
    put("overviewBillAccuracy", percent(test.bill_accuracy));
    put("overviewFalseReject", percent(test.false_rejection_rate));
    put("overviewThreshold", `${threshold ?? "non calibré"} inliers`);
    put("overviewValidationTime", `${Math.round(val.mean_time_ms)} ms`);
    put("overviewRunId", `Dernier benchmark : ${data.run_id}`);
    put("overviewTakeaway", `L'exactitude billets est de ${percent(test.bill_accuracy)} ; le faux rejet atteint ${percent(test.false_rejection_rate)} sur ${test.bill_count} billets du test.`);

    put("metricGlobalTest", percent(test.global_accuracy));
    put("metricGlobalTestCount", `${testCorrect} / ${test.count} images`);
    put("metricBillTest", percent(test.bill_accuracy));
    put("metricBillTestCount", `${testBillsCorrect} / ${test.bill_count} billets`);
    put("metricRejectTest", percent(test.correct_rejection_rate));
    put("metricRejectTestCount", `${testNegativeRejects} / ${test.negative_count} sans billet`);
    put("metricFalseRejectTest", percent(test.false_rejection_rate));
    put("metricFalseRejectTestCount", `${testBillRejects} / ${test.bill_count} billets`);
    put("benchmarkRunLabel", `Exécution ${data.run_id} · seuil calibré sur validation : ${threshold ?? "indisponible"} inliers`);

    const deltas = {
      global: (test.global_accuracy - val.global_accuracy) * 100,
      bill: (test.bill_accuracy - val.bill_accuracy) * 100,
      reject: (test.correct_rejection_rate - val.correct_rejection_rate) * 100,
      falseReject: (test.false_rejection_rate - val.false_rejection_rate) * 100,
      time: test.mean_time_ms - val.mean_time_ms,
    };
    const signed = (value, unit) => `${value > 0 ? "+" : "−"}${Math.abs(value).toFixed(1).replace(".", ",")}${unit}`;
    put("tableGlobalValidation", percent(val.global_accuracy)); put("tableGlobalTest", percent(test.global_accuracy)); put("tableGlobalDelta", signed(deltas.global, " pts"));
    put("tableBillValidation", percent(val.bill_accuracy)); put("tableBillTest", percent(test.bill_accuracy)); put("tableBillDelta", signed(deltas.bill, " pts"));
    put("tableRejectValidation", percent(val.correct_rejection_rate)); put("tableRejectTest", percent(test.correct_rejection_rate)); put("tableRejectDelta", signed(deltas.reject, " pts"));
    put("tableFalseRejectValidation", percent(val.false_rejection_rate)); put("tableFalseRejectTest", percent(test.false_rejection_rate)); put("tableFalseRejectDelta", signed(deltas.falseReject, " pts"));
    put("tableTimeValidation", `${Math.round(val.mean_time_ms)} ms`); put("tableTimeTest", `${Math.round(test.mean_time_ms)} ms`); put("tableTimeDelta", `${deltas.time > 0 ? "+" : "−"}${Math.abs(Math.round(deltas.time))} ms`);

    const setBar = (id, numerator, denominator) => {
      const bar = document.getElementById(id);
      if (bar) bar.style.width = `${denominator ? 100 * numerator / denominator : 0}%`;
    };
    put("errorRecognizedCount", `${testBillsCorrect}/${test.bill_count}`);
    put("errorRejectedCount", `${testBillRejects}/${test.bill_count}`);
    put("errorConfusedCount", `${testBillConfusions}/${test.bill_count}`);
    put("errorNegativeRejectCount", `${testNegativeRejects}/${test.negative_count}`);
    put("errorFalseAcceptCount", `${testFalseAccepts}/${test.negative_count}`);
    setBar("errorRecognizedBar", testBillsCorrect, test.bill_count);
    setBar("errorRejectedBar", testBillRejects, test.bill_count);
    setBar("errorConfusedBar", testBillConfusions, test.bill_count);
    setBar("errorNegativeRejectBar", testNegativeRejects, test.negative_count);
    setBar("errorFalseAcceptBar", testFalseAccepts, test.negative_count);
    put("confusionNote", `${testFalseAccepts} photo(s) sans billet acceptée(s) ; ${testBillRejects} billet(s) rejeté(s) et ${testBillConfusions} confusion(s) entre valeurs.`);
    put("errorDiagnosis", `Le seuil de ${threshold ?? "non calibré"} inliers rejette ${testBillRejects}/${test.bill_count} billets, en confond ${testBillConfusions}/${test.bill_count} et accepte à tort ${testFalseAccepts}/${test.negative_count} images sans billet.`);
    put("reportInterpretation", currentInterpretation());
    drawConfusion(data.confusion_matrix);

    window.sentraBenchmarkRows = [
      ["Accuracy globale", val.global_accuracy * 100, test.global_accuracy * 100],
      ["Accuracy billets", val.bill_accuracy * 100, test.bill_accuracy * 100],
      ["Rejet correct", val.correct_rejection_rate * 100, test.correct_rejection_rate * 100],
      ["Faux rejet", val.false_rejection_rate * 100, test.false_rejection_rate * 100],
    ];
    if (typeof window.drawCharts === "function") window.drawCharts();
  }

  function adoptBenchmarkParameters(config) {
    if (!config) return;
    const configNames = {
      max_image_side: "paramMaxSide",
      orb_nfeatures: "paramFeatures",
      orb_scale_factor: "paramScale",
      orb_nlevels: "paramLevels",
      ratio_test: "paramRatio",
      min_matches: "paramMinMatches",
      ransac_reprojection_threshold: "paramRansac",
      rejection_threshold: "paramThreshold",
    };
    for (const [name, id] of Object.entries(configNames)) {
      const control = document.getElementById(id);
      const value = config[name];
      if (control && name === "rejection_threshold" && value == null) {
        control.value = 0;
        continue;
      }
      if (control && value != null && Number(value) >= Number(control.min) && Number(value) <= Number(control.max)) {
        control.value = value;
      }
    }
    updateParameterLabels();
  }

  async function refreshMetrics(adoptParameters = false, silent = false) {
    try {
      const response = await fetch("/api/metrics", { cache: "no-store" });
      const data = await response.json();
      if (!response.ok || !data.ok) throw new Error(data.error || "Métriques indisponibles.");
      if (adoptParameters) adoptBenchmarkParameters(data.config);
      applyBenchmark(data);
      return data;
    } catch (error) {
      if (!silent) showToast(error.message || "Impossible de charger les métriques enregistrées.");
      return null;
    }
  }

  function currentInterpretation() {
    if (!benchmark) return "Aucun benchmark complet n'est encore disponible.";
    const val = benchmark.metrics.validation;
    const test = benchmark.metrics.test;
    const fmt = value => value == null ? "non calculée" : `${(100 * value).toFixed(1).replace(".", ",")} %`;
    const rejectedBills = countFor(test.false_rejection_rate, test.bill_count);
    const acceptedNegatives = test.negative_count - countFor(test.correct_rejection_rate, test.negative_count);
    return `Sur l'ensemble de test de ${test.count} photographies, la baseline ORB obtient une exactitude globale de ${fmt(test.global_accuracy)}. ` +
      `L'exactitude sur les ${test.bill_count} images contenant un billet est de ${fmt(test.bill_accuracy)}, tandis que ` +
      `${fmt(test.correct_rejection_rate)} des ${test.negative_count} images sans billet sont correctement rejetées. ` +
      `Le taux de faux rejet des billets atteint ${fmt(test.false_rejection_rate)} (${rejectedBills} billets). ` +
      `Le temps moyen mesuré est de ${Math.round(test.mean_time_ms)} ms par photo. ` +
      `${acceptedNegatives} image(s) sans billet ont été acceptées à tort. ` +
      `Le seuil de ${test.rejection_threshold_inliers ?? "non calibré"} inliers a été choisi à partir de la validation ` +
      `(exactitude globale validation : ${fmt(val.global_accuracy)}).`;
  }

  function exportMetricsCSV() {
    if (!benchmark) {
      showToast("Aucun benchmark complet à exporter.");
      return;
    }
    const val = benchmark.metrics.validation;
    const test = benchmark.metrics.test;
    const rows = [
      ["Indicateur", "Validation", "Test"],
      ["Effectif total", val.count, test.count],
      ["Billets", val.bill_count, test.bill_count],
      ["Sans billet", val.negative_count, test.negative_count],
      ["Exactitude globale (%)", val.global_accuracy == null ? "" : (100 * val.global_accuracy).toFixed(1), test.global_accuracy == null ? "" : (100 * test.global_accuracy).toFixed(1)],
      ["Exactitude billets (%)", val.bill_accuracy == null ? "" : (100 * val.bill_accuracy).toFixed(1), test.bill_accuracy == null ? "" : (100 * test.bill_accuracy).toFixed(1)],
      ["Rejet correct sans billet (%)", val.correct_rejection_rate == null ? "" : (100 * val.correct_rejection_rate).toFixed(1), test.correct_rejection_rate == null ? "" : (100 * test.correct_rejection_rate).toFixed(1)],
      ["Faux rejet billets (%)", val.false_rejection_rate == null ? "" : (100 * val.false_rejection_rate).toFixed(1), test.false_rejection_rate == null ? "" : (100 * test.false_rejection_rate).toFixed(1)],
      ["Temps moyen (ms)", val.mean_time_ms, test.mean_time_ms],
      ["Seuil rejet (inliers)", val.rejection_threshold_inliers ?? "", test.rejection_threshold_inliers ?? ""],
    ];
    const csv = rows.map(row => row.map(value => `"${String(value).replaceAll('"', '""')}"`).join(";")).join("\r\n");
    const blob = new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `sentra_metriques_${benchmark.run_id}.csv`;
    link.click();
    URL.revokeObjectURL(url);
    showToast("CSV du dernier benchmark généré.");
  }

  async function copyCurrentInterpretation() {
    try {
      await navigator.clipboard.writeText(currentInterpretation());
      showToast("Paragraphe copié.");
    } catch (_error) {
      showToast("Copie non disponible dans ce navigateur.");
    }
  }

  async function runBenchmark() {
    const button = document.getElementById("runBenchmark");
    const status = document.getElementById("experimentStatus");
    const controlsToDisable = Object.values(controls).map(id => document.getElementById(id));
    button.disabled = true;
    button.textContent = "Évaluation en cours…";
    controlsToDisable.forEach(control => { control.disabled = true; });
    status.textContent = "Validation puis test en cours…";
    try {
      const response = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ parameters: readParameters() }),
      });
      const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || "Évaluation impossible.");
      const calibrated = result.calibration?.threshold;
      document.getElementById("paramThreshold").value = calibrated ?? 0;
      updateParameterLabels();
      await refreshMetrics(false, true);
      status.textContent = `Benchmark terminé · seuil ${calibrated ?? "non calibré"} inliers`;
      status.className = "tag";
      showToast("Validation et test recalculés avec les paramètres courants.");
      if (hasRun && selectedFile) await runAnalysis();
    } catch (error) {
      status.textContent = "Échec du benchmark";
      status.className = "tag danger";
      showToast(error.message || "Impossible de recalculer le benchmark.");
    } finally {
      button.disabled = false;
      button.textContent = "Recalculer validation/test";
      controlsToDisable.forEach(control => { control.disabled = false; });
    }
  }

  function displayAnalysis(data) {
    const shownValue = valueNames[data.value] || data.value;
    resultBox.replaceChildren();
    const heading = document.createElement("div");
    heading.className = "eyebrow";
    heading.textContent = "Résultat de reconnaissance";
    const value = document.createElement("div");
    value.className = "result-value";
    value.style.margin = "8px 0";
    value.textContent = shownValue;
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = `Candidat : ${valueNames[data.candidate_value] || "aucun"} · seuil : ${data.threshold} inliers.`;
    resultBox.append(heading, value, note);

    document.getElementById("rInliers").textContent = `${data.score} inliers`;
    document.getElementById("rTime").textContent = `${data.time_ms} ms`;
    document.getElementById("rClass").textContent = valueNames[data.candidate_value] || "—";
    const stageImages = data.preview_images;
    setImage("labGray", stageImages.grayscale, "Image convertie en niveaux de gris et redimensionnée par OpenCV");
    setImage("labKeypoints", stageImages.keypoints, "Points caractéristiques détectés par ORB");
    setImage("labMatches", stageImages.matches, "Correspondances retenues par le ratio de Lowe avec la meilleure référence");
    setImage("labInliers", stageImages.inliers, "Correspondances vérifiées par RANSAC");
    document.getElementById("labOriginalSize").textContent = `Dimensions originales : ${data.original_size.width} × ${data.original_size.height} px`;
    document.getElementById("labProcessedSize").textContent = `Dimensions préparées : ${data.processed_size.width} × ${data.processed_size.height} px`;
    document.getElementById("labKeypointCount").textContent = data.keypoint_count;
    document.getElementById("labDescriptorCount").textContent = data.descriptor_count;
    document.getElementById("labDescriptorWidth").textContent = data.descriptor_width_bytes;
    document.getElementById("labMatchCount").textContent = data.good_match_count;
    document.getElementById("labReference").textContent = data.best_reference || "aucune";
    document.getElementById("labInlierCount").textContent = data.inlier_count;
    document.getElementById("labOutlierCount").textContent = data.outlier_count;
    document.getElementById("labScore").textContent = `${data.score} inliers`;
    document.getElementById("labThreshold").textContent = `${data.threshold} inliers`;
    document.getElementById("labStatus").textContent = "Pipeline exécuté";
    document.getElementById("orbKeypointCount").textContent = data.keypoint_count;
    document.getElementById("orbMatchCount").textContent = data.good_match_count;
    document.getElementById("orbInlierCount").textContent = data.inlier_count;
    document.getElementById("orbScore").textContent = data.score;
    document.getElementById("orbThreshold").textContent = data.threshold;
    document.getElementById("orbScoreProgress").style.width = `${data.threshold > 0 ? Math.min(100, data.score / data.threshold * 100) : 100}%`;
    updateSession(data);
  }

  async function runAnalysis() {
    if (!selectedFile) {
      showToast("Choisis une photo dans Reconnaissance.");
      return;
    }
    predictButton.disabled = true;
    const requestId = ++analysisRunId;
    predictButton.textContent = "Pipeline en cours…";
    document.getElementById("labStatus").textContent = "Calcul OpenCV en cours…";
    showMessage("Préparation, ORB, appariement et vérification géométrique en cours.");
    try {
      const form = new FormData();
      form.append("image", selectedFile, selectedFile.name);
      form.append("parameters", JSON.stringify(readParameters()));
      const response = await fetch("/api/predict", { method: "POST", body: form });
      const data = await response.json();
      if (requestId !== analysisRunId) return;
      if (!response.ok || !data.ok) throw new Error(data.error || "Le serveur a refusé l’image.");
      displayAnalysis(data);
      showToast("Pipeline terminé ; les étapes sont visibles dans le Laboratoire et Analyse ORB.");
    } catch (error) {
      if (requestId !== analysisRunId) return;
      showMessage(error.message || "Impossible de contacter le backend Flask.", true);
      document.getElementById("labStatus").textContent = "Échec de l'analyse";
      showToast(error.message || "Erreur de connexion au backend.");
    } finally {
      if (requestId === analysisRunId) {
        predictButton.disabled = false;
        predictButton.textContent = "Relancer le pipeline";
      }
    }
  }

  function clearStages() {
    analysisRunId += 1;
    const placeholders = {
      labOriginal: "Choisissez une photo dans Reconnaissance.",
      labGray: "L'image préparée apparaîtra après l'analyse.",
      labKeypoints: "Les points ORB apparaîtront après l'analyse.",
      labMatches: "Les appariements apparaîtront après l'analyse.",
      labInliers: "Les inliers apparaîtront après l'analyse.",
    };
    for (const [id, text] of Object.entries(placeholders)) {
      const node = document.getElementById(id);
      const placeholder = document.createElement("div");
      placeholder.className = "stage-placeholder";
      placeholder.textContent = text;
      node.replaceChildren(placeholder);
    }
    selectedFile = null;
    ["labOriginalSize", "labProcessedSize"].forEach(id => { document.getElementById(id).textContent = "Dimensions : —"; });
    ["labKeypointCount", "labDescriptorCount", "labDescriptorWidth", "labMatchCount", "labReference", "labInlierCount", "labOutlierCount", "labScore", "labThreshold",
      "orbKeypointCount", "orbMatchCount", "orbInlierCount", "orbScore"].forEach(id => { document.getElementById(id).textContent = "—"; });
    document.getElementById("labStatus").textContent = "En attente d'une analyse";
    document.getElementById("orbScoreProgress").style.width = "0%";
    document.getElementById("sessionCount").textContent = "0";
    document.getElementById("sessionAccepted").textContent = "0";
    document.getElementById("sessionRejected").textContent = "0";
    document.getElementById("sessionMeanTime").textContent = "—";
    session.count = session.accepted = session.rejected = session.totalMs = 0;
    hasRun = false;
    predictButton.disabled = false;
    predictButton.textContent = "Lancer la reconnaissance";
  }

  fileInput.addEventListener("change", () => {
    analysisRunId += 1;
    selectedFile = fileInput.files[0] || null;
    hasRun = false;
    predictButton.disabled = false;
    predictButton.textContent = "Lancer la reconnaissance";
    if (selectedFile) document.getElementById("labStatus").textContent = "Nouvelle photo prête";
  });
  dropZone.addEventListener("drop", event => {
    analysisRunId += 1;
    selectedFile = event.dataTransfer.files[0] || null;
    hasRun = false;
    predictButton.disabled = false;
    predictButton.textContent = "Lancer la reconnaissance";
  });
  document.getElementById("clearUpload").addEventListener("click", clearStages);
  predictButton.addEventListener("click", () => { hasRun = true; runAnalysis(); });
  document.getElementById("runBenchmark").addEventListener("click", runBenchmark);
  window.refreshMetrics = () => refreshMetrics(false, false);
  window.downloadCSV = exportMetricsCSV;
  window.copyInterpretation = copyCurrentInterpretation;

  for (const id of Object.values(controls)) {
    const input = document.getElementById(id);
    input.addEventListener("input", () => {
      updateParameterLabels();
      const status = document.getElementById("experimentStatus");
      status.textContent = "Paramètres ajustés pour la session";
      status.className = "tag warn";
      if (!selectedFile || !hasRun) return;
      document.getElementById("labStatus").textContent = "Paramètre modifié · recalcul en attente";
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(runAnalysis, 650);
    });
  }
  updateParameterLabels();
  refreshMetrics(true, true);
})();
