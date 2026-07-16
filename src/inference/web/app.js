import { $, element, icon, formatName, formatScore, checkFile, download, onDrop } from "./ui.js";
import { setupBatch } from "./batch.js";

const viewer = $("stage"),
  image = $("photo"),
  surface = $("canvas");
let model,
  current,
  request,
  recent = [],
  sampleLabels = {},
  initialized = false;
let zoom = 1,
  x = 0,
  y = 0,
  drag;

function route() {
  const sections = ["analysis", "batch", "history", "model"];
  const page = sections.find((name) => location.hash === "#" + name) || "analysis";
  for (const name of sections) $(name).hidden = page !== name;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (page === "history") showHistory();
  document.title = "DermaLens · " + $(page).querySelector("h1").textContent;
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
for (const btn of document.querySelectorAll("[data-help]")) btn.onclick = () => $("help").showModal();
$("close").onclick = () => $("help").close();

function notify(text) {
  $("notice").hidden = !text;
  $("notice").textContent = text;
}

function pending(title, hint, busy = false) {
  $("pending").hidden = false;
  $("pending").classList.toggle("busy", busy);
  $("message").textContent = title;
  $("hint").textContent = hint;
  $("scored").hidden = true;
  $("download").disabled = true;
  $("heatmap").disabled = true;
}

function clearViewer() {
  request?.abort();
  if (current && !recent.includes(current)) URL.revokeObjectURL(current.url);
  current = null;
  image.removeAttribute("src");
  $("browse").hidden = false;
  surface.hidden = $("image-tools").hidden = $("file-row").hidden = true;
  notify("");
  selectSample(null);
  toggleMap(false);
  setZoom(1);
  if (model) pending("Waiting for image", "Choose an image to see the class scores.");
  else
    pending("No model loaded", "Train a model or set MODEL_PATH to a checkpoint, then restart the app.");
}
$("remove").onclick = clearViewer;

function selectSample(name) {
  for (const button of $("examples").children) {
    button.setAttribute("aria-pressed", button.dataset.name === name);
  }
}

function present(entry) {
  current = entry;
  image.src = entry.url;
  $("browse").hidden = true;
  surface.hidden = $("image-tools").hidden = $("file-row").hidden = false;
  $("filename").textContent = entry.name;
  $("dimensions").textContent = entry.width + " × " + entry.height + " px";
  $("sample-tag").hidden = !entry.sample;
  selectSample(entry.sample ? entry.name : null);
  setZoom(1);
  toggleMap(false);
  if (entry.result) showScores(entry);
}

function showScores(entry) {
  const result = entry.result;
  $("pending").hidden = true;
  $("scored").hidden = false;
  $("prediction").textContent = formatName(result.class);
  $("percent").textContent = formatScore(result.confidence);
  $("ring").style.setProperty("--score", result.confidence * 100 + "%");
  $("scores").replaceChildren();
  const sorted = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);
  for (const [label, value] of sorted) {
    const li = element("li"),
      row = element("div"),
      track = element("div"),
      bar = element("span");
    row.className = "row";
    track.className = "track";
    row.append(element("span", formatName(label)), element("strong", formatScore(value)));
    bar.style.width = value * 100 + "%";
    track.append(bar);
    li.append(row, track);
    $("scores").append(li);
  }
  $("reference").hidden = !entry.reference;
  if (entry.reference) {
    const match = result.class === entry.reference;
    $("reference").classList.toggle("mismatch", !match);
    $("reference").replaceChildren(
      icon(match ? "check" : "info"),
      (match ? "Matches dataset label" : "Different dataset label") +
        " · " +
        formatName(entry.reference),
    );
  }
  const votes = result.view_predictions || [];
  const agreement = votes.filter((label) => label === result.class).length;
  $("views").hidden = votes.length < 2;
  if (!$("views").hidden) {
    $("views").open = false;
    $("views").querySelector("summary").textContent =
      agreement + " of " + votes.length + " views match the top prediction";
    const dl = $("views").querySelector("dl");
    dl.replaceChildren();
    const labels = ["Original", "Horizontal flip", "Vertical flip", "Both flips"];
    votes.forEach((label, i) => dl.append(element("dt", labels[i]), element("dd", formatName(label))));
  }
  const warnings = [];
  if (!result.threshold_met) warnings.push("Top score below " + formatScore(result.threshold) + ".");
  if (result.review_reasons?.includes("view_disagreement"))
    warnings.push("Flipping the image changed the leading class.");
  $("caution").hidden = !warnings.length;
  $("caution").textContent = warnings.join(" ");
  $("download").disabled = false;
  $("heatmap").disabled = !result.heatmap;
  if (result.heatmap) drawHeatmap(result.heatmap, entry.width, entry.height);
}

// Interpolate the low-resolution Grad-CAM grid over the same image bounds as the preview.
function drawHeatmap(values, width, height) {
  const grid = element("canvas"),
    map = $("map");
  grid.width = values[0].length;
  grid.height = values.length;
  const ctx = grid.getContext("2d");
  values.forEach((row, i) =>
    row.forEach((v, j) => {
      ctx.fillStyle = "hsla(" + (235 - (235 * v) / 255) + ",100%,50%," + (0.35 + (0.65 * v) / 255) + ")";
      ctx.fillRect(j, i, 1, 1);
    }),
  );
  const scale = Math.min(1, 1200 / Math.max(width, height));
  map.width = Math.max(1, Math.round(width * scale));
  map.height = Math.max(1, Math.round(height * scale));
  const scaled = map.getContext("2d");
  scaled.imageSmoothingQuality = "high";
  scaled.drawImage(grid, 0, 0, map.width, map.height);
}

function toggleMap(show) {
  $("map").hidden = $("cam-note").hidden = !show;
  $("original").setAttribute("aria-pressed", !show);
  $("heatmap").setAttribute("aria-pressed", show);
}
$("original").onclick = () => toggleMap(false);
$("heatmap").onclick = () => toggleMap(true);

async function analyze(file, sampleName) {
  if (!initialized) return;
  clearViewer();
  request = new AbortController();
  const { signal } = request;
  let url;
  try {
    if (sampleName) {
      const response = await fetch("/samples/" + sampleName, { signal });
      if (!response.ok) throw Error("This sample is unavailable.");
      file = await response.blob();
    }
    if (signal.aborted) return;
    checkFile(file);
    const preview = new Image();
    url = URL.createObjectURL(file);
    preview.src = url;
    await preview.decode();
    if (signal.aborted) return;
    const width = preview.naturalWidth,
      height = preview.naturalHeight;
    if (width * height > 16000000) throw Error("Choose an image up to 16 megapixels.");
    const entry = {
      url,
      name: sampleName || file.name,
      sample: !!sampleName,
      reference: sampleName ? sampleLabels[sampleName] : undefined,
      width,
      height,
      time: new Date(),
    };
    present(entry);
    if (!model) return;
    pending("Analyzing image", "Calculating class scores and Grad-CAM…", true);
    const body = new FormData();
    body.append("file", file, "image");
    const response = await fetch("/predict?explain=true", { method: "POST", body, signal });
    const data = await response.json();
    if (signal.aborted) return;
    if (!response.ok) throw Error(data.detail || "Analysis failed.");
    entry.result = data.result;
    showScores(entry);
    recent.unshift(entry);
    if (recent.length > 20) URL.revokeObjectURL(recent.pop().url);
    if (!$("history").hidden) showHistory();
  } catch (error) {
    if (signal.aborted) return;
    const detail =
      error.name === "EncodingError" ? "The browser could not read this image." : error.message;
    notify(detail);
    if (model) pending("Analysis unavailable", "Try a different image or check the server.");
  } finally {
    if (url && current?.url !== url) URL.revokeObjectURL(url);
  }
}

$("upload").onclick = $("browse").onclick = () => $("file").click();
let startBatch;
function handleFiles(files) {
  if (files.length === 1) analyze(files[0]);
  if (files.length > 1) {
    if (!startBatch) return notify("Batch review requires a loaded model.");
    location.hash = "batch";
    startBatch(files);
  }
}
$("file").onchange = (event) => {
  handleFiles(Array.from(event.target.files));
  event.target.value = "";
};
onDrop(viewer, handleFiles);

function setZoom(next, tx = 0, ty = 0) {
  zoom = Math.min(4, Math.max(1, next));
  const limitX = (viewer.clientWidth * (zoom - 1)) / 2;
  const limitY = (viewer.clientHeight * (zoom - 1)) / 2;
  x = Math.min(limitX, Math.max(-limitX, tx));
  y = Math.min(limitY, Math.max(-limitY, ty));
  surface.style.transform = "translate(" + x + "px," + y + "px) scale(" + zoom + ")";
  surface.classList.toggle("magnified", zoom > 1);
  $("reset").textContent = Math.round(zoom * 100) + "%";
  $("minus").disabled = zoom === 1;
  $("plus").disabled = zoom === 4;
}
$("minus").onclick = () => setZoom(zoom - 0.25, x, y);
$("plus").onclick = () => setZoom(zoom + 0.25, x, y);
$("reset").onclick = () => setZoom(1);
surface.onpointerdown = (e) => {
  if (zoom === 1) return;
  surface.setPointerCapture(e.pointerId);
  drag = [e.clientX - x, e.clientY - y];
};
surface.onpointermove = (e) => {
  if (drag) setZoom(zoom, e.clientX - drag[0], e.clientY - drag[1]);
};
surface.onlostpointercapture = () => {
  drag = null;
};
$("expand").onclick = () => {
  const open = viewer.classList.toggle("large");
  $("expand").replaceChildren(icon(open ? "close" : "expand"));
  $("expand").setAttribute("aria-label", open ? "Exit viewer" : "Expand viewer");
  for (const el of document.querySelectorAll("header, .page-title, .results, .viewer > :not(#stage)"))
    el.inert = open;
  setZoom(1);
  viewer.focus();
};
viewer.onkeydown = (e) => {
  if (e.key === "Escape" && viewer.classList.contains("large")) $("expand").click();
  if (e.key === "+" || e.key === "=") $("plus").click();
  if (e.key === "-") $("minus").click();
};

$("download").onclick = () => {
  const { url, ...report } = current;
  const file = new Blob(
    [
      JSON.stringify(
        {
          ...report,
          model,
          intended_use: "Research only. Not a diagnosis.",
        },
        null,
        2,
      ),
    ],
    { type: "application/json" },
  );
  download(file, "json");
};

function showHistory() {
  $("entries").replaceChildren();
  $("clear").disabled = recent.length === 0;
  if (!recent.length) $("entries").append(element("p", "No analyses in this session yet."));
  for (const entry of recent) {
    const row = element("button"),
      thumb = new Image(),
      name = element("span", entry.name);
    thumb.src = entry.url;
    thumb.alt = "";
    name.append(element("small", entry.time.toLocaleTimeString()));
    row.append(
      thumb,
      name,
      element("strong", formatName(entry.result.class)),
      element("b", formatScore(entry.result.confidence)),
      icon("arrow"),
    );
    row.onclick = () => {
      clearViewer();
      present(entry);
      location.hash = "analysis";
    };
    $("entries").append(row);
  }
}
$("clear").onclick = () => {
  clearViewer();
  recent.forEach((entry) => URL.revokeObjectURL(entry.url));
  recent = [];
  showHistory();
};

function comparison(details, evaluation) {
  const base = evaluation.baseline;
  if (!base) return;
  const intervals = evaluation.intervals?.paired_change;
  const panel = element("details"),
    scroll = element("div"),
    table = element("table");
  panel.id = "comparison";
  scroll.className = "table-scroll";
  const descriptor = [
    base.architecture.replace(/^resnet/, "ResNet-"),
    base.epoch && "epoch " + base.epoch,
    base.tta ? "four views" : "single view",
  ]
    .filter(Boolean)
    .join(" · ");
  panel.append(element("summary", "Compare with baseline · " + descriptor));
  const header = element("tr");
  for (const title of [
    "Metric",
    "Baseline",
    "Current",
    "Change",
    ...(intervals ? ["95% interval for change"] : []),
  ])
    header.append(element("th", title));
  table.append(header);
  function metric(label, before, after, interval, percent = true) {
    const row = element("tr");
    const value = (x) => (percent ? (100 * x).toFixed(2) + "%" : x.toFixed(3));
    const change = (x) => (x > 0 ? "+" : "") + (percent ? (100 * x).toFixed(2) : x.toFixed(3));
    for (const text of [label, value(before), value(after), change(after - before)])
      row.append(element("td", text));
    if (intervals) row.append(element("td", interval?.map(change).join(" to ") ?? "—"));
    table.append(row);
  }
  metric("Accuracy", base.metrics.accuracy, evaluation.metrics.accuracy, intervals?.accuracy);
  metric("Macro F1", base.metrics.f1_macro, evaluation.metrics.f1_macro, intervals?.f1_macro, false);
  for (const name of model.classes) {
    if (evaluation.per_class[name].support)
      metric(
        formatName(name) + " recall",
        base.per_class[name].recall,
        evaluation.per_class[name].recall,
        intervals?.recall[name],
      );
  }
  scroll.append(table);
  panel.append(
    scroll,
    element(
      "p",
      "Accuracy and recall changes are in percentage points." +
        (intervals
          ? " Each bootstrap draw used the same groups for both checkpoints. An interval that crosses zero is consistent with either a gain or a loss."
          : ""),
    ),
  );
  details.append(panel);
}

function errorBreakdown(details, evaluation) {
  const matrix = evaluation.confusion_matrix;
  if (!matrix) return;
  const panel = element("div"),
    header = element("div"),
    selector = element("select"),
    summary = element("p"),
    chart = element("div");
  panel.className = "breakdown";
  header.className = "section-title";
  selector.id = "reference-label";
  selector.setAttribute("aria-label", "Dataset label");
  chart.setAttribute("aria-live", "polite");
  for (const name of model.classes) selector.add(new Option(formatName(name), name));
  header.append(element("h2", "Errors by dataset label"), selector);
  panel.append(header, summary, chart);
  function draw() {
    const index = selector.selectedIndex;
    const counts = matrix[index];
    const total = counts.reduce((a, b) => a + b, 0);
    const misses = total - counts[index];
    const unflagged = evaluation.per_class[selector.value].unflagged_errors;
    summary.textContent = total
      ? counts[index] +
        " of " +
        total +
        " matched the dataset label. " +
        (misses
          ? misses +
            (misses === 1 ? " error" : " errors") +
            (unflagged === undefined ? "." : " · " + unflagged + " unflagged.")
          : "No errors in this class.")
      : "No test images for this class.";
    chart.replaceChildren();
    const errors = counts
      .map((count, i) => ({ count, i }))
      .filter((x) => x.i !== index && x.count > 0)
      .sort((a, b) => b.count - a.count);
    for (const { count, i } of errors) {
      const line = element("div"),
        track = element("span"),
        fill = element("span");
      line.className = "error-line";
      track.className = "track";
      fill.style.width = (count / misses) * 100 + "%";
      track.append(fill);
      line.append(
        element("span", formatName(model.classes[i])),
        track,
        element("strong", count),
        element("span", formatScore(count / misses) + " of errors"),
      );
      chart.append(line);
    }
  }
  selector.onchange = draw;
  draw();
  details.append(panel);
  const review = evaluation.review;
  if (review) {
    const total = review.flagged_errors + review.unflagged_errors;
    details.append(
      element("h3", "Review flags on test images"),
      element(
        "p",
        "At a " +
          formatScore(review.threshold) +
          " cutoff, " +
          review.flagged +
          " of " +
          evaluation.samples.toLocaleString() +
          " images were flagged for low scores" +
          (model.tta ? " or view disagreement" : "") +
          ". The flags covered " +
          review.flagged_errors +
          " of " +
          total +
          " errors. " +
          review.unflagged_errors +
          " errors went unflagged.",
      ),
    );
  }
}

function modelDetails() {
  const details = $("details");
  const name = model.architecture.replace(/^resnet/, "ResNet-").replaceAll("_", " ");
  $("model-name").textContent = name;
  $("model-name").hidden = false;
  function stats(pairs) {
    const list = element("dl");
    for (const [label, value] of pairs) {
      const group = element("div");
      group.append(element("dt", label), element("dd", value));
      list.append(group);
    }
    details.append(list);
  }
  stats([
    ["Architecture", name],
    ["Input size", model.image_size.join(" × ")],
    ["Parameters", model.parameters.toLocaleString()],
    ["Device", model.device.toUpperCase()],
    ["Scoring", model.tta ? "Four views" : "Single view"],
    ["Training epoch", model.epoch || "Unknown"],
  ]);
  const calibration = model.calibration;
  details.append(
    element(
      "p",
      calibration
        ? "Temperature scaling was fitted on " +
            calibration.samples.toLocaleString() +
            " validation images (T = " +
            model.temperature.toFixed(3) +
            ")."
        : "This checkpoint has no validation calibration report.",
    ),
  );
  const evaluation = model.evaluation;
  if (!evaluation) {
    details.append(
      element("h3", "Output classes"),
      element("p", model.classes.map(formatName).join(" · ")),
    );
    return;
  }
  details.append(element("h3", "Held-out test results"));
  stats([
    ["Test images", evaluation.samples.toLocaleString()],
    ["Accuracy", (evaluation.metrics.accuracy * 100).toFixed(2) + "%"],
    ["Macro F1", evaluation.metrics.f1_macro.toFixed(3)],
    ["Calibration error", (evaluation.metrics.ece * 100).toFixed(2) + "%"],
  ]);
  const intervals = evaluation.intervals;
  if (intervals) {
    const range = intervals.accuracy.map(formatScore).join("–");
    const f1 = intervals.f1_macro.map((x) => x.toFixed(3)).join("–");
    details.append(
      element(
        "p",
        "95% bootstrap intervals across " +
          intervals.groups.toLocaleString() +
          " groups · Accuracy " +
          range +
          " · Macro F1 " +
          f1,
      ),
    );
  }
  const melanoma = evaluation.per_class.melanoma;
  if (melanoma?.support) {
    const limitation = element(
      "p",
      "Melanoma recall was " +
        formatScore(melanoma.recall) +
        ". The model identified " +
        melanoma.true_positives +
        " of " +
        melanoma.support +
        " melanoma images and missed " +
        melanoma.false_negatives +
        ".",
    );
    limitation.className = "limitation";
    details.append(limitation);
  }
  const scroll = element("div"),
    table = element("table"),
    header = element("tr");
  scroll.className = "table-scroll";
  for (const text of ["Class", "Images", "Precision", "Recall", "Specificity", "F1"])
    header.append(element("th", text));
  table.append(header);
  for (const [key, m] of Object.entries(evaluation.per_class)) {
    const row = element("tr");
    for (const value of [
      formatName(key),
      m.support,
      formatScore(m.precision),
      formatScore(m.recall),
      formatScore(m.specificity),
      m.f1.toFixed(3),
    ])
      row.append(element("td", value));
    table.append(row);
  }
  scroll.append(table);
  details.append(scroll);
  comparison(details, evaluation);
  errorBreakdown(details, evaluation);
  details.append(
    element("h3", "Limitations"),
    element(
      "p",
      "These metrics describe this test split only. Estimates for classes with few examples are particularly uncertain. The model has no class for unfamiliar inputs.",
    ),
  );
}

async function init() {
  route();
  $("upload").disabled = $("browse").disabled = true;
  try {
    const response = await fetch("/health");
    const health = await response.json();
    if (health.model_loaded) {
      const info = await fetch("/model_info");
      if (!info.ok) throw Error();
      model = await info.json();
      modelDetails();
      startBatch = setupBatch(model, health.samples, analyze);
      $("status").textContent = "Model online";
      $("status").classList.add("online");
    } else {
      $("status").textContent = "Model offline";
      $("batch-empty").textContent = "Load a checkpoint and restart the app to analyze a batch.";
      $("details").textContent =
        "No checkpoint loaded. Train a model, set MODEL_PATH and restart the service.";
    }
    initialized = true;
    $("upload").disabled = $("browse").disabled = false;
    clearViewer();
    sampleLabels = health.sample_labels || {};
    if (!health.samples.length) return;
    document.querySelector(".samples").hidden = false;
    for (const [index, name] of health.samples.entries()) {
      const button = element("button"),
        thumb = new Image();
      button.dataset.name = name;
      button.setAttribute("aria-label", "Analyze sample " + (index + 1));
      button.setAttribute("aria-pressed", "false");
      thumb.src = "/samples/" + name;
      thumb.alt = "";
      button.append(thumb, icon("check"));
      button.onclick = () => analyze(null, name);
      $("examples").append(button);
    }
    if (!$("analysis").hidden) analyze(null, health.samples[0]);
  } catch {
    $("status").textContent = "Disconnected";
    pending("Server unavailable", "Check the inference service and reload the page.");
  }
}
init();
