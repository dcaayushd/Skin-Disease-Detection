"use strict";

const $ = (id) => document.getElementById(id);
const element = (tag, text) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  return el;
};
const icon = (name) => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "/assets/icons.svg#" + name);
  svg.append(use);
  return svg;
};
const formatName = (key) => key.charAt(0).toUpperCase() + key.slice(1).replaceAll("_", " ");
const formatScore = (score) => {
  if (score > 0 && score < 0.001) return "<0.1%";
  if (score > 0.999 && score < 1) return ">99.9%";
  return (score * 100).toFixed(1) + "%";
};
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
  const sections = ["analysis", "history", "model"];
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
  $("caution").hidden = result.threshold_met;
  $("caution").textContent = "Low confidence. No class reached the 50% review threshold.";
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
    if (file.size > 10 * 1024 * 1024) throw Error("Choose a file up to 10 MiB.");
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type))
      throw Error("Choose a JPEG, PNG or WebP file.");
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
$("file").onchange = (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) analyze(file);
};
viewer.ondragover = (e) => {
  e.preventDefault();
  viewer.classList.add("dragging");
};
viewer.ondragleave = () => viewer.classList.remove("dragging");
viewer.ondrop = (e) => {
  e.preventDefault();
  viewer.classList.remove("dragging");
  if (e.dataTransfer.files.length === 1) analyze(e.dataTransfer.files[0]);
  else notify("Drop one image at a time.");
};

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
  const link = element("a");
  link.download = "dermalens-" + current.time.getTime() + ".json";
  link.href = URL.createObjectURL(file);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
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
    ["Classes", model.num_classes],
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
    ["Accuracy", formatScore(evaluation.metrics.accuracy)],
    ["Macro F1", evaluation.metrics.f1_macro.toFixed(3)],
    ["Calibration error", formatScore(evaluation.metrics.ece)],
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
  details.append(
    scroll,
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
      $("status").textContent = "Model online";
      $("status").classList.add("online");
    } else {
      $("status").textContent = "Model offline";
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
