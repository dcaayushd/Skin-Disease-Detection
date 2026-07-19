import { modelDetails, showReference } from "./details.js";
import { showPair, clearPair } from "./pair.js";
import { setMaps, selectMap, updateTransform } from "./explain.js";
import {
  $,
  element,
  icon,
  formatName,
  formatScore,
  checkFile,
  download,
  onDrop,
  qualityNotes,
} from "./ui.js";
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
  const sections = ["analysis", "batch", "history", "compare", "model"];
  const page = sections.find((name) => location.hash === "#" + name) || "analysis";
  for (const name of sections) $(name).hidden = page !== name;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + (page === "compare" ? "history" : page))
      link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (page === "history") showHistory();
  if (page === "compare") showPair(recent, current);
  else clearPair();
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
  $("quality-note").hidden = true;
  $("pending").hidden = false;
  $("pending").classList.toggle("busy", busy);
  $("message").textContent = title;
  $("hint").textContent = hint;
  $("scored").hidden = true;
  $("download").disabled = true;
  setMaps(null);
}

function clearViewer() {
  request?.abort();
  if (current && !recent.includes(current)) URL.revokeObjectURL(current.url);
  current = null;
  image.removeAttribute("src");
  $("filename").textContent = $("dimensions").textContent = "";
  $("scores").replaceChildren();
  $("views").querySelector("dl").replaceChildren();
  for (const id of ["prediction", "percent", "caution", "reference", "quality-note", "layer-name"])
    $(id).textContent = "";
  $("browse").hidden = false;
  surface.hidden = $("image-tools").hidden = $("file-row").hidden = true;
  notify("");
  selectSample(null);
  setMaps(null);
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
  setMaps(null);
  if (entry.result) showScores(entry);
}

function showScores(entry) {
  const result = entry.result;
  const issues = result.input_quality?.warnings ?? [];
  $("quality-note").hidden = issues.length === 0;
  $("quality-note").textContent = issues.map((key) => qualityNotes[key]).join(" ");
  $("pending").hidden = true;
  $("scored").hidden = false;
  $("prediction").textContent = formatName(result.class);
  $("percent").textContent = formatScore(result.confidence);
  $("ring").style.setProperty("--score", result.confidence * 100 + "%");
  $("scores").replaceChildren();
  const sorted = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);
  setMaps(entry);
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
    if (label !== result.class && result.candidates?.includes(label)) {
      const badge = element("small", "Candidate");
      badge.className = "candidate";
      row.firstChild.append(badge);
    }
    const map = result.heatmaps?.[label] || (label === result.class && result.heatmap);
    if (map) {
      const button = element("button");
      button.dataset.label = label;
      button.setAttribute(
        "aria-label",
        "View Grad-CAM for " + formatName(label) + " at " + formatScore(value),
      );
      button.setAttribute("aria-pressed", "false");
      button.append(row, track);
      button.onclick = () => {
        selectMap(label);
        if (window.matchMedia("(max-width: 900px)").matches) viewer.scrollIntoView({ block: "center" });
      };
      li.append(button);
    } else li.append(row, track);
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
  if (result.candidates?.length > 1)
    warnings.push("Also review " + result.candidates.slice(1).map(formatName).join(", ") + ".");
  $("caution").hidden = !warnings.length;
  $("caution").textContent = warnings.join(" ");
  $("download").disabled = false;
}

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
    const response = await fetch("/predict?explain_all=true&check_input=true", {
      method: "POST",
      body,
      signal,
    });
    const data = await response.json();
    if (signal.aborted) return;
    if (!response.ok) throw Error(data.detail || "Analysis failed.");
    entry.result = data.result;
    showScores(entry);
    recent.unshift(entry);
    if (recent.length > 20) URL.revokeObjectURL(recent.pop().url);
    if (!$("history").hidden) showHistory();
    if (!$("compare").hidden) showPair(recent, current);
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
  updateTransform(zoom, x);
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
  $("compare-link").hidden = recent.length < 2;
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
  clearPair();
  recent.forEach((entry) => URL.revokeObjectURL(entry.url));
  recent = [];
  showHistory();
};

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
      modelDetails(model);
      startBatch = setupBatch(model, health.samples, analyze);
      $("status").textContent = "Model online";
      $("status").classList.add("online");
    } else {
      $("status").textContent = "Model offline";
      $("batch-empty").textContent = "Load a checkpoint and restart the app to analyze a batch.";
      showReference();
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
    if (model && !$("analysis").hidden) analyze(null, health.samples[0]);
  } catch {
    $("status").textContent = "Disconnected";
    pending("Server unavailable", "Check the inference service and reload the page.");
  }
}
init();
