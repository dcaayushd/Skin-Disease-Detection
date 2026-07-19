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

function csvCell(value) {
  let text = String(value ?? "").replace(/[\r\n\t]/g, " ");
  // Quote fields and prevent spreadsheet formulas in filenames or labels.
  if (/^\s*[=+@-]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

function exportBatch(rows, model) {
  const fields = [
    "filename",
    "top_class",
    "score",
    "candidate_classes",
    "review_reasons",
    "input_warnings",
    "error",
    "architecture",
    "tta",
    "temperature",
    "threshold",
    ...model.classes.map((key) => "p_" + key),
  ];
  const records = rows.map(({ name, result, error }) => [
    name,
    result?.class,
    result?.confidence,
    result?.candidates?.join(" | "),
    result?.review_reasons.join(" | "),
    result?.input_quality?.warnings.join(" | "),
    error,
    model.architecture,
    model.tta,
    model.temperature,
    result?.threshold,
    ...model.classes.map((key) => result?.probabilities[key]),
  ]);
  const csv = [fields, ...records].map((row) => row.map(csvCell).join(",")).join("\r\n");
  download(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }), "csv");
}

async function scoreChunk(rows, signal) {
  const body = new FormData();
  const valid = [];
  for (const row of rows) {
    try {
      if (row.sample) {
        const response = await fetch("/samples/" + row.name, { signal });
        if (!response.ok) throw Error("Sample unavailable.");
        row.file = await response.blob();
      }
      checkFile(row.file);
      body.append("files", row.file, "image");
      valid.push(row);
    } catch (error) {
      if (signal.aborted) return;
      row.error = error.message;
    }
  }
  if (!valid.length) return;
  try {
    const response = await fetch("/predict_batch?check_input=true", { method: "POST", body, signal });
    if (!response.ok) throw Error("Could not score these images. Check the server.");
    const { results } = await response.json();
    if (signal.aborted) return;
    if (results.length !== valid.length) throw Error("Incomplete batch response.");
    // Match by position so repeated filenames stay independent.
    valid.forEach((row, i) => {
      row.result = results[i].result;
      row.error = results[i].error;
      if (row.result) row.url = URL.createObjectURL(row.file);
    });
  } catch (error) {
    if (signal.aborted) return;
    for (const row of valid) row.error = error.message;
  }
}

const flagged = (row) =>
  Boolean(row.result?.review_reasons.length || row.result?.input_quality?.warnings.length);
function batchRow(row, analyze) {
  const { file, name, sample, result, error, url } = row;
  const item = element(error ? "div" : "button");
  item.className = "batch-row";
  const source = element("span");
  source.className = "batch-source";
  const filename = element("span", name);
  filename.title = name;
  if (error) {
    source.append(icon("info"), filename);
    const message = element("span", error);
    message.className = "batch-error";
    item.append(source, message);
    return item;
  }
  const thumb = new Image();
  thumb.alt = "";
  thumb.loading = "lazy";
  thumb.src = url;
  source.append(thumb, filename);
  const score = element("span");
  score.className = "batch-score";
  const track = element("span");
  track.className = "track";
  const fill = element("span");
  fill.style.width = result.confidence * 100 + "%";
  track.append(fill);
  score.append(track, formatScore(result.confidence));
  const reasonNames = {
    low_score: "Low score",
    view_disagreement: "Views differ",
    multiple_candidates: result.candidates?.length + " candidates",
  };
  const reasons = result.review_reasons.map((key) => reasonNames[key] || formatName(key));
  const warnings = result.input_quality?.warnings ?? [];
  if (warnings.length) reasons.push("Check input");
  const flag = element("span", reasons.join(" · ") || "No flag");
  flag.title = warnings.map((key) => qualityNotes[key]).join(" ");
  flag.className = flagged(row) ? "flag marked" : "flag";
  const prediction = element("strong", formatName(result.class));
  if (result.candidates?.length > 1) {
    prediction.append(element("small", "Also " + result.candidates.slice(1).map(formatName).join(", ")));
  }
  item.append(source, prediction, score, flag, icon("arrow"));
  item.onclick = () => {
    location.hash = "analysis";
    analyze(file, sample ? name : null);
  };
  return item;
}

export function setupBatch(model, samples, analyze) {
  let controller,
    rows = [],
    filter = "all";
  const list = $("batch-rows"),
    progress = $("batch-progress"),
    notice = $("batch-notice");
  const labelFilter = $("batch-label");
  labelFilter.add(new Option(model.review_policy ? "All candidates" : "All classes", ""));
  for (const label of model.classes) labelFilter.add(new Option(formatName(label), label));
  const filters = { all: () => true, flagged, failed: (row) => Boolean(row.error) };
  const byConfidence = (a, b) => (a.result?.confidence ?? 2) - (b.result?.confidence ?? 2);
  function render() {
    const label = labelFilter.value;
    const filtered = label
      ? rows.filter((row) => row.result && (row.result.candidates ?? [row.result.class]).includes(label))
      : rows;
    for (const btn of $("batch-filter").children) {
      const key = btn.dataset.filter;
      btn.setAttribute("aria-pressed", key === filter);
      const subset = key === "failed" ? rows : filtered;
      btn.textContent = formatName(key) + " (" + subset.filter(filters[key]).length + ")";
    }
    const shown = (filter === "failed" ? rows : filtered).filter(filters[filter]);
    labelFilter.disabled = filter === "failed";
    if ($("batch-order").value === "review")
      shown.sort((a, b) => Number(flagged(b)) - Number(flagged(a)) || byConfidence(a, b));
    else if ($("batch-order").value === "confidence") shown.sort(byConfidence);
    list.replaceChildren(...shown.map((row) => batchRow(row, analyze)));
    if (!shown.length && !controller) list.append(element("p", "No images match this filter."));
  }
  function reset() {
    controller?.abort();
    controller = null;
    for (const row of rows) if (row.url) URL.revokeObjectURL(row.url);
    rows = [];
    list.replaceChildren();
    filter = "all";
    labelFilter.value = "";
    $("batch-order").value = "review";
    $("batch-upload").disabled = false;
    $("batch-results").hidden = notice.hidden = true;
    $("batch-empty").hidden = false;
  }
  async function run(files) {
    if (!files.length) return;
    if (controller) {
      notice.textContent = "A batch is running. Wait for it to finish or cancel before adding images.";
      notice.hidden = false;
      return;
    }
    if (files.length > 50) {
      notice.hidden = false;
      notice.textContent = "Select up to 50 images per batch.";
      return;
    }
    reset();
    controller = new AbortController();
    const { signal } = controller;
    $("batch-empty").hidden = $("batch-upload").disabled = $("batch-export").disabled = true;
    $("batch-results").hidden = progress.hidden = false;
    $("batch-clear").textContent = "Cancel";
    progress.max = files.length;
    progress.value = 0;
    $("batch-status").textContent = "Analyzing " + files.length + " images…";
    render();
    for (let start = 0; start < files.length; start += 8) {
      const chunk = files
        .slice(start, start + 8)
        .map((file) =>
          typeof file === "string" ? { sample: true, name: file } : { file, name: file.name },
        );
      await scoreChunk(chunk, signal);
      if (signal.aborted) return;
      rows.push(...chunk);
      progress.value = rows.length;
      $("batch-status").textContent = rows.length + " of " + files.length + " processed";
      render();
    }
    controller = null;
    notice.hidden = true;
    progress.hidden = true;
    $("batch-clear").textContent = "Clear batch";
    $("batch-status").textContent =
      rows.length + " " + (rows.length === 1 ? "image" : "images") + " processed";
    $("batch-upload").disabled = $("batch-export").disabled = false;
    render();
  }

  for (const btn of $("batch-filter").children)
    btn.onclick = () => {
      filter = btn.dataset.filter;
      render();
    };
  $("batch-order").onchange = render;
  labelFilter.onchange = render;
  $("batch-clear").onclick = reset;
  $("batch-export").onclick = () => exportBatch(rows, model);
  $("batch-browse").disabled = $("batch-upload").disabled = false;
  $("batch-upload").onclick = $("batch-browse").onclick = () => $("batch-file").click();
  $("batch-file").onchange = (event) => {
    run(Array.from(event.target.files));
    event.target.value = "";
  };
  $("batch-samples").hidden = !samples.length;
  $("batch-samples").onclick = () => run(samples);
  onDrop($("batch-card"), run);
  return run;
}
