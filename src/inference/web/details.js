import { $, element, formatName, formatScore } from "./ui.js";
import { reviewDetails } from "./review.js";

function architectureName(model) {
  if (model.members?.length) return model.members.map(architectureName).join(" + ");
  return model.architecture.replace(/^resnet/, "ResNet-").replaceAll("_", " ");
}

export async function showReference() {
  $("model-description").textContent = "No checkpoint loaded.";
  try {
    const response = await fetch("/assets/reference.json");
    if (!response.ok) throw Error();
    modelDetails(await response.json(), true);
  } catch {
    $("details").textContent =
      "Train a model, set MODEL_PATH and restart the service to see model details.";
  }
}

function confusionMatrix(panel, names, matrix, selector, unit) {
  const details = element("details"),
    toggle = element("input"),
    label = element("label"),
    scroll = element("div");
  details.id = "matrix";
  toggle.type = "checkbox";
  toggle.id = "show-percent";
  label.append(toggle, "Show percentages within each row");
  const table = element("table"),
    head = element("tr");
  table.setAttribute("aria-label", "Test " + unit + " by dataset label and predicted class");
  head.append(element("th", "Dataset label"));
  for (const name of names) {
    const col = element("th", formatName(name));
    col.scope = "col";
    head.append(col);
  }
  table.append(head);
  const buttons = [],
    cells = [];
  matrix.forEach((counts, i) => {
    const row = element("tr"),
      heading = element("th"),
      button = element("button", formatName(names[i]));
    heading.scope = "row";
    button.onclick = () => {
      selector.selectedIndex = i;
      selector.onchange();
    };
    heading.append(button);
    row.append(heading);
    buttons.push(button);
    const total = counts.reduce((sum, n) => sum + n, 0);
    counts.forEach((n, j) => {
      const cell = element("td", n),
        share = total ? n / total : 0;
      cell.title = formatName(names[i]) + " → " + formatName(names[j]) + " · " + n + " / " + total;
      cell.className = i === j ? "match" : "other";
      cell.style.setProperty("--share", share);
      if (share >= 0.77) cell.classList.add("dark");
      cells.push({ cell, n, share, total });
      row.append(cell);
    });
    table.append(row);
  });
  toggle.onchange = () => {
    for (const { cell, n, share, total } of cells)
      cell.textContent = toggle.checked ? (total ? formatScore(share) : "—") : n;
  };
  scroll.className = "table-scroll";
  scroll.append(table);
  details.append(
    element("summary", "Explore the full confusion matrix"),
    element(
      "p",
      "Rows show dataset labels. Columns show the model’s top prediction. Select a row label to see its errors above.",
    ),
    label,
    scroll,
  );
  panel.append(details);
  return (index) => buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
}

function comparison(details, evaluation, model) {
  const base = evaluation.baseline;
  if (!base) return;
  const intervals = evaluation.intervals?.paired_change;
  const panel = element("details"),
    scroll = element("div"),
    table = element("table");
  panel.id = "comparison";
  scroll.className = "table-scroll";
  const descriptor = [
    architectureName(base),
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
    const change = (x) => {
      const number = percent ? 100 * x : x;
      const digits = percent && Math.abs(number) >= 0.005 ? 2 : 3;
      return (number > 0 ? "+" : "") + number.toFixed(digits);
    };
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

function errorBreakdown(details, evaluation, model, unit) {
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
  const highlightRow = confusionMatrix(panel, model.classes, matrix, selector, unit);
  // Start with the label responsible for the most errors.
  const errorsByClass = matrix.map((row, i) => row.reduce((sum, n) => sum + n, 0) - row[i]);
  selector.selectedIndex = errorsByClass.indexOf(Math.max(...errorsByClass));
  function draw() {
    const index = selector.selectedIndex;
    highlightRow(index);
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
      : "No test " + unit + " for this class.";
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
}

function stats(details, pairs) {
  const list = element("dl");
  for (const [label, value] of pairs) {
    const group = element("div");
    group.append(element("dt", label), element("dd", value));
    list.append(group);
  }
  details.append(list);
}

export function modelDetails(model, reference = false) {
  const details = $("details");
  const name = architectureName(model);
  if (reference) {
    $("model-description").textContent = "Saved results from the HAM10000 reference run.";
    const banner = element(
      "p",
      "Reference report only. No checkpoint is loaded. New images cannot be scored.",
    );
    banner.className = "offline-banner";
    details.append(banner);
    $("model-name").textContent = "View reference report";
  } else {
    $("model-name").textContent = model.architecture === "balanced_fusion" ? "Balanced fusion" : name;
  }
  $("model-name").hidden = false;
  stats(details, [
    ["Architecture", model.members ? "Ensemble" : name],
    ["Input size", model.image_size.join(" × ")],
    ["Parameters", model.parameters.toLocaleString()],
    reference ? ["Dataset", "HAM10000"] : ["Device", model.device.toUpperCase()],
    ["Scoring", model.tta ? "Four views" : "Single view"],
    model.members ? ["Models", model.members.length] : ["Training epoch", model.epoch || "Unknown"],
  ]);
  if (model.members) {
    const names = model.members.map(
      (m) => architectureName(m) + (m.epoch ? " (epoch " + m.epoch + ")" : ""),
    );
    details.append(
      element(
        "p",
        model.architecture === "balanced_fusion"
          ? "Four views per image. The model combines " + names.join(", ") + " using validation weights and class-specific adjustments."
          : "The ensemble averages logits from " + names.join(" and ") + " before temperature scaling.",
      ),
    );
  }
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
  const controls = element("div"),
    results = element("div");
  controls.className = "test-heading";
  controls.append(element("h3", "Held-out test results"));
  if (evaluation.lesions) {
    const unit = element("select");
    unit.id = "evaluation-unit";
    unit.setAttribute("aria-label", "Unit of evaluation");
    unit.add(new Option("Per image", "image"));
    unit.add(new Option("Per lesion", "lesion"));
    unit.onchange = () => renderResults(results, model, unit.value === "lesion");
    controls.append(unit);
  }
  details.append(controls, results);
  renderResults(results, model, false);
}

function renderResults(details, model, pooled) {
  const evaluation = pooled ? model.evaluation.lesions : model.evaluation;
  const unit = pooled ? "lesions" : "images";
  details.replaceChildren();
  if (pooled) {
    details.append(
      element(
        "p",
        "Each lesion counts once. For the " +
          evaluation.repeated.toLocaleString() +
          " lesions with multiple photos, we averaged the class probabilities before selecting the leading label. Review flags and baseline comparisons apply to individual photos.",
      ),
    );
  }
  stats(details, [
    ["Test " + unit, evaluation.samples.toLocaleString()],
    ["Accuracy", (evaluation.metrics.accuracy * 100).toFixed(2) + "%"],
    ["Mean class recall", formatScore(evaluation.metrics.recall_macro)],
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
        " melanoma " +
        unit +
        " and missed " +
        melanoma.false_negatives +
        ".",
    );
    const before = evaluation.baseline?.per_class.melanoma;
    if (before?.support === melanoma.support)
      limitation.append(
        " The baseline identified " + before.true_positives + " of " + before.support + ".",
      );
    if (melanoma.unflagged_errors !== undefined)
      limitation.append(" " + melanoma.unflagged_errors + " misses had no review flag.");
    limitation.className = "limitation";
    details.append(limitation);
  }
  const scroll = element("div"),
    table = element("table"),
    header = element("tr");
  scroll.className = "table-scroll class-metrics";
  const headings = ["Class", "Correct / total", "Missed", "False positives", "Precision", "Recall", "Specificity", "F1"];
  table.setAttribute("aria-label", "Test performance by class");
  for (const text of headings) header.append(element("th", text));
  table.append(header);
  for (const [key, m] of Object.entries(evaluation.per_class)) {
    const row = element("tr");
    const values = [
      formatName(key),
      m.true_positives + " / " + m.support,
      m.false_negatives,
      m.false_positives,
      formatScore(m.precision),
      formatScore(m.recall),
      formatScore(m.specificity),
      m.f1.toFixed(3),
    ];
    values.forEach((value, i) => {
      const cell = element("td", value);
      cell.dataset.label = headings[i];
      row.append(cell);
    });
    table.append(row);
  }
  scroll.append(table);
  details.append(scroll);
  comparison(details, evaluation, model);
  if (evaluation.reliability) reliabilityChart(details, evaluation.reliability, unit);
  errorBreakdown(details, evaluation, model, unit);
  if (!pooled) reviewDetails(details, model);
  details.append(
    element("h3", "Limitations"),
    element(
      "p",
      "These metrics describe this test split only. Estimates for classes with few examples are particularly uncertain. The model has no class for unfamiliar inputs.",
    ),
  );
}

function reliabilityChart(details, bins, unit) {
  const panel = element("details"),
    grid = element("div"),
    table = element("table"),
    titles = element("tr");
  panel.id = "reliability";
  panel.append(
    element("summary", "Compare predicted confidence with accuracy"),
    element(
      "p",
      "Each row groups " +
        unit +
        " by the top score. The blue bar shows the mean score. The vertical line marks the fraction of correct predictions. Small groups give less precise estimates.",
    ),
  );
  grid.className = "table-scroll";
  for (const title of [
    "Score range",
    formatName(unit),
    "Mean score",
    "Accuracy",
    "Score and accuracy",
    "Errors",
  ])
    titles.append(element("th", title));
  table.append(titles);
  for (const bin of bins) {
    const row = element("tr");
    row.append(
      element("td", formatScore(bin.lower) + "–" + formatScore(bin.upper)),
      element("td", bin.samples.toLocaleString()),
      element("td", formatScore(bin.confidence)),
      element("td", formatScore(bin.accuracy)),
    );
    const chart = element("td"),
      track = element("div"),
      avg = element("span"),
      observed = element("i");
    track.className = "track";
    avg.style.width = bin.confidence * 100 + "%";
    observed.style.left = bin.accuracy * 100 + "%";
    track.append(avg, observed);
    chart.append(track);
    row.append(chart, element("td", bin.samples - bin.correct));
    table.append(row);
  }
  grid.append(table);
  panel.append(grid);
  details.append(panel);
}
