import { element, formatName, formatScore } from "./ui.js";

function workloadBar(label, count, total) {
  const group = element("div"),
    track = element("div"),
    fill = element("span");
  group.className = "workload-stat";
  group.append(
    element("span", label),
    element("strong", count.toLocaleString() + " / " + total.toLocaleString()),
  );
  track.className = "track";
  fill.style.width = (total ? (100 * count) / total : 0) + "%";
  track.append(fill);
  group.append(track);
  return group;
}

export function reviewDetails(container, model) {
  const { review_policy: policy, evaluation } = model;
  const { review: r, samples: n, per_class: metrics } = evaluation;
  if (!r) return;
  const errors = r.flagged_errors + r.unflagged_errors;
  const panel = element("section");
  panel.className = "review-panel";
  const heading = element("h2", "Review workload");
  const bars = element("div");
  bars.className = "workload";
  bars.append(
    workloadBar("Images flagged", r.flagged, n),
    workloadBar("Errors flagged", r.flagged_errors, errors),
  );
  panel.append(heading, bars);
  const reasons = ["a top score below " + formatScore(r.threshold)];
  if (model.tta) reasons.push("disagreement between views");
  if (policy) reasons.push("more than one candidate");
  panel.append(
    element(
      "p",
      "Flags mark " + reasons.join(" or ") + ". " + r.unflagged_errors + " errors went unflagged.",
    ),
  );
  if (policy && r.label_coverage !== undefined) {
    const baselineErrors = errors - r.original_flagged_errors;
    panel.append(
      element(
        "p",
        "Adding candidates flagged " +
          (r.flagged - r.original_flagged) +
          " more images. Unflagged errors fell from " +
          baselineErrors +
          " to " +
          r.unflagged_errors +
          ". The leading prediction stays the same.",
      ),
    );
    const cuts = element("details"),
      scroll = element("div"),
      table = element("table"),
      header = element("tr");
    scroll.className = "table-scroll";
    cuts.id = "cutoffs";
    cuts.append(element("summary", "Inspect candidate cutoffs and coverage"));
    cuts.append(
      element(
        "p",
        "Each class has a cutoff based on the lowest score per validation lesion, targeting " +
          formatScore(policy.target) +
          " of those lesions. Coverage measures how often a candidate list includes the dataset label. It can vary on new data.",
      ),
    );
    const average =
      "The lists averaged " +
      r.average_size.toFixed(2) +
      " labels. They included the dataset label for " +
      formatScore(r.label_coverage) +
      " of test images";
    cuts.append(
      element(
        "p",
        average +
          (r.lesion_coverage != null
            ? " and for every photo of " + formatScore(r.lesion_coverage) + " of test lesions."
            : "."),
      ),
    );
    const totalsAvailable = model.classes.every((name) => metrics[name].candidate_count !== undefined);
    if (totalsAvailable) {
      cuts.append(
        element(
          "p",
          "A label can appear on an image from another class. The last column counts these extra suggestions, including incorrect leading labels.",
        ),
      );
    }
    for (const title of [
      "Label",
      "Validation lesions",
      "Cutoff",
      "Top class matches",
      "In candidate list",
      "Unflagged errors",
      ...(totalsAvailable ? ["Suggested on other classes"] : []),
    ])
      header.append(element("th", title));
    table.append(header);
    for (const name of model.classes) {
      const row = element("tr"),
        m = metrics[name];
      for (const text of [
        formatName(name),
        policy.validation_lesions[name],
        formatScore(policy.cutoffs[name]),
        m.true_positives + " / " + m.support,
        m.included + " / " + m.support,
        m.unflagged_errors,
        ...(totalsAvailable ? [m.candidate_count - m.included] : []),
      ])
        row.append(element("td", text));
      table.append(row);
    }
    scroll.append(table);
    cuts.append(scroll);
    panel.append(cuts);
  }
  container.append(panel);
}
