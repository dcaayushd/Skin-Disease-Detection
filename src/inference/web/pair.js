import { $, element, formatName, formatScore } from "./ui.js";
import { drawHeatmap } from "./explain.js";

const images = $("pair-images"),
  classes = $("pair-class"),
  zoom = $("pair-zoom");
let analyses = [],
  indices = [],
  showMaps = false;
const letters = ["A", "B"];

export function clearPair() {
  analyses = [];
  indices = [];
  images.replaceChildren();
  classes.replaceChildren();
  $("pair-table").replaceChildren();
}

export function showPair(history, current) {
  clearPair();
  $("pair-empty").hidden = history.length >= 2;
  $("pair-workspace").hidden = history.length < 2;
  if (history.length < 2) return;
  analyses = [...history];
  const second = Math.max(0, analyses.indexOf(current));
  indices = [second === 0 ? 1 : 0, second];
  zoom.value = 100;
  showMaps = false;
  for (let i = 0; i < 2; i++) {
    const card = element("article"),
      heading = element("div"),
      select = element("select"),
      stage = element("div"),
      surface = element("div"),
      photo = new Image(),
      map = element("canvas"),
      info = element("div");
    card.className = "card";
    heading.className = "pair-heading";
    select.setAttribute("aria-label", "Image " + letters[i]);
    analyses.forEach((entry, j) => select.add(new Option(history.length - j + " · " + entry.name, j)));
    select.onchange = () => {
      const next = Number(select.value);
      if (indices[1 - i] === next) indices[1 - i] = indices[i];
      indices[i] = next;
      render();
    };
    stage.className = "pair-stage";
    surface.className = "pair-surface";
    photo.alt = "Session image " + letters[i];
    photo.draggable = false;
    info.className = "pair-info";
    surface.append(photo, map);
    stage.append(surface);
    heading.append(element("b", letters[i]), select);
    card.append(heading, stage, info);
    images.append(card);
  }
  render();
}

function render() {
  const pair = indices.map((i) => analyses[i]);
  const names = Object.keys(pair[0].result.probabilities);
  const previous = classes.value;
  classes.replaceChildren();
  for (const label of names) {
    if (pair.every((entry) => entry.result.heatmaps?.[label]))
      classes.add(new Option(formatName(label), label));
  }
  const preferred = [previous, pair[1].result.class, pair[0].result.class].find((label) =>
    [...classes.options].some((o) => o.value === label),
  );
  if (preferred) classes.value = preferred;
  if (!classes.length) showMaps = false;
  classes.disabled = $("pair-maps").disabled = !classes.length;
  $("pair-original").setAttribute("aria-pressed", !showMaps);
  $("pair-maps").setAttribute("aria-pressed", showMaps);
  pair.forEach(({ url, width, height, result }, i) => {
    const card = images.children[i];
    card.querySelector("select").value = indices[i];
    card.querySelector("img").src = url;
    const map = card.querySelector("canvas");
    map.hidden = !showMaps;
    if (showMaps) {
      map.setAttribute("aria-label", formatName(classes.value) + " Grad-CAM for image " + letters[i]);
      drawHeatmap(result.heatmaps[classes.value], width, height, map);
    }
    card
      .querySelector(".pair-info")
      .replaceChildren(
        element("strong", formatName(result.class)),
        element("b", formatScore(result.confidence)),
      );
  });
  zoom.oninput();
  const table = $("pair-table"),
    head = element("div");
  head.className = "pair-line pair-head";
  head.append(...["Class", "A", "B", "B − A"].map((title) => element("span", title)));
  table.replaceChildren(head);
  for (const name of names) {
    const [a, b] = pair.map((entry) => entry.result.probabilities[name]);
    const diff = (b - a) * 100;
    const row = element("div");
    row.className = "pair-line";
    if (showMaps && name === classes.value) row.classList.add("active");
    row.append(element("span", formatName(name)));
    for (const score of [a, b]) {
      const bar = element("span"),
        track = element("span"),
        fill = element("span");
      track.className = "track";
      fill.style.width = score * 100 + "%";
      track.append(fill);
      bar.append(track, formatScore(score));
      row.append(bar);
    }
    const change = Math.abs(diff) < 0.05 ? "0.0" : (diff > 0 ? "+" : "−") + Math.abs(diff).toFixed(1);
    row.append(element("strong", change));
    table.append(row);
  }
}
zoom.oninput = () => {
  $("pair-scale").value = zoom.value + "%";
  images.style.setProperty("--pair-zoom", zoom.value / 100);
};
$("pair-original").onclick = () => {
  showMaps = false;
  render();
};
$("pair-maps").onclick = classes.onchange = () => {
  showMaps = true;
  render();
};
$("swap").onclick = () => {
  indices.reverse();
  render();
};
