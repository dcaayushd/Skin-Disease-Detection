import { $, element, formatName } from "./ui.js";

// Interpolate the low-resolution Grad-CAM grid over the same image bounds as the preview.
export function drawHeatmap(values, width, height, map = $("map")) {
  const grid = element("canvas");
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

const stage = $("stage"),
  divider = $("divider"),
  selector = $("cam-class");
let mode = "original",
  reveal = 50,
  scale = 1,
  pan = 0,
  maps = {},
  size;

function positionDivider() {
  if (mode !== "split") return;
  // The divider is in viewport coordinates. Clip the scaled, panned canvas in its own coordinates.
  const edge = 50 + (reveal - 50 - (100 * pan) / Math.max(1, stage.clientWidth)) / scale;
  $("map").style.clipPath = "inset(0 " + Math.max(0, Math.min(100, 100 - edge)) + "% 0 0)";
  divider.style.left = reveal + "%";
  divider.setAttribute("aria-valuenow", Math.round(reveal));
}
export function updateTransform(zoom, x) {
  scale = zoom;
  pan = x;
  positionDivider();
}
new ResizeObserver(positionDivider).observe(stage);

function display(next) {
  const label = selector.value;
  const visible = next !== "original";
  if (visible && !maps[label]) return;
  mode = next;
  for (const key of ["original", "heatmap", "split"]) $(key).setAttribute("aria-pressed", key === mode);
  $("map").hidden = $("layer-name").hidden = $("cam-tools").hidden = $("cam-note").hidden = !visible;
  divider.hidden = mode !== "split";
  $("map").style.clipPath = "none";
  if (visible) {
    drawHeatmap(maps[label], size.width, size.height);
    $("layer-name").textContent = formatName(label);
    positionDivider();
  }
  for (const button of $("scores").querySelectorAll("button"))
    button.setAttribute("aria-pressed", visible && label === button.dataset.label);
}
export function selectMap(label) {
  selector.value = label;
  display(mode === "split" ? "split" : "heatmap");
}
export function setMaps(entry) {
  display("original");
  // Release the previous image's attribution pixels, even when the layer is hidden.
  $("map").width = 0;
  reveal = 50;
  selector.replaceChildren();
  maps = {};
  size = null;
  if (entry) {
    const { result, width, height } = entry;
    size = { width, height };
    maps = result.heatmaps || { [result.class]: result.heatmap };
    const ranked = Object.keys(maps).sort((a, b) => result.probabilities[b] - result.probabilities[a]);
    for (const label of ranked) if (maps[label]) selector.add(new Option(formatName(label), label));
  }
  $("heatmap").disabled = $("split").disabled = !selector.options.length;
  $("map-hint").hidden = selector.options.length < 2;
}
for (const key of ["original", "heatmap", "split"]) $(key).onclick = () => display(key);
selector.onchange = () => display(mode);
$("opacity").oninput = (event) => {
  $("map").style.opacity = event.target.value / 100;
  $("opacity-value").value = event.target.value + "%";
};

function moveDivider(event) {
  const bounds = stage.getBoundingClientRect();
  reveal = Math.max(0, Math.min(100, (100 * (event.clientX - bounds.left)) / bounds.width));
  positionDivider();
}
divider.onpointerdown = (event) => {
  divider.setPointerCapture(event.pointerId);
  moveDivider(event);
};
divider.onpointermove = (event) => {
  if (divider.hasPointerCapture(event.pointerId)) moveDivider(event);
};
divider.onkeydown = (event) => {
  const moves = { ArrowLeft: reveal - 5, ArrowRight: reveal + 5, Home: 0, End: 100 };
  if (!Object.hasOwn(moves, event.key)) return;
  event.preventDefault();
  reveal = Math.min(100, Math.max(0, moves[event.key]));
  positionDivider();
};
