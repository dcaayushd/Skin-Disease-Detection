export const $ = (id) => document.getElementById(id);
export const element = (tag, text) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  return el;
};
export const icon = (name) => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "/assets/icons.svg#" + name);
  svg.append(use);
  return svg;
};
export const formatName = (key) => key.charAt(0).toUpperCase() + key.slice(1).replaceAll("_", " ");
export const qualityNotes = {
  upscaled: "The original is smaller than the model input.",
  low_contrast: "The image has little contrast.",
  aspect_ratio: "Resizing substantially changes the image proportions.",
};
export const formatScore = (score) => {
  if (score > 0 && score < 0.001) return "<0.1%";
  if (score > 0.999 && score < 1) return ">99.9%";
  return (score * 100).toFixed(1) + "%";
};

export function download(blob, extension) {
  const link = element("a");
  link.download = "dermalens-" + Date.now() + "." + extension;
  link.href = URL.createObjectURL(blob);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function checkFile(file) {
  if (file.size > 10 * 1024 * 1024) throw Error("Choose a file up to 10 MiB.");
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type))
    throw Error("Choose a JPEG, PNG or WebP file.");
}

export function onDrop(target, handleFiles) {
  target.ondragover = (event) => {
    event.preventDefault();
    target.classList.add("dragging");
  };
  target.ondragleave = () => target.classList.remove("dragging");
  target.ondrop = (event) => {
    event.preventDefault();
    target.classList.remove("dragging");
    handleFiles(Array.from(event.dataTransfer.files));
  };
}
