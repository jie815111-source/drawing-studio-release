export function upscaleSize(size, target, scale, scales) {
  const { width, height } = size || {};
  const short = Math.min(width, height);
  if (!(short > 0)) return null;
  const ratio = target ? target / short : scale;
  const native = target ? scales.find(n => n >= ratio) || scales.at(-1) : scale;
  const edge = n => target ? Math.max(2, Math.round(n * ratio / 2) * 2) : Math.ceil(n * scale / 2) * 2;
  const w = edge(width), h = edge(height);
  return { w, h, native, ratio, pixels: w * h / (width * height) };
}
