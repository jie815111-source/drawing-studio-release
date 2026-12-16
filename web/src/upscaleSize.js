export function upscaleSize(size, target, scale, scales, fit = true) {
  const { width, height } = size || {};
  const short = Math.min(width, height);
  if (!(short > 0)) return null;
  const ratio = target ? target / short : scale;
  const native = target ? scales.find(n => n >= ratio) || scales.at(-1) : scale;
  const modelEdge = n => Math.ceil(n * native / 2) * 2;
  const edge = n => target && fit ? Math.max(2, Math.round(n * ratio / 2) * 2) : modelEdge(n);
  const w = edge(width), h = edge(height);
  const modelW = modelEdge(width), modelH = modelEdge(height);
  const finalRatio = target && fit ? ratio : native;
  return {
    w, h, modelW, modelH, native, ratio: finalRatio,
    pixels: w * h / (width * height),
    resized: modelW !== w || modelH !== h,
  };
}
