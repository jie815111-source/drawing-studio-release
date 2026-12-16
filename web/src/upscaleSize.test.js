import test from 'node:test';
import assert from 'node:assert/strict';
import { upscaleSize } from './upscaleSize.js';

test('target presets preserve orientation and choose a supported scale', () => {
  for (const [width, height, target, w, h, native] of [
    [1280,720,2160,3840,2160,3], [720,1280,2160,2160,3840,3],
    [854,480,1080,1922,1080,3], [1280,720,4320,7680,4320,4],
    [1024,1024,1440,1440,1440,2], [1920,1080,0,3840,2160,2],
  ]) {
    const out = upscaleSize({width, height}, target, 2, [2,3,4]);
    assert.deepEqual([out.w, out.h, out.native], [w,h,native]);
  }
  assert.equal(upscaleSize({width:1280,height:720},2160,4,[4]).native,4);
  const raw = upscaleSize({width:1280,height:720},2160,4,[4], false);
  assert.deepEqual([raw.w, raw.h, raw.modelW, raw.modelH, raw.resized], [5120,2880,5120,2880,false]);
  const fitted = upscaleSize({width:1280,height:720},2160,4,[4], true);
  assert.deepEqual([fitted.w, fitted.h, fitted.resized], [3840,2160,true]);
  assert.equal(upscaleSize(null,2160,4,[4]),null);
});
