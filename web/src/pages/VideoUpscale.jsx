import { upscaleSize } from '../upscaleSize';
import React, { useEffect, useState } from 'react';
import { api, IS_DEMO, list, post, upload } from '../api';
import { Button, ErrorBox, Field, Section, Status } from '../ui';

const upscaleModels = {
  'realesr-animevideov3': {
    label: '动画视频 · AnimeVideo v3',
    description: '适合番剧、动态漫画和 AI 动画，重点改善轮廓线和色块边缘。长视频可以先试 2×。',
    performance: '模型较轻，通常处理较快，显存需求较低。',
    scales: [2, 3, 4],
  },
  'realesrgan-x4plus': {
    label: '真人与风景 · x4plus',
    description: '适合实拍人像、建筑和风景，侧重衣物、头发和自然表面的纹理。建议先用短片检查面部细节。',
    performance: '处理耗时和显存需求通常较高，显存紧张时可减小分块。',
    scales: [4],
  },
  'realesrgan-x4plus-anime': {
    label: '动漫插画 · x4plus Anime',
    description: '适合线稿、插画和二次元游戏 CG，侧重细线和清晰边缘。动作较多时可先对比 AnimeVideo v3。',
    performance: '通常比通用 x4plus 更快，4× 输出仍需留意显存占用。',
    scales: [4],
  },
};

export default function VideoUpscale({ active, settings, navigate, openSettings }) {
  const [videos, setVideos] = useState([]);
  const [source, setSource] = useState('');
  const [file, setFile] = useState(null);
  const [model, setModel] = useState('realesr-animevideov3');
  const selectedModel = upscaleModels[model];
  const [scale, setScale] = useState(2);
  const [tile, setTile] = useState(128);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [preview, setPreview] = useState('');
  const [size, setSize] = useState(null);
  const [target, setTarget] = useState(0);
  const output = upscaleSize(size, target, scale, selectedModel.scales);
  const videoUrl = source ? '/api/gallery/' + encodeURIComponent(source) + '/media' : preview;
  const [runtime, setRuntime] = useState(null);
  const [account, setAccount] = useState('');
  const [gpu, setGpu] = useState('T4');
  const [gpus, setGpus] = useState([]);
  const [idle, setIdle] = useState(30);
  const [revision, setRevision] = useState(0);
  const ready = runtime?.state === 'ready';
  const occupied = runtime?.endpoint || ['allocating', 'waiting_for_capacity', 'allocation_unknown', 'bootstrapping', 'stopping'].includes(runtime?.state);
  const accounts = (settings?.colab_accounts || []).filter(a => a.configured);
  const preferred = accounts.find(item => item.id === account) || accounts.find(item => item.active);
  const selected = occupied ? runtime.colab_account : preferred?.id || accounts[0]?.id;
  const jobs = runtime?.jobs || [];
  const running = jobs.some(job => ['running', 'queued'].includes(job.status));

  useEffect(() => {
    if (!active || IS_DEMO) return;
    let current = true;
    let timer;
    async function load() {
      try {
        const state = await api('/api/upscale/runtime');
        if (current) setRuntime(state);
      } catch (e) {
        if (current) setError(e.message);
      } finally {
        if (current) timer = setTimeout(load, 4000);
      }
    }
    load();
    return () => { current = false; clearTimeout(timer); };
  }, [active, revision]);

  useEffect(() => {
    if (!active || !selected || occupied || IS_DEMO) return;
    let current = true;
    setGpus([]);
    api('/api/upscale/gpus?account_id=' + encodeURIComponent(selected))
      .then(data => {
        if (!current) return;
        const cards = data.gpus || [];
        setGpus(cards);
        setGpu(previous => cards.some(card => card.id === previous) ? previous : cards[0]?.id || '');
      })
      .catch(e => { if (current) setError(e.message); });
    return () => { current = false; };
  }, [active, selected, occupied]);

  async function action(path) {
    if (path === 'stop' && running && !window.confirm('关闭超分机器会取消正在处理和排队的视频，继续吗？')) return;
    setBusy(true);
    setError('');
    try {
      const state = await post('/api/upscale/' + path, path === 'start' ?
        { gpu, account_id: selected, idle_minutes: idle } : {});
      if (path === 'start' || path === 'stop') setRuntime({ ...state, jobs });
      setRevision(value => value + 1);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!active) return;
    let current = true;
    api('/api/gallery?media_type=video&order=desc&page=1&limit=40')
      .then(data => { if (current) setVideos(list(data).filter(item => item.media_type === 'video')); })
      .catch(e => { if (current) setError(e.message); });
    return () => { current = false; };
  }, [active]);

  useEffect(() => {
    const url = file ? URL.createObjectURL(file) : '';
    setPreview(url);
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [file]);

  async function submit() {
    setBusy(true);
    setError('');
    try {
      const input = source ? { source_video_id: source } : { source_video: (await upload(file)).path };
      await post('/api/upscale/jobs', {
        ...input, ncnn_model: model, scale: output?.native ?? scale, tile, target_short: target,
      });
      setRevision(value => value + 1);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="video-upscale">
      <Section title="超分机器" action={<Status state={runtime?.state || 'off'} />}>
        <div className="stack">
          <ErrorBox error={error || runtime?.error} />
          {!occupied && <small className="muted">单独申请 Colab GPU，按所选账号消耗 CU。开机时会测试 Vulkan 支持。</small>}
          {occupied ? (
            <>
              <strong>{runtime.actual_gpu || runtime.gpu} · {accounts.find(a => a.id === selected)?.label || selected}</strong>
              <span>{runtime.message}</span>
              <small>运行 {Math.floor((runtime.uptime || 0) / 60)} 分钟 · 空闲 {runtime.idle_minutes || idle} 分钟关机</small>
              {runtime.memory_total > 0 && <span>显存 {(runtime.memory_used / 2 ** 30).toFixed(1)} / {(runtime.memory_total / 2 ** 30).toFixed(1)} GiB</span>}
              {runtime.quota && <span>账号剩余 {runtime.quota.balance ?? '—'} CU · 本次约 {Number(runtime.session_cu_used || 0).toFixed(2)} CU</span>}
              {runtime.rate_hourly > 0 && <small>超分用量估算 · {Number(runtime.rate_hourly).toFixed(2)} CU/h</small>}
              <Button disabled={busy} onClick={() => action('stop')}>关闭超分机器</Button>
            </>
          ) : accounts.length ? (
            <>
              <Field label="Colab 账号">
                <select value={selected} disabled={busy} onChange={e => setAccount(e.target.value)}>
                  {accounts.map(a => <option key={a.id} value={a.id}>{a.label || a.id} {a.account_email}</option>)}
                </select>
              </Field>
              <Field label="GPU">
                <select value={gpu} disabled={busy} onChange={e => setGpu(e.target.value)}>
                  {!gpus.length && <option value="">暂无可选 GPU</option>}
                  {gpus.map(card => <option key={card.id} value={card.id}>{card.name}</option>)}
                </select>
              </Field>
              <Field label="空闲自动关机">
                <select value={idle} disabled={busy} onChange={e => setIdle(Number(e.target.value))}>
                  {[10, 30, 60, 120].map(n => <option value={n} key={n}>{n} 分钟</option>)}
                </select>
              </Field>
              <Button primary disabled={busy || !runtime || !gpus.length || IS_DEMO} onClick={() => action('start')}>申请超分机器</Button>
            </>
          ) : <Button onClick={openSettings}>绑定 Colab 账号</Button>}
        </div>
      </Section>
      <Section title="源视频">
        <div className="stack">
          <Field label="最近的图库视频">
            <select value={source} disabled={busy} onChange={e => {
              setSource(e.target.value);
              setFile(null);
              setSize(videos.find(item => item.id === e.target.value));
            }}>
              <option value="">从图库选择，或上传本地视频</option>
              {videos.map(item => <option key={item.id} value={item.id}>{item.filename || item.id}</option>)}
            </select>
          </Field>
          <label className="upload-field">
            {file?.name || '选择本地视频 · MP4 / MOV / WebM / MKV'}
            <input type="file" accept=".mp4,.mov,.webm,.mkv" disabled={busy} onChange={e => {
              const selected = e.target.files[0];
              if (!selected) return;
              setFile(selected);
              setSource('');
              setSize(null);
              e.target.value = '';
            }} />
          </label>
          {active && videoUrl && <video key={videoUrl} controls preload="metadata" src={videoUrl} onLoadedMetadata={e => {
            setSize({ width: e.target.videoWidth, height: e.target.videoHeight });
          }} />}
        </div>
      </Section>
      <Section title="Real-ESRGAN · Vulkan">
        <div className="stack">
          <Field label="超分模型">
            <select disabled={busy} value={model} onChange={e => {
              setModel(e.target.value);
              setScale(upscaleModels[e.target.value].scales[0]);
            }}>
              {Object.entries(upscaleModels).map(([id, item]) => (
                <option key={id} value={id}>{item.label}</option>
              ))}
            </select>
          </Field>
          <div className="upscale-model-info" role="status" aria-atomic="true">
            <strong>{selectedModel.label} · {selectedModel.scales.map(n => n + '×').join(' / ')}</strong>
            <span>{selectedModel.description}</span>
            <small className="muted">{selectedModel.performance}</small>
          </div>
          <Field label="目标分辨率" hint="按短边等比例缩放，横屏和竖屏均适用">
            <select value={target} disabled={busy} onChange={e => setTarget(Number(e.target.value))}>
              <option value="0">自定义倍率</option>
              <option value="1080">1080p · 全高清</option>
              <option value="1440">1440p · 2K</option>
              <option value="2160">2160p · 4K</option>
              <option value="4320">4320p · 8K</option>
            </select>
          </Field>
          {!target && <Field label="放大倍率">
            <select value={scale} disabled={busy || selectedModel.scales.length === 1} onChange={e => setScale(Number(e.target.value))}>
              {selectedModel.scales.map(n => <option key={n} value={n}>{n}×</option>)}
            </select>
          </Field>}
          <Field label="分块大小" hint="显存不足时选较小的分块">
            <select value={tile} disabled={busy} onChange={e => setTile(Number(e.target.value))}>
              {[64, 128, 256, 512].map(n => <option key={n} value={n}>{n} px</option>)}
            </select>
          </Field>
          {output ? <div className="upscale-model-info" role="status">
            <strong>原片 {size.width} × {size.height} → 输出 {output.w} × {output.h}</strong>
            <span>尺寸约 {+output.ratio.toFixed(2)}× · 总像素约为原片的 {+output.pixels.toFixed(2)} 倍</span>
            <small className="muted">模型 {output.native}×{output.ratio > output.native
              ? '，再由 FFmpeg 放大到目标尺寸，额外放大不会增加 AI 细节'
              : output.ratio < output.native ? '，再由 FFmpeg 缩小到目标尺寸' : ''}</small>
            {output.ratio <= 1 && <span>目标尺寸未超过原片，仍会执行超分并消耗 GPU 时间。</span>}
          </div> : <small className="muted">{source || file ? '暂未读取到尺寸，提交后将按源视频计算。' : '选择视频后可预览输出尺寸。'}</small>}
          <small className="muted">输出 MP4，按源视频平均帧率编码，保留首条音轨。开机会准备模型，需要超分 GPU 支持 Vulkan。</small>

          {IS_DEMO ? <p>演示版仅供预览，请在部署版提交视频。</p> :
            <Button primary disabled={!ready || busy || (!source && !file)} onClick={submit}>{busy ? '正在提交…' : '开始视频超分'}</Button>}
        </div>
      </Section>
      <Section title="超分任务" action={<Button onClick={() => navigate('gallery')}>打开图库</Button>}>
        <div className="stack">
          {!jobs.length && <small className="muted">提交的视频会在这里依次处理，完成后自动保存到图库。</small>}
          {jobs.map(job => (
            <article className="stack" key={job.id}>
              <strong>{job.filename} · {job.options.target_short ? '短边 ' + job.options.target_short + ' px' : job.options.scale + '×'}</strong>
              <div className="row between">
                <span>{{ queued: '排队中', running: job.stage, completed: '已完成', failed: '失败', cancelled: '已取消' }[job.status]}</span>
                {['queued', 'running'].includes(job.status) &&
                  <Button disabled={busy} onClick={() => action('jobs/' + job.id + '/cancel')}>取消</Button>}
                {job.result && <a href={job.result} download>下载 MP4</a>}
              </div>
              {job.status === 'running' && <progress value={job.progress} max="100" />}
              <ErrorBox error={job.error} />
            </article>
          ))}
        </div>
      </Section>
    </div>
  );
}
