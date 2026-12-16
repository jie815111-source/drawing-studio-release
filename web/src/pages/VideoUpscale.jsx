import { upscaleSize } from '../upscaleSize';
import React, { useEffect, useRef, useState } from 'react';
import { Coins, Cpu, Film, Power, RefreshCw, RotateCcw } from 'lucide-react';
import { api, IS_DEMO, list, patch, post, upload } from '../api';
import { Button, ErrorBox, Field, Section, Status } from '../ui';
import { formatCu } from '../taskData';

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

function recommendTile(gpu) {
  const name = String(gpu || '').toUpperCase();
  if (name.includes('H100') || name.includes('G4')) return 512;
  if (name.includes('A100') || name.includes('L4')) return 256;
  return 128;
}

const gpuHints = {
  T4: '16 GB · 视频超分首选',
  L4: '24 GB · 适合 4× 和较大分块',
  V100: '16 GB · 可用，优先选 T4 或 L4',
  A100: '40 GB · 余量充足，费用更高',
  G4: '96 GB · 通常不需要为超分申请',
  H100: '80 GB · 通常不需要为超分申请',
};

const defaultConfig = {
  account_id: '',
  gpu: 'T4',
  mode: 'temporary',
  idle_minutes: 30,
  gpu_strategy: 'single',
  fallback_gpus: ['L4', 'V100', 'T4'],
  auto_retry: false,
  high_ram: false,
  model: 'realesr-animevideov3',
  scale: 2,
  tile: 128,
  target_short: 0,
  fit_target: true,
  backend: 'vulkan',
};

function formatUptime(seconds) {
  if (!seconds || seconds <= 0) return '未运行';
  const value = Math.floor(seconds);
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  return hours > 0 ? `${hours} 小时 ${minutes} 分钟` : `${minutes} 分钟 ${value % 60} 秒`;
}

function upscaleStopResult(runtime, logs) {
  const state = runtime?.state;
  if (runtime?.endpoint || ['allocating', 'waiting_for_capacity', 'bootstrapping', 'ready', 'stopping', 'error', 'disconnected', 'allocation_unknown'].includes(state)) {
    if (state === 'stopping') return { tone: '', text: '正在关闭超分机器。看到“已确认释放”才算关闭成功。' };
    return { tone: 'bad', text: '超分机器还没有确认关闭。' };
  }
  for (let index = logs.length - 1; index >= 0; index -= 1) {
    const message = typeof logs[index] === 'string' ? logs[index] : (logs[index].message || '');
    if (/关闭未成功|关闭失败/.test(message)) return { tone: 'bad', text: '最近一次关闭没有成功，机器可能仍在运行。' };
    if (message.includes('已确认释放')) return { tone: 'ok', text: '最近一次关闭已确认，Colab 已释放超分机器。' };
    if (/已停止运行时|已确认无活跃实例|已完成状态复位/.test(message)) return { tone: 'ok', text: '最近一次关闭已完成，当时没有需要释放的超分机器。' };
  }
  return { tone: '', text: '还没有关机记录。' };
}

export default function VideoUpscale({ active, settings, navigate, openSettings }) {
  const [videos, setVideos] = useState([]);
  const [source, setSource] = useState('');
  const [file, setFile] = useState(null);
  const [config, setConfig] = useState(defaultConfig);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [preview, setPreview] = useState('');
  const [size, setSize] = useState(null);
  const [runtime, setRuntime] = useState(null);
  const [gpus, setGpus] = useState([]);
  const [gpuInfo, setGpuInfo] = useState(null);
  const [revision, setRevision] = useState(0);
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));
  const [tileManual, setTileManual] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(true);
  const [livePreviewOpen, setLivePreviewOpen] = useState(true);
  const loadedConfig = useRef(false);
  const selectedModel = upscaleModels[config.model] || upscaleModels['realesr-animevideov3'];
  const output = upscaleSize(size, config.target_short, config.scale, selectedModel.scales, config.fit_target);
  const videoUrl = source ? '/api/gallery/' + encodeURIComponent(source) + '/media' : preview;
  const ready = runtime?.state === 'ready';
  const occupied = Boolean(runtime?.endpoint) || ['allocating', 'waiting_for_capacity', 'allocation_unknown', 'bootstrapping', 'stopping'].includes(runtime?.state);
  const waiting = runtime?.state === 'waiting_for_capacity';
  const unknown = ['allocation_unknown', 'disconnected', 'error'].includes(runtime?.state);
  const accounts = (settings?.colab_accounts || []).filter(item => item.configured);
  const selected = occupied ? runtime.colab_account : config.account_id || accounts.find(item => item.active)?.id || accounts[0]?.id;
  const jobs = runtime?.jobs || [];
  const running = jobs.some(job => ['running', 'queued'].includes(job.status));
  const breakdown = runtime?.cu_breakdown || {};
  const upscaleScope = breakdown.upscale || {};
  const imageScope = breakdown.image || {};
  const llmScope = breakdown.llm || {};
  const balance = runtime?.quota?.balance ?? gpuInfo?.balance;
  const assignments = gpuInfo?.assignments_count;
  const rate = runtime?.rate_hourly || upscaleScope.rate_hourly || 0;
  const sessionCu = runtime?.session_cu_used ?? upscaleScope.session_cu_used;
  const totalCu = runtime?.total_cu_used ?? upscaleScope.total_cu_used ?? 0;
  const shared = Boolean(runtime?.shared_account || upscaleScope.shared_account);
  const memoryUsed = runtime?.memory_used;
  const memoryTotal = runtime?.memory_total;
  const memoryPercent = memoryTotal > 0 ? Math.min(100, (memoryUsed / memoryTotal) * 100) : 0;
  const gpuUtil = Number.isFinite(runtime?.gpu_util) ? runtime.gpu_util : null;
  const waitRemain = waiting && runtime?.next_retry_at ? Math.max(0, Math.ceil(runtime.next_retry_at - nowSec)) : 0;
  const locked = occupied && !unknown;
  const tileGpu = runtime?.actual_gpu || config.gpu;
  const suggestedTile = recommendTile(tileGpu);
  const availableBackends = runtime?.upscale_backends || [];
  const chosenBackend = availableBackends.includes(config.backend) ? config.backend : (availableBackends[0] || config.backend);
  const backendLabel = chosenBackend === 'cuda' ? 'CUDA' : chosenBackend === 'vulkan' ? 'Vulkan' : '待检测';
  const logs = runtime?.logs || [];
  const stopResult = upscaleStopResult(runtime, logs);

  function update(changes) {
    setConfig(current => ({ ...current, ...changes }));
  }

  async function loadGpus(accountId = selected) {
    if (!accountId || IS_DEMO) return;
    const data = await api('/api/upscale/gpus?account_id=' + encodeURIComponent(accountId));
    const cards = (data.gpus || []).filter(card => card.id !== 'CPU' && Object.hasOwn(gpuHints, card.id));
    setGpus(cards);
    setGpuInfo(data);
    setConfig(current => {
      if (cards.some(card => card.id === current.gpu)) return current;
      const gpu = cards[0]?.id || current.gpu;
      return tileManual ? { ...current, gpu } : { ...current, gpu, tile: recommendTile(gpu) };
    });
  }

  useEffect(() => {
    if (!active || IS_DEMO) return;
    let current = true;
    let timer;
    async function load() {
      try {
        const state = await api('/api/upscale/runtime');
        if (!current) return;
        setRuntime(state);
        if (state.config && !loadedConfig.current) {
          loadedConfig.current = true;
          setConfig({ ...defaultConfig, ...state.config });
          setTileManual(state.config.tile !== recommendTile(state.config.gpu));
        }
      } catch (e) {
        if (current) setError(e.message);
      } finally {
        if (current) timer = setTimeout(load, 2000);
      }
    }
    load();
    return () => { current = false; clearTimeout(timer); };
  }, [active, revision]);

  useEffect(() => {
    if (!active || !selected || IS_DEMO) return;
    let current = true;
    loadGpus(selected).catch(e => { if (current) setError(e.message); });
    return () => { current = false; };
  }, [active, selected]);

  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(() => setNowSec(Math.floor(Date.now() / 1000)), 1000);
    return () => clearInterval(timer);
  }, [waiting]);

  useEffect(() => {
    if (!active) return;
    let current = true;
    api('/api/gallery?media_type=video&order=desc&page=1&limit=40')
      .then(data => { if (current) setVideos(list(data).filter(item => item.media_type === 'video')); })
      .catch(e => { if (current) setError(e.message); });
    return () => { current = false; };
  }, [active, revision]);

  useEffect(() => {
    const url = file ? URL.createObjectURL(file) : '';
    setPreview(url);
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [file]);

  async function action(path, body) {
    if (path === 'stop' && running && !window.confirm('关闭超分机器会取消正在处理和排队的视频，继续吗？')) return;
    if (path === 'reset' && !window.confirm('复位只会清理超分机器，不会影响生图和大模型。确定复位？')) return;
    setBusy(path);
    setError('');
    try {
      const state = await post('/api/upscale/' + path, body || {});
      if (path === 'start' || path === 'stop' || path === 'reset') setRuntime({ ...state, jobs, config });
      setRevision(value => value + 1);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy('');
    }
  }

  async function saveConfig() {
    setBusy('save');
    setError('');
    try {
      const saved = await patch('/api/upscale/config', { ...config, account_id: selected || config.account_id });
      setConfig({ ...defaultConfig, ...saved.config });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy('');
    }
  }

  async function refresh() {
    setBusy('refresh');
    setError('');
    try {
      const state = await api('/api/upscale/runtime');
      setRuntime(state);
      if (selected) await loadGpus(selected);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy('');
    }
  }

  async function submit() {
    setBusy('submit');
    setError('');
    try {
      const input = source ? { source_video_id: source } : { source_video: (await upload(file)).path };
      await post('/api/upscale/jobs', {
        ...input,
        ncnn_model: config.model,
        scale: output?.native ?? config.scale,
        tile: config.tile,
        target_short: config.target_short,
        fit_target: config.fit_target,
        backend: chosenBackend,
      });
      setRevision(value => value + 1);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy('');
    }
  }

  const account = accounts.find(item => item.id === selected);

  return (
    <div className="machine-layout video-upscale">
      <div className="stack">
        {!accounts.length && !IS_DEMO && (
          <div className="machine-auth-alert" role="status">
            <span>尚未绑定 Google Colab 账号，开机前需先完成授权。</span>
            <Button primary className="mini-btn" onClick={openSettings}>前往设置完成授权</Button>
          </div>
        )}
        <section className="machine-card">
          <div className="row between wrap" style={{ gap: 8 }}>
            <div className="row wrap" style={{ gap: 8 }}>
              <Status state={runtime?.state || 'off'} />
              <span className="pill tone-muted">Real-ESRGAN · {backendLabel}</span>
              {shared && <span className="cu-compare-pill">同号多开 · 已独立分账</span>}
            </div>
            <Button className="mini-btn" disabled={busy === 'refresh' || IS_DEMO} onClick={refresh}>
              <RefreshCw size={13} />
              {busy === 'refresh' ? '刷新中…' : '刷新额度与状态'}
            </Button>
          </div>
          <h2>
            {selectedModel.label}
            <span className="muted" style={{ fontSize: 14, fontWeight: 500, marginLeft: 8 }}>
              · {runtime?.actual_gpu || runtime?.gpu || config.gpu}
            </span>
          </h2>
          <p className="muted">{runtime?.message || (ready ? '视频超分已就绪' : '超分机器未启动。开机后会同时检查 Vulkan 和 CUDA。')}</p>
          {waiting && (
            <div className="waiting-banner" role="status">
              <div className="row between wrap" style={{ gap: 8 }}>
                <div>
                  <strong>超分排队抢卡中 · 第 {runtime.retry_attempt || 0}/{runtime.retry_max || 0} 轮</strong>
                  <div className="muted small">
                    当前目标：{runtime.current_target_gpu || runtime.gpu}
                    {runtime.next_retry_at ? ` · 下次探测：${waitRemain}s` : ''}
                  </div>
                </div>
                <Button className="mini-btn" disabled={!!busy} onClick={() => action('stop')}>
                  <Power size={14} />
                  停止抢卡
                </Button>
              </div>
            </div>
          )}
          <div className="machine-metrics-grid">
            <div className="kpi-card">
              <small><Coins size={12} />账号总剩余额度</small>
              <strong>{balance != null ? formatCu(balance) : '—'}</strong>
              <span>{assignments != null ? `活跃实例 ${assignments} 个${shared ? '（含其他服务）' : ''}` : 'Colab Compute Units'}</span>
            </div>
            <div className="kpi-card">
              <small><Film size={12} />超分独立消耗</small>
              <strong>{sessionCu > 0 ? formatCu(sessionCu) : rate > 0 ? `${Number(rate).toFixed(2)} CU/h` : `${Number(totalCu || 0).toFixed(2)} CU 累计`}</strong>
              <span>{rate > 0 ? `费率 ${Number(rate).toFixed(2)} CU/h · 累计 ${Number(totalCu || 0).toFixed(2)} CU` : `累计 ${Number(totalCu || 0).toFixed(2)} CU（独立计数）`}</span>
            </div>
            <div className="kpi-card">
              <small><Cpu size={12} />生图 / 大模型对照</small>
              <strong>{Number(imageScope.total_cu_used || 0).toFixed(2)} / {Number(llmScope.total_cu_used || 0).toFixed(2)} CU</strong>
              <span>生图{imageScope.active ? '运行中' : '未开机'} · 大模型{llmScope.active ? '运行中' : '未开机'}</span>
            </div>
            <div className="kpi-card">
              <small>超分运行时长与任务</small>
              <strong>{formatUptime(runtime?.uptime)}</strong>
              <span>累计任务 {runtime?.job_count ?? jobs.length} 个 · {runtime?.mode === 'persistent' ? '持久模式' : `空闲 ${runtime?.idle_minutes || config.idle_minutes} 分关机`}</span>
            </div>
          </div>
          <div className="memory-label">
            <span>超分显存使用</span>
            <strong>
              {memoryTotal > 0
                ? `${(memoryUsed / 1073741824).toFixed(1)} / ${(memoryTotal / 1073741824).toFixed(1)} GB`
                : '— / — GB'}
            </strong>
          </div>
          <progress max="100" value={memoryPercent} style={{ marginBottom: 14 }} />
          <div className="memory-label">
            <span>GPU 利用率</span>
            <strong>{gpuUtil == null ? '—' : `${gpuUtil}%`}</strong>
          </div>
          <progress max="100" value={gpuUtil || 0} style={{ marginBottom: 14 }} />
          <ErrorBox error={error || runtime?.error} />
          <div className="row actions wrap">
            {!occupied && !unknown && (
              <Button primary disabled={!!busy || !selected || IS_DEMO} onClick={() => action('start', { ...config, account_id: selected })}>
                <Power size={17} />
                {busy === 'start' ? '正在申请…' : `启动 ${config.gpu} 视频超分`}
              </Button>
            )}
            {occupied && (
              <Button disabled={!!busy} onClick={() => action('stop')}>
                <Power size={17} />
                {busy === 'stop' ? '正在停止…' : waiting ? '停止抢卡' : '关闭超分机器'}
              </Button>
            )}
            {unknown && (
              <Button primary disabled={!!busy} onClick={() => action('reset')}>
                <RotateCcw size={16} />
                {busy === 'reset' ? '正在复位…' : '安全复位（不影响生图和大模型）'}
              </Button>
            )}
          </div>
          {account && <small className="muted">当前账号 {account.label || account.id}{account.account_email ? ` · ${account.account_email}` : ''}。超分消耗单独记账，不占用生图或大模型的会话。</small>}
        </section>

        <Section title="算力与超分配置" action={<Button className="mini-btn" disabled={!!busy || locked || IS_DEMO} onClick={saveConfig}>{busy === 'save' ? '保存中…' : '保存配置'}</Button>}>
          <Field label="算力账号（Colab）" hint="可与生图、大模型共用账号，额度分别核算">
            <select value={selected || ''} disabled={locked || !!busy} onChange={e => update({ account_id: e.target.value })}>
              {accounts.map(item => (
                <option key={item.id} value={item.id}>{item.label || item.id}{item.account_email ? ` · ${item.account_email}` : ''}</option>
              ))}
            </select>
          </Field>
          <Field label="GPU 型号" hint="开机后同时检查 Vulkan 和 CUDA，至少一种可用即可启动">
            <select value={config.gpu} disabled={locked || !!busy} onChange={e => {
              const gpu = e.target.value;
              update(tileManual ? { gpu } : { gpu, tile: recommendTile(gpu) });
            }}>
              {(gpus.length ? gpus : Object.keys(gpuHints).map(id => ({ id }))).map(card => (
                <option key={card.id} value={card.id}>{card.id} · {gpuHints[card.id]}</option>
              ))}
            </select>
          </Field>
          {['A100', 'T4'].includes(config.gpu) && (
            <label className="row" style={{ gap: 8 }}>
              <input type="checkbox" checked={config.high_ram} disabled={locked} onChange={e => update({ high_ram: e.target.checked })} />
              <span>启用高内存形态</span>
            </label>
          )}
          <Field label="空闲自动关机（分钟）">
            <input type="number" min="1" max="1440" value={config.idle_minutes} disabled={locked || config.mode === 'persistent'} onChange={e => update({ idle_minutes: Math.max(1, Math.min(1440, Number(e.target.value) || 30)) })} />
          </Field>
          <div className="mode-options">
            {[
              ['temporary', '临时模式', `超分空闲 ${config.idle_minutes} 分钟自动关闭，不影响生图和大模型`],
              ['persistent', '持久模式', '不自动空闲关机，用完请手动关闭'],
            ].map(([value, name, hint]) => (
              <label key={value} className={`choice ${config.mode === value ? 'selected' : ''}`}>
                <input type="radio" name="upscale-mode" checked={config.mode === value} disabled={locked} onChange={() => update({ mode: value })} />
                <span><strong>{name}</strong><small>{hint}</small></span>
              </label>
            ))}
          </div>
          <div className="capacity-policy-box">
            <Field label="抢卡策略" hint="固定单卡只申请目标型号；自动轮询会在无空闲时依次探测候选卡">
              <div className="strategy-tabs" role="radiogroup" aria-label="超分抢卡策略">
                <button type="button" role="radio" aria-checked={config.gpu_strategy === 'single'} className={config.gpu_strategy === 'single' ? 'active' : ''} disabled={locked} onClick={() => update({ gpu_strategy: 'single' })}>仅抢指定卡</button>
                <button type="button" role="radio" aria-checked={config.gpu_strategy === 'fallback'} className={config.gpu_strategy === 'fallback' ? 'active' : ''} disabled={locked} onClick={() => update({ gpu_strategy: 'fallback' })}>自动轮询候选卡</button>
              </div>
            </Field>
            {config.gpu_strategy === 'fallback' && (
              <div className="fallback-gpu-list">
                {Object.keys(gpuHints).map(id => {
                  const primary = id === config.gpu;
                  const checked = primary || config.fallback_gpus.includes(id);
                  return (
                    <label key={id} className={`fallback-gpu-chip${checked ? ' checked' : ''}`}>
                      <input type="checkbox" checked={checked} disabled={primary || locked} onChange={() => update({
                        fallback_gpus: checked ? config.fallback_gpus.filter(item => item !== id) : [...config.fallback_gpus, id],
                      })} />
                      <span>{id}</span>
                    </label>
                  );
                })}
              </div>
            )}
            <label className="row" style={{ gap: 8, marginTop: 8 }}>
              <input type="checkbox" checked={config.auto_retry} disabled={locked} onChange={e => update({ auto_retry: e.target.checked })} />
              <strong>无空闲卡时自动排队抢卡</strong>
            </label>
          </div>
        </Section>
      </div>

      <div className="stack">
        <Section title="源视频">
          <div className="stack">
            <Field label="最近的图库视频">
              <select value={source} disabled={!!busy} onChange={e => {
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
              <input type="file" accept=".mp4,.mov,.webm,.mkv" disabled={!!busy} onChange={e => {
                const chosen = e.target.files[0];
                if (!chosen) return;
                setFile(chosen);
                setSource('');
                setSize(null);
                e.target.value = '';
              }} />
            </label>
            {active && videoUrl && <video className={previewOpen ? '' : 'preview-collapsed'} key={videoUrl} controls preload="metadata" src={videoUrl} onLoadedMetadata={e => {
              setSize({ width: e.target.videoWidth, height: e.target.videoHeight });
            }} />}
            {videoUrl && (
              <Button onClick={() => setPreviewOpen(open => !open)}>{previewOpen ? '收起预览' : '展开预览'}</Button>
            )}
          </div>
        </Section>
        <Section title={`Real-ESRGAN · ${backendLabel}`}>
          <div className="stack">
            <Field label="超分方式" hint={availableBackends.length > 1 ? '这台机器两种都可用，提交前可以选择' : ready ? '这台机器目前只支持这一种' : '开机并完成检测后，可在这里选择'}>
              <select value={chosenBackend} disabled={!!busy || availableBackends.length < 2} onChange={e => update({ backend: e.target.value })}>
                <option value="vulkan" disabled={ready && !availableBackends.includes('vulkan')}>Vulkan</option>
                <option value="cuda" disabled={ready && !availableBackends.includes('cuda')}>CUDA</option>
              </select>
            </Field>
            <Field label="超分模型">
              <select disabled={!!busy} value={config.model} onChange={e => update({
                model: e.target.value,
                scale: upscaleModels[e.target.value].scales[0],
              })}>
                {Object.entries(upscaleModels).map(([id, item]) => <option key={id} value={id}>{item.label}</option>)}
              </select>
            </Field>
            <div className="upscale-model-info" role="status" aria-atomic="true">
              <strong>{selectedModel.label} · {selectedModel.scales.map(n => n + '×').join(' / ')}</strong>
              <span>{selectedModel.description}</span>
              <small className="muted">{selectedModel.performance}</small>
            </div>
            <Field label="目标分辨率" hint="按短边等比例缩放，横屏和竖屏均适用">
              <select value={config.target_short} disabled={!!busy} onChange={e => update({ target_short: Number(e.target.value) })}>
                <option value="0">自定义倍率</option>
                <option value="1080">1080p · 全高清</option>
                <option value="1440">1440p · 2K</option>
                <option value="2160">2160p · 4K</option>
                <option value="4320">4320p · 8K</option>
              </select>
            </Field>
            {!config.target_short && (
              <Field label="放大倍率">
                <select value={config.scale} disabled={!!busy || selectedModel.scales.length === 1} onChange={e => update({ scale: Number(e.target.value) })}>
                  {selectedModel.scales.map(n => <option key={n} value={n}>{n}×</option>)}
                </select>
              </Field>
            )}
            {config.target_short > 0 && (
              <Field label="输出尺寸" hint="对齐会缩放到所选分辨率；保留则输出模型放大后的原始尺寸">
                <select value={config.fit_target ? 'fit' : 'native'} disabled={!!busy} onChange={e => update({ fit_target: e.target.value === 'fit' })}>
                  <option value="fit">对齐目标分辨率</option>
                  <option value="native">保留模型原始尺寸</option>
                </select>
              </Field>
            )}
            <Field label="分块大小" hint={`${tileGpu} 推荐 ${suggestedTile} px。显存不足时改小，仍可手动调整`}>
              <select value={config.tile} disabled={!!busy} onChange={e => {
                setTileManual(true);
                update({ tile: Number(e.target.value) });
              }}>
                {[64, 128, 256, 512].map(n => <option key={n} value={n}>{n} px{n === suggestedTile ? ' · 推荐' : ''}</option>)}
              </select>
            </Field>
            {config.tile !== suggestedTile && (
              <Button disabled={!!busy} onClick={() => {
                setTileManual(false);
                update({ tile: suggestedTile });
              }}>改用推荐分块 {suggestedTile} px</Button>
            )}
            {output ? (
              <div className="upscale-model-info" role="status">
                <strong>原片 {size.width} × {size.height} → 输出 {output.w} × {output.h}</strong>
                <span>尺寸约 {+output.ratio.toFixed(2)}× · 总像素约为原片的 {+output.pixels.toFixed(2)} 倍</span>
                <small className="muted">模型 {output.native}× 输出 {output.modelW} × {output.modelH}{
                  !output.resized ? ''
                    : output.w * output.h < output.modelW * output.modelH
                      ? '，再缩小到目标尺寸'
                      : '，再放大到目标尺寸，额外放大会增加像素但不会增加 AI 细节'
                }</small>
                {output.ratio <= 1 && <span>目标尺寸未超过原片，仍会执行超分并消耗 GPU 时间。</span>}
              </div>
            ) : <small className="muted">{source || file ? '暂未读取到尺寸，提交后将按源视频计算。' : '选择视频后可预览输出尺寸。'}</small>}
            <small className="muted">输出 MP4，保留首条音轨。机器未就绪时不能提交。峰值期建议开启排队抢卡。</small>
            {IS_DEMO ? <p>演示版仅供预览，请在部署版提交视频。</p> : (
              <Button primary disabled={!ready || !!busy || (!source && !file)} onClick={submit}>
                {busy === 'submit' ? '正在提交…' : ready ? '开始视频超分' : '请先启动超分机器'}
              </Button>
            )}
          </div>
        </Section>
        <Section title="超分任务" action={<Button onClick={() => navigate('gallery')}>打开图库</Button>}>
          <div className="stack">
            {!jobs.length && <small className="muted">提交的视频会在这里依次处理，完成后自动保存到图库。</small>}
            {jobs.map(job => (
              <article className="stack" key={job.id}>
                <strong>{job.filename} · {job.options.target_short
                  ? (job.options.fit_target === false ? '模型 ' : '短边 ') + (job.options.fit_target === false ? job.options.scale + '×' : job.options.target_short + ' px')
                  : job.options.scale + '×'}</strong>
                <div className="row between">
                  <span>{{ queued: '排队中', running: job.stage, completed: '已完成', failed: '失败', cancelled: '已取消' }[job.status]}</span>
                  {['queued', 'running'].includes(job.status) && (
                    <Button disabled={!!busy} onClick={() => action('jobs/' + job.id + '/cancel')}>取消</Button>
                  )}
                  {job.result && <a href={job.result} download>下载 MP4</a>}
                </div>
                {job.status === 'running' && <progress value={job.progress} max="100" />}
                {job.status === 'running' && job.preview && (
                  <div className="stack">
                    <Button onClick={() => setLivePreviewOpen(open => !open)}>{livePreviewOpen ? '收起超分预览' : '展开超分预览'}</Button>
                    {livePreviewOpen && (
                      <img className="upscale-live-preview" alt="最近完成的一帧" src={`/api/upscale/jobs/${job.id}/preview?t=${job.preview_at}`} />
                    )}
                  </div>
                )}
                <ErrorBox error={job.error} />
              </article>
            ))}
          </div>
        </Section>

        <Section title="运行日志">
          <div className="stack">
            <div className={`upscale-stop-result ${stopResult.tone}`} role="status">{stopResult.text}</div>
            <div className="logs">
              {logs.length ? logs.slice().reverse().map((item, index) => {
                const message = typeof item === 'string' ? item : (item.message || item.text || '');
                const tone = /关闭未成功|关闭失败/.test(message) ? 'bad' : /已确认释放|已停止运行时|已确认无活跃实例/.test(message) ? 'ok' : '';
                return (
                  <div key={`${item.time || index}-${index}`} className={tone}>
                    {item.time ? new Date(Number(item.time) * 1000).toLocaleString('zh-CN') + ' · ' : ''}{message}
                  </div>
                );
              }) : <p>暂无运行日志。开机和关机后会留在这里。</p>}
            </div>
          </div>
        </Section>
      </div>
    </div>
  );
}
