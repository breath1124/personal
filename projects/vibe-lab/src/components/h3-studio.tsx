"use client";

import { ChangeEvent, FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  DEFAULT_H3_ENDPOINT,
  DEFAULT_H3_EXPIRES_AT,
  formatCountdown,
  H3_DURATION_PRESETS,
  H3_HISTORY_KEY,
  H3_PROMPT_PRESETS,
  H3_QUALITY_PRESETS,
  H3_RATIO_PRESETS,
  H3_STORAGE_KEY,
  H3_UPSCALE_PRESETS,
  H3ConnectionConfig,
  H3Health,
  H3Job,
  H3Mode,
  H3Quality,
  normalizeEndpoint,
  STATIC_H3_DEMOS
} from "@/lib/h3";
import { usePersistentState } from "@/lib/storage";

interface UploadedImage {
  name: string;
  dataUrl: string;
}

/**
 * Buffers remote tunnel MP4 videos into a local Blob URL with progress UI
 * so playback runs smoothly at 24fps from local RAM without mid-play rebuffering.
 */
function BufferedVideo({
  src,
  autoPlay = false,
  eager = false
}: {
  src: string;
  autoPlay?: boolean;
  eager?: boolean;
}) {
  const isRemote = src.startsWith("http://") || src.startsWith("https://");
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [progress, setProgress] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [requested, setRequested] = useState<boolean>(eager);

  useEffect(() => {
    setRequested(eager);
  }, [src, eager]);

  useEffect(() => {
    if (!isRemote || !requested) return;
    let cancelled = false;
    let objectUrl: string | null = null;

    const load = async () => {
      setLoading(true);
      setError(null);
      setProgress(0);
      try {
        const res = await fetch(src, { cache: "force-cache" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const total = Number(res.headers.get("content-length") || 0);
        if (!res.body || !total) {
          const blob = await res.blob();
          if (cancelled) return;
          objectUrl = URL.createObjectURL(blob);
          setBlobUrl(objectUrl);
          setProgress(100);
          return;
        }
        const reader = res.body.getReader();
        const chunks: BlobPart[] = [];
        let loaded = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            chunks.push(value);
            loaded += value.byteLength;
            if (!cancelled) {
              setProgress(Math.min(99, Math.round((loaded / total) * 100)));
            }
          }
        }
        if (cancelled) return;
        const blob = new Blob(chunks, { type: "video/mp4" });
        objectUrl = URL.createObjectURL(blob);
        setBlobUrl(objectUrl);
        setProgress(100);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "视频缓冲失败");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void load();
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [src, isRemote, requested]);

  if (!isRemote) {
    return (
      <video
        className="h3-video-player"
        controls
        playsInline
        loop
        preload="metadata"
        src={src}
      />
    );
  }

  if (blobUrl) {
    return (
      <video
        key={blobUrl}
        className="h3-video-player"
        controls
        autoPlay={autoPlay}
        playsInline
        loop
        src={blobUrl}
      />
    );
  }

  return (
    <div className="h3-buffer-box">
      {loading ? (
        <>
          <div className="h3-spinner" aria-hidden="true" />
          <p style={{ margin: 0, fontWeight: 600 }}>
            正在缓冲视频到本地内存以实现无卡顿播放：{progress}%
          </p>
          <div className="h3-progress-bar">
            <div className="h3-progress-bar__fill" style={{ width: `${progress}%` }} />
          </div>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            跨国隧道下载完成后将直接从本地内存流畅播放与循环
          </p>
        </>
      ) : error ? (
        <>
          <p className="muted" style={{ margin: 0 }}>
            缓冲失败（{error}）
          </p>
          <button
            type="button"
            className="button button--secondary"
            onClick={() => setRequested(true)}
          >
            重新缓冲播放
          </button>
        </>
      ) : (
        <>
          <p className="muted" style={{ margin: 0 }}>
            点击先缓冲到本地内存再流畅播放（避免隧道边下边播卡顿）
          </p>
          <button
            type="button"
            className="button"
            onClick={() => setRequested(true)}
          >
            缓冲并流畅播放
          </button>
        </>
      )}
    </div>
  );
}

export function H3Studio() {
  const [conn, setConn, connHydrated] = usePersistentState<H3ConnectionConfig>(H3_STORAGE_KEY, {
    endpointUrl: DEFAULT_H3_ENDPOINT,
    accessToken: ""
  });
  const [history, setHistory] = usePersistentState<H3Job[]>(H3_HISTORY_KEY, []);

  const [showConfig, setShowConfig] = useState(false);
  const [health, setHealth] = useState<H3Health | null>(null);
  const [healthState, setHealthState] = useState<"checking" | "online" | "offline">("checking");
  const [healthError, setHealthError] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const [mode, setMode] = useState<H3Mode>("t2va");
  const [prompt, setPrompt] = useState<string>(H3_PROMPT_PRESETS[1].prompt);
  const [ratioId, setRatioId] = useState<string>("16:9");
  const [length, setLength] = useState<number>(124);
  const [quality, setQuality] = useState<H3Quality>("turbo");
  const [upscaleFactor, setUpscaleFactor] = useState<number>(1.0);
  const [seedText, setSeedText] = useState<string>("");

  const [firstFrame, setFirstFrame] = useState<UploadedImage | null>(null);
  const [lastFrame, setLastFrame] = useState<UploadedImage | null>(null);
  const [refImages, setRefImages] = useState<UploadedImage[]>([]);

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<H3Job | null>(null);
  const [remoteRecent, setRemoteRecent] = useState<H3Job[]>([]);

  useEffect(() => {
    if (!connHydrated) return;
    if (!conn.endpointUrl && DEFAULT_H3_ENDPOINT) {
      setConn((prev) => ({ ...prev, endpointUrl: DEFAULT_H3_ENDPOINT }));
    }
  }, [connHydrated, conn.endpointUrl, setConn]);

  const effectiveEndpoint = useMemo(
    () => normalizeEndpoint(conn.endpointUrl || DEFAULT_H3_ENDPOINT),
    [conn.endpointUrl]
  );

  const authHeaders = useMemo(() => {
    const h: Record<string, string> = {};
    if (conn.accessToken.trim()) {
      h.Authorization = `Bearer ${conn.accessToken.trim()}`;
    }
    return h;
  }, [conn.accessToken]);

  const checkHealth = useCallback(async () => {
    if (!effectiveEndpoint) {
      setHealth(null);
      setHealthState("offline");
      setHealthError("尚未配置 Colab 直连地址，当前展示离线样片。");
      return;
    }
    setHealthState((prev) => (prev === "online" ? "online" : "checking"));
    try {
      const res = await fetch(`${effectiveEndpoint}/api/health`, {
        headers: authHeaders,
        cache: "no-store"
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as H3Health;
      setHealth(data);
      setHealthState(data.status === "ready" && data.remaining_seconds > 0 ? "online" : "offline");
      setHealthError(null);

      try {
        const rec = await fetch(`${effectiveEndpoint}/api/recent`, {
          headers: authHeaders,
          cache: "no-store"
        });
        if (rec.ok) {
          const payload = (await rec.json()) as { items?: H3Job[] };
          const items = (payload.items || []).map((item) => ({
            ...item,
            absolute_video_url: item.video_url
              ? `${effectiveEndpoint}${item.video_url}`
              : undefined
          }));
          setRemoteRecent(items);
        }
      } catch {
        // Non-fatal
      }
    } catch (err) {
      setHealth(null);
      setHealthState("offline");
      setHealthError(
        err instanceof Error
          ? `直连后端当前不可达（${err.message}），可能已过期或关机。`
          : "直连后端当前不可达。"
      );
    }
  }, [effectiveEndpoint, authHeaders]);

  useEffect(() => {
    if (!connHydrated) return;
    void checkHealth();
    const timer = window.setInterval(() => {
      void checkHealth();
    }, 30000);
    return () => window.clearInterval(timer);
  }, [connHydrated, checkHealth]);

  useEffect(() => {
    const tick = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(tick);
  }, []);

  useEffect(() => {
    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) {
      return;
    }
    if (!effectiveEndpoint) return;

    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch(`${effectiveEndpoint}/api/jobs/${activeJob.job_id}`, {
          headers: authHeaders,
          cache: "no-store"
        });
        if (!res.ok) return;
        const next = (await res.json()) as H3Job;
        if (cancelled) return;
        const enriched: H3Job = {
          ...next,
          absolute_video_url: next.video_url ? `${effectiveEndpoint}${next.video_url}` : undefined
        };
        setActiveJob(enriched);
        if (enriched.status === "done") {
          setHistory((prev) => {
            const dedup = prev.filter((item) => item.job_id !== enriched.job_id);
            return [enriched, ...dedup].slice(0, 12);
          });
          void checkHealth();
        }
      } catch {
        // Keep polling transiently
      }
    };

    const id = window.setInterval(() => {
      void poll();
    }, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [activeJob, effectiveEndpoint, authHeaders, setHistory, checkHealth]);

  const expiresAtMs = health?.expires_at || DEFAULT_H3_EXPIRES_AT;
  const remainingSec = expiresAtMs > 0 ? Math.max(0, Math.floor((expiresAtMs - nowMs) / 1000)) : 0;

  const selectedRatio =
    H3_RATIO_PRESETS.find((r) => r.id === ratioId) ?? H3_RATIO_PRESETS[0];

  const readSingleImage = (
    event: ChangeEvent<HTMLInputElement>,
    setter: (img: UploadedImage | null) => void
  ) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (file.size > 10 * 1024 * 1024) {
      setSubmitError("单张图片请控制在 10MB 以内。");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setter({ name: file.name, dataUrl: reader.result });
        setSubmitError(null);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleRefImagesUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;
    const slotsLeft = Math.max(0, 4 - refImages.length);
    if (slotsLeft === 0) {
      setSubmitError("Ref2VA 最多支持上传 4 张参考图，请先移除不需要的图片。");
      return;
    }
    const batch = files.slice(0, slotsLeft);
    for (const file of batch) {
      if (file.size > 10 * 1024 * 1024) {
        setSubmitError(`图片 ${file.name} 超过 10MB 限制。`);
        continue;
      }
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === "string") {
          setRefImages((prev) =>
            prev.length >= 4 ? prev : [...prev, { name: file.name, dataUrl: reader.result as string }]
          );
          setSubmitError(null);
        }
      };
      reader.readAsDataURL(file);
    }
    event.target.value = "";
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!effectiveEndpoint) {
      setSubmitError("请先配置在线 Colab 后端地址。");
      return;
    }
    if (!prompt.trim()) {
      setSubmitError("请输入视频画面与声音描述。");
      return;
    }
    if (mode === "i2va" && !firstFrame) {
      setSubmitError("首尾帧图生模式需要上传至少一张首帧参考图。");
      return;
    }
    if (mode === "ref2va" && refImages.length === 0) {
      setSubmitError("Ref2VA 多图全参考模式请至少上传 1 张参考图。");
      return;
    }

    setSubmitting(true);
    setSubmitError(null);
    try {
      const parsedSeed = seedText.trim() ? Number.parseInt(seedText.trim(), 10) : undefined;
      const body: Record<string, unknown> = {
        prompt: prompt.trim(),
        mode,
        width: selectedRatio.width,
        height: selectedRatio.height,
        length,
        quality,
        upscale_factor: upscaleFactor,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : undefined
      };
      if (mode === "i2va" && firstFrame) {
        body.first_frame_base64 = firstFrame.dataUrl;
        if (lastFrame) body.last_frame_base64 = lastFrame.dataUrl;
      }
      if (mode === "ref2va") {
        body.ref_images_base64 = refImages.map((img) => img.dataUrl);
      }

      const res = await fetch(`${effectiveEndpoint}/api/generate`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders
        },
        body: JSON.stringify(body)
      });

      if (!res.ok) {
        const errPayload = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(errPayload.detail || `提交失败 (${res.status})`);
      }

      const created = (await res.json()) as {
        job_id: string;
        status: "queued";
        position: number;
        width: number;
        height: number;
        length: number;
        seed: number;
        mode: H3Mode;
        quality: H3Quality;
        upscale_factor: number;
      };

      setActiveJob({
        job_id: created.job_id,
        status: "queued",
        prompt: prompt.trim(),
        width: created.width,
        height: created.height,
        final_width: created.width,
        final_height: created.height,
        length: created.length,
        seed: created.seed,
        mode: created.mode,
        quality: created.quality,
        upscale_factor: created.upscale_factor,
        progress_text: `任务已提交（排队第 ${created.position} 位），等待 L4 GPU 执行...`
      });
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "提交生成任务失败");
    } finally {
      setSubmitting(false);
    }
  };

  const galleryItems = useMemo(() => {
    const map = new Map<string, H3Job>();
    for (const item of remoteRecent) {
      if (item.absolute_video_url) map.set(item.job_id, item);
    }
    for (const item of history) {
      if (item.absolute_video_url && !map.has(item.job_id)) {
        map.set(item.job_id, item);
      }
    }
    for (const demo of STATIC_H3_DEMOS) {
      if (!map.has(demo.job_id)) {
        map.set(demo.job_id, demo);
      }
    }
    return Array.from(map.values());
  }, [remoteRecent, history]);

  const modeLabel = (m: H3Mode) =>
    m === "ref2va" ? "Ref2VA多图" : m === "i2va" ? "首尾帧图生" : "文生音画";

  return (
    <div className="section-stack">
      {/* Live connection status card */}
      <section className="panel-card">
        <div className="section-heading section-heading--tight">
          <div>
            <p className="eyebrow">Colab L4 Pro · 10h Direct Link</p>
            <h3>GPU 直连状态（FL2VA + 2K 超分 + 15s + Ref2VA）</h3>
          </div>
          <div className="button-row">
            <span
              className={`tone-pill ${
                healthState === "online"
                  ? "tone-pill--positive"
                  : healthState === "checking"
                    ? "tone-pill--watch"
                    : "tone-pill--calm"
              }`}
            >
              {healthState === "online"
                ? "直连在线"
                : healthState === "checking"
                  ? "检测中..."
                  : "当前离线"}
            </span>
            <button
              className="button button--secondary"
              type="button"
              onClick={() => void checkHealth()}
            >
              刷新状态
            </button>
            <button
              className="button button--secondary"
              type="button"
              onClick={() => setShowConfig((v) => !v)}
            >
              {showConfig ? "收起连接配置" : "连接配置"}
            </button>
          </div>
        </div>

        <div className="stats-grid h3-stats-grid">
          <div className="stat-card">
            <span className="muted">算力节点</span>
            <strong>{health?.gpu || "NVIDIA L4"}</strong>
            <p className="muted">
              {health
                ? `显存 ${(health.vram_used_mb / 1024).toFixed(1)} / ${(
                    health.vram_total_mb / 1024
                  ).toFixed(1)} GB`
                : "24 GB VRAM · 滑动窗口防爆显存"}
            </p>
          </div>
          <div className="stat-card">
            <span className="muted">本次 10h 直连剩余</span>
            <strong>{healthState === "online" ? formatCountdown(remainingSec) : "00:00:00"}</strong>
            <p className="muted">
              {healthState === "online" ? "到期后自动停机防超额" : "离线时可浏览下方样片"}
            </p>
          </div>
          <div className="stat-card">
            <span className="muted">当前队列</span>
            <strong>
              {health ? `${health.queue_size + (health.active_job_id ? 1 : 0)} 个任务` : "-"}
            </strong>
            <p className="muted">
              {health?.active_job_id ? "GPU 正在推理中" : "GPU 空闲，提交即跑"}
            </p>
          </div>
          <div className="stat-card">
            <span className="muted">已解锁能力</span>
            <strong>H3 Pro</strong>
            <p className="muted">10-15s 直出 · 2K超分 · Ref2VA</p>
          </div>
        </div>

        {healthError && <p className="callout callout--warn">{healthError}</p>}

        {showConfig && (
          <div className="h3-config-box">
            <div className="form-grid">
              <label className="field">
                <span>Colab 后端 HTTPS 地址</span>
                <input
                  className="control"
                  type="url"
                  placeholder="https://xxxx.trycloudflare.com"
                  value={conn.endpointUrl}
                  onChange={(e) =>
                    setConn((prev) => ({ ...prev, endpointUrl: e.target.value }))
                  }
                />
              </label>
              <label className="field">
                <span>访问 Token（可选，公开直连时段可留空）</span>
                <input
                  className="control"
                  type="password"
                  placeholder="可选 Bearer Token"
                  value={conn.accessToken}
                  onChange={(e) =>
                    setConn((prev) => ({ ...prev, accessToken: e.target.value }))
                  }
                />
              </label>
            </div>
            <div className="button-row" style={{ marginTop: 14 }}>
              <button
                className="button"
                type="button"
                onClick={() => void checkHealth()}
              >
                保存并检测连接
              </button>
              {DEFAULT_H3_ENDPOINT && (
                <button
                  className="button button--secondary"
                  type="button"
                  onClick={() =>
                    setConn({ endpointUrl: DEFAULT_H3_ENDPOINT, accessToken: "" })
                  }
                >
                  恢复默认 10h Pro 地址
                </button>
              )}
            </div>
            <p className="muted" style={{ marginTop: 10, fontSize: 13 }}>
              连接配置仅保存在你当前浏览器本地（localStorage），随时可切换为你自己重新拉起的 Colab Tunnel 地址。
            </p>
          </div>
        )}
      </section>

      {/* Main creator + live result */}
      <section className="grid two-up h3-workspace-grid">
        <form className="panel-card" onSubmit={handleSubmit}>
          <div className="section-heading section-heading--tight">
            <div>
              <p className="eyebrow">Prompt & Pro Controls</p>
              <h3>音视频联合生成</h3>
            </div>
            <div className="h3-mode-tabs" role="tablist" aria-label="生成模式">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "t2va"}
                className={`h3-tab${mode === "t2va" ? " is-active" : ""}`}
                onClick={() => setMode("t2va")}
              >
                文生视频
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "i2va"}
                className={`h3-tab${mode === "i2va" ? " is-active" : ""}`}
                onClick={() => setMode("i2va")}
              >
                首尾帧图生
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "ref2va"}
                className={`h3-tab${mode === "ref2va" ? " is-active" : ""}`}
                onClick={() => setMode("ref2va")}
              >
                Ref2VA多图
              </button>
            </div>
          </div>

          <div className="app-card__chips" style={{ marginTop: 16 }}>
            {H3_PROMPT_PRESETS.map((preset) => (
              <button
                key={preset.title}
                type="button"
                className="chip h3-preset-chip"
                onClick={() => {
                  setPrompt(preset.prompt);
                  setMode(preset.mode);
                }}
              >
                {preset.title}
              </button>
            ))}
          </div>

          {mode === "i2va" && (
            <div className="form-grid" style={{ marginTop: 18 }}>
              <div className="field">
                <span>首帧参考图（必填，≤ 10MB）</span>
                <input
                  className="control h3-file-input"
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  onChange={(e) => readSingleImage(e, setFirstFrame)}
                />
                {firstFrame && (
                  <div className="h3-preview-frame">
                    <img src={firstFrame.dataUrl} alt={firstFrame.name} />
                    <button
                      type="button"
                      className="button button--secondary"
                      onClick={() => setFirstFrame(null)}
                    >
                      清除首帧
                    </button>
                  </div>
                )}
              </div>
              <div className="field">
                <span>尾帧目标图（可选，自动平滑过渡）</span>
                <input
                  className="control h3-file-input"
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  onChange={(e) => readSingleImage(e, setLastFrame)}
                />
                {lastFrame && (
                  <div className="h3-preview-frame">
                    <img src={lastFrame.dataUrl} alt={lastFrame.name} />
                    <button
                      type="button"
                      className="button button--secondary"
                      onClick={() => setLastFrame(null)}
                    >
                      清除尾帧
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {mode === "ref2va" && (
            <div className="field field--full">
              <span>
                上传 1–4 张主体/角色/商品参考图（提示词中用 &lt;Picture 1&gt;、&lt;Picture 2&gt; 指代）
              </span>
              <input
                className="control h3-file-input"
                type="file"
                multiple
                accept="image/png,image/jpeg,image/webp"
                onChange={handleRefImagesUpload}
              />
              {refImages.length > 0 && (
                <div className="h3-ref-grid">
                  {refImages.map((img, idx) => (
                    <div className="h3-ref-card" key={`${img.name}-${idx}`}>
                      <span className="h3-ref-badge">{`<Picture ${idx + 1}>`}</span>
                      <img src={img.dataUrl} alt={img.name} />
                      <button
                        type="button"
                        className="h3-ref-remove"
                        onClick={() =>
                          setRefImages((prev) => prev.filter((_, i) => i !== idx))
                        }
                      >
                        移除
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          <label className="field field--full">
            <span>画面与声音提示词（英文效果最佳，末尾加 Audio: 描述环境音与配乐）</span>
            <textarea
              className="control control--textarea h3-textarea"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="描述主体、镜头运动与光影；Ref2VA 模式下用 <Picture 1> 指代第 1 张参考图..."
            />
          </label>

          <div className="form-grid" style={{ marginTop: 16 }}>
            <label className="field">
              <span>画幅比例</span>
              <select
                className="control"
                value={ratioId}
                onChange={(e) => setRatioId(e.target.value)}
              >
                {H3_RATIO_PRESETS.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>单次直出时长</span>
              <select
                className="control"
                value={length}
                onChange={(e) => setLength(Number(e.target.value))}
              >
                {H3_DURATION_PRESETS.map((d) => (
                  <option key={d.length} value={d.length}>
                    {d.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="form-grid" style={{ marginTop: 16 }}>
            <label className="field">
              <span>采样画质档位</span>
              <select
                className="control"
                value={quality}
                onChange={(e) => setQuality(e.target.value as H3Quality)}
              >
                {H3_QUALITY_PRESETS.map((q) => (
                  <option key={q.id} value={q.id}>
                    {q.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>3D Latent 超分（二阶段精修）</span>
              <select
                className="control"
                value={upscaleFactor}
                onChange={(e) => setUpscaleFactor(Number(e.target.value))}
              >
                {H3_UPSCALE_PRESETS.map((u) => (
                  <option key={u.factor} value={u.factor}>
                    {u.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="form-grid" style={{ marginTop: 16 }}>
            <label className="field">
              <span>随机种子（留空自动随机）</span>
              <input
                className="control"
                type="number"
                placeholder="例如 42"
                value={seedText}
                onChange={(e) => setSeedText(e.target.value)}
              />
            </label>
            <div className="field" style={{ alignSelf: "end" }}>
              <button
                type="button"
                className="button button--secondary"
                onClick={() => setSeedText(String(Math.floor(Math.random() * 1_000_000)))}
              >
                随机一个 Seed
              </button>
            </div>
          </div>

          {submitError && <p className="callout callout--warn">{submitError}</p>}

          <div className="button-row" style={{ marginTop: 20 }}>
            <button
              className="button"
              type="submit"
              disabled={
                submitting ||
                healthState !== "online" ||
                activeJob?.status === "queued" ||
                activeJob?.status === "running"
              }
            >
              {submitting
                ? "提交中..."
                : activeJob?.status === "queued" || activeJob?.status === "running"
                  ? "正在生成中..."
                  : "开始生成音画视频"}
            </button>
            <span className="muted" style={{ fontSize: 13 }}>
              5s Turbo 约 2–3 分钟；10–15s 或开启 1.5×/2K 超分需 6–15 分钟，请耐心等待
            </span>
          </div>
        </form>

        {/* Live status / output player */}
        <article className="panel-card">
          <div className="section-heading section-heading--tight">
            <div>
              <p className="eyebrow">Live Preview</p>
              <h3>当前任务与预览</h3>
            </div>
            {activeJob && (
              <span
                className={`tone-pill ${
                  activeJob.status === "done"
                    ? "tone-pill--positive"
                    : activeJob.status === "error"
                      ? "tone-pill--watch"
                      : "tone-pill--calm"
                }`}
              >
                {activeJob.status === "queued"
                  ? "排队中"
                  : activeJob.status === "running"
                    ? "生成中"
                    : activeJob.status === "done"
                      ? "已完成"
                      : "失败"}
              </span>
            )}
          </div>

          {!activeJob ? (
            <div className="h3-empty-stage">
              <video
                className="h3-video-player"
                controls
                playsInline
                loop
                preload="metadata"
                src={STATIC_H3_DEMOS[1].absolute_video_url}
              />
              <p className="muted" style={{ marginTop: 12 }}>
                左侧已升级支持 <strong>Ref2VA 多图参考</strong>、<strong>10–15 秒滑动窗口单次直出</strong> 与 <strong>1.5× / 2K Latent 超分</strong>。首次切换 FL2VA / Ref2VA 权重会多花约 30 秒热加载。
              </p>
            </div>
          ) : activeJob.status === "done" && activeJob.absolute_video_url ? (
            <div className="h3-empty-stage">
              <BufferedVideo
                key={activeJob.job_id}
                src={activeJob.absolute_video_url}
                autoPlay
                eager
              />
              <div className="app-card__chips" style={{ marginTop: 12 }}>
                <span className="chip">{modeLabel(activeJob.mode)}</span>
                <span className="chip">
                  {activeJob.final_width || activeJob.width}×{activeJob.final_height || activeJob.height}
                </span>
                <span className="chip">{(activeJob.length / 24).toFixed(1)}s · 24fps</span>
                {activeJob.upscale_factor && activeJob.upscale_factor > 1.05 && (
                  <span className="chip">{activeJob.upscale_factor}×超分</span>
                )}
                <span className="chip">Seed {activeJob.seed}</span>
                {activeJob.elapsed_seconds && (
                  <span className="chip">耗时 {activeJob.elapsed_seconds}s</span>
                )}
              </div>
              <div className="button-row" style={{ marginTop: 14 }}>
                <a
                  className="button"
                  href={`${activeJob.absolute_video_url}?hq=1`}
                  download={`minimax_h3_${activeJob.job_id}.mp4`}
                >
                  下载高清原片 MP4
                </a>
              </div>
            </div>
          ) : activeJob.status === "error" ? (
            <div className="callout callout--warn" style={{ marginTop: 20 }}>
              生成失败：{activeJob.error || "未知错误，请尝试关闭 2K 超分或缩短时长后重试"}
            </div>
          ) : (
            <div className="h3-progress-stage">
              <div className="h3-spinner" aria-hidden="true" />
              <h4>{activeJob.progress_text || "正在推理中..."}</h4>
              <p className="muted">
                任务 ID：{activeJob.job_id} · {modeLabel(activeJob.mode)} ·{" "}
                {activeJob.final_width || activeJob.width}×{activeJob.final_height || activeJob.height} ·{" "}
                {(activeJob.length / 24).toFixed(1)} 秒
              </p>
              <p className="muted" style={{ fontSize: 13 }}>
                页面每 3 秒自动同步后端进度，生成完毕后会自动缓冲到本地内存流畅播放。
              </p>
            </div>
          )}
        </article>
      </section>

      {/* Gallery */}
      <section className="section-stack">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Gallery</p>
            <h2>最近生成与样片展厅</h2>
          </div>
          <p>实时生成记录会自动出现在这里，离线时也会保留精选样片可播</p>
        </div>
        <div className="grid two-up">
          {galleryItems.map((item) => (
            <article className="panel-card" key={item.job_id}>
              <div className="section-heading section-heading--tight">
                <h3>{item.title || `作品 #${item.job_id}`}</h3>
                <span className="notice-tag">
                  {item.is_static_demo ? "内置样片" : modeLabel(item.mode)}
                </span>
              </div>
              <div style={{ marginTop: 14 }}>
                {item.absolute_video_url && (
                  <BufferedVideo
                    src={item.absolute_video_url}
                    eager={!item.is_static_demo && galleryItems.indexOf(item) === 0}
                  />
                )}
              </div>
              <p className="h3-prompt-excerpt">{item.prompt}</p>
              <div className="app-card__chips">
                <span className="chip">
                  {item.final_width || item.width}×{item.final_height || item.height}
                </span>
                <span className="chip">{(item.length / 24).toFixed(1)}s · 24fps</span>
                <span className="chip">Seed {item.seed}</span>
                {item.elapsed_seconds && <span className="chip">{item.elapsed_seconds}s</span>}
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
