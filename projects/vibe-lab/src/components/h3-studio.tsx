"use client";

import { ChangeEvent, FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  DEFAULT_H3_ENDPOINT,
  DEFAULT_H3_EXPIRES_AT,
  formatCountdown,
  H3_DURATION_PRESETS,
  H3_HISTORY_KEY,
  H3_PROMPT_PRESETS,
  H3_RATIO_PRESETS,
  H3_STORAGE_KEY,
  H3ConnectionConfig,
  H3Health,
  H3Job,
  normalizeEndpoint,
  STATIC_H3_DEMOS
} from "@/lib/h3";
import { usePersistentState } from "@/lib/storage";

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

  const [mode, setMode] = useState<"t2va" | "i2va">("t2va");
  const [prompt, setPrompt] = useState<string>(H3_PROMPT_PRESETS[0].prompt);
  const [ratioId, setRatioId] = useState<string>("16:9");
  const [length, setLength] = useState<number>(124);
  const [seedText, setSeedText] = useState<string>("");
  const [firstFrameDataUrl, setFirstFrameDataUrl] = useState<string | null>(null);
  const [firstFrameName, setFirstFrameName] = useState<string>("");

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<H3Job | null>(null);
  const [remoteRecent, setRemoteRecent] = useState<H3Job[]>([]);

  // If saved endpoint is empty or stale from an older session, automatically pick up fresh DEFAULT_H3_ENDPOINT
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
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = (await res.json()) as H3Health;
      setHealth(data);
      setHealthState(data.status === "ready" && data.remaining_seconds > 0 ? "online" : "offline");
      setHealthError(null);

      // Also pull recent completed videos from the live server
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

  // Poll active job status every 3s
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

  const handleImageUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (file.size > 8 * 1024 * 1024) {
      setSubmitError("首帧参考图请控制在 8MB 以内。");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setFirstFrameDataUrl(reader.result);
        setFirstFrameName(file.name);
        setSubmitError(null);
      }
    };
    reader.readAsDataURL(file);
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
    if (mode === "i2va" && !firstFrameDataUrl) {
      setSubmitError("图生音画模式需要上传一张首帧参考图。");
      return;
    }

    setSubmitting(true);
    setSubmitError(null);
    try {
      const parsedSeed = seedText.trim() ? Number.parseInt(seedText.trim(), 10) : undefined;
      const body: Record<string, unknown> = {
        prompt: prompt.trim(),
        width: selectedRatio.width,
        height: selectedRatio.height,
        length,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : undefined
      };
      if (mode === "i2va" && firstFrameDataUrl) {
        body.first_frame_base64 = firstFrameDataUrl;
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
        mode: "t2va" | "i2va";
      };

      setActiveJob({
        job_id: created.job_id,
        status: "queued",
        prompt: prompt.trim(),
        width: created.width,
        height: created.height,
        length: created.length,
        seed: created.seed,
        mode: created.mode,
        progress_text: `任务已提交（排队位置第 ${created.position} 位），等待 L4 GPU 执行...`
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

  return (
    <div className="section-stack">
      {/* Live connection status card */}
      <section className="panel-card">
        <div className="section-heading section-heading--tight">
          <div>
            <p className="eyebrow">Colab L4 Direct Link</p>
            <h3>GPU 直连状态</h3>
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
                ? `显存 ${Math.round(health.vram_used_mb / 1024 * 10) / 10} / ${Math.round(
                    health.vram_total_mb / 1024 * 10
                  ) / 10} GB`
                : "24 GB VRAM · Turbo 8-step"}
            </p>
          </div>
          <div className="stat-card">
            <span className="muted">本次 5h 直连剩余</span>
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
            <span className="muted">推理模型</span>
            <strong>MiniMax-H3</strong>
            <p className="muted">FL2VA 音视频同步 · 24fps</p>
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
                  恢复默认 5h 直连地址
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
              <p className="eyebrow">Prompt & Controls</p>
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
                首帧图生视频
              </button>
            </div>
          </div>

          <div className="app-card__chips" style={{ marginTop: 16 }}>
            {H3_PROMPT_PRESETS.map((preset) => (
              <button
                key={preset.title}
                type="button"
                className="chip h3-preset-chip"
                onClick={() => setPrompt(preset.prompt)}
              >
                {preset.title}
              </button>
            ))}
          </div>

          {mode === "i2va" && (
            <div className="field field--full">
              <span>上传首帧参考图（PNG / JPG / WebP，≤ 8MB）</span>
              <input
                className="control h3-file-input"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={handleImageUpload}
              />
              {firstFrameDataUrl && (
                <div className="h3-preview-frame">
                  <img src={firstFrameDataUrl} alt={firstFrameName || "首帧参考图"} />
                  <div className="button-row">
                    <span className="muted" style={{ fontSize: 13 }}>
                      {firstFrameName}
                    </span>
                    <button
                      type="button"
                      className="button button--secondary"
                      onClick={() => {
                        setFirstFrameDataUrl(null);
                        setFirstFrameName("");
                      }}
                    >
                      清除图片
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          <label className="field field--full">
            <span>画面与声音提示词（英文效果最佳，建议末尾加上 Audio: 描述环境音与配乐）</span>
            <textarea
              className="control control--textarea h3-textarea"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="描述镜头运动、光影、主体动作，并在末尾用 Audio: 描述你希望同步生成的声音..."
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
              <span>视频时长</span>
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
              L4 8 步 Turbo 推理单条约需 2.5–4.5 分钟（首次热机略慢）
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
                preload="metadata"
                src={STATIC_H3_DEMOS[0].absolute_video_url}
              />
              <p className="muted" style={{ marginTop: 12 }}>
                上面是本机 L4 实测样片（打开声音可听原生同步立体声）。在左侧挑一个预设或写一段提示词，点击「开始生成音画视频」即可实时出片。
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
                <span className="chip">{activeJob.width}×{activeJob.height}</span>
                <span className="chip">{(activeJob.length / 24).toFixed(1)}s · 24fps</span>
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
              生成失败：{activeJob.error || "未知错误，请重试或缩短时长"}
            </div>
          ) : (
            <div className="h3-progress-stage">
              <div className="h3-spinner" aria-hidden="true" />
              <h4>{activeJob.progress_text || "正在推理中..."}</h4>
              <p className="muted">
                任务 ID：{activeJob.job_id} · {activeJob.width}×{activeJob.height} ·{" "}
                {(activeJob.length / 24).toFixed(1)} 秒 · Seed {activeJob.seed}
              </p>
              <p className="muted" style={{ fontSize: 13 }}>
                页面每 3 秒自动同步后端进度，生成完毕后会自动出现播放器与下载按钮。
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
          <p>实时生成记录会自动出现在这里，离线时也会保留样片可播</p>
        </div>
        <div className="grid two-up">
          {galleryItems.map((item) => (
            <article className="panel-card" key={item.job_id}>
              <div className="section-heading section-heading--tight">
                <h3>{item.title || `作品 #${item.job_id}`}</h3>
                <span className="notice-tag">
                  {item.is_static_demo ? "内置样片" : item.mode === "i2va" ? "图生音画" : "文生音画"}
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
                <span className="chip">{item.width}×{item.height}</span>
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
