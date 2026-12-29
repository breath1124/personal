export interface H3Health {
  status: string;
  model: string;
  auth_required: boolean;
  started_at: number;
  expires_at: number;
  remaining_seconds: number;
  queue_size: number;
  active_job_id: string | null;
  gpu: string;
  vram_used_mb: number;
  vram_total_mb: number;
}

export interface H3Job {
  job_id: string;
  status: "queued" | "running" | "done" | "error";
  prompt: string;
  width: number;
  height: number;
  length: number;
  seed: number;
  mode: "t2va" | "i2va";
  created_at?: number;
  finished_at?: number;
  elapsed_seconds?: number;
  progress_text?: string;
  video_url?: string | null;
  error?: string | null;
  /** Absolute URL when saved into local history or static gallery */
  absolute_video_url?: string;
  is_static_demo?: boolean;
  title?: string;
}

export interface H3ConnectionConfig {
  endpointUrl: string;
  accessToken: string;
}

/**
 * Default live Colab L4 direct endpoint (5-hour open session).
 * Visitors can override this anytime in the UI via localStorage.
 */
export const DEFAULT_H3_ENDPOINT = "https://catalog-trainer-startup-matter.trycloudflare.com";
export const DEFAULT_H3_EXPIRES_AT = 1798541839537;

export const H3_STORAGE_KEY = "cy-lab:h3-connection:v1";
export const H3_HISTORY_KEY = "cy-lab:h3-history:v1";

export const H3_RATIO_PRESETS = [
  { id: "16:9", label: "横屏 16:9 (960×544)", width: 960, height: 544 },
  { id: "9:16", label: "竖屏 9:16 (544×960)", width: 544, height: 960 },
  { id: "1:1", label: "方形 1:1 (640×640)", width: 640, height: 640 }
] as const;

export const H3_DURATION_PRESETS = [
  { length: 124, label: "5.2 秒（124 帧 · 完整体验）" },
  { length: 73, label: "3.0 秒（73 帧 · 速度更快）" },
  { length: 56, label: "2.3 秒（56 帧 · 极速预览）" }
] as const;

export const H3_PROMPT_PRESETS = [
  {
    title: "日落海滨复古电车",
    tag: "旅行氛围",
    prompt:
      "Cinematic travel film shot at golden hour on a coastal railway in Japan. Slow tracking shot from inside a vintage green-and-cream train car looking out an open window as the train glides past a sparkling turquoise ocean under warm sunset clouds. Warm sunlight streams across wooden seats, gentle sea breeze fluttering a linen curtain, 35mm film aesthetic.\n\nAudio: rhythmic gentle clack-clack of train wheels on steel rails, soft ocean waves and warm coastal breeze, accompanied by a nostalgic acoustic guitar melody."
  },
  {
    title: "京都雨夜石板巷",
    tag: "电影质感",
    prompt:
      "Slow dolly-in shot down a quiet rain-slicked cobblestone alley in Kyoto at night. Warm amber light from wooden machiya lanterns reflects vividly across wet stones as delicate raindrops ripple in puddles. A lone traveler holding a clear umbrella walks gently away into the mist. Shallow depth of field, cinematic anamorphic lens.\n\nAudio: crisp steady rainfall on umbrella and stone tiles, distant soft wooden wind chime, subtle warm ambient piano."
  },
  {
    title: "赛博霓虹深夜拉面摊",
    tag: "霓虹蒸汽",
    prompt:
      "Close-up cinematic shot of a bustling neon-lit cyberpunk ramen stall on a misty night street. Thick white steam rises dramatically from a steaming ceramic ramen bowl illuminated by cyan and magenta neon reflections. Rain drips from a corrugated awning while silhouettes of passersby blur in the background.\n\nAudio: sizzling wok and simmering broth, soft rain against metal roof, distant city hum with a mellow lo-fi synth bassline."
  },
  {
    title: "雪山日出云海",
    tag: "风光延时",
    prompt:
      "Sweeping aerial cinematic shot soaring gently above a sea of golden-pink clouds surrounding jagged snow-capped alpine peaks at sunrise. First rays of warm sunlight ignite the mountain ridges while mist rolls like ocean waves across the valley below. Crisp 4K nature documentary look.\n\nAudio: gentle high-altitude mountain wind sweeping over snowy ridges, uplifting cinematic string pad slowly swelling with the sunrise."
  }
] as const;

export const STATIC_H3_DEMOS: H3Job[] = [
  {
    job_id: "demo-coastal-train",
    title: "日落海滨复古电车（Colab L4 实测样片）",
    status: "done",
    mode: "t2va",
    width: 960,
    height: 544,
    length: 124,
    seed: 42,
    elapsed_seconds: 271.3,
    prompt: H3_PROMPT_PRESETS[0].prompt,
    absolute_video_url: "/lab/demos/minimax_h3_coastal_train.mp4",
    is_static_demo: true
  }
];

export function normalizeEndpoint(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

export function formatCountdown(totalSeconds: number): string {
  const sec = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
