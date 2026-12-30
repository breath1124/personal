export interface H3Health {
  status: string;
  model: string;
  capabilities?: string[];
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

export type H3Mode = "t2va" | "i2va" | "ref2va";
export type H3Quality = "turbo" | "high";

export interface H3Job {
  job_id: string;
  status: "queued" | "running" | "done" | "error";
  prompt: string;
  width: number;
  height: number;
  final_width?: number;
  final_height?: number;
  length: number;
  seed: number;
  mode: H3Mode;
  quality?: H3Quality;
  upscale_factor?: number;
  ref_count?: number;
  created_at?: number;
  finished_at?: number;
  elapsed_seconds?: number;
  progress_text?: string;
  video_url?: string | null;
  error?: string | null;
  absolute_video_url?: string;
  is_static_demo?: boolean;
  title?: string;
}

export interface H3ConnectionConfig {
  endpointUrl: string;
  accessToken: string;
}

/**
 * Default live Colab L4 Pro direct endpoint (10-hour session: FL2VA + 2K Upscaler + 15s + Ref2VA).
 * Bumped to v2 storage key so returning visitors auto-switch to the active 10h endpoint.
 */
export const DEFAULT_H3_ENDPOINT = "https://eb31366e9cf0fbba-136-85-111-206.serveousercontent.com";
export const DEFAULT_H3_EXPIRES_AT = 1798637231641;

export const H3_STORAGE_KEY = "cy-lab:h3-connection:v4";
export const H3_HISTORY_KEY = "cy-lab:h3-history:v1";

export const H3_RATIO_PRESETS = [
  { id: "16:9", label: "横屏 16:9 (960×544)", width: 960, height: 544 },
  { id: "9:16", label: "竖屏 9:16 (544×960)", width: 544, height: 960 },
  { id: "1:1", label: "方形 1:1 (640×640)", width: 640, height: 640 }
] as const;

export const H3_DURATION_PRESETS = [
  { length: 124, label: "5.2 秒（124 帧 · 极速单段）" },
  { length: 243, label: "10.1 秒（243 帧 · 滑动窗口直出）" },
  { length: 362, label: "15.1 秒（362 帧 · 超长连贯直出）" }
] as const;

export const H3_QUALITY_PRESETS = [
  { id: "turbo" as H3Quality, label: "Turbo 极速（FL2VA 8 步 / Ref2VA 4 步，推荐）" },
  { id: "high" as H3Quality, label: "原生高画质（20 步 / 16 步，细节更足）" }
] as const;

export const H3_UPSCALE_PRESETS = [
  { factor: 1.0, label: "关闭（标准分辨率，最快）" },
  { factor: 1.5, label: "开启 1.5× 高清超分（如 1440×800）" },
  { factor: 2.0, label: "开启 2K 级超分（如 1920×1088，较慢）" }
] as const;

export const H3_PROMPT_PRESETS = [
  {
    title: "Ref2VA 角色联动示例",
    tag: "多图参考",
    mode: "ref2va" as H3Mode,
    prompt:
      "3D Pixar-style plush animated film shot. <Picture 1> and <Picture 2> sit happily side-by-side on a sunlit wooden coastal deck overlooking sparkling turquoise ocean waves at golden hour. They wave warmly at the camera and lean cheek-to-cheek with joyful smiles as warm sea breeze flutters gently.\n\nAudio: soothing coastal waves, light cheerful acoustic ukulele and kalimba melody, adorable soft giggles."
  },
  {
    title: "日落海滨复古电车",
    tag: "旅行氛围",
    mode: "t2va" as H3Mode,
    prompt:
      "Cinematic travel film shot at golden hour on a coastal railway in Japan. Slow tracking shot from inside a vintage green-and-cream train car looking out an open window as the train glides past a sparkling turquoise ocean under warm sunset clouds. Warm sunlight streams across wooden seats, gentle sea breeze fluttering a linen curtain, 35mm film aesthetic.\n\nAudio: rhythmic gentle clack-clack of train wheels on steel rails, soft ocean waves and warm coastal breeze, accompanied by a nostalgic acoustic guitar melody."
  },
  {
    title: "京都雨夜石板巷",
    tag: "电影质感",
    mode: "t2va" as H3Mode,
    prompt:
      "Slow dolly-in shot down a quiet rain-slicked cobblestone alley in Kyoto at night. Warm amber light from wooden machiya lanterns reflects vividly across wet stones as delicate raindrops ripple in puddles. A lone traveler holding a clear umbrella walks gently away into the mist. Shallow depth of field, cinematic anamorphic lens.\n\nAudio: crisp steady rainfall on umbrella and stone tiles, distant soft wooden wind chime, subtle warm ambient piano."
  },
  {
    title: "雪山日出云海",
    tag: "风光大片",
    mode: "t2va" as H3Mode,
    prompt:
      "Sweeping aerial cinematic shot soaring gently above a sea of golden-pink clouds surrounding jagged snow-capped alpine peaks at sunrise. First rays of warm sunlight ignite the mountain ridges while mist rolls like ocean waves across the valley below. Crisp 4K nature documentary look.\n\nAudio: gentle high-altitude mountain wind sweeping over snowy ridges, uplifting cinematic string pad slowly swelling with the sunrise."
  }
] as const;

export const STATIC_H3_DEMOS: H3Job[] = [
  {
    job_id: "demo-bobo-nomi-ep01",
    title: "《啵啵与糯米》EP01 · 别飘走！牵手漂浮（9:16 原创 15s）",
    status: "done",
    mode: "t2va",
    width: 544,
    height: 960,
    length: 362,
    seed: 880101,
    elapsed_seconds: 498.5,
    prompt: "原创治愈系 IP《啵啵与糯米》第 1 集：日落粉金海湾水面，呆萌海獭啵啵与奶白小海豹糯米牵手漂浮入睡。",
    absolute_video_url: "/lab/demos/ep01_dont_drift_away.mp4",
    is_static_demo: true
  },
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
    prompt: H3_PROMPT_PRESETS[1].prompt,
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
