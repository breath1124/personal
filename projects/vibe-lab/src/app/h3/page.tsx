import { AppShell } from "@/components/app-shell";
import { H3Studio } from "@/components/h3-studio";

export default function H3StudioPage() {
  return (
    <AppShell
      activePath="/h3"
      title="MiniMax-H3 影像工坊"
      description="直连云端 Colab L4 GPU，输入一段画面与声音描述（或上传首帧参考图），实时生成带 32kHz 原生立体声的 24fps 短视频。"
    >
      <H3Studio />
    </AppShell>
  );
}
