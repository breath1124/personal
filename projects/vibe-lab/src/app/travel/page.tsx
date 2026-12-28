import { AppShell } from "@/components/app-shell";
import { TravelPlanner } from "@/components/travel-planner";

export default function TravelPage() {
  return (
    <AppShell
      activePath="/travel"
      title="旅行规划助手"
      description="按目的地、天数、预算和节奏生成逐日行程与可勾选打包清单，支持 AI 动线避坑优化，并一键导出为主站旅游攻略 Markdown。"
    >
      <TravelPlanner />
    </AppShell>
  );
}
