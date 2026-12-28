export type TravelPace = "relaxed" | "balanced" | "packed";
export type TravelScope = "domestic" | "international";
export type TravelSeason = "spring" | "summer" | "autumn" | "winter";

export type TravelInterest =
  | "food"
  | "nature"
  | "culture"
  | "citywalk"
  | "photo"
  | "relax";

export type BudgetCategoryKey = "transport" | "lodging" | "food" | "tickets" | "buffer";

export type TravelBudgetPlan = Record<BudgetCategoryKey, number>;

export type ChecklistItem = {
  id: string;
  category: "证件预订" | "衣物穿戴" | "电子装备" | "日用药品" | "自定义";
  label: string;
  checked: boolean;
};

export type DayScheduleItem = {
  day: number;
  title: string;
  morning: string;
  afternoon: string;
  evening: string;
  note: string;
};

export type TravelPlanDraft = {
  destination: string;
  region: string;
  scope: TravelScope;
  days: number;
  travelers: number;
  budgetPerPerson: number;
  pace: TravelPace;
  season: TravelSeason;
  interests: TravelInterest[];
  transport: string;
  notes: string;
  budgetBreakdown: TravelBudgetPlan;
  itinerary: DayScheduleItem[];
  checklist: ChecklistItem[];
};

export const BUDGET_META: Array<{ key: BudgetCategoryKey; label: string; hint: string }> = [
  { key: "transport", label: "大交通与市内通勤", hint: "机票/高铁、地铁打车" },
  { key: "lodging", label: "酒店住宿", hint: "按每晚折算人均" },
  { key: "food", label: "餐饮美食", hint: "正餐、咖啡、小吃" },
  { key: "tickets", label: "门票与体验", hint: "景点预约、展览或包车" },
  { key: "buffer", label: "机动与购物", hint: "应急或伴手礼预留" }
];

export const INTEREST_OPTIONS: Array<{ value: TravelInterest; label: string }> = [
  { value: "citywalk", label: "Citywalk" },
  { value: "food", label: "本地美食" },
  { value: "nature", label: "自然风光" },
  { value: "culture", label: "历史人文" },
  { value: "photo", label: "拍照出片" },
  { value: "relax", label: "度假松弛" }
];

const PACE_PROFILES: Record<
  TravelPace,
  {
    label: string;
    morningHint: string;
    afternoonHint: string;
    eveningHint: string;
    summary: string;
  }
> = {
  relaxed: {
    label: "松弛慢游",
    morningHint: "自然醒后逛 1 个核心街区或咖啡馆",
    afternoonHint: "留足 3 小时慢慢看风景或喝下午茶",
    eveningHint: "吃一顿地道晚餐，沿河/海边散步",
    summary: "每天控制在 2 个主点位以内，留出临时发呆和换店的弹性。"
  },
  balanced: {
    label: "均衡经典",
    morningHint: "早起避开人流，拿下当天最热门的核心地标",
    afternoonHint: "串联 1–2 个顺路街区、博物馆或自然步道",
    eveningHint: "打卡口碑餐厅 + 夜景/市集收尾",
    summary: "兼顾代表性景点与步行舒适度，不走回头路。"
  },
  packed: {
    label: "高效打卡",
    morningHint: "开门第一波进核心景点，提升拍照和游览效率",
    afternoonHint: "紧凑衔接 2–3 个相邻片区，尽量地铁/打车提速",
    eveningHint: "夜景机位 + 宵夜/特色街区拉满体验",
    summary: "适合假期短、想一次看完精华的行程，建议提前全预约。"
  }
};

const SEASON_LABELS: Record<TravelSeason, string> = {
  spring: "春季",
  summer: "夏季",
  autumn: "秋季",
  winter: "冬季"
};

export function estimateBudgetBreakdown(
  budgetPerPerson: number,
  scope: TravelScope,
  days: number
): TravelBudgetPlan {
  const safeBudget = Math.max(300, Math.round(budgetPerPerson || 2500));
  const weights =
    scope === "international"
      ? { transport: 0.34, lodging: 0.28, food: 0.18, tickets: 0.1, buffer: 0.1 }
      : days <= 3
        ? { transport: 0.24, lodging: 0.32, food: 0.24, tickets: 0.1, buffer: 0.1 }
        : { transport: 0.28, lodging: 0.3, food: 0.22, tickets: 0.12, buffer: 0.08 };

  const transport = Math.round((safeBudget * weights.transport) / 50) * 50;
  const lodging = Math.round((safeBudget * weights.lodging) / 50) * 50;
  const food = Math.round((safeBudget * weights.food) / 50) * 50;
  const tickets = Math.round((safeBudget * weights.tickets) / 50) * 50;
  const buffer = Math.max(0, safeBudget - transport - lodging - food - tickets);

  return { transport, lodging, food, tickets, buffer };
}

export function buildDefaultChecklist(
  scope: TravelScope,
  season: TravelSeason,
  days: number
): ChecklistItem[] {
  const items: Array<{ category: ChecklistItem["category"]; label: string }> = [
    {
      category: "证件预订",
      label: scope === "international" ? "护照原件、签证/电子签与机酒确认单" : "身份证原件与高铁/机票订单"
    },
    { category: "证件预订", label: "酒店入住凭证与热门景点提前预约码" },
    {
      category: "证件预订",
      label: scope === "international" ? "外币少量现金 + 支持境外的信用卡/电子交通卡" : "学生证/优惠证件及常用乘车码"
    },
    { category: "衣物穿戴", label: `换洗衣物（按 ${days} 天准备，轻便易搭）与舒适步行鞋` },
    {
      category: "衣物穿戴",
      label:
        season === "winter"
          ? "防风保暖外套、围巾与保暖内搭"
          : season === "summer"
            ? "防晒衣、墨镜、遮阳帽与轻便雨伞"
            : "早晚温差防风薄外套与折叠雨伞"
    },
    { category: "电子装备", label: "手机、充电宝（确认航司容量合规）、充电线" },
    {
      category: "电子装备",
      label: scope === "international" ? "境外流量卡 / eSIM 与多国转换插头" : "耳机、备用数据线或相机电池"
    },
    { category: "日用药品", label: "肠胃药、感冒药、创可贴与个人常用药" },
    { category: "日用药品", label: "防晒霜、纸巾湿巾、便携洗漱用品" }
  ];

  return items.map((item, index) => ({
    id: `chk-${index + 1}`,
    category: item.category,
    label: item.label,
    checked: false
  }));
}

export function generateItinerary(
  destination: string,
  days: number,
  pace: TravelPace,
  interests: TravelInterest[]
): DayScheduleItem[] {
  const safeDays = Math.min(14, Math.max(1, Math.round(days || 3)));
  const place = destination.trim() || "目的地";
  const profile = PACE_PROFILES[pace];
  const focusLabel =
    interests.length > 0
      ? INTEREST_OPTIONS.filter((item) => interests.includes(item.value))
          .map((item) => item.label)
          .slice(0, 3)
          .join(" / ")
      : "城市漫游与美食";

  return Array.from({ length: safeDays }, (_, idx) => {
    const day = idx + 1;

    if (day === 1) {
      return {
        day,
        title: `抵达 ${place} · 初见街区`,
        morning: `抵达 ${place} 并前往酒店寄存行李，熟悉周边交通站点`,
        afternoon: `围绕「${focusLabel}」逛第一个核心片区，避免高强度赶路`,
        evening: `${profile.eveningHint}，提前确认次日预约信息`,
        note: "首日预留交通延误缓冲，别把强预约景点排太紧。"
      };
    }

    if (day === safeDays && safeDays > 1) {
      return {
        day,
        title: `查漏补缺 · 返程收尾`,
        morning: `逛本地早市/咖啡馆或补完最想去的 1 个顺路点位`,
        afternoon: `整理行李、买伴手礼并预留充足时间前往车站/机场`,
        evening: `顺利返程，顺手记录本次花费与避坑笔记`,
        note: "返程日尽量把活动范围控制在离车站/机场近的区域。"
      };
    }

    return {
      day,
      title: `${place} 深度日（第 ${day} 天）`,
      morning: profile.morningHint,
      afternoon: `${profile.afternoonHint}（侧重：${focusLabel}）`,
      evening: profile.eveningHint,
      note: profile.summary
    };
  });
}

export function createInitialTravelDraft(): TravelPlanDraft {
  const days = 3;
  const budgetPerPerson = 2400;
  const scope: TravelScope = "domestic";
  const season: TravelSeason = "autumn";
  const pace: TravelPace = "balanced";
  const interests: TravelInterest[] = ["citywalk", "food", "nature"];

  return {
    destination: "青岛",
    region: "国内 · 山东",
    scope,
    days,
    travelers: 2,
    budgetPerPerson,
    pace,
    season,
    interests,
    transport: "高铁 + 市内地铁与步行",
    notes: "不想太赶，重点看海边日落和逛老城建筑。",
    budgetBreakdown: estimateBudgetBreakdown(budgetPerPerson, scope, days),
    itinerary: generateItinerary("青岛", days, pace, interests),
    checklist: buildDefaultChecklist(scope, season, days)
  };
}

export function buildMarkdownGuide(draft: TravelPlanDraft): string {
  const today = new Date().toISOString().slice(0, 10);
  const destination = draft.destination.trim() || "未命名目的地";
  const region =
    draft.region.trim() || (draft.scope === "international" ? "出境" : "国内");
  const totalBudget = Object.values(draft.budgetBreakdown).reduce((a, b) => a + b, 0);
  const interestTags = INTEREST_OPTIONS.filter((item) =>
    draft.interests.includes(item.value)
  ).map((item) => item.label);

  const tags = [
    draft.scope === "international" ? "出境游" : "国内游",
    ...interestTags
  ];

  const daysSection = draft.itinerary
    .map(
      (item) =>
        `### Day ${item.day}：${item.title}\n\n` +
        `- **上午**：${item.morning}\n` +
        `- **下午**：${item.afternoon}\n` +
        `- **晚上**：${item.evening}\n` +
        (item.note ? `- **备注**：${item.note}\n` : "")
    )
    .join("\n");

  const budgetRows = BUDGET_META.map(
    (item) => `| ${item.label} | ¥${draft.budgetBreakdown[item.key]} | ${item.hint} |`
  ).join("\n");

  const checklistLines = draft.checklist
    .map((item) => `- [${item.checked ? "x" : " "}] ${item.label}（${item.category}）`)
    .join("\n");

  return [
    "---",
    `title: "${destination} ${draft.days} 天 ${Math.max(0, draft.days - 1)} 晚旅行攻略"`,
    `description: "${draft.notes.trim() || `${destination} ${draft.days} 天实用路线、预算拆解与行前清单。`}"`,
    `destination: "${destination}"`,
    `region: "${region}"`,
    `days: ${draft.days}`,
    `budget: "约 ¥${totalBudget.toLocaleString("zh-CN")} / 人"`,
    `season: "${SEASON_LABELS[draft.season]}"`,
    `transport: "${draft.transport.trim() || "公共交通 + 步行"}"`,
    `highlights: [${interestTags.map((item) => `"${item}"`).join(", ")}]`,
    `pubDate: ${today}`,
    `tags: [${tags.map((item) => `"${item}"`).join(", ")}]`,
    "---",
    "",
    "## 行程总览",
    "",
    `- **出行人数**：${draft.travelers} 人`,
    `- **节奏偏好**：${PACE_PROFILES[draft.pace].label}`,
    `- **人均预算估算**：¥${totalBudget.toLocaleString("zh-CN")}（总预算约 ¥${(totalBudget * draft.travelers).toLocaleString("zh-CN")}）`,
    draft.notes.trim() ? `- **行程想法**：${draft.notes.trim()}` : "",
    "",
    "## 每日行程安排",
    "",
    daysSection,
    "## 预算拆解（人均）",
    "",
    "| 项目 | 预算参考 | 说明 |",
    "| :--- | :--- | :--- |",
    budgetRows,
    "",
    "## 行前准备清单",
    "",
    checklistLines,
    ""
  ]
    .filter((line) => line !== undefined)
    .join("\n");
}
