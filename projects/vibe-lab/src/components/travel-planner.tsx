"use client";

import Link from "next/link";
import { type FormEvent, useMemo, useState } from "react";
import {
  TRAVEL_AI_SKILLS,
  type TravelAiSkillId,
  getTravelAiSkill
} from "@/lib/ai-skills";
import { AI_SETTINGS_KEY, DEFAULT_AI_SETTINGS, TRAVEL_PLAN_KEY } from "@/lib/config";
import { requestModelAnalysis } from "@/lib/openai";
import { readStorage, usePersistentState } from "@/lib/storage";
import {
  BUDGET_META,
  INTEREST_OPTIONS,
  type BudgetCategoryKey,
  type DayScheduleItem,
  type TravelInterest,
  type TravelPace,
  type TravelPlanDraft,
  type TravelScope,
  type TravelSeason,
  buildDefaultChecklist,
  buildMarkdownGuide,
  createInitialTravelDraft,
  estimateBudgetBreakdown,
  generateItinerary
} from "@/lib/travel";

const paceOptions: Array<{ value: TravelPace; label: string }> = [
  { value: "relaxed", label: "松弛慢游" },
  { value: "balanced", label: "均衡经典" },
  { value: "packed", label: "高效打卡" }
];

const seasonOptions: Array<{ value: TravelSeason; label: string }> = [
  { value: "spring", label: "春季（3–5 月）" },
  { value: "summer", label: "夏季（6–8 月）" },
  { value: "autumn", label: "秋季（9–11 月）" },
  { value: "winter", label: "冬季（12–2 月）" }
];

const scopeOptions: Array<{ value: TravelScope; label: string }> = [
  { value: "domestic", label: "国内旅行" },
  { value: "international", label: "出境旅行" }
];

const initialFallback = createInitialTravelDraft();

export function TravelPlanner() {
  const [draft, setDraft] = usePersistentState<TravelPlanDraft>(
    TRAVEL_PLAN_KEY,
    initialFallback
  );
  const [newChecklistLabel, setNewChecklistLabel] = useState("");
  const [copyMessage, setCopyMessage] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [aiSkillId, setAiSkillId] = useState<TravelAiSkillId>(TRAVEL_AI_SKILLS[0].id);
  const [aiQuestion, setAiQuestion] = useState<string>(TRAVEL_AI_SKILLS[0].suggestedQuestion);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState("");
  const [aiResponse, setAiResponse] = useState("");

  const selectedAiSkill = getTravelAiSkill(aiSkillId);

  const budgetStats = useMemo(() => {
    const allocatedPerPerson = Object.values(draft.budgetBreakdown).reduce(
      (sum, amount) => sum + (Number.isFinite(amount) ? amount : 0),
      0
    );
    const totalGroupBudget = allocatedPerPerson * Math.max(1, draft.travelers);
    const diff = draft.budgetPerPerson - allocatedPerPerson;
    const ratio =
      draft.budgetPerPerson > 0
        ? Math.min(100, Math.round((allocatedPerPerson / draft.budgetPerPerson) * 100))
        : 0;
    return { allocatedPerPerson, totalGroupBudget, diff, ratio };
  }, [draft.budgetBreakdown, draft.budgetPerPerson, draft.travelers]);

  const checklistStats = useMemo(() => {
    const total = draft.checklist.length;
    const done = draft.checklist.filter((item) => item.checked).length;
    const percent = total > 0 ? Math.round((done / total) * 100) : 0;
    return { total, done, percent };
  }, [draft.checklist]);

  function updateField<K extends keyof TravelPlanDraft>(
    key: K,
    value: TravelPlanDraft[K]
  ) {
    setDraft((current) => ({
      ...current,
      [key]: value
    }));
  }

  function toggleInterest(interest: TravelInterest) {
    setDraft((current) => {
      const exists = current.interests.includes(interest);
      const next = exists
        ? current.interests.filter((item) => item !== interest)
        : [...current.interests, interest];
      return {
        ...current,
        interests: next
      };
    });
  }

  function rebuildPlanFromSettings(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const safeDays = Math.min(14, Math.max(1, Math.round(draft.days || 3)));
    const safeTravelers = Math.min(20, Math.max(1, Math.round(draft.travelers || 1)));
    const safeBudget = Math.max(300, Math.round(draft.budgetPerPerson || 2000));

    setDraft((current) => ({
      ...current,
      days: safeDays,
      travelers: safeTravelers,
      budgetPerPerson: safeBudget,
      budgetBreakdown: estimateBudgetBreakdown(safeBudget, current.scope, safeDays),
      itinerary: generateItinerary(
        current.destination,
        safeDays,
        current.pace,
        current.interests
      ),
      checklist: buildDefaultChecklist(current.scope, current.season, safeDays)
    }));
    setStatusMessage("已按当前目的地、天数与预算重新生成行程框架、预算拆解与行前清单。");
  }

  function updateBudgetItem(key: BudgetCategoryKey, rawValue: string) {
    const numeric = Math.max(0, Math.round(Number(rawValue) || 0));
    setDraft((current) => ({
      ...current,
      budgetBreakdown: {
        ...current.budgetBreakdown,
        [key]: numeric
      }
    }));
  }

  function updateItineraryItem(
    day: number,
    field: keyof Omit<DayScheduleItem, "day">,
    value: string
  ) {
    setDraft((current) => ({
      ...current,
      itinerary: current.itinerary.map((item) =>
        item.day === day ? { ...item, [field]: value } : item
      )
    }));
  }

  function toggleChecklistItem(id: string) {
    setDraft((current) => ({
      ...current,
      checklist: current.checklist.map((item) =>
        item.id === id ? { ...item, checked: !item.checked } : item
      )
    }));
  }

  function addChecklistItem() {
    const label = newChecklistLabel.trim();
    if (!label) return;
    setDraft((current) => ({
      ...current,
      checklist: [
        ...current.checklist,
        {
          id: `custom-${Date.now()}`,
          category: "自定义",
          label,
          checked: false
        }
      ]
    }));
    setNewChecklistLabel("");
  }

  function removeChecklistItem(id: string) {
    setDraft((current) => ({
      ...current,
      checklist: current.checklist.filter((item) => item.id !== id)
    }));
  }

  function resetAll() {
    setDraft(createInitialTravelDraft());
    setStatusMessage("已恢复默认示例行程。");
    setAiError("");
    setAiResponse("");
    setCopyMessage("");
  }

  async function copyMarkdownTemplate() {
    const md = buildMarkdownGuide(draft);
    try {
      await navigator.clipboard.writeText(md);
      setCopyMessage(
        "已复制为 Markdown 攻略模板（含 frontmatter），直接保存为 src/content/travel/*.md 即可发布到主站攻略区。"
      );
    } catch {
      setCopyMessage("浏览器拦截了剪贴板权限，请手动全选下方导出预览区复制。");
    }
  }

  async function generateAiAdvice() {
    const settings = readStorage(AI_SETTINGS_KEY, DEFAULT_AI_SETTINGS);
    if (!settings.apiKey) {
      setAiError(
        "未检测到本地 API Key。请先前往「设置」页填入 OpenAI 兼容接口配置（仅保存在浏览器本地）。"
      );
      return;
    }

    setAiLoading(true);
    setAiError("");

    try {
      const content = await requestModelAnalysis(settings, [
        {
          role: "system",
          content: selectedAiSkill.systemPrompt
        },
        {
          role: "user",
          content: JSON.stringify({
            skill: {
              id: selectedAiSkill.id,
              label: selectedAiSkill.label
            },
            question: aiQuestion.trim() || selectedAiSkill.suggestedQuestion,
            plan: {
              destination: draft.destination,
              region: draft.region,
              scope: draft.scope,
              days: draft.days,
              travelers: draft.travelers,
              budgetPerPerson: draft.budgetPerPerson,
              pace: draft.pace,
              season: draft.season,
              interests: draft.interests,
              transport: draft.transport,
              notes: draft.notes,
              budgetBreakdown: draft.budgetBreakdown,
              itinerary: draft.itinerary
            }
          })
        }
      ]);
      setAiResponse(content);
    } catch (analysisError) {
      setAiError(
        analysisError instanceof Error ? analysisError.message : "AI 行程建议生成失败"
      );
    } finally {
      setAiLoading(false);
    }
  }

  const markdownPreview = useMemo(() => buildMarkdownGuide(draft), [draft]);

  return (
    <div className="section-stack">
      <section className="stats-grid">
        <article className="panel-card stat-card">
          <p className="eyebrow">Destination</p>
          <strong>{draft.destination || "未填写"}</strong>
          <p className="muted">
            {draft.days} 天 · {draft.travelers} 人同行
          </p>
        </article>
        <article className="panel-card stat-card">
          <p className="eyebrow">Per Person</p>
          <strong>¥{budgetStats.allocatedPerPerson.toLocaleString("zh-CN")}</strong>
          <p className={budgetStats.diff < 0 ? "fall" : "rise"}>
            {budgetStats.diff < 0
              ? `超出目标 ¥${Math.abs(budgetStats.diff).toLocaleString("zh-CN")}`
              : `距目标结余 ¥${budgetStats.diff.toLocaleString("zh-CN")}`}
          </p>
        </article>
        <article className="panel-card stat-card">
          <p className="eyebrow">Total Budget</p>
          <strong>¥{budgetStats.totalGroupBudget.toLocaleString("zh-CN")}</strong>
          <p className="muted">按 {draft.travelers} 人汇总估算</p>
        </article>
        <article className="panel-card stat-card">
          <p className="eyebrow">Packing</p>
          <strong>
            {checklistStats.done}/{checklistStats.total}
          </strong>
          <p className="muted">行前清单完成度 {checklistStats.percent}%</p>
        </article>
      </section>

      <section className="grid oracle-layout">
        <article className="panel-card">
          <div className="section-heading section-heading--tight">
            <div>
              <p className="eyebrow">Trip Setup</p>
              <h2>定制行程参数</h2>
            </div>
            <a className="inline-link inline-link--subtle" href="/travel/">
              查看已发布攻略 →
            </a>
          </div>

          <form className="section-stack" onSubmit={rebuildPlanFromSettings}>
            <div className="form-grid">
              <label className="field">
                <span>目的地</span>
                <input
                  className="control"
                  type="text"
                  placeholder="例如：青岛、京都、川西"
                  value={draft.destination}
                  onChange={(event) => updateField("destination", event.target.value)}
                />
              </label>
              <label className="field">
                <span>所属地区</span>
                <input
                  className="control"
                  type="text"
                  placeholder="例如：国内 · 山东 / 出境 · 日本"
                  value={draft.region}
                  onChange={(event) => updateField("region", event.target.value)}
                />
              </label>
              <label className="field">
                <span>出行范围</span>
                <select
                  className="control"
                  value={draft.scope}
                  onChange={(event) =>
                    updateField("scope", event.target.value as TravelScope)
                  }
                >
                  {scopeOptions.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>出发季节</span>
                <select
                  className="control"
                  value={draft.season}
                  onChange={(event) =>
                    updateField("season", event.target.value as TravelSeason)
                  }
                >
                  {seasonOptions.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>行程天数（1–14 天）</span>
                <input
                  className="control"
                  type="number"
                  min={1}
                  max={14}
                  value={draft.days}
                  onChange={(event) =>
                    updateField("days", Math.max(1, Math.min(14, Number(event.target.value) || 1)))
                  }
                />
              </label>
              <label className="field">
                <span>出行人数</span>
                <input
                  className="control"
                  type="number"
                  min={1}
                  max={20}
                  value={draft.travelers}
                  onChange={(event) =>
                    updateField(
                      "travelers",
                      Math.max(1, Math.min(20, Number(event.target.value) || 1))
                    )
                  }
                />
              </label>
              <label className="field">
                <span>目标人均预算（元）</span>
                <input
                  className="control"
                  type="number"
                  min={300}
                  step={100}
                  value={draft.budgetPerPerson}
                  onChange={(event) =>
                    updateField("budgetPerPerson", Math.max(0, Number(event.target.value) || 0))
                  }
                />
              </label>
              <label className="field">
                <span>行程节奏</span>
                <select
                  className="control"
                  value={draft.pace}
                  onChange={(event) =>
                    updateField("pace", event.target.value as TravelPace)
                  }
                >
                  {paceOptions.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="field">
              <span>主要交通方式</span>
              <input
                className="control"
                type="text"
                placeholder="例如：高铁 + 地铁 / 自驾 / 飞机 + 租车"
                value={draft.transport}
                onChange={(event) => updateField("transport", event.target.value)}
              />
            </label>

            <div className="field">
              <span>旅行偏好（可多选）</span>
              <div className="travel-chip-picker">
                {INTEREST_OPTIONS.map((option) => {
                  const active = draft.interests.includes(option.value);
                  return (
                    <button
                      key={option.value}
                      type="button"
                      className={`answer-pill${active ? " is-active" : ""}`}
                      aria-pressed={active}
                      onClick={() => toggleInterest(option.value)}
                    >
                      {option.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <label className="field">
              <span>特别要求 / 想去的地方</span>
              <textarea
                className="control control--textarea"
                placeholder="例如：带老人不适合爬山、想看海边日落、必吃哪家店..."
                value={draft.notes}
                onChange={(event) => updateField("notes", event.target.value)}
              />
            </label>

            <div className="button-row">
              <button className="button" type="submit">
                重新生成行程与清单
              </button>
              <button
                className="button button--secondary"
                type="button"
                onClick={resetAll}
              >
                恢复示例
              </button>
            </div>

            {statusMessage && <p className="callout">{statusMessage}</p>}
          </form>
        </article>

        <article className="panel-card section-stack">
          <div className="section-heading section-heading--tight">
            <div>
              <p className="eyebrow">Budget Split</p>
              <h2>人均预算拆解</h2>
            </div>
            <span className="tone-pill">目标 ¥{draft.budgetPerPerson}</span>
          </div>

          <div className="progress-track" aria-hidden="true">
            <span className="progress-fill" style={{ width: `${budgetStats.ratio}%` }} />
          </div>

          <div className="travel-budget-list">
            {BUDGET_META.map((item) => (
              <label key={item.key} className="travel-budget-row">
                <div>
                  <strong>{item.label}</strong>
                  <p className="muted">{item.hint}</p>
                </div>
                <input
                  className="control travel-budget-input"
                  type="number"
                  min={0}
                  step={50}
                  value={draft.budgetBreakdown[item.key]}
                  onChange={(event) => updateBudgetItem(item.key, event.target.value)}
                />
              </label>
            ))}
          </div>

          <div className="section-heading section-heading--tight">
            <div>
              <p className="eyebrow">Checklist</p>
              <h2>行前打包与预订清单</h2>
            </div>
            <span className="tone-pill">{checklistStats.percent}%</span>
          </div>

          <div className="progress-track" aria-hidden="true">
            <span className="progress-fill" style={{ width: `${checklistStats.percent}%` }} />
          </div>

          <div className="travel-checklist">
            {draft.checklist.map((item) => (
              <div
                key={item.id}
                className={`travel-check-item${item.checked ? " is-done" : ""}`}
              >
                <label className="travel-check-label">
                  <input
                    type="checkbox"
                    checked={item.checked}
                    onChange={() => toggleChecklistItem(item.id)}
                  />
                  <span>
                    {item.label}
                    <small className="muted"> · {item.category}</small>
                  </span>
                </label>
                <button
                  type="button"
                  className="micro-button micro-button--danger"
                  onClick={() => removeChecklistItem(item.id)}
                >
                  移除
                </button>
              </div>
            ))}
          </div>

          <div className="travel-add-row">
            <input
              className="control"
              type="text"
              placeholder="新增一项清单（如：泳衣、三脚架、驾照翻译件）"
              value={newChecklistLabel}
              onChange={(event) => setNewChecklistLabel(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  addChecklistItem();
                }
              }}
            />
            <button
              type="button"
              className="button button--secondary"
              onClick={addChecklistItem}
            >
              添加
            </button>
          </div>
        </article>
      </section>

      <section className="panel-card section-stack">
        <div className="section-heading section-heading--tight">
          <div>
            <p className="eyebrow">Itinerary Board</p>
            <h2>逐日行程工作台（可直接编辑，自动保存）</h2>
          </div>
          <button className="button" type="button" onClick={copyMarkdownTemplate}>
            复制为博客 Markdown 攻略
          </button>
        </div>

        {copyMessage && <p className="callout">{copyMessage}</p>}

        <div className="grid two-up">
          {draft.itinerary.map((dayItem) => (
            <article key={dayItem.day} className="subtle-card section-stack">
              <div className="stat-row">
                <span className="tone-pill">Day {dayItem.day}</span>
                <input
                  className="control"
                  aria-label={`第 ${dayItem.day} 天主题`}
                  value={dayItem.title}
                  onChange={(event) =>
                    updateItineraryItem(dayItem.day, "title", event.target.value)
                  }
                />
              </div>

              <label className="field">
                <span>上午安排</span>
                <input
                  className="control"
                  value={dayItem.morning}
                  onChange={(event) =>
                    updateItineraryItem(dayItem.day, "morning", event.target.value)
                  }
                />
              </label>

              <label className="field">
                <span>下午安排</span>
                <input
                  className="control"
                  value={dayItem.afternoon}
                  onChange={(event) =>
                    updateItineraryItem(dayItem.day, "afternoon", event.target.value)
                  }
                />
              </label>

              <label className="field">
                <span>晚上安排</span>
                <input
                  className="control"
                  value={dayItem.evening}
                  onChange={(event) =>
                    updateItineraryItem(dayItem.day, "evening", event.target.value)
                  }
                />
              </label>

              <label className="field">
                <span>提醒与备注</span>
                <input
                  className="control"
                  value={dayItem.note}
                  onChange={(event) =>
                    updateItineraryItem(dayItem.day, "note", event.target.value)
                  }
                />
              </label>
            </article>
          ))}
        </div>

        <details className="subtle-card">
          <summary className="travel-summary-toggle">
            展开查看可直接放进 <code>src/content/travel/</code> 的 Markdown 攻略源码
          </summary>
          <pre className="travel-markdown-preview">{markdownPreview}</pre>
        </details>
      </section>

      <section className="panel-card section-stack">
        <div className="section-heading section-heading--tight">
          <div>
            <p className="eyebrow">AI Travel Copilot</p>
            <h2>AI 行程优化与避坑建议（可选）</h2>
          </div>
          <Link className="inline-link inline-link--subtle" href="/settings">
            配置模型接口 →
          </Link>
        </div>

        <div className="grid three-up">
          {TRAVEL_AI_SKILLS.map((skill) => {
            const active = skill.id === aiSkillId;
            return (
              <button
                key={skill.id}
                type="button"
                className={`holding-row${active ? " is-active" : ""}`}
                onClick={() => {
                  setAiSkillId(skill.id);
                  setAiQuestion(skill.suggestedQuestion);
                }}
              >
                <div>
                  <div className="holding-title">
                    <strong>{skill.label}</strong>
                  </div>
                  <p className="muted">{skill.description}</p>
                </div>
              </button>
            );
          })}
        </div>

        <label className="field">
          <span>你想让 AI 重点帮你看什么？</span>
          <textarea
            className="control control--textarea"
            value={aiQuestion}
            onChange={(event) => setAiQuestion(event.target.value)}
          />
        </label>

        <div className="button-row">
          <button
            className="button"
            type="button"
            disabled={aiLoading}
            onClick={generateAiAdvice}
          >
            {aiLoading ? "正在生成建议..." : `使用「${selectedAiSkill.label}」生成建议`}
          </button>
        </div>

        {aiError && <p className="callout callout--warn">{aiError}</p>}

        {aiResponse && (
          <article className="markdown-card">
            <h3>AI 建议结果</h3>
            <pre className="travel-markdown-preview">{aiResponse}</pre>
          </article>
        )}
      </section>
    </div>
  );
}
