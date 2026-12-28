# personal-blog（Astro）

一个面向 GitHub Pages 的个人网站，目前由三个部分组成：

- 博客：长期内容沉淀
- 旅游攻略：独立旅行路线、预算与避坑沉淀区（`/travel/`）
- Lab：独立的交互应用区，部署在 `/lab/`

## 功能

- 文章：列表页、详情页（Content Collections）
- 旅游攻略：`/travel/`、`/travel/<slug>/`（支持地区与关键词筛选、行前概览卡）
- 门户首页：博客 / 旅游攻略 / Lab 三入口
- Lab 入口：`/lab/`
- 旧路径兼容：`/vibe/` 和 `/vibe/<slug>/` 会跳转到新的 `/lab/`
- 标签：`/tags/`、`/tags/<tag>/`
- 分类：`/categories/`、`/categories/<category>/`
- 搜索：`/search/`（构建时生成 `search.json`，前端本地检索）
- 评论：Giscus（可选）
- 统计：Plausible / Umami / Google Analytics（可选）

## 开发

```bash
cd projects/personal-blog
npm install
npm run dev
```

## 构建与预览

```bash
cd projects/personal-blog
npm run build
npm run preview
```

若需要同时验证新的 Lab 应用：

```bash
cd projects/vibe-lab
npm install
npm run build
```

## 写文章

- 新增文章：`src/content/blog/*.md`
- 文章字段定义：`src/content/config.ts`
- `tags`：标签数组（可选）
- `category` 或 `categories`：分类（可选）

## 写旅游攻略

- 新增攻略：`src/content/travel/*.md`
- 攻略字段定义：`src/content/config.ts`（`destination`、`region`、`days`、`budget`、`season`、`transport`、`highlights`、`tags`）
- 也可以先在 `/lab/travel/` 规划行程后一键复制为带 frontmatter 的 Markdown 模板。

## 开启评论（Giscus）

1. 按 `https://giscus.app/` 的指引，为你的仓库启用 Giscus。
2. 编辑 `src/config/integrations.ts`：将 `GISCUS.enabled` 设为 `true`，并填入 `repo` / `repoId` / `categoryId` 等配置。

## 开启统计（可选）

编辑 `src/config/integrations.ts` 的 `ANALYTICS`：

- `provider: "plausible"`：填写 `plausibleDomain`
- `provider: "umami"`：填写 `umamiScriptSrc` 与 `umamiWebsiteId`
- `provider: "google"`：填写 `googleMeasurementId`

## 部署到 GitHub Pages

1. 将本仓库推到 GitHub（默认分支 `main`）。
2. GitHub 仓库设置：`Settings → Pages → Build and deployment → Source` 选择 `GitHub Actions`。
3. 推送到 `main` 后会触发工作流：`.github/workflows/deploy-personal-blog.yml`。

## 自定义站点信息

编辑：`src/config/site.ts`

## Lab 应用

新的交互应用区位于：

- `projects/vibe-lab`

主站会在 GitHub Actions 构建时，把 `projects/vibe-lab/out` 合并到博客产物的 `/lab/` 路径。

当前 Lab 中已包含：

- 基金助手
- MBTI 助手

## 自定义域名（可选）

若你为 Pages 绑定了自定义域名，建议在构建时覆盖站点地址（用于 `sitemap.xml` / `rss.xml` 等生成正确的绝对链接）：

- 推荐在 GitHub 仓库里设置 Actions 变量（无需改代码）：
  - `Settings → Secrets and variables → Actions → Variables`
  - 新增 `SITE`：例如 `https://example.com`
  - 新增 `BASE_PATH`：自定义域名通常用根路径，设为 `/`
