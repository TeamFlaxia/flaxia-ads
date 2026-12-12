import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Rng } from '@flaxia/core';
import { defaultConfig } from './config.js';
import { generateWorld } from './generator.js';
import { runSimulation, type SimulationResult } from './simulation.js';
import type { PolicyName } from './policies.js';
import { measure } from './measurement.js';
import {
  billingError,
  benchmarkRanking,
  catalogPayloadBytes,
  ctr,
  meanNdcg,
  oneOverFiveError,
  recoveredError,
  suppressedFraction,
} from './metrics.js';

const cfg = defaultConfig;
const policies: PolicyName[] = ['random', 'context', 'interest', 'hybrid'];

interface PolicySummary {
  ctrHuman: number;
  ndcg: number;
  viewableImpressions: number;
  clicks: number;
}

const summaries: Record<string, PolicySummary> = {};
let interestRun: SimulationResult | null = null;

for (const policy of policies) {
  const world = generateWorld(cfg, new Rng(cfg.seed));
  const res = runSimulation(cfg, world, policy, new Rng(cfg.seed + 101));
  let viewable = 0;
  let clicks = 0;
  for (const e of res.events) {
    if (e.viewable && !e.isBot) {
      viewable++;
      if (e.clicked) clicks++;
    }
  }
  summaries[policy] = {
    ctrHuman: ctr(res.events, true),
    ndcg: meanNdcg(res.ndcg),
    viewableImpressions: viewable,
    clicks,
  };
  if (policy === 'interest') interestRun = res;
  const s = summaries[policy];
  console.log(
    `[policy] ${policy.padEnd(8)} ctr=${(s.ctrHuman * 100).toFixed(3)}% ndcg@5=${s.ndcg.toFixed(4)} viewable=${viewable}`,
  );
}

if (!interestRun) throw new Error('interest run missing');

interface VariantSummary {
  epsilon: number;
  contributionBound: number;
  botCap: number;
  median: number;
  p95: number;
  recoveredMedian: number;
  n: number;
  suppressed: number;
}

const K = 100;
const variants: VariantSummary[] = [];
for (const contributionBound of [1, 2, 4]) {
  for (const epsilon of [0.5, 1, 2]) {
    const measurements = measure(
      cfg,
      interestRun.events,
      interestRun.top5Counts,
      {
        epsilon,
        delta: cfg.delta,
        kThreshold: K,
        botReportCapPerDay: cfg.botReportsPerDay,
        contributionBound,
      },
      new Rng(cfg.seed + 55),
    );
    const err = billingError(measurements);
    const rec = recoveredError(measurements);
    variants.push({
      epsilon,
      contributionBound,
      botCap: cfg.botReportsPerDay,
      median: err.median,
      p95: err.p95,
      recoveredMedian: rec.median,
      n: err.n,
      suppressed: suppressedFraction(measurements),
    });
  }
}

const C_SELECTED = 2;
const measureRecovered = (
  contributionBound: number,
  botReportCapPerDay: number,
  includeBots: boolean,
  seedOffset: number,
) =>
  recoveredError(
    measure(
      cfg,
      interestRun.events,
      interestRun.top5Counts,
      {
        epsilon: 1,
        delta: cfg.delta,
        kThreshold: K,
        botReportCapPerDay,
        contributionBound,
        includeBots,
      },
      new Rng(cfg.seed + seedOffset),
    ),
  );

// Bot ablation at the selected bound: no bots / capped / uncapped. Comparing
// against "no bots" avoids the cancellation artifact of comparing two runs
// that both carry the repeat-truncation undercount.
const botNoBots = measureRecovered(C_SELECTED, cfg.botReportsPerDay, false, 57);
const botCapped = measureRecovered(C_SELECTED, cfg.botReportsPerDay, true, 58);
const botUncapped = measureRecovered(C_SELECTED, Infinity, true, 59);

// Distribution of viewable reports per user and day (drives the sensitivity
// assumption: L2 sensitivity = C requires a daily budget R <= C^2).
const perUserDay = new Map<string, number>();
for (const e of interestRun.events) {
  if (!e.viewable) continue;
  const key = `${e.day}:${e.userId}`;
  perUserDay.set(key, (perUserDay.get(key) ?? 0) + 1);
}
const rValues = [...perUserDay.values()].sort((a, b) => a - b);
const rMedian = rValues[Math.floor(rValues.length / 2)] ?? 0;
const rP90 = rValues[Math.floor(rValues.length * 0.9)] ?? 0;
const rMax = rValues[rValues.length - 1] ?? 0;

const reference = measure(
  cfg,
  interestRun.events,
  interestRun.top5Counts,
  {
    epsilon: 1,
    delta: cfg.delta,
    kThreshold: cfg.kThreshold,
    botReportCapPerDay: cfg.botReportsPerDay,
    contributionBound: 1,
  },
  new Rng(cfg.seed + 99),
);
const naive = oneOverFiveError(reference, interestRun.displayedCounts);

const payloadBytes = catalogPayloadBytes(cfg);
const latency = benchmarkRanking(cfg, generateWorld(cfg, new Rng(cfg.seed)));

const uplift =
  summaries.context.ctrHuman === 0
    ? Infinity
    : (summaries.interest.ctrHuman - summaries.context.ctrHuman) / summaries.context.ctrHuman;

const selected = variants.find((v) => v.epsilon === 1 && v.contributionBound === C_SELECTED);
if (!selected) throw new Error('epsilon=1/C=2 variant missing');
const botDeltaPt = (botCapped.median - botNoBots.median) * 100;
const botUncappedDeltaPt = (botUncapped.median - botNoBots.median) * 100;

interface Judgement {
  criterion: string;
  result: string;
  pass: boolean;
}

const judgements: Judgement[] = [
  {
    criterion: 'ビューアブル CTR がコンテキスト比 +25% 以上',
    result: `${(uplift * 100).toFixed(1)}%`,
    pass: uplift >= 0.25,
  },
  {
    criterion: 'ε=1・k=100・C=2（日次予算 R≤4 前提）で課金相対誤差 中央値 ≤5%',
    result: `${(selected.median * 100).toFixed(2)}% (p95 ${(selected.p95 * 100).toFixed(2)}%)`,
    pass: selected.median <= 0.05,
  },
  {
    criterion: 'カタログペイロード ≤32KB',
    result: `${(payloadBytes / 1024).toFixed(1)} KiB`,
    pass: payloadBytes <= 32 * 1024,
  },
  {
    criterion: 'ランキングレイテンシ 中央値 ≤5ms（100件×256次元 int8）',
    result: `${latency.medianMs.toFixed(4)} ms (p95 ${latency.p95Ms.toFixed(4)} ms)`,
    pass: latency.medianMs <= 5,
  },
  {
    criterion: 'ボット5%時の課金誤差増分 ≤2pt（C=2・上限あり vs ボット除外）',
    result: `${botDeltaPt.toFixed(2)} pt（上限なしは ${botUncappedDeltaPt.toFixed(2)} pt）`,
    pass: botDeltaPt <= 2,
  },
];

const pct = (x: number) => `${(x * 100).toFixed(2)}%`;

const lines: string[] = [];
lines.push('# M0 レポート（合成データ実験）');
lines.push('');
lines.push(`- 生成日: ${new Date().toISOString()}`);
lines.push(
  `- 設定: seed=${cfg.seed}, users=${cfg.users}, ads=${cfg.ads}, days=${cfg.days}, slots/session=${cfg.slotsPerSession}, catalog=${cfg.catalogSize}, dim=${cfg.dim}, topK=${cfg.topK}, k=${K}（計測）/ ${cfg.kThreshold}（基準）, ε=1（計測表の各値）`,
);
lines.push('');
lines.push('## 1. ランキングポリシー比較（人間・ビューアブル基準）');
lines.push('');
lines.push('| ポリシー | ビューアブル CTR | NDCG@5 | ビューアブル表示 | クリック |');
lines.push('|---|---:|---:|---:|---:|');
for (const p of policies) {
  const s = summaries[p];
  lines.push(`| ${p} | ${pct(s.ctrHuman)} | ${s.ndcg.toFixed(4)} | ${s.viewableImpressions} | ${s.clicks} |`);
}
lines.push('');
lines.push(`コンテキスト配信に対する興味ランキングの CTR 改善: **${(uplift * 100).toFixed(1)}%**`);
lines.push('');
lines.push('## 2. 計測方式の比較');
lines.push('');
lines.push('| 方式 | ε | 寄与上限 C | 課金誤差 中央値 | p95 | 構造バイアス 中央値 | 対象広告数 | 閾値抑制率 |');
lines.push('|---|---:|---:|---:|---:|---:|---:|---:|');
for (const v of variants) {
  lines.push(
    `| Prio+DP | ${v.epsilon} | ${v.contributionBound} | ${pct(v.median)} | ${pct(v.p95)} | ${pct(v.recoveredMedian)} | ${v.n} | ${pct(v.suppressed)} |`,
  );
}
lines.push(
  `| 1/5 推計（草案方式） | - | - | ${pct(naive.median)} | ${pct(naive.p95)} | - | ${naive.n} | - |`,
);
lines.push('');
lines.push(
  `- ボット影響（C=2, 構造バイアス中央値）: ボット除外 ${pct(botNoBots.median)} / 上限あり ${pct(botCapped.median)} / 上限なし ${pct(botUncapped.median)}`,
);
lines.push(
  `- 1ユーザー1日のビューアブルレポート数 R: 中央値 ${rMedian} / p90 ${rP90} / 最大 ${rMax}。L2 感度 = C の根拠には R ≤ C² の日次予算クリップが必要（C=2 なら R≤4、C=4 なら R≤16）。`,
);
lines.push('');
lines.push('## 3. ペイロードとレイテンシ');
lines.push('');
lines.push(`- カタログ 100 件 × ${cfg.dim} 次元 int8 + メタデータ: **${(payloadBytes / 1024).toFixed(1)} KiB**`);
lines.push(
  `- ランキング（100件×${cfg.dim}次元 int8 ドット積）: 中央値 **${latency.medianMs.toFixed(4)} ms**, p95 ${latency.p95Ms.toFixed(4)} ms`,
);
lines.push('');
lines.push('## 4. 受け入れ基準の判定');
lines.push('');
lines.push('| 基準 | 結果 | 判定 |');
lines.push('|---|---|---|');
for (const j of judgements) {
  lines.push(`| ${j.criterion} | ${j.result} | ${j.pass ? 'PASS' : 'FAIL'} |`);
}
lines.push('');
lines.push('## 5. 所見');
lines.push('');
const passed = judgements.filter((j) => j.pass).length;
lines.push(`- ${judgements.length} 基準中 ${passed} 件が PASS。`);
lines.push('- 秘密分散の合計はノイズ前に厳密復元（テストで保証）。DP ノイズのみが後段に乗る。');
lines.push(
  '- 寄与上限 C=1 は、興味ランキングが同一ユーザー・同日に同じ広告を繰り返し表示するため約12%の構造的過小カウントを生む。C=2 で約1%まで下がる（上表の構造バイアス列）。',
);
lines.push(
  '- 1/5 推計は誤差自体は小さいが、どの5件が選ばれたかをサーバーが知る設計のためプライバシーミッションと両立しない。またビューアビリティを測れない。',
);
lines.push(
  '- ボットの影響は「ボット除外」との比較で評価する。上限なしでは人間側の過小カウントを偶然埋め合わせており、単純な有無比較は相殺で誤解を生む。',
);
lines.push(
  '- 感度 = C は R ≤ C² の日次レポート予算クリップが前提。未クリップなら厳密な感度は sqrt(C·R) 程度まで増え、ε=1 ではノイズが支配的になる。',
);
lines.push(
  '- 残課題: 日次予算のクリップ方式、k 閾値未満の広告の扱い、複数日分のプライバシー会計、在庫規模の拡大。',
);

const report = lines.join('\n');
const root = join(dirname(fileURLToPath(import.meta.url)), '../../..');
const reportsDir = join(root, 'reports');
mkdirSync(reportsDir, { recursive: true });
writeFileSync(join(reportsDir, 'm0-report.md'), report, 'utf8');
writeFileSync(
  join(reportsDir, 'm0-results.json'),
  JSON.stringify(
    {
      config: cfg,
      policies: summaries,
      measurementVariants: variants,
      oneOverFive: naive,
      botAblation: { noBots: botNoBots, capped: botCapped, uncapped: botUncapped },
      reportBudget: { median: rMedian, p90: rP90, max: rMax },
      payloadBytes,
      latency,
      uplift,
      judgements,
    },
    null,
    2,
  ),
  'utf8',
);

console.log('');
console.log('--- judgements ---');
for (const j of judgements) console.log(`${j.pass ? 'PASS' : 'FAIL'}  ${j.criterion} -> ${j.result}`);
console.log('');
console.log(`report written: ${join(reportsDir, 'm0-report.md')}`);
