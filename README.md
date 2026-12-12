# Flaxia Ads

Privacy-first ad engine. パーソナライズは端末で完結し、サーバーはカタログ生成・予算ペーシング・集計のみを担う。

- 計画・決定ログ: [plan.md](./plan.md)
- ミッション草案: [mission-drafts.md](./mission-drafts.md)
- M0 レポート: [reports/m0-report.md](./reports/m0-report.md)

## 構成

```
packages/core   # 共通: 乱数・ベクトル・int8 量子化・DP ノイズ・統計
packages/sim    # M0: 合成データ生成器・シミュレーター・計測・評価
```

## 実行

```sh
pnpm install
pnpm test        # ユニットテスト
pnpm sim         # 合成データ実験を実行し reports/ に出力
```
