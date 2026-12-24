# LightGBM-MoE

このリポジトリで新しいセッションを始めたら、最初に [LightGBM-MoEで実現したいこと](docs/moe/principles.ja.md) を全文読む。設計の合意事項はこの文書を参照する。

成長型MoEの設計・実装・評価に入るときは、[現行の学習規則と検証結果](docs/moe/growing.ja.md) も確認する。目標と実測結果を区別し、提案が専門家の発見、担当の学び直し、観測前の予測にどう効くかを説明する。現在の研究対象は `lightgbm_moe.growing` で、既定の `fit_moe` は凍結している。
