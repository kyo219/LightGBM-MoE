# MoE 設定の再監査

> `98067972` 時点の記録です。現行の12項目は[目的別の再検証](design-review.ja.md)を参照してください。

[旧版の50項目](parameter-audit.ja.md)のうち26項目を削除し、学習時に指定する項目を24個に絞った。標準探索は専門家数、初期化、ゲート葉数、予測誤差の重みの4個。残り20個には時系列や専門家別の設定、比較実験のための入力を含む。

## 削除と修正の確認

- 旧監査の廃止候補8個は最初の19個にすべて含まれていた。内部で決める予定だった11個のうち5個が残っていたので、残差尺度の推定、損失の選択、負荷補正の閾値、ゲート深さと更新回数を内部で決めるようにした。
- 固定尺度用の `e_step_alpha` を削除し、`expert_choice_score` は `e_step_mode` に統合。両方式で同じスコアを使う。旧50項目に含まれない `mixture_enable` も真偽を問わず拒否する。[移行先一覧](migration.md)を参照。
- 学習時に削除した26個の名前と3種類の旧モードを渡すとエラーになる。旧ファイルの予測に必要な複数ゲート更新の情報は保存形式に残した。過去の比較表、集計スクリプト、拒否テストにも旧名がある。
- 平滑化の方式と強度が対応しない設定や、通常方式での Expert Choice 専用指定などを拒否する。無効な設定変更に続けて有効な設定を渡しても、先の失敗が残らないようにした。
- `benchmark.py` では Optuna の変数名をそのまま渡すと専門家別設定が再学習で無視されていた。検証に使った学習用の配列を保存し、最良試行の再学習にも同じ値を使用する。

## 残した24項目の実測

[全1,444比較](../../bench_results/moe_parameter_review.csv)のうち、表は `main` の768比較。合成6課題を各5シード、VIXと実質GDPを各1期間、合計32条件で比べた。各条件の先頭80%を学習、末尾20%を評価に使用し、実時系列は境界を1行空けた。専門家2個、初期化 `interaction`、専門家6葉、ゲート4葉、学習率0.2、32ラウンドが基準。初期化の比較は `projected_interaction` に変更した。平滑化方式は強度0.3で Markov から EMA に変更し、強度の比較は EMA で0.1から0.3に変更した。定員とハード選択の比較は Expert Choice で実行した。

「予測変化」は最大絶対差が1e-10を超えた条件数。「改善／悪化」は評価RMSEが1%以上低下／上昇した条件数。中央値は条件ごとのRMSEの相対変化で、負が改善。名前の先頭の `mixture_` は省略した。

| 項目 | 変更後 | 予測変化 | 改善／悪化 | 中央値 |
|---|---|---:|---:|---:|
| `num_experts` | `3` | 32 | 10／13 | +0.39% |
| `init` | `projected_interaction` | 22 | 18／0 | -1.77% |
| `e_step_mode` | `loss_only` | 32 | 3／21 | +2.11% |
| `load_balance_alpha` | `0.5` | 32 | 7／5 | -0.06% |
| `r_smoothing` | `ema` | 32 | 8／15 | +0.83% |
| `smoothing_lambda` | `0.3` | 32 | 1／24 | +5.73% |
| `warmup_iters` | `12` | 32 | 4／18 | +1.36% |
| `refit_every_n` | `10` | 32 | 14／3 | -0.56% |
| `gate_num_leaves` | `8` | 32 | 11／4 | -0.03% |
| `gate_learning_rate` | `0.1` | 32 | 3／20 | +2.50% |
| `gate_lambda_l2` | `5.0` | 32 | 4／3 | -0.12% |
| `expert_max_depths` | `[1, 3]` | 32 | 4／24 | +4.51% |
| `expert_num_leaves` | `[4, 8]` | 32 | 8／15 | +0.85% |
| `expert_min_data_in_leaf` | `[50, 10]` | 32 | 7／11 | +0.44% |
| `expert_min_gain_to_split` | `[10.0, 0.0]` | 32 | 1／13 | +0.53% |
| `expert_extra_trees` | `[1, 0]` | 32 | 5／16 | +0.98% |
| `hard_m_step` | `false` | 32 | 8／8 | +0.12% |
| `gate_type` | `none` | 32 | 1／31 | +50.88% |
| `gate_mse_weight` | `1.0` | 32 | 13／6 | -0.34% |
| `routing_mode` | `expert_choice` | 32 | 8／5 | +0.15% |
| `expert_capacity_factor` | `1.5` | 32 | 7／8 | -0.15% |
| `expert_choice_hard` | `true` | 32 | 9／10 | +0.02% |
| `gate_temperature_init` | `2.0` | 32 | 11／8 | -0.36% |
| `gate_temperature_final` | `0.5` | 32 | 14／8 | -0.36% |

各項目で少なくとも一度は予測が変わった。ゲートを外すと31条件で悪化した。EMA の強度を増やすと24条件で悪化したが、順序に意味のない合成課題を含むため、時系列を対象にした有効性の判断には別の検証が必要。葉の再推定を10ラウンドごとに行うと14条件で改善、3条件で悪化した。計算負荷や予測誤差項との併用制限があり、既定はオフのままとした。

残りは追加設定448比較、単独で変更できる既定値の比較100件、葉数上限640の比較128件。`main` は同じラウンド数で、専門家数やゲート葉数を変えると総葉数も変わる。32条件のうち30条件が合成データで、同じ評価区間を繰り返し使っている。予測が変わることだけで汎用的な精度向上は判断できない。

## 再実行

ライブラリをビルドし、[既存のデータキャッシュ](routing-study.ja.md)を使う。最初の2出力をヘッダー1行で連結すると保存CSVになる。

```sh
PYTHONPATH=python-package python examples/moe_parameter_audit.py --extended > /tmp/main.csv
PYTHONPATH=python-package python examples/moe_parameter_audit.py --extended --budget > /tmp/budget.csv
PYTHONPATH=python-package python examples/moe_parameter_audit.py --checks
```
