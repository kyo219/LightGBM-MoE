# 運用中に独立した木の状態を学ぶ試験

## 事前に固定する比較

比較先は線形回帰や分散の異なる状態を追加できる `b441b603`。前版も局所補正にはLightGBMを使える。同じ事前学習モデルから出発して、前版と新版のフィルターが各行を予測した後、その正解を受け取る。変化時点や正しい状態の情報は渡さない。新版は新しい状態の平均として独立したLightGBMも試す。木の有無を指定する公開引数は設けない。

- 開発に[既存の1,221分割](../state_birth/)と追加の合成80分割（乱数102100〜102107）を使う。[評価コード](../../examples/benchmark_nonlinear_states.py)と学習器の固定後、別の乱数108100〜108119で同じ10条件、計200分割を評価する。この結果で学習器を調整しない。乱数が同じ条件は入力と事前学習データを共有する。
- 主要指標は変化開始行から末尾までのRMSEと負対数予測密度。検出や学習の遅れを含める。変化前も含む全行での比較と、90%等裾予測区間の被覆率も出す。変化時点のある試験では変化後の区間幅も出す。採用有無に関係なく全分割を含める。
- 条件内では対象行をまとめる。RMSE変化率は各条件の新版と前版の比から求め、非線形7条件を等重みで平均する。勝敗は分割単位で両指標とも小さい側が勝ち。絶対差1e−9以下は同点。既存1,221分割は全テスト行で比較する。
- CSVの `previous` は前版、`birth` は新版、`post` は変化開始後。`trees` は新しい木の状態数、`first_tree` は最初に木の状態が加わるまでの観測数（採用なしは0）。`regressions` は追加した線形回帰の数。

## 採点前の修正記録

最初の固定点 `8a283bc5` の後、既存の補正統合テストと開発用の1行ずつの再生で、補正と木の重複および行列積の丸め順による学習結果のずれが見つかった。前版の200分割を準備・再照合した段階で、新版の200分割は未採点。補正で説明済みの変化に対する採用の抑制、行列積の形の統一、回帰テストを追加してから新版を採点する。データ、乱数、指標は当初のまま。

## 生成条件

独立な標準正規分布の8列。訓練3,200行、検証1,000行、較正1,000行、テスト4,096行。変化の先頭はテストの0始まりの650〜899から等確率で選ぶ。元の平均は `1.4 x₀ − 0.8 x₁`、標準偏差0.6。誤差は正規分布。以下の `u, v, w` は順に入力の列2, 3, 4。

| 条件 | 変化後の平均 | 標準偏差 |
|---|---|---:|
| stable | 元のまま | 0.6 |
| noise | 元のまま | 1.9 |
| linear | 2.8u − 1.7v + 1.1 | 1.35 |
| stairs | 3 sign(u − 0.25) + 1.7 I(v > 0) | 0.55 |
| curved | 3.2 sin(2.5w) + 1.2 abs(v) − 1 | 0.85 |
| interaction | 3u sign(v) | 0.75 |
| mixed | −2.3u + 3.5 (abs(w) − 0.8) | 0.65 |
| recurring | 元の状態とstairsを往復 | 各状態に従う |
| competing | stairsとcurvedを往復 | 各状態に従う |
| fast | 元の状態とcurvedを往復 | 各状態に従う |

往復の切り替え確率は1行ごとに0.025、fastのみ0.22。切り替え用の系列はテスト先頭から生成し、変化時点以降だけ反映する。

## 再現手順

この版とpandasを入れたPython 3.14を使い、リポジトリ直下で実行する。キャッシュは観測値を含む。自分で作成した信頼できるpickleだけを読み込む。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
git clone --local --no-hardlinks . "$out/v4"
git -C "$out/v4" checkout --detach b441b603
git -C "$out/v4" submodule update --init --recursive
python -m pip install --no-deps --target "$out/reference" "$out/v4/python-package"
study=examples/benchmark_nonlinear_states.py
for suite in curves_dev curves_test; do
  PYTHONPATH="$out/reference" python "$study" "$out/cache" --prepare --suite "$suite"
  PYTHONPATH="$out/reference" python "$study" "$out/cache" --verify --suite "$suite"
  python "$study" "$out/cache" --score "$out/results" --suite "$suite"
  python "$study" --report "$out/results" --suite "$suite"
done
```

既存分割も含める場合、[前の手順](../state_birth/plan.ja.md#再現手順)で生成する7組のキャッシュを同じ `$out/cache` に置く。前版を再実行して、保存したスコア、データのハッシュ、区間の長さなどを照合する。`--report` は指定した範囲で `comparisons.csv` を上書きする。

```bash
PYTHONPATH="$out/reference" python "$study" "$out/cache" --verify --suite history
python "$study" "$out/cache" --score "$out/results" --suite history
python "$study" --report "$out/results" --suite all
```

[開発例の図](../../examples/plot_nonlinear_states.py)はmatplotlibを追加し、`python examples/plot_nonlinear_states.py "$out/results"` で再現する。描画前に全行のRMSEと負対数予測密度を照合する。

## 採点後の再生確認

主表は `e7b2f20b` の一括予測から作成した。採点後に同じテスト行を小分けにして再生したところ、`mixed/108105` の1分割で加法モデルの行列積の丸め順により、学習行上で同じ領域を選ぶ2つの閾値の選択が変わった。`1d080680` で加法モデルにも同じ固定サイズの行列演算を適用した。学習器の採用基準、データ、評価指標は変更していない。

`curves_test` の最初の乱数では全10条件を1行ずつ、残りは1、9、44、65、173、513行の長さから選んで順に渡す。一括処理との平均、標準偏差、対数予測密度の最大絶対差を[分割別に保存](chunk_check.csv)し、1e−8を超えた場合は検査を失敗させる。

```bash
python "$study" "$out/cache" --suite curves_test --check-chunks "$out/results"
```
