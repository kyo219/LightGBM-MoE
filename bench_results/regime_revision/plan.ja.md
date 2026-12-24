# 配備後の状態の再学習と入れ替えをどう評価するか

## 採点前に固定すること

対照はオンラインで最大3状態まで追加できる `9d5eb210`。両者で同じ学習済みモデルを使い、各行の目的変数を渡す前に発行した予測を採点する。変化点、真の状態、残りの系列長は学習器に渡さない。全ケースを最後まで流し、切り替わり直後の検知遅れも含める。新しい公開設定は設けない。

- 開発時に参照した9組1,501分割と `revision_dev` の8乱数（115200〜115207）×10条件は再現確認と診断に使う。
- 新規の `revision_test` は20乱数（118600〜118619）×10条件。実装、生成コード、採点方法をコミットしてから生成する。結果を見た後で選択基準や分割を変更しない。同じ乱数の10条件は途中まで同じ系列を共有するので独立した200回の試行とは扱わない。
- 主指標は最後の変化以降のRMSE。条件別に全対象行の二乗誤差を合算してから平方根を取り、新版÷対照の比を求める。平均構造が変わる下記6条件の比を等重みで平均する。全分割の値と、変化直前の新版に追加状態が3つあった分割（`at_change == 3`）の値を併記する。
- 負対数予測密度（NLL）、90%予測区間の被覆率と幅、条件ごとの勝敗、最悪の悪化も確認する。勝敗は分割単位で、RMSEとNLLそれぞれの絶対差が1e−9以下なら引き分けとする。既存9組の集計は全期間で行う。
- `previous` が対照、`birth` が新版。`_post` は最後の変化以降。`prior_*` は変化直前の累計で、全期間の採用数から引いて変化以降の採用数を出す。最後の変化前に採用した修正も予測には引き継ぐ。
- 先頭の乱数は全10条件を1行ずつ、残りは1、9、44、65、173、513行のいずれかに区切って再生する。一括処理との平均、標準偏差、対数予測密度の最大絶対差が1e−8を超えたら検査を失敗させる。

## 系列の生成

[生成コード](../../examples/benchmark_regime_revision.py)で8次元の独立な標準正規特徴量を作り、学習3,200、検証1,000、校正1,000、テスト5,376行に分ける。テスト先頭384行は学習時と同じ分布。その後、異なる3つの線形回帰を順に提示する。切り替え位置はテスト先頭を0として384、1,216、2,048行目。最後の変化点を2,880〜3,071行目から一様に選ぶ。

| 条件 | 最後の変化以降の生成過程 |
| --- | --- |
| rotate | 第3の回帰と同じ説明変数で係数を変更 |
| replace | 別の説明変数を使う回帰に交代 |
| split | 未知の2つの線形回帰を往復 |
| alternating | 第3の回帰と未知の非線形関数を往復 |
| curves | 未知の滑らかな関数と段差のある関数を往復 |
| temporary | 850行だけ別の回帰に交代して第3の回帰へ戻る |
| unchanged | 第3の回帰が継続 |
| return | 既出の3つの回帰を160行ずつ繰り返す |
| outliers | 第3の回帰に確率0.008で大きな外れ値を追加 |
| variance | 第3の回帰の雑音の標準偏差を1から2.5に拡大 |

上6条件が主評価、下4条件が対照。往復の切り替え確率は1行あたり0.022。

## 再現手順

この版とpandasをインストールしたPython 3.14でリポジトリ直下から実行する。キャッシュには観測値とモデルを含む。自分で作った信頼できるpickleだけを読み込む。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
git clone --local --no-hardlinks . "$out/v5"
git -C "$out/v5" checkout --detach 9d5eb210
git -C "$out/v5" submodule update --init --recursive
python -m pip install --no-deps --target "$out/reference" "$out/v5/python-package"
study=examples/benchmark_regime_revision.py
for suite in revision_dev revision_test; do
  PYTHONPATH="$out/reference" python "$study" "$out/cache" --suite "$suite" --prepare
  PYTHONPATH="$out/reference" python "$study" "$out/cache" --suite "$suite" --verify
  python "$study" "$out/cache" --suite "$suite" --score "$out/results"
  python "$study" --suite "$suite" --report "$out/results"
done
python "$study" "$out/cache" --suite revision_test --check-chunks "$out/results"
```

過去の9組は[前版の手順](../nonlinear_states/plan.ja.md#再現手順)で作ったキャッシュを同じ `$out/cache` に置く。新旧でデータのハッシュ、区間の長さと対応を照合し、前版を再実行して保存済みスコアと照合する。`--report` は指定した範囲で `comparisons.csv` を上書きする。

```bash
PYTHONPATH="$out/reference" python "$study" "$out/cache" --verify --suite history
python "$study" "$out/cache" --score "$out/results" --suite history
python "$study" --report "$out/results" --suite all
```
