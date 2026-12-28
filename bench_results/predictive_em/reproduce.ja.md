# v6の採点方法

[実験結果](README.ja.md) · [採点前の計画](plan.ja.md) · [学習の仕組み](method.ja.md)

## 実行

Python 3.14.7、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.2、公式LightGBM 4.6.0を使用した。v5.1のwheelは [3912824c](https://github.com/kyo219/LightGBM-MoE/commit/3912824c) から作った。計画時の [5173f52d](https://github.com/kyo219/LightGBM-MoE/commit/5173f52d) まで `python-package` に変更はない。v6は [3ca5ce0f](https://github.com/kyo219/LightGBM-MoE/commit/3ca5ce0f) で固定した。リポジトリのルートから、現在の評価スクリプトをそれぞれの環境で動かす。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=growing-output/predictive
mkdir -p "$out"
base=$(mktemp -d)
for version in 3912824c 3ca5ce0f
do
    git worktree add --detach "$base/$version" "$version"
    git -C "$base/$version" submodule update --init --recursive
    python -m venv "$base/env-$version"
    "$base/env-$version/bin/python" -m pip install "$base/$version/python-package" \
        lightgbm==4.6.0 numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 matplotlib==3.11.2
done
old="$base/env-3912824c/bin/python"
new="$base/env-3ca5ce0f/bin/python"
"$old" examples/benchmark_predictive.py --wheel v51 --download --jobs 4 --output "$out/v51.csv"
"$new" examples/benchmark_predictive.py --wheel v6 --jobs 4 --output "$out/v6.csv"
"$new" examples/summarize_predictive.py "$out"
"$new" examples/probe_predictive_em.py --jobs 4 "$out/em.csv"
"$new" examples/plot_predictive.py "$out"
"$new" examples/probe_predictive_revisions.py "$out"
```

`--dev` を付けると開発用の実測5区間と乱数0だけを実行する。主比較のファイルとは別の出力先を指定する。アーカイブはダウンロード時と読み込み時にハッシュを検査する。元データは同梱しない。

旧実験の39区間を再測定するには、[前回の実験](../mean_specialization/README.ja.md#再現方法)と同じデータキャッシュを用意した上で以下を実行する。

```bash
"$new" examples/replay_predictive.py --jobs 3 "$out/replay.csv"
```

## 記録と比較の意味

- [入力・分割](../../examples/predictive_tasks.py) で各区間の入力、目的変数、ラグ、分割位置、合成データの状態ラベルから指紋を作る。[集計](../../examples/summarize_predictive.py) は全手法で区間と指紋の一致、欠落や重複、二乗誤差差分の恒等式を検査する。
- [採点](../../examples/benchmark_predictive.py) は各区間の冒頭で履歴を空にする。`online` は公開APIで逐次予測し、観測後の追加・交代を許す。`fixed` は学習後の構造を固定して、観測後の担当更新だけを続ける。入力の履歴や誤差の自己回帰はどちらも利用できる。構造改訂が起きなければ両者の平均の一致を検査する。
- `reset` は担当を毎回入力だけで引き直す。`no_age` は継続時間だけを消し、通常の状態遷移を保つ。両方とも同じ専門家と履歴を使い、再学習は行わない。`prior_changed` は観測前の担当確率の差の絶対値の和が $10^{-9}$ を超えた行数。`shifted` は予測平均の差が $10^{-9}\max(1, |\hat y_{\mathrm{reset}}|)$ を超えた行数。
- `one` はv5.1で専門家の追加を無効にしたもの。分散の木と誤差の自己回帰、変化への応答を学べる。`previous` は直前値。`level` と `change` は[公式版の8設定](../../examples/benchmark_single.py)から検証で選んだ水準と変化量の予測。`_age` はモーター電流に限り3群の識別、現在の継続行数、各群の最後の観測からの行数を追加する。単体の標準偏差は確認区間の残差から一定値を推定した。
- `contrast`、`duration`、`shift` は傾きの分裂、継続時間による遷移、切片調整の採用件数。`fixed` 行の `rounds` と `movement` は傾きの分裂に採用した木のラウンド数と、各ラウンドでの担当確率の平均全変動距離の合計。初期の回帰6回と最終再学習を含まない。
- 合成データの真の状態は診断だけに使う。確認区間で各専門家の担当確率がどちらの状態で高いかを調べ、テストで該当する専門家の観測前確率の和が0.5を超えたかで判定する。状態ごとの正答率を全シードで集計し、2状態の正答率を等しい重みで平均した。独立な分散状態がある条件では平均の状態を、分散だけが変わる条件では分散の状態を測った。
- [集計CSV](summary.csv) の勝・分・敗は各行の方式をv5.1の `online` と区間ごとのRMSEで比べた回数。差の絶対値が基準の $10^{-9}$ 倍以下なら同点。負対数尤度は1行あたりで、値が小さいほど良い。
