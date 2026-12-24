# 直前の実測値を超える予測ができるか

[比較計画を固定](https://github.com/kyo219/LightGBM-MoE/commit/10d0c79a)してから、UCIの5課題で各3区間、計20,400件を逐次予測した。予測を出した後で初めてその行の正解を渡す。成長型の [v4](https://github.com/kyo219/LightGBM-MoE/commit/4236a45fa80b740dfeaae4982f6d9b542b75804a) は、各専門家で前回の予測誤差が続くか反転するかを学べる。[アルゴリズム](../../docs/moe/growing.ja.md#誤差が続く状態と反転する状態を分ける)に公開の調整パラメータは増えていない。

**主比較でv4のRMSEはv3.1に4勝1分、公式LightGBMに2勝3敗、直前値に3勝2敗。** 公式版に勝った2課題のうち、CO₂は直前値より悪い。一方、圧縮機の圧力と家電使用量は直前値に勝っても公式版に負けた。両方に勝ったのはソウルの自転車需要で、ここでも同じ根だけの方がさらに低いRMSEだった。

![左は水準、右は変化量を学習した場合の、直前値に対するRMSE比。1未満が改善](forecast.png)

縦の破線は直前の値をそのまま予測した場合。横軸は対数目盛。右側の変化量は追加調査で、結果を見て左右の良い方を選ぶことはしていない。[作図](../../examples/plot_field.py)

## 主比較

直近3回の実測値と[各課題の測定済み入力](plan.ja.md)を全モデルに渡した。RMSEは各課題の全テスト行から計算し、異なる単位を混ぜていない。数値が小さいほどよい。

| 予測対象 | 行数 | 直前値 | 公式LightGBM | 同じ根 | 同じ根＋誤差補正 | v3.1 | v4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [油圧試験機の流量](https://doi.org/10.24432/C5CW21) L/min | 600 | **0.03360** | 0.03716 | 0.04998 | 0.03899 | 0.06434 | 0.05618 |
| [鉄道圧縮機のパネル圧力](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) bar | 5,400 | 0.05968 | **0.02719** | 0.02992 | 0.02929 | 0.02991 | 0.02991 |
| [オフィスのCO₂](https://doi.org/10.24432/C5X01N) ppm | 5,400 | **20.31** | 196.52 | 209.74 | 28.37 | 87.87 | 26.98 |
| [家電使用量](https://doi.org/10.24432/C5VC8G) Wh | 5,400 | 66.42 | **58.89** | 59.73 | 59.73 | 59.73 | 59.39 |
| [ソウルの自転車貸出台数](https://doi.org/10.24432/C5F62R) 台 | 3,600 | 323.36 | 166.53 | **141.92** | 145.75 | 147.33 | 144.37 |

各行の最小値を太字で示す。v4は同じ根に3勝2敗、補正付きの根にも3勝2敗。v3.1に対しては15区間で7勝7分1敗。CO₂の第2区間で20.24から29.66に悪化したが、第3区間で150.59から35.26に改善した。公式版も第3区間は339.22であり、課題全体の大差はこの区間に左右される。単純な持続性を超える平均予測ができたという証拠にはならない。

- 公式版はLightGBM 4.6.0の[固定8設定](../../examples/benchmark_single.py)から検証区間で木数と設定を選び、確認区間までの全行で再学習した。成長型が自動的に追加した履歴列も同じブロック境界で渡した。確認後のテストでは再学習しない。成長型は通常の逐次改訂を行う。計算時間や木の総数は揃えていない。
- 根は成長型の分裂前のLightGBMを同じ木数で再学習したもの。誤差補正付きの根でも同じ検証と確認を行い、担当は1人のままにした。こちらもテスト中の追加・交代はない。
- 区間ごとに履歴を初期化した。後の区間の学習には既に判明した過去の測定値を使える。MetroPTとオフィスは過去の実験とも系列を共有する。15区間は独立な15データセットではなく、勝敗は統計的な有意差を表さない。

[全指標](summary.csv) · [単体・v3.1の各区間](reference.csv) · [補正付きの根・v4の各区間](candidate.csv) · [データ処理](../../examples/field_tasks.py) · [逐次予測](../../examples/benchmark_field.py) · [集計](../../examples/report_field.py)

## 専門家を分ける効果

下表は1行あたりの負の対数予測密度（NLL、自然対数）。小さいほど観測値に高い密度を割り当てた。公式版は確認区間のRMSEを一定の標準偏差とした正規分布。根は検証時の標準偏差を保持する。**単体と成長型では分散モデルが異なる。** NLLの優位から平均の精度や状態の正しさは判断できない。

| 課題 | 公式版 | 補正付きの根 | v3.1 | v4 | v4の改訂停止 | さらに担当の記憶を消去 |
|---|---:|---:|---:|---:|---:|---:|
| 油圧 | −1.754 | −1.652 | −1.870 | −2.347 | −2.317 | −2.301 |
| 圧縮機 | −2.072 | −2.166 | −2.851 | −2.851 | −2.851 | −2.790 |
| CO₂ | 281.590 | 16.559 | 5.69522 | 5.69500 | 18.132 | 18.229 |
| 家電 | 5.509 | 5.528 | 4.679 | 4.595 | 4.595 | 4.701 |
| 自転車 | 6.515 | 6.417 | 6.260 | 6.258 | 6.258 | 6.310 |

最後の2列は運用中の専門家の追加・交代・再学習を止め、同じ木、分散、ラグ、誤差補正を維持した。片方は直前の事後担当を遷移させ、もう片方は毎行入力ゲートだけを使う。**記憶を残すと5課題ともNLLが改善したが、RMSEが改善したのはCO₂だけ。** CO₂で改訂の効果が大きく、担当の記憶だけに由来する改善は小さい。

### 実際の運転状態と担当の対応

運転状態はモデルへの入力から除外した。確認区間における各専門家の観測前の担当確率を実測クラスごとに平均し、高い側のクラスに対応づけた。テストの当該行の正解を観測する前にそのクラスの担当確率を合計し、過半数なら陽性とした。下表は陽性と陰性の再現率の平均。50%は常に同じクラスを答える場合の値。改訂を止めて専門家番号を保った。

| 状態 | v3.1 | v4 | v4で記憶を消去 |
|---|---:|---:|---:|
| ポンプ内部漏れあり | 75.9% | 69.7% | 64.6% |
| 圧縮機が負荷運転中 | 88.8% | 88.8% | 95.8% |
| 在室 | 50.0% | 50.0% | 50.0% |

圧縮機は直前のモーター電流が分かるため、入力だけでも状態の情報がある。在室は最初の2区間で確認用800行すべてが無人だった。片方のクラスしかないときはそのクラスに固定しており、対応づけにも限界がある。状態が見つかったかを担当数だけで評価することはできない。

### 誤差の動きから生まれた専門家

主比較15区間で自己回帰が有効になったのは8区間。このうち誤差の動きから1人が2人に分かれたのは、CO₂の第2区間だけだった。採用後に調べた[分裂だけを止めた対照](no_split.csv)ではRMSEが29.74で、分裂ありの29.66と近かった。v3.1の20.24からの悪化は分裂を止めても残った。ラグを渡さない補助実験で分裂した圧縮機の第1区間では、分裂によりRMSEが0.1233から0.1245に悪化し、NLLは−0.450から−0.869へ改善した。

## 追加調査

**両方に変化量を学習させた場合。** 同じ3つの過去の値を直前値と2つの差分に変換し、次の値と直前値の差を学習した。予測値に直前値を足して水準に戻しても誤差は同じになる。主比較を置き換えず、同じテスト行で別途調べた。

| 課題 | 直前値 | 公式版 | v3.1 | v4 |
|---|---:|---:|---:|---:|
| 油圧 | 0.03360 | 0.03365 | 0.03553 | 0.03540 |
| 圧縮機 | 0.05968 | 0.02421 | 0.02466 | 0.02466 |
| CO₂ | 20.314 | 20.286 | 20.441 | 20.436 |
| 家電 | 66.42 | 59.90 | 59.07 | 59.07 |
| 自転車 | 323.36 | 148.79 | 129.72 | 129.87 |

公式版とのRMSE比較は2勝3敗だが、勝った課題は家電と自転車。v3.1に2勝2分1敗。圧縮機では担当の記憶があると負荷運転の識別率は64.0%から85.0%に上がり、NLLは−3.594から−3.722に改善した。改訂なしのRMSEは両方とも0.02463だった。[集計](summary_changes.csv) · [単体・v3.1](reference_changes.csv) · [補正付きの根・v4](candidate_changes.csv)

**目的変数の3ラグを列として渡さない場合。** 公式版に5勝したが、成長型だけが逐次観測を内部で使える。直前値には油圧、圧縮機、CO₂で敗れた。主比較で全方式に履歴を渡す重要性が分かる。[全指標の `lags=False` 行](summary.csv)

**誤差の持続と反転だけが異なる合成対照。** 実測とは別に[新しい10シードずつ](../../examples/probe_innovation_states.py)で、係数の符号から正解観測前の状態を識別した。係数±0.88で切替確率3%なら91.2%、±0.60で3%なら85.2%、±0.88で15%なら74.7%。最初の条件では担当の記憶を消すとRMSEが0.637から1.059に悪化した。一方、一定の自己回帰でも先行の構造探索で平均3.7人に分かれた。新しい分裂は一定の自己回帰と独立雑音の20試行で0回だった。[50試行](latent.csv)

## 再現方法

Python 3.14で試した。保存済みCSVを別ディレクトリで集計するだけなら、元の系列や成長型のビルドは不要。

```bash
python -m pip install numpy pandas matplotlib
out=growing-output/field
mkdir -p "$out"
cp bench_results/field/reference*.csv bench_results/field/candidate*.csv "$out/"
python examples/report_field.py "$out" --candidate
python examples/report_field.py "$out" --candidate --changes
python examples/plot_field.py "$out"
```

全件を再学習するには、リポジトリのルートで以下を実行する。[v3.1](https://github.com/kyo219/LightGBM-MoE/commit/24fe6785eca88edee99cf69cb903b20ca65c6f94)は別の環境に用意する。両方ともこのPRの評価スクリプトを使う。公式LightGBMの比較はv3.1側で実行する。入力はUCIから取得し、アーカイブのSHA-256を照合する。ダウンロードしたデータはリポジトリに含めていない。

```bash
out=growing-output/field
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git submodule update --init --recursive
python -m pip install ./python-package lightgbm==4.6.0 pandas matplotlib
python examples/benchmark_field.py --candidate --download --output "$out"
python examples/benchmark_field.py --candidate --changes --output "$out"
python examples/probe_innovation_states.py "$out/latent.csv"

base=$(mktemp -d)
git worktree add --detach "$base/v31" 24fe6785eca88edee99cf69cb903b20ca65c6f94
git -C "$base/v31" submodule update --init --recursive
python -m venv "$base/env"
py31="$base/env/bin/python"
"$py31" -m pip install "$base/v31/python-package" lightgbm==4.6.0 pandas
"$py31" examples/benchmark_field.py --output "$out"
"$py31" examples/benchmark_field.py --changes --output "$out"
python examples/report_field.py "$out" --candidate
python examples/report_field.py "$out" --candidate --changes
python examples/plot_field.py "$out"
```

`reference` はv3.1と対照群、`candidate` はv4と補正付きの根、`_changes` は変化量を学習した条件。`_fixed` は運用中の構造改訂を止め、`_reset` はさらにゲートの記憶を毎行消した場合を示す。区間別ファイルの `sse` は二乗誤差の和、`sae` は絶対誤差の和、`nll_sum` はNLLの和。`summary` の `skill_previous` と `skill_constant` はそれぞれ直前値と学習側の平均値に対する二乗誤差の改善率（1 − 誤差の比）。`ar_split` は誤差の動きに基づく分裂の採否。`sha256` は分割境界、入力、目的変数、3ラグ、評価ラベルから算出した。集計時に手法間の一致を確認する。

分裂を除いた追試は、v4で分裂が生じた2区間だけを次のように再実行する。

```bash
PYTHONPATH=examples python - <<'PY'
from unittest.mock import patch
import pandas as pd
import benchmark_field as bench

rows = []
for task, fold, lags in [("metro", 0, False), ("office", 1, True)]:
    data = list(bench.tasks.load(task))[fold]
    with patch.object(bench.train, "_lag_split", return_value=None):
        rows.extend(bench.trial((data, lags, True, False)))
pd.DataFrame(rows).to_csv("growing-output/field/no_split.csv", index=False)
PY
```
