# 共有の木に加えたときに役立つ専門家を選べるか

> この検証で使った旧APIの実行には[整理前の版](https://github.com/kyo219/LightGBM-MoE/tree/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff)を使ってください。現在の使い方は[`fit_moe` の例](../../README.ja.md#クイックスタート)を参照してください。

> 過去の比較実験の記録です。現在の[公開API](residual.md)はデータだけを受け取り、本文中の方式指定は実験用コードに移りました。[現在の自動選択と検証](automatic.ja.md)

`fit_experts` に `lookahead="blend"` を追加した。共有の木と混ぜた最終予測で、成長中の選択を一度だけ見直す。未使用の36条件558分割で、前回の探索に比べてテストRMSEが1%超改善したのは6条件、1%超悪化したのは0条件。学習CPU時間は10.5%増えた。

**既定は従来の `lookahead=True` のままにした。** [事前の候補基準](../../bench_results/blend_selection/plan.ja.md)は満たしたが、実測で選択が変わったのは33分割中1件だけだった。さらに、切り替えを決める入力にノイズがある場合、テスト行を取り直しても大きな悪化が残る。

[36条件の集計](../../bench_results/blend_selection/summary.csv) · [全558分割](../../bench_results/blend_selection/folds.csv) · [追加検証](../../bench_results/blend_selection/retest.csv) · [実装](https://github.com/kyo219/LightGBM-MoE/blob/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff/python-package/lightgbm_moe/residual.py)

## 何を選び直すのか

一人目の専門家に、担当領域の異なる二候補があるとする。単独で成績が良い候補でも、共有の木がすでに説明できる効果を繰り返すと、混合後の利得は小さい。そこで `fit_experts(..., lookahead="blend")` では、**最終的に返す二つの回帰モデルを比べる**。

1. [前回の探索](continuation.ja.md)で選ぶ経路をAとする。もう一方のBも、最大4人まで追加できるか試す。2段目で大差がついても試すが、追加に失敗した段を再試行することはない。候補の生成と成長には訓練用・追加判断用の行だけを使う。
2. 各経路で残す人数を決め、必要なら境界を引き直し、共有の木との混合比と補正の適用量を調整する。木とその予測は同じ学習呼び出しの中で設定ごとに再利用する。経路ごとに木の配分や重みは変えられる。
3. 最終予測を比較し、下のすべてを満たしたときだけBを返す。採用しなかった経路は診断用の数値だけを残す。推論するモデルは一つ。

| 判断に使う行 | Bへの切り替え条件 |
|---|---|
| 追加判断用と確認用を合算 | BのRMSEがAより1%超小さい |
| 同じ行での絶対誤差の差 | AからBを引いた値の平均が、差の標本標準偏差を行数の平方根で割った値を超える |
| 確認用のみ | BのRMSEと平均絶対誤差（MAE）がともにAより小さい |

開発中に、木と仮に混ぜた予測で成長中の専門家を評価する方法も試した。コンピュータ性能で、混合後には優位になる3分割のうち2分割を見逃した。採用人数やゲートの境界が後から変わるため、最後まで進めた結果を比較する方式にした。

追加判断用と確認用の行は、混合比の調整などに再利用している。上の標準誤差は一部の行に依存する選択を減らすための目安。最終的な性能評価には別に取っておいたテスト行を使う。

## 開発例での確認

前回の761分割で、旧方式の選択とテストRMSEを再現した上で、選び直しの効果を調べた。単に合算RMSEが小さい方を選ぶと、1%超の改善が55分割、1%超の悪化が17分割、最大の悪化が34.19%だった。今回の規則は33分割で1%超改善、4分割で1%超悪化、最大の悪化は6.29%。改善の機会も一部失った。

| 開発例 | 前回のテストRMSE | 合算RMSEで選ぶ | 今回 |
|---|---:|---:|---:|
| コンピュータ性能 1 | 126.0093 | 103.8181 | 103.8181 |
| 縫製の生産性 2 | 0.1268 | 0.1315 | 0.1268 |
| 学習データに空白のある境界 `gap` 32011 | 1.3608 | 0.5451 | 0.5451 |

コンピュータ性能の分割1では、専門家側の成長終了時の追加判断用RMSEはAが39.00、Bが39.86。木と混合した後の合算RMSEはAが35.80、Bが34.63となり、順位が入れ替わった。縫製の分割2では合算RMSEはBが小さかったが、確認用のMAEが上がったため切り替えなかった。いずれも規則を決めるために使った事例で、以下の追試には含めていない。

## 未使用の36条件558分割での結果

| 選択方法 | 1%超改善 | ±1%以内 | 1%超悪化 | 選び直した分割 |
|---|---:|---:|---:|---:|
| 合算RMSEだけで選ぶ | 6 | 27 | 3 | 94 |
| 今回の `blend` | 6 | 30 | 0 | 35 |

どちらも前回の成長中の判断を対照とした。二候補があったのは515分割。今回の規則で個々の分割のテストRMSEが1%超改善したのは29件、1%超悪化したのは5件。最大の改善は31.62%、最大の悪化は36.37%。合算RMSEだけで選ぶ場合は36件改善、14件悪化、最大の悪化は88.44%だった。判断を慎重にしたことで、改善する機会も一部失った。

### 1%超改善した全6条件

| 条件 | 変更 / 分割 | テストRMSE（前回 → 今回） | 変化率 | 誤差上位1%の変化率 |
|---|---:|---:|---:|---:|
| 圧縮機・電流付き | 1 / 6 | 0.0303 → 0.0298 | −1.58% | +0.22% |
| 切り替えに相関あり `correlated` | 8 / 50 | 0.5243 → 0.5174 | −1.32% | −3.89% |
| 境界と訓練の空白がずれる `offset` | 3 / 20 | 0.8938 → 0.8745 | −2.16% | −0.20% |
| 境界付近に逆方向の効果 `opposing` | 2 / 20 | 2.6462 → 2.5622 | −3.18% | −5.81% |
| 切り替え位置のずれ `shifted` | 1 / 10 | 0.5929 → 0.5711 | −3.68% | −6.73% |
| 状態に手掛かりあり `visible` | 1 / 10 | 0.5382 → 0.5246 | −2.54% | −13.14% |

実測7条件のうち変化したのは、同じ圧縮機の別区間で評価した電流付きの1条件。分割3で専門家0人の経路から3人の経路に替え、誤差が7.37%減った。新たに加えた実測5条件では一度も切り替えなかった。相関ありの50系列では再抽出した95%区間が−2.72〜−0.19%で、表のほかの合成4条件では区間にゼロを含む。

新しい段差と局所傾きの合成では、局所効果がないときは全30系列で元の経路を維持した。弱い効果では0.10%、強い効果では0.25%の改善にとどまった。`local=False` と比べると強い効果で20.31%改善したので、この条件の改善の大部分は以前の学習方法ですでに得られていた。

参考に、全36条件で `local=False` に比べると27条件で1%超改善、8条件で±1%以内、圧縮機の圧力だけの条件で1.96%悪化した。合計学習CPU時間は `local=False` 98.42秒、前回394.18秒、今回435.53秒。今回の推論用モデルは最大3,664葉だった。

## なぜ既定にしなかったか

個別分割の悪化がテスト行の偶然に左右された可能性を調べた。経路を替えた合成34分割すべてで、元の学習行、選択用の行、規則を固定した。元のテストRMSEの再現を確認したうえで、各モデルを新たな3万行で採点した。これは結果を見た後の追加診断で、同じ学習済みの経路を比較しているため、独立な学習試験には数えない。

![元のテストと再評価のRMSE変化率。ノイズのある境界の3件はすべて再評価で悪化](../../bench_results/blend_selection/retest.png)

横軸は最初のテスト、縦軸は再評価での変化率。下側が再評価での改善。再評価では29件が1%超改善し、5件が1%超悪化した。悪化した対象は一部入れ替わった。例えば `offset` の35002は27.44%悪化から14.48%改善に反転した。

一方で、切り替え入力に標準偏差0.02のノイズを加えた `jitter` は、選択を変えた3件すべてが再評価で悪化した。

| 系列 | 元のテスト | 新しい3万行 | 同じ3万行で適用量調整を無効化 |
|---|---:|---:|---:|
| 35000 | +0.56% | +3.72% | +3.21% |
| 35007 | +36.37% | +26.84% | +23.31% |
| 35011 | −14.16% | +10.42% | +8.64% |

最後の列では両方式の推論に `calibrated=False` を指定した。最終調整を外しても悪化が残る。真の切り替え位置1.8から観測値が0.06以内の入力が一つでもある行は、3万行中1,092行（3.64%）。3件の二乗誤差の増加分を合算すると53.1%がこの範囲に集中した。残りは境界から離れた行にある。次の課題は、測定のぶれで担当が変わる行と、担当変更に伴う係数の再推定の影響を切り分けること。

## 比較条件と再現

[評価計画](../../bench_results/blend_selection/plan.ja.md)と学習規則を `e48c61d8` で固定した。追試前に開発で使ったのは前回の761分割と、それ以前の実験の122分割。追試の36条件558分割とは分けている。

各条件のテスト行で二乗誤差を合計し、行数で割った平方根を比較する。変化率は前回の探索に対する比率から1を引いた百分率で、負なら改善。各方式の各分割で誤差上位1%の行を切り上げて取り出し、同様に合算した。合成とシミュレーションは同じ分割を対にして5,000回再抽出した中央95%区間を付けた。再抽出は分割間の独立性を保証しない。2種の大気質、圧縮機、同じ乱数を使う合成条件には重複がある。

### 追試のデータ

| 公開資料 | 予測対象と分割 |
|---|---|
| [Automobile](https://archive.ics.uci.edu/dataset/10/automobile) | 価格を車体・エンジン・燃費の数値で予測。使用列の欠損行を除き製造元で5分割 |
| [Communities and Crime](https://archive.ics.uci.edu/dataset/183/communities+and+crime) | 住宅の状況、人口、世帯規模、所得から家賃中央値 `RentMedian` を予測。家賃関連の他の列を除き州で5分割 |
| [Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) | 数学の最終成績を、先の2学期の成績、通学時間、学習時間、落第歴で予測。同一入力をまとめて5分割 |
| [Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) | センサー5列と気象3列で同時刻のCOとNO₂を別々に推定。欠損値を除き日付を8区間に分け、最後の3区間を順にテスト、直前2区間を追加判断と確認、それ以前を訓練に使用 |
| [MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) | 同一圧縮機の別区間。各月0〜7時台の36,001〜42,000件目を3,000件ずつ区切って履歴を作成。圧力のみと電流付きの各6分割 |
| [Naval Propulsion Plants](https://archive.ics.uci.edu/dataset/316/condition+based+maintenance+of+naval+propulsion+plants) | 船舶のシミュレーション。圧縮機の劣化係数をセンサーなど16列で推定。二つの劣化係数の組をまとめて5分割。人工的な条件として集計 |

新しい合成条件 `hybrid` では、木で表せる三つの段差に、二領域でそれぞれ入力の傾きが変わる効果を加えた。入力、共通の段差、雑音を固定して追加効果の強さを0、1、4と変えた。ほかの条件は[前回](continuation.ja.md)から乱数を替えた。

### 測定方法

Python 3.14.7、macOS arm64、6プロセス。各分割で学習順を入れ替え、プロセスCPU時間を合計した。両経路の比較に必要な予測は学習時間に含み、テスト採点、照合用の再学習、保存・読込は含めない。時間の上限は設けず、保存するモデルは各方式ともゲート込み4,096葉以内。線形係数や不採用の候補の学習コストは葉数に含まない。

`growth` は前回の `lookahead=True`、`blend` は今回の `lookahead="blend"`。比較用の `pooled` は同じ二候補を合算RMSEだけで選ぶ。もう一方の経路は初手を固定して別に再学習し、各段のRMSE、最終予測での選択用の指標を照合した。`shared` は `local=False` で、共有の木と全体回帰を残して共同回帰を省く。後者との比較には共同回帰の寄与も含まれる。

[測定コード](../../examples/benchmark_blend_selection.py) · [集計コード](../../examples/report_blend_selection.py) · [API](residual.md) · [テスト](../../tests/python_package_test/test_mixture_residual.py)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
git submodule update --init --recursive
python -m pip install ./python-package pandas matplotlib
PYTHONPATH=examples python -c 'import switching_tasks as s; s.source("sw-791.zip", download=True)'
out=$(mktemp -d)
python examples/benchmark_blend_selection.py --download --workers 6 "$out"
python examples/report_blend_selection.py "$out"
```

保存済みの経路選択と集計は、依存関係を入れて `python examples/report_blend_selection.py bench_results/blend_selection` で再計算できる。

追加診断は `python examples/audit_blend_retest.py "$out"` で再現できる。[診断コード](../../examples/audit_blend_retest.py)は各合成条件の新しい30系列（36000〜36029）からテスト行を1,000行ずつ使う。`varying` では元の系列の相関と強さを固定し、入力と雑音のみ新しくした。同じ条件のモデルは同じ3万行で比べる。

開発例を再現する場合は、[前回の手順](continuation.ja.md#比較条件と再現)で必要なデータを用意してから次のコードを実行する。記録済みの二経路のテストRMSEと、新しい実装の選択から予測誤差を照合する。

```bash
PYTHONPATH=examples python - <<'PY'
import numpy as np
from pathlib import Path
from benchmark_continuation import data, trace
from lightgbm_moe.residual import _fit_experts
from report_expert_value import read

for row in read(Path("bench_results/continuation/folds.csv")).itertuples():
    x, y, (a, b, c, t) = data((row.group, row.task, row.fold))
    model = _fit_experts(x[a], y[a], validation=(x[b], y[b]),
                        calibration=(x[c], y[c]), lookahead="blend")
    score = np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))
    expected = row.other if trace(model).get("switched") else row.greedy
    np.testing.assert_allclose(score, expected, rtol=1e-9)
    print(row.task, row.fold, row.adaptive, row.both, score)
PY
```
