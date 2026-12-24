# 残差から増やす専門家と現行MoEの比較

> この検証で使った旧APIの実行には[整理前の版](https://github.com/kyo219/LightGBM-MoE/tree/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff)を使ってください。現在の使い方は[`fit_moe` の例](../../README.ja.md#クイックスタート)を参照してください。

このページはコミット `c2b375a4` の評価記録。[最新の実装と前回版との比較](refinement.ja.md)も参照。

数値回帰の入口を [`lightgbm_moe.fit_experts`](residual.md) に切り替えた。現行MoEを初期化として使わず、線形回帰の残差から専門家を増やし、共有のLightGBMと組み合わせる。状態確率や既存の保存ファイルを使う場合は、引き続き `boosting="mixture"` と `Booster` を使う。

**実測24条件と最終評価の合成13条件を並べると、37条件すべてで現行MoEの2設定よりテストRMSEが低かった。** 条件ごとにテスト全行の二乗誤差を合算して比較した。2設定の良い方に対して、改善率の中央値は6.61%、1%を超える改善は29条件。前の2版の検証を受けて改良したため、設計を固定してから初めて使った観測・系列での結果は分けた。

| 第3版の評価対象 | 条件別の勝ち | 1%超の改善 | 個別の分割での勝ち |
|---|---:|---:|---:|
| 開発に使った実測20条件・合成13条件 | 33/33 | 26 | 309/338 |
| 開発に組み入れた深夜2条件・合成の別系列 | 15/15 | 14 | 261/266 |
| 設計を固定した後の深夜2条件・新しい合成系列 | 15/15 | 15 | 261/266 |

合成は各行とも同じ13種類の生成器を使った。37条件の集計と図は、実測については表の全行、合成については最終行だけを採用した。全870分割では831勝39敗。実測は65勝25敗、合成は766勝14敗だった。実測の各条件も目的変数や時間帯を変えて同じ資料を使用しており、独立した37データセットではない。

[評価計画](../../bench_results/replacement/plan.ja.md) · [元の33条件](../../bench_results/replacement/summary.csv) · [深夜の追試](../../bench_results/replacement/confirm_summary.csv) · [最終評価](../../bench_results/replacement/replicate_summary.csv)

## 最初に見逃した領域を後から見つけられたか

**新方式で初回の候補を固定する実験をした。強い効果と弱い効果が重なる合成データでは、再探索が40系列すべてで弱い方の領域を拾い、テストRMSEを1.990から0.946に下げた。** 初回の候補から選んで係数を毎回学び直す場合と比べ、52.48%の改善。共有の木、学習・評価行、全係数の再推定、段数と混合比の選び方はそろえた。最初に採用したゲートの種類とその時点の検証誤差も両方式で一致した。

![初回ゲート固定と再探索での弱い領域の一致度とテストRMSE](../../bench_results/replacement/gates.png)

正解の領域は評価にだけ使った。担当の重みが0.5を超える行と真の領域との共通部分を和集合で割り、分割の左右を入れ替えた場合も含めた最大値を使う。初回全候補の最大値の中央値は0.076、初回固定で最終採用したものは0.074、再探索後は0.969。全系列が「初回0.2未満から最終0.5超」の基準を満たした。これは1つの合成設計での結果で、実測に同じ構造があるかは確認できない。

[40系列の内訳](../../bench_results/replacement/gates.csv) · [対照実験](../../examples/audit_residual_gates.py) · [前の試作での実験](rediscovery.ja.md)

## 開発中の結果と追試

実測の初期18条件と合成の開発系列で候補構成を選んだ。比較ごとに新しい時間帯か系列を取り置いた。後で設計に反映した分は開発データとして扱う。

- [初版](../../bench_results/replacement/first/summary.csv)は31勝2敗。追加した夕方の2条件で0.013%、0.336%負けた。ノイズのみ、切替なし、定常の計60系列中10系列に専門家を残した。
- [第2版](../../bench_results/replacement/second/summary.csv)は確認区間で局所効果の改善が不明瞭な段階を取り消し、混合比を決めるときに複数候補がそろって大きく外した行の重みを下げた。上の60系列に残った専門家は0件。夕方を含む33条件で全勝したが、[深夜と新しい合成系列](../../bench_results/replacement/second/confirm_summary.csv)では14勝1敗。深夜の履歴だけの予測で0.031%負けた。最後の期間では局所経路の重みが35.4%あり、共有だけのモデルより悪化した。
- 第3版で、ゲートの形と段数の両方を探索した経路の混合係数への正則化を2倍にした。以下はこの版で再計測した結果。初版と第2版のデータはすべて開発扱いとした。

### 元の33条件

| 条件 | 102ラウンド上限 | 48候補から選択 | 新方式 | 新方式の局所経路なし |
|---|---:|---:|---:|---:|
| 強弱の異なる領域が重なる | 2.6845 | 2.3213 | 0.9241 | 2.6300 |
| 傾き反転の手掛かりあり | 0.9216 | 0.8559 | 0.6804 | 1.5250 |
| 電力ゾーン3 | 2,673.64 | 2,682.30 | 1,183.87 | 1,186.46 |
| 発電所出力 | 3.6929 | 3.5180 | 3.5143 | 3.5276 |
| ヨット | 1.2225 | 1.2707 | 1.1869 | 1.1183 |
| 米国実質GNP成長率 | 1.1220 | 1.1250 | 1.1198 | 1.1198 |

新方式全体での勝利と、局所経路が効いたかは分けて読む。局所経路を除いて混合係数を学び直すと、新方式が1%超改善したのは19条件、1%超悪化したのはヨットの1条件。電力ゾーン3の改善は共有側でほぼ説明できる。GNPは少数データ用の浅い木の平均だけで予測している。

[全338分割](../../bench_results/replacement/folds.csv)のうち、実測では78分割中55分割、合成では260系列中254系列で両対照を上回った。48候補の現行MoE比で最も大きな悪化はXORの系列11010の+33.26%。実測での最大はヨット第5分割の+19.85%。小さな差を含む全勝と、どの期間でも安全に改善することは区別する必要がある。

### 深夜の再評価と未使用の観測での最終評価

第3版は[深夜と合成系列12000〜12019](../../bench_results/replacement/confirm.csv)の15条件を再評価して15勝、個別には261勝5敗。深夜の履歴のみで調整済みMoEより0.125%改善したが、共有だけのモデルには0.468%負けた。電流付きではそれぞれ2.20%、1.47%改善した。

方式を固定してから、同じ圧縮機の深夜の各月3001〜6000件目と合成13条件の系列13000〜13019で[最終評価](../../bench_results/replacement/replicate.csv)を実施した。前の観測と履歴も重ねず、各月の対象行だけで特徴を作り直した。調整済みMoEに対して、履歴だけなら1.99%、電流付きなら1.14%改善。実測の6分割は全勝した。合成で5敗あり、内訳は visible が3敗、sparse と union が各1敗。ノイズのみ・切替なし・定常の計60系列で専門家の採用は0件だった。別の装置での有効性は未確認。

![実測条件と新しい合成系列におけるRMSEの変化率](../../bench_results/replacement/comparison.png)

### 最初に分割して個別に学習する場合

[比較コード](../../examples/compare_split_regression.py) · [全350分割](../../bench_results/replacement/split.csv) · [条件別集計](../../bench_results/replacement/split_summary.csv)

実測24条件と最終評価の合成13条件を対象に、同じ訓練行と選択行を使った。全体で8葉のLightGBMを16本学習し、残差と特徴の関係が大きく変わる閾値で一度だけ分け、左右でそれぞれ別のLightGBMを学習する。左右ごとに6段階、最大128本から選ぶ。分けられなければ全体の8葉モデルで最大256本から選ぶ。加えて共通の48候補から選んだ単体LightGBMとも比較した。初回分割の方式にはゲート探索、線形回帰、混合は含まれず、新方式全体との比較になる。

初回だけ分割して個別学習した場合に対しては37条件すべてで1%以上改善した。実測24条件の改善率中央値は6.62%。一方、48候補から選んだ単体LightGBMには35勝2敗で、発電所出力で1.09%、最終評価の深夜・電流付きで0.035%悪化した。全体の8葉モデルには34勝3敗。ヨットで1.68%悪化し、夕方の2条件は悪化幅が1%以内だった。

### 予算と計算時間

現行MoEの主対照は、専門家2人、ゲート4葉、専門家の葉数・学習率・葉の最小件数を各2通りに変え、総葉数の上限を128から4,096まで6段階で選ぶ。もう一方は[従来の102ラウンド比較](../../examples/benchmark_local_growth.py)と同じ設定で11段階から選ぶ。全方式で同じ学習行、選択行、テスト行を使う。内側2区間より前の行、または両方の訓練グループに共通の行で学習し、選択後に全行で再学習しない。READMEの従来の4方式比較とは分割、再学習、予算が異なる。

新方式は共有の木4設定、全体リッジ、局所経路の最大6候補。最終予測の木はゲートを含め最大4,024葉。両方式で4,096葉以内を確認した。線形係数、候補探索、棄却した木の計算量は葉数に入らない。

元の338分割で、学習と選択の経過時間の総和は48候補の現行MoEが545秒、新方式が101秒。テスト行の予測はそれぞれ6.04秒、1.82秒。保存サイズの中央値は434,474バイト、255,209バイト。5プロセス並列、各モデル1スレッドの計測で、選択する候補数も異なる。固定設定での学習速度の比較には使えない。

## 使い方

[インストールと合成例](../../README.ja.md#クイックスタート) · [設計とAPI](residual.md) · [実装](https://github.com/kyo219/LightGBM-MoE/blob/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff/python-package/lightgbm_moe/residual.py) · [テスト](../../tests/python_package_test/test_mixture_residual.py)

```python
import lightgbm_moe as lgb

model = lgb.fit_experts(
    X_train, y_train,
    validation=(X_valid, y_valid),
    calibration=(X_cal, y_cal),
)
model.save_model("experts.json")
loaded = lgb.ExpertRegressor.load_model("experts.json")
pred = loaded.predict(X_test)
parts = loaded.contributions(X_test)
```

- 学習、候補を増やす判断、確認、テストの4つに分ける。時系列は古い順、同じ個体の反復測定はグループ単位で分ける。候補判断と確認の両方で段数と混合係数を選ぶ。最終テストの正解を使って方式を選び直さない。
- 残差から軸分割、木の重み、線形射影、特徴ペアの積を含む射影を試す。専門家を追加するたびに、担当領域を保ったまま共有部分と全専門家の係数をまとめて最小二乗で推定し直す。木は1本ずつ担当を移す仕組みではない。
- `parts[:, 0]` が共有部分で、残りの列は各専門家の符号付きの寄与。各行の和が予測になる。`gate_weights` は重なりを許す。排他的な状態確率が必要な場合は[ネイティブのMoE](parameters.md)を使う。モデルファイルの形式が異なるため、移行には再学習が必要。
- 選択行が合計60行未満なら6本の浅い森林を均等に混ぜる。特徴列の多いデータでは行列計算の負担が増える。対象は数値・有限・重みなしの単一出力回帰に限る。

## 再現

[比較コード](../../examples/benchmark_replacement.py) · [集計と作図](../../examples/report_replacement.py) · [データと分割](benchmark-protocol.ja.md) · [コンプレッサーの出典](switching-protocol.ja.md)

この結果を再現する場合は `c2b375a4` を別の作業ツリーに展開し、その直下で実行する。初版は `2418fd99`、第2版は `bf84f0d1`、最終評価に使ったパッケージと手順は `f41b9372`。課題名 `null` を欠損として扱わないよう、CSVは `keep_default_na=False` で読む。

```bash
git submodule update --init --recursive
python -m pip install ./python-package pandas matplotlib xlrd openpyxl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH=examples python -c 'import switching_tasks as s; [s.source(k, download=True) for k in s.FILES]'
PYTHONPATH=examples python -c 'import benchmark_tasks as b; [b.archive(k, download=True).close() for k in (*b.SOURCES, *b.AUDIT)]'
out=$(mktemp -d)
python examples/benchmark_replacement.py --out "$out/folds.csv"
python examples/benchmark_replacement.py --confirm --out "$out/confirm.csv"
python examples/benchmark_replacement.py --replicate --out "$out/replicate.csv"
python examples/compare_split_regression.py --out "$out/split.csv"
python examples/report_replacement.py "$out"
python examples/audit_residual_gates.py --out "$out/gates.csv"
```
