# EMで状態ごとに回帰式、自己回帰係数、分散を学ぶ

> この検証で使った旧APIの実行には[整理前の版](https://github.com/kyo219/LightGBM-MoE/tree/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff)を使ってください。現在の使い方は[`fit_moe` の例](../../README.ja.md#クイックスタート)を参照してください。

ここでの評価対象は `67664b70`。その後の変更と比較結果は[初代MoEに負けていた分割の検証](native-challenge.ja.md)を参照。

`fit_adaptive_regimes` の逐次予測で、専門家ごとに「直前の観測が今にどう効くか」も学べるようにした。状態数や混合比を指定する引数は増えていない。**新しい15条件の平均RMSE比で、加法型、初代のC++ EM、2状態版、前回の可変状態版をすべて上回った。** 68分割で4方式に同時に勝ったのは37分割、最良と同点が10分割、どれかに負けたのは21分割だった。前回版にも直前の入力と正解を手動で追加すると、15条件の平均改善は6.45%から1.97%に縮んだ。

特に効いたのは、状態が変わると直前の観測値の影響が正から負へ反転する場合。下図はテスト中の正解が届く直前の確率を示す。上段の黒線は真値、色の棒は学習値。下段の細い帯は真の状態で、直下の面が各状態の予測確率。切り替えの瞬間には直前の状態を引きずる。

![4つの回帰係数と雑音の推定、テスト冒頭240行の観測前の状態確率](../../bench_results/regime_guard/dynamics.png)

[評価計画](../../bench_results/regime_guard/plan.ja.md) · [条件別RMSE](../../bench_results/regime_guard/summary.csv) · [分割別結果と初期の重み](../../bench_results/regime_guard/folds.csv) · [方式別の勝敗](../../bench_results/regime_guard/macro.csv) · [予測と保存のAPI](residual.md#growing-the-number-of-regressions)

## 何を学習するか

1. 最初は1つの回帰式。入力と残差の関係が変わる場所や、予測の外し方が時間的に持続する区間を探して専門家を分ける。候補ごとに担当を更新し、統合や削除も検討する。1つの探索の上限は8状態。
2. 状態別の自己回帰候補（`arx_markov`）は次の式を使う。状態 $k$ ごとに係数、残差の標準偏差 $\sigma_k$、他の状態への遷移確率を推定する。$\bar y$ は探索用の訓練部分の平均。

$$
y_t \mid s_t=k \sim \mathcal N\left(
 a_k + b_k^\top x_t + c_k^\top x_{t-1}
 + \phi_k(y_{t-1}-\bar y),\ \sigma_k^2
\right)
$$

3. **Eステップ**では訓練系列の前向き・後ろ向き計算で各行の担当確率と状態間の期待遷移回数を求める。**Mステップ**では担当確率で重み付けした回帰、分散、遷移確率を再推定する。各回帰を全体の回帰に向けて正則化し、自己回帰係数の絶対値を0.995以下に抑える。分裂後の反復は最大6回。正則化、早期停止、構造選択を含む近似EMで、全体の最適性や尤度の単調増加は保証しない。
4. 較正用データの前半60%で構造を比較する。線形混合の一部はここまでのデータでさらに4回更新する。訓練と較正の境界をまたぐ遷移はここに含めない。各状態からの離脱率を共通にし、移動先を等確率にする簡単な遷移行列も、期待遷移回数とBIC型の罰則で比較する。
5. 残る40%で、入力だけの予測と逐次予測を別々に選ぶ。候補には従来の2状態版、加法型、木、共通の自己回帰、分裂した専門家がある。連続した4〜8区間の誤差、予測密度、改善幅のばらつきから、合計1の非負の重みを求める。予測がほぼ同じときは1方式に絞り、複数残す場合は最大5方式を使う。すべてのデータで複数の回帰を採用するわけではない。

**予測時の2種類の更新**を区別する。各方式の内部では、直前までの観測による状態確率と遷移行列から次の担当確率を計算する。次の正解が届くと、その確率を各専門家の尤度で更新する。複数方式が残ったときは、方式間の重みも直近の二乗誤差で変える。誤差の影響を制限し、初期配分へ戻す割合を1/16と1/256にした2通りを併用する。予測時に回帰係数や人数は変わらない。新しい系列では前回入力を現在の入力、前回応答を訓練平均で初期化する。

[分裂とEM](../../python-package/lightgbm_moe/_regime_growth.py) · [方式の選択](../../python-package/lightgbm_moe/_regime_selection.py) · [方式間の重み](../../python-package/lightgbm_moe/_regime_weights.py) · [予測処理](../../python-package/lightgbm_moe/_regime_model.py)

## 動かす例

図と同じ4状態の系列を作る。状態ラベルはデータ生成にだけ使い、学習時に与えない。訓練・検証・較正のすべてが学習に関わるので、評価用のテスト部分は取り分ける。

```python
import numpy as np
import lightgbm_moe as lgb

rng = np.random.default_rng(75000)
n = 9000
X = rng.normal(size=(n, 5))
jump = rng.integers(1, 4, size=n) * (rng.random(n) < 0.04)
jump[0] = rng.integers(4)
state = np.cumsum(jump) % 4
slope = np.array([-4, -1.3, 1.3, 4])[state]
phi = np.array([-0.65, 0.8, -0.3, 0.5])[state]
y = slope * X[:, 1] + X[:, 2] + np.linspace(0.3, 0.9, 4)[state] * rng.normal(size=n)
for i in range(1, n):
    y[i] += phi[i] * y[i - 1]

X_train, X_valid, X_cal, X_test = np.split(X, [4000, 5000, 7000])
y_train, y_valid, y_cal, y_test = np.split(y, [4000, 5000, 7000])
model = lgb.fit_adaptive_regimes(
    X_train, y_train, validation=(X_valid, y_valid), calibration=(X_cal, y_cal),
)
print(model.selection["ordered_members"])
independent = model.predict(X_test)
stream = model.filter()
dist = stream.predict_then_observe(X_test, y_test)
print(np.sqrt(np.mean((dist.mean - y_test) ** 2)), stream.weights)
```

`model.predict` は行を独立に扱う。`predict_then_observe` は各行の予測後にその行の正解を受け取る。別の系列では `model.filter()` を作り直す。ラベルが届かない間は `stream.predict_distribution(X)` で状態を進めずに予測できる。自己回帰の複数ステップ先の分散には将来の雑音の累積を含めていない。

`ordered_count` は初期の重みが最大の方式の回帰式の数。`ordered_members` は選ばれた全方式と初期重み、`stream.weights` は同じ順の次回予測用の重み。保存形式はv2になり、v1も読み込める。**フィルターの保存ファイルには直近の入力と観測した正解が含まれる場合がある。** 元データと同様に扱う。

## 新しい68分割の結果

[前回](regime-growth.ja.md)までの147分割は開発に使った。追加の68分割の結果を見る前に、実装、比較対象の結果、採点方法を `47b28816` で固定した。合成は11条件を各5乱数。実測は北京のPM10が4地点、夜間の圧力変化が電流の有無別に各3か月、オフィスの湿度変化が3期間。アーカイブや生成法に以前の実験と共通する部分があり、完全に独立した外部検証ではない。

各条件のテスト行をまとめてRMSEを計算し、新版と対照の比を条件ごとに等重みで平均した。表はその比から1を引いた変化率で、負が改善。勝敗は分割単位で、差が絶対値で1e−9以下なら同点。入力だけの予測も、各行の予測後にだけ正解を使う逐次予測も、学習済みの同じモデルで採点した。

| 比較先 | 入力のみ | 逐次 | 逐次の勝・分・敗 | 実測のみの逐次 |
|---|---:|---:|---:|---:|
| 加法型 `fit_experts` | −2.88% | −28.23% | 64・0・4 | −12.83% |
| 初代C++ EM | −4.23% | −29.42% | 66・0・2 | −15.30% |
| 2状態版 `fit_regimes` | −3.32% | −19.27% | 60・3・5 | −11.94% |
| 前回の可変状態版 | −0.45% | **−6.45%** | **40・12・16** | **−1.63%** |
| 共通の回帰と直前の残差補正 | — | −27.55% | 65・0・3 | −11.59% |

- 加法型と初代はここではテスト中に正解を受け取らない。2状態版と前回版は新版と同じタイミングで正解を使う。計算量は方式ごとに異なる。初代は `3cba944c` からビルドしたパッケージでも[全68分割](../../bench_results/regime_guard/original.csv)を実行し、学習回数とRMSEが一致した。
- 実測の逐次予測は前回版に9勝4敗。条件平均でPM10は2.55%、電流なしの夜間圧力は0.31%、電流ありは0.41%、湿度は3.27%改善した。時期や対象が重複するので信頼区間は付けていない。入力のみでの実測は0.76%改善の8勝5敗。全68分割の入力のみでは前回版に31勝14分23敗、過去4方式の最良に25勝12分31敗。
- 合成11条件の逐次予測は前回版に対して8.20%改善した。乱数番号を条件間で対応させた5,000回の復元抽出で、RMSE比の中央95%は0.913〜0.922。**新しい自己回帰2条件だけでは43.31%改善、これらを除く実測と合成の13条件では0.78%改善**。入力で傾きが切り替わる3状態の例では0.079%悪化した。
- 予測分布も平均負対数予測密度（NLL）が低いほど良い。前回版との逐次の差は15条件平均で−0.473、実測で−1.171。一方で夜間の圧力は電流なしで+0.115、ありで+0.060。入力のみの合成11条件も+0.032と悪化した。[条件ごとの比較と区間](../../bench_results/regime_guard/comparisons.csv)

### どの更新が効いたか

同じ学習過程から候補を外して選び直すか、選択後の重みを固定して再度予測した。各行の数値は対照に対する通常の逐次予測のRMSE変化率。複数の操作の効果が重なるので足し合わせられない。

| 対照 | 15条件 | 実測4条件 | 状態別の自己回帰2条件 |
|---|---:|---:|---:|
| 状態別の自己回帰EM候補だけを除く | −5.95% | −0.82% | −42.99% |
| 分裂で得た複数状態の候補を除く | −15.71% | −1.37% | −55.00% |
| 方式間の重みだけを固定する | −0.49% | −1.67% | 0.00% |

従来の2状態版と共通の自己回帰は分裂を止めても残る。重みを固定した対照でも各方式の中の状態確率は更新する。自己回帰2条件では10系列すべてで `arx_markov` だけが選ばれ、方式間の切り替えは起きなかった。実測では13分割すべてで複数の方式が残り、7分割で `arx_markov` が含まれた。

### 最後の分裂後に、初期担当から動いたか

以下は採点後の診断。自己回帰の10系列で、実際に採用した最後の分裂直後の担当確率を取り出した。この時点から1回だけ重み付き回帰と分散・遷移推定を行う場合と、同じ行でEMを繰り返す場合を比較した。テスト時はどちらも逐次的に状態確率を更新する。

| 学習方法 | テスト2万行のRMSE | NLL |
|---|---:|---:|
| 提案時の担当で1回だけ推定 | 1.4314 | 1.0746 |
| 担当も反復更新 | 1.3923 | 0.9704 |
| さらに較正前半を加えて再推定 | 1.3892 | 0.9685 |

訓練中の担当確率の重なりを最大にするよう列を対応付けると、最有力の担当は3.04%の行で変わり、確率の全変動距離は平均0.0405だった。反復更新で10系列すべてのRMSEが下がり、全行で2.74%改善。これより前の分裂と構造選択には両方ともEMを使っている。この実験で分かるのは最後の分裂後の効果まで。[反復前後の記録](../../bench_results/regime_guard/refinement.csv)

### 本当に異なる関数を復元したか

3状態と4状態で各5系列とも状態数は正解。学習した傾きの順で真の状態に対応付けると、計35個の専門家で、入力の傾き、自己回帰係数、雑音の標準偏差の平均絶対誤差はそれぞれ0.0125、0.0093、0.0081。予測時点で最大確率の状態は94.37%の行で合っていた。

| 図の4状態 | 真の傾き → 推定値 | 真の自己回帰係数 → 推定値 | 真の標準偏差 → 推定値 |
|---|---:|---:|---:|
| 1 | −4 → −3.987 | −0.65 → −0.647 | 0.30 → 0.293 |
| 2 | −1.3 → −1.295 | 0.80 → 0.799 | 0.50 → 0.508 |
| 3 | 1.3 → 1.305 | −0.30 → −0.283 | 0.70 → 0.706 |
| 4 | 4 → 4.018 | 0.50 → 0.498 | 0.90 → 0.897 |

比較用に、**真の回帰式、雑音、遷移確率を知っていても、現在の状態は観測できない**フィルターを実装した。テスト冒頭は一様な状態確率と直前の応答0で始め、以降は届いた正解だけで更新した。生成過程はテスト前から続くので、これは厳密な下限ではない。全行のRMSEは推定したモデルで1.3892、真の係数で1.3878。切り替わった748行だけではそれぞれ5.700と5.693、残る行は0.862と0.861だった。切り替えの事前予告がない設定では、正しい係数でも切り替え直後の誤差が大きい。

[推定係数](../../bench_results/regime_guard/coefficients.csv) · [真の係数との比較](../../bench_results/regime_guard/reference.csv) · [図の状態確率](../../bench_results/regime_guard/trace.csv) · [検証コード](../../examples/audit_guarded_regimes.py)

### 前回版にも直前の入力と正解を渡すとどうなるか

この比較は事後に追加した。新しい68分割で、4つの旧方式にすべて $x_t, x_{t-1}, y_{t-1}$ を明示的な入力列として与えて再学習した。各データ区間の先頭と中断後は前回入力に現在の入力、前回応答に訓練応答の平均を使う。新版は最初に採点した値のまま。どの方式にも当該行や将来の正解は渡さない。

| 過去の情報を列に追加した比較先 | 新版の逐次RMSE変化率 | 実測4条件 | 自己回帰2条件 | 68分割の勝敗 |
|---|---:|---:|---:|---:|
| 加法型 | −19.95% | −4.15% | −49.87% | 64勝4敗 |
| 初代C++ EM | −24.94% | −10.20% | −51.58% | 66勝2敗 |
| 2状態版 | −15.85% | −7.06% | −32.31% | 63勝5敗 |
| 前回の可変状態版 | **−1.97%** | **−5.45%** | **−0.42%** | **53勝15敗** |

4方式の最良を上回ったのは15条件中14条件、分割単位では50勝18敗。`two` で2状態版と前回版に0.036%負けた。この対照は元の入力で学習した旧方式を選び直せないので、先の比較と併せて読む必要がある。

**自己回帰2条件での43.31%改善の大半は、適切な過去の情報を利用できたことによる。** 前回版もその列を手で追加すれば状態別の係数を学べる。新版では入力を加工する手間がなく、不要なら過去の観測を使わない方式も同時に選べる。この比較だけで新しいEMの更新式が43%優れているとは言えない。

[比較コード](../../examples/benchmark_lagged_inputs.py) · [各分割](../../bench_results/regime_guard/lagged.csv) · [条件別結果](../../bench_results/regime_guard/lagged_summary.csv)

## 開発に使った過去の結果を再検証

[前回の147分割](../../bench_results/regime_growth/plan.ja.md)は同じ条件で再実行した。テスト期間の一部で開発中に比較を行っているため、追加の68分割とは別集計にした。以下はRMSEの変化率。

| 対象 | 対加法型 | 対初代EM | 対2状態版 | 対前回版 | 対分裂無効 |
|---|---:|---:|---:|---:|---:|
| 全13条件・逐次 | −23.55% | −25.52% | −14.12% | −4.10% | −9.66% |
| 全13条件・入力のみ | −2.60% | −4.80% | −2.88% | −2.21% | −1.42% |
| 実測4条件・逐次 | −16.07% | −19.32% | −15.47% | −12.50% | −2.22% |
| 実測4条件・入力のみ | −1.87% | −5.55% | −2.27% | −6.30% | **+1.04%** |

実測の逐次予測は2状態版に57勝、前回版に55勝2敗。過去4方式すべてを同時に上回ったのは54分割。入力のみの実測では依然として分裂を止めた方がよかった。

さらに以前の[2状態の合成144分割](../../bench_results/regime_guard/replay.csv)も再生した。9条件平均で逐次RMSEは加法型より22.81%、初代より24.05%、2状態版より0.42%、前回版より0.16%下がった。前回版に64勝61分19敗。入力のみは前回版に対して0.20%改善。比較には[2状態版との集計](../../bench_results/regime_guard/replay_summary.csv)と[前回の分割別結果](../../bench_results/regime_growth/replay.csv)を使用した。両者で加法型のRMSEは全分割一致した。

## 何がまだ弱いか

[予測時の重みと各方式単独の誤差](../../bench_results/regime_guard/cases.csv)を、分割ごとに学習からやり直して確認した。以下の個別事例は結果を見て選んだ。単独で最良の方式は、運用時に事前に分かるものではない。

- **電流を含む圧力予測**（開発用 `metro_current/1`）。前回版のRMSE 0.02461が0.01288に低下。重みを固定すると0.01500。ランダム化した木の重みが初期52.8%から予測時平均89.4%に増えた。この分割では木だけの0.01270がさらに良い。
- **電流がない同時期の圧力予測**（開発用 `metro/1`）。前回版0.01809に対し、重み固定で0.01928、更新ありで0.02187と20.87%悪化した。状態別の自己回帰は単独で0.02570。そこに平均36.8%、最大98.3%の重みが乗った。その候補を除くと0.01824。短い期間で効く方式に重みを寄せると、大きな誤差を出す局面がある。
- **夜間の圧力予測**（追加 `night_pressure/2`）。逐次予測の前回比で追加68分割の最大の負け。前回0.02976、重み固定0.03095、更新後0.03033で1.91%悪化。2状態版と加法型の残差補正が残り、2状態版単独に届かなかった。入力のみの最大悪化は `PM10/0` の1.76%。
- **CO₂変化の予測**（開発用 `office/0`）。木が1方式だけ残り、平均予測標準偏差4.93に対しRMSEは46.58、最大絶対誤差は652.94。90%予測区間に正解が入ったのは63.4%で、NLLは14.30から47.16に悪化。開発用の実測4条件全体でも逐次のNLLは前回より2.689高く、点予測と予測区間で評価が分かれる。特に急変時の区間の信頼性には課題がある。

## 再現

Python 3.14.7、macOS arm64、リポジトリ直下で実行。実測の取得元は[データの説明](../../bench_results/switching_scale/plan.ja.md)に記載。公開済みの分割別スコアから集計と図を再生成するだけなら、次の手順で元の観測データをダウンロードせずに確認できる。

```bash
git submodule update --init --recursive
python -m pip install ./python-package pandas matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
report=$(mktemp -d)
cp bench_results/regime_guard/*.csv "$report/"
python examples/benchmark_guarded_regimes.py "$report" --report-only
python examples/benchmark_lagged_inputs.py "$report" --report-only
python examples/replay_growth_regimes.py "$report" --report-only
python examples/plot_guarded_regimes.py "$report"
```

再学習は次の手順。較正とテストの境界で状態を初期化し、センサー系列は連続区間の先頭で追加の初期化を行う。訓練時の区間の連結については[評価計画](../../bench_results/regime_guard/plan.ja.md)を参照。前回版のパッケージ部分は `8d1ab656` と `35f72407` で同一。

```bash
out=$(mktemp -d)
PYTHONPATH=examples python - <<'PY'
from benchmark_growth_regimes import SOURCES, archive, source
archive("beijing", download=True, sources=SOURCES).close()
for name in ("sw-791.zip", "sw-357.zip"):
    source(name, download=True)
PY
git clone --local --no-hardlinks . "$out/old"
git -C "$out/old" checkout --detach 35f72407
git -C "$out/old" submodule update --init --recursive
python -m pip install --target "$out/previous" --no-deps "$out/old/python-package"
PYTHONPATH="$out/previous" python examples/benchmark_guarded_regimes.py "$out" --baseline
python examples/benchmark_guarded_regimes.py "$out" --suite fresh
python examples/benchmark_guarded_regimes.py "$out" --suite dev
python examples/benchmark_guarded_regimes.py "$out" --report-only
PYTHONPATH="$out/previous" python examples/benchmark_lagged_inputs.py "$out"
python examples/audit_guarded_regimes.py "$out"
python examples/audit_guarded_regimes.py "$out" --failures
python examples/plot_guarded_regimes.py "$out"
python examples/replay_growth_regimes.py "$out"
```

初代のパッケージだけで追加68分割の数値を照合するには、同じ入力と分割を一時ファイルに書き出して渡す。

```bash
python examples/audit_guarded_regimes.py "$out" --export "$out/arrays"
git clone --local --no-hardlinks . "$out/native"
git -C "$out/native" checkout --detach 3cba944c
git -C "$out/native" submodule update --init --recursive
python -m pip install --target "$out/base" --no-deps "$out/native/python-package"
PYTHONPATH="$out/base" python examples/audit_growth_regimes.py "$out" --original "$out/arrays"
```
