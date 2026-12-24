<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

[English](README.md) · **日本語**  |  [クイックスタート](#クイックスタート) · [最新の検証](docs/moe/regime-opening.ja.md) · [回帰API](docs/moe/residual.md) · [従来の4方式比較](#4方式の比較)

**LightGBM-MoE は、共有の木だけでは予測しにくい領域を見つけ、そこで専門家による補正を加える回帰ライブラリです。** `fit_experts` に訓練・検証・確認用のデータを渡すと、専門家の人数、探索の深さ、担当の切り替え方、共有の木との混合比を自動で決めます。学習時に指定するハイパーパラメータはありません。

専門家の担当領域は重なってもかまいません。共有部分に各専門家の補正を足して予測します。補正が役立たなければ専門家は0人のままです。

状態によって回帰関数や誤差の分散が変わるときは、同じ引数で [`fit_adaptive_regimes`](#状態数が分からない場合) を使えます。専門家の人数もデータから決めます。

## クイックスタート

Python 3.10 以降、Linux（x86_64、aarch64）または macOS（Intel、Apple Silicon）向けです。ソースビルドには CMake 3.28 以降と C++17 対応コンパイラを使います。macOS では `brew install libomp` で OpenMP を用意してください。

この README を含む版のリポジトリ直下で実行します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

開発用にはリポジトリ直下で `python -m pip install -e ./python-package` を使えます。

入力の組み合わせで傾きが反転する例です。学習、専門家の追加判断、確認、最終テストの順にデータを分けます。追加判断用と確認用の行は混合比の決定や混合後の補正の学習にも使います。最終評価用の行は別に確保してください。

```python
import numpy as np
import lightgbm_moe as lgb

rng = np.random.default_rng(42)
X = rng.normal(size=(5000, 4))
slope = np.where(X[:, 0] > 0.5 * X[:, 3], 3.0, -3.0)
y = slope * X[:, 1] + X[:, 2] + rng.normal(scale=0.5, size=len(X))

model = lgb.fit_experts(
    X[:3000], y[:3000],
    validation=(X[3000:3500], y[3000:3500]),
    calibration=(X[3500:4000], y[3500:4000]),
)
test = X[4000:]
pred = model.predict(test)
parts = model.contributions(test)
np.testing.assert_allclose(parts.sum(axis=1), pred)
print(model.selection)
print([step["action"] for step in model.evolution])
print("RMSE", np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

`model.evolution` で混合後の操作と停止理由、`model.history` で各専門家の採否、`model.gate_weights(test)` で行ごとの担当の重みを確認できます。重みの合計が1になる制約はありません。`parts` の先頭列が共有部分で、続く列が各専門家の寄与です。`model.predict(test, calibrated=False)` で学習した係数を保ったまま担当の重みの調整を外せます。

対象は有限な数値行列と重みなし単一出力の回帰です。[検証結果と制約](docs/moe/joint-routing.ja.md) · [初回ゲート固定との比較](docs/moe/rediscovery.ja.md) · [保存と移行](docs/moe/residual.md)

## どこで専門家を追加するか

1. **専門家0人で共有のLightGBMを育てます。** 木の予測誤差から、ある入力を境に別の入力の傾きが変わる場所を探します。傾きを1つずつ追加し、重複する境界をまとめます。
2. 見つけた担当を固定し、元の目的変数から局所効果の大きさを推定し直します。その寄与を引いた残りを使って、共有の木も学習し直します。
3. 斜めの境界や複雑な条件を拾える従来の回帰も試します。こちらは木との混合後に専門家の追加、再推定、交代、削除を繰り返します。
4. 木から専門家を発見でき、検証用と確認用の両方で誤差が下がったときだけ、木から始めたモデルを採用します。選択理由は `model.selection` で確認できます。採用したモデルを土台にします。
5. 残った誤差に非線形の専門家を1人試します。検証用と確認用で別々に補正を学び、互いのデータでも改善すれば採用します。行ごとに同じ向きなら絶対値の小さい補正を使い、向きが違えば何も足しません。採否は `model.selection.get("agreement")` で確認できます。採用したモデルの読込にはv3対応版が必要です。

`model.history` に経路の比較は `lookahead`、境界の幅の推定は `boundary_noise`、混合後に追加した線形の専門家は `residual_fit` として残ります。いずれも診断用の記録です。開発中の旧版から更新する場合、学習呼び出しから `local`、`lookahead`、`boundary_noise` を外してください。保存済みのモデルはそのまま読み込めます。

新しい実測108分割で、最後の補正によってテストRMSEが10分割で下がり、94分割で同点、4分割で上がりました。北京のPM2.5推定は同じ観測所で学習した場合に1.29%、別の観測所で学習した場合に0.52%改善しました。製鉄所の電力予測は同点でした。**最大の悪化は17.72%**。確認後に誤差の傾向が反転すると補正が逆効果になります。

[非線形の補正と失敗例](docs/moe/agreement.ja.md) · [条件別の結果](bench_results/agreement/summary.csv) · [前回の共有木からの探索](docs/moe/tree-first.ja.md)

## 状態数が分からない場合

`model = lgb.fit_adaptive_regimes(X, y, validation=(Xv, yv), calibration=(Xc, yc))` は1人の専門家から始め、残差に残る規則性を手がかりに分裂・統合・削除を試します。EMで各行の担当確率と、専門家ごとの回帰式・誤差分散を交互に更新します。時系列なら直前の観測値の効き方も状態ごとに学べます。

入力だけなら `model.predict(X_test)` を使います。次の行の予測までに正解が届くなら、`stream = model.filter()` で系列を開始し、`stream.predict_then_observe(X_test, y_test)` で各行を予測してから正解を反映します。複数の方式が残ると、過去の誤差に応じて重みが変わります。採用した方式は `model.selection["ordered_members"]`、次の予測の重みは `stream.weights` で確認できます。

系列の最初の予測には、どの係数を共有し、どの係数を状態ごとに推定するかを自動で選ぶ回帰も試します。平均を共有して分散だけを変えることもできます。変化が続いたり新しい専門家が加わったりすると、次の行から並行して学習していたフィルターに引き継ぎます。

運用中も最短192件の正解から、最大4つの局所補正と、独自の平均や分散を持つ状態を最大3つ追加できます。平均には線形回帰と独立したLightGBMを試します。**3枠が埋まった後も、状態の再学習・分裂・統合・交代ができます。** 追加の設定はありません。

現在の状態と事後確率は `stream.states`、採用した変更の累計は `stream.state_updates` で確認できます。局所補正とその累計は `stream.experts` と `stream.discoveries` で確認できます。**フィルターの保存ファイルには直近最大191行の入力と正解が含まれます。** 観測履歴を含めずに共有するには `model.save_model(path)` を使います。

実装を固定した後の比較で、専門家を追加できる加法型に対し、RMSEは合成96分割で91勝5敗、同じ圧縮機の実測12期間で10勝2敗でした。直前の版と比べると全行のRMSEは合成で0.067%、実測で0.281%下がりました。弱い効果が重なる合成条件では悪化し、実測でも前版を上回ったのは12期間中5期間です。

[系列の最初の予測と検証](docs/moe/regime-opening.ja.md) · [3枠が埋まった後の学習と検証](docs/moe/regime-revision.ja.md) · [木を持つ状態の発見と検証](docs/moe/nonlinear-states.ja.md) · [新しい状態を学ぶ仕組みと限界](docs/moe/state-birth.ja.md) · [運用後に新しい関係を発見できるか](docs/moe/online-regimes.ja.md) · [旧加法型との比較](docs/moe/without-em.ja.md) · [初代EMとの比較](docs/moe/native-challenge.ja.md) · [学習と保存のAPI](docs/moe/residual.md#growing-the-number-of-regressions)

## 2状態の回帰を試す場合

同じ入力でも、ある時期は値が滑らかに変わり、別の時期は段差が生じる場合に `regimes = lgb.fit_regimes(X, y, validation=(Xv, yv), calibration=(Xc, yc))` を使えます。各状態が独自の回帰関数と誤差分散を持ち、学習中に担当を更新します。別々の回帰を使う効果が確認できなければ平均を共有します。

`regimes.predict_distribution(X_test)` で各専門家の予測と状態確率を取得できます。時系列では `regimes.filter()` で過去の正解を反映します。真の状態を入力から読めず、正弦波と段差が切り替わる合成試験で、直前までの正解を使ったRMSEは共通平均に比べて43.54%下がりました。切替直後には前の状態を引きずり、かえって誤差が大きくなりました。[使い方・2本の関数を復元した図・実測の限界](docs/moe/regimes.ja.md)

## 予測の幅が変わる場合

平均の学習・検証・確認に使っていない正解付きの行を `sw = model.fit_switching(X_scale, y_scale)` に渡すと、平均予測を保ったまま、誤差のばらつきが異なる状態を学習します。分散を一定にするか、2状態に分けるかは自動で選びます。`sw.predict_distribution(X_test).interval(0.90)` で各行の90%予測区間が得られます。時系列では `sw.filter()` で過去の正解から状態確率を更新できます。

平均が100で標準偏差だけが1と50に変わる合成試験で、90%区間に正解が入る割合は、分散一定での100%と75.52%から、90.31%と89.76%になりました。学習時を超える急変では区間が狭すぎることがあります。[使い方と検証結果](docs/moe/switching-scale.ja.md)

## 正解が後から届く場合

`stream = model.monitor()` で、効かなくなった専門家の補正を自動で弱め、再び効けば戻せます。`stream.predict(X)` で予測し、正解が届いた行だけを `stream.observe(X, y)` に一度ずつ渡します。通常の `model.predict` は変わりません。

直前の正解を使えるとき、6つの効果のうち1つが途中で消える合成試験で、固定モデルよりRMSEが39.58%下がりました。変化のない条件では0.11%悪化しました。北京の実測では直近の平均誤差を足す方が有効な場合もあり、正解の遅れで結果が変わります。[使い方・復帰の推移と遅延別の結果](docs/moe/monitor.ja.md)

**学習後に初めて現れた構造を見つける**場合は `stream = model.adaptive_stream()` を使います。同じ `predict` と `observe` の呼び出しで、後から届く正解でも改善した専門家を最大4人追加できます。更新状態と保存ファイルには最大383行の特徴量・残差・適用した補正が入ります。

直前までの正解を使えるとき、傾きと非線形の段差が順に現れる合成試験で、既存の専門家の調整だけの場合よりRMSEが47.67%下がりました。北京の実測3項目では平均誤差を足す方法の方が強い結果でした。[新しい専門家の発見と限界](docs/moe/adaptive-stream.ja.md)

<details>
<summary>過去の実験で確認したこと</summary>

共有木からの探索を導入した段階では、局所効果を6つ埋め込んだ合成60系列のすべてで、[1係数ずつ探索する版](docs/moe/sparse.ja.md)よりテストRMSEが下がりました。20系列ずつ合算すると、強い効果で41.13%、弱い効果と段差で14.56%、まれな効果で38.70%の改善です。実測86分割ではすべて従来の経路を選び、精度は変わりませんでした。全266分割の学習CPU時間は合計20%増えました。

[共有木からの探索と制約](docs/moe/tree-first.ja.md) · [条件別の結果](bench_results/tree_first/summary.csv) · [専門家が引き受けた局所効果](bench_results/tree_first/signal.png)

[境界の幅の検証](docs/moe/boundary-noise.ja.md)では、切り替え入力に標準偏差の2%の誤差を加えた合成50系列でテストRMSEが10.58%改善しました。[混合後に経路を選び直す方式](docs/moe/blend-selection.ja.md)と併用すると他の条件で大きな悪化が再現したため、従来の回帰では成長中に最初の経路を決めます。

[前回の761分割での比較](docs/moe/continuation.ja.md)では、2段目で決める方式に比べ、逆方向の補正が重なる合成データのテストRMSEが1.75%改善しました。実測5条件は変わらず、合計学習CPU時間は7.3%増えました。

前回の[2段目で経路を決める方式](docs/moe/lookahead.ja.md)は一人ずつ選ぶ方式に比べ、合成データで二つの効果が同じ強さならテストRMSEが22.4%、逆方向なら20.2%改善しました。切り替え変数に相関がある条件は1.17%悪化し、実測5条件はすべて±1%以内でした。563分割の学習CPU時間は合計26.1%増えました。

先読みを導入する前の[専門家の効果と発見順の調査](docs/moe/expert-value.ja.md)では、共有の木と全体回帰を残し、専門家の探索だけを止めた場合と比較しました。同じCPU時間の上限で50条件中28条件はテストRMSEが1%超改善し、19条件は±1%以内、3条件は1%超悪化しました。改善のうち16条件は合成です。新しい圧縮機の2条件では両方とも悪化しました。最初に選んだ専門家によっては、後から有用な組み合わせを見逃します。

強弱2つの効果が重なる新しい合成データ40系列で、初回の候補が見逃した弱い領域を、残差の再探索で40系列すべて拾えました。初回候補を固定して全係数を学び直す場合と比べ、テストRMSEは2.003から0.747に下がりました。

![初回候補の固定と再探索を同じ40系列で比較した結果](bench_results/refinement/gates.png)

[適用量の調整を導入する前の21条件](docs/moe/refinement.ja.md)では、前回版に比べてRMSEが1%超改善したのは12条件で、残り9条件は±1%以内でした。改善の多くは合成データで、追加した外部データと圧縮機の5条件では暖房負荷だけが1%超改善しました。従来MoEと調整済み単体LightGBMにはそれぞれ20勝1敗で、不動産価格で負けました。[比較表](bench_results/refinement/summary.csv) · [前回の検証](docs/moe/replacement.ja.md)

</details>

## 従来のMoEを使う場合

平均の異なる専門家の状態確率の推定や既存のモデルファイルには、引き続きC++の `boosting="mixture"` を使えます。以下の圧縮機の例と4方式の比較はこの従来方式の結果です。[既存MoEの初期化の検証](docs/moe/em-audit.ja.md)

<details>
<summary>従来のMoEを学習し、状態確率を確認する</summary>

次の例は、入力の組み合わせで傾きが反転するデータを生成します。学習・早期終了・評価の行を分け、**各行で専門家の予測をゲートの重みで足し合わせると、最終予測になる**ことを確認します。

```python
import numpy as np
import lightgbm_moe as lgb

rng = np.random.default_rng(42)
X = rng.normal(size=(5000, 4))
slope = np.where(X[:, 0] > 0.5 * X[:, 3], 3.0, -3.0)
y = slope * X[:, 1] + X[:, 2] + rng.normal(scale=0.5, size=len(X))

train = lgb.Dataset(X[:3000], label=y[:3000])
valid = lgb.Dataset(X[3000:4000], label=y[3000:4000], reference=train)
model = lgb.train(
    {
        "boosting": "mixture",
        "mixture_num_experts": 2,
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
    },
    train,
    num_boost_round=300,
    valid_sets=[valid],
    callbacks=[lgb.early_stopping(30, verbose=False)],
)

test = X[4000:]
pred = model.predict(test)
weights = model.predict_regime_proba(test)  # (1000, 2)
experts = model.predict_expert_pred(test)   # (1000, 2)
np.testing.assert_allclose(pred, (weights * experts).sum(axis=1), atol=1e-8)
print("RMSE", np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

`model.predict_regime(test)` で最も重みの大きい専門家の番号を取得できます。担当件数を均等にする制約はありません。実データでは、同じ専門家を固定比率で混ぜた場合も [`diagnose_moe`](docs/moe/advanced-collapse.md) で比較できます。

### 自分のデータでの選び方

1. 時系列では最後の期間を評価用に確保します。それ以前の期間で [`select_num_experts`](docs/moe/migration.md#python) を使い、単体と専門家2〜4個を共通の葉数上限で比較します。予測期間に応じて `gap` を指定し、選ばれた `params` と `best_iteration` で再学習します。
2. まず `mixture_num_experts=2`、`mixture_init="auto"` で試します。検証結果を見てゲートの葉数と損失を調整します。[全12設定と既定値](docs/moe/parameters.md) · [初期化の検証](docs/moe/initialization.ja.md) · [ゲートの検証](docs/moe/predictive-routing.ja.md)
3. 状態が続くなら、過去の観測を特徴量に加えてみてください。`predict_markov` は `mixture_smoothing_lambda` を正にすると隣り合う2行のゲート重みを混ぜます。比較表のマルコフ切替回帰のような実測後の更新は行いません。

</details>

## 圧縮機の負荷が変わる瞬間

鉄道車両の空気圧縮機で、次の9〜10秒間の圧力変化を予測します。[MetroPT-3](docs/moe/switching-protocol.ja.md) の評価期間では、圧力は無負荷時に平均 **0.020 bar 低下**し、負荷時に平均 **0.115 bar 上昇**しました。負荷を記録した弁の信号は評価専用です。

![圧力と電流を入力した6月最初の負荷サイクル。上段は圧力変化の実測と予測、下段は負荷側の専門家の重み。](bench_results/switching_v1/routing.png)

図は6月の評価期間で最初に記録された負荷サイクルです。圧力履歴とモーター電流を入力に使いました。緑の帯が実際の負荷区間です。負荷側の専門家の重みは開始時の49%から次の観測で92%に上がり、負荷が切れた直後も73%残りました。[同じ区間で4方式の予測を見比べる](bench_results/switching_v1/cycle.png)

## 4方式の比較

全方式に同じ特徴量を与え、過去の2区間で設定を選んで再学習し、その先の期間で1ステップ先を予測しました。状態ラベルは学習にも設定選びにも使っていません。表は全テスト行をまとめた **RMSE** で、太字は各行の最小値です。異なる単位の行は平均しません。

| 予測対象 | マルコフ切替回帰 | LightGBM | 2本平均 | LightGBM-MoE |
|---|---:|---:|---:|---:|
| 圧縮機・圧力履歴（bar） | 0.03796 | 0.03435 | 0.03363 | **0.03275** |
| 同じ圧力履歴＋電流 | 0.03608 | 0.03470 | 0.03314 | **0.03312** |
| オフィスのCO₂変化（ppm） | 40.36 | 40.88 | 39.65 | **36.58** |
| 米国の実質GNP成長率 | **1.140** | 1.156 | 1.158 | 1.161 |
| 合成・手掛かりあり | 1.487 | 1.394 | 1.346 | **0.772** |
| 合成・手掛かりを隠す | **1.486** | 2.251 | 2.296 | 2.311 |
| 合成・切替なし | **0.496** | 0.522 | 0.520 | 0.527 |

![MoEのRMSE変化率。圧力履歴では3方式すべてを下回り、合成データで状態の手掛かりを隠すとマルコフ切替回帰を55.51%上回る。](bench_results/switching_v1/comparison.png)

図の点は `100 × (MoE の RMSE ÷ 比較相手の RMSE − 1)` です。**左ほど MoE が有利**で、横線は同じ観測を対にして2,000回再抽出した中央95%の範囲です。青灰色はゼロをまたぎます。実測は連続区間、合成はシード単位で再抽出し、再学習のばらつきは含みません。上下で横軸の目盛りが異なります。

### 全体の誤差と切替直後の誤差

圧力履歴だけで、MoE の RMSE は単体より **4.64%**、2本平均より **2.62%** 低くなりました。ただし、負荷が変わった最初の観測から次の値を予測する場合は、2本平均が最良でした。切替を事前に当てる評価ではありません。

| 負荷が切り替わった146行 | マルコフ切替回帰 | LightGBM | 2本平均 | LightGBM-MoE |
|---|---:|---:|---:|---:|
| 圧力履歴（bar） | 0.09962 | 0.07330 | **0.07163** | 0.07322 |
| 同じ圧力履歴＋電流 | 0.08366 | 0.05346 | 0.05281 | **0.05190** |

電流を加えると MoE の切替直後の RMSE は **29.1%低下**しました。一方、全8,970行では少し悪化し、電流を使う2本平均との差も −0.06%（−0.79%〜+0.81%）でした。切替直後の予測ミスによる損失が大きい用途では、この区間の誤差を分けて確認してください。

### 従来のMoEをどんなときに試すか

- **入力から状態が分かる場合**　合成実験では説明変数の傾きが +3 と −3 の間で反転します。境界が入力から分かると、MoE は2本平均より RMSE が42.7%低くなりました。これは既定の初期化が探す構造に合う条件です。
- **状態が隠れて長く続く場合**　境界の手掛かりを独立な系列に差し替えると、過去の予測誤差から状態を更新するマルコフ切替回帰が最良でした。実質GNPでも同方式が最小ですが、評価は60四半期、切替は8回で差は不確かです。
- **状態そのものを知りたい場合**　オフィスのCO₂変化では MoE が最良でも、ゲートと在室記録の一致度はバランス精度で50.0%でした。専門家の番号は学習ごとに変わります。意味付けには独立した記録での検証が必要です。

以前の[公開データ6件の比較](docs/moe/benchmark-results.ja.md)では、単体比で ±1% 以内を同等とすると従来の MoE は1勝・2同等・3敗で、RMSE の変化率の中央値は +1.35% でした。[6件の比較図](bench_results/regression_v4/comparison.svg)

<details>
<summary>4方式の学習条件と評価の詳細</summary>

- **マルコフ切替回帰**は2状態のガウス線形回帰です。遷移後の確率で予測し、実測値が得られてから状態確率を更新します。傾き・分散の共有と正則化を変えた8候補です。
- **LightGBM** はこのフォークの通常の GBDT です。**2本平均**は、異なるシードで毎回80%の行を抽出して学習した2モデルの予測を等しく混ぜます。
- **LightGBM-MoE** は専門家2つと入力依存のゲートを使います。木の3方式はそれぞれ8設定と6段階の葉数上限を比べました。予算はゲートを含む合計で最大4,096葉です。方式ごとに計算時間は異なります。

[事前の評価計画とデータ出典](docs/moe/switching-protocol.ja.md) · [切替直後の4方式比較と制約](docs/moe/switching-results.ja.md) · [集計CSV](bench_results/switching_v1/summary.csv) · [分割別CSV](bench_results/switching_v1/folds.csv)

</details>

## 評価の再現

数値回帰の比較は[系列の最初の予測](bench_results/regime_opening/plan.ja.md#再現手順)、[状態の再学習と入れ替え](bench_results/regime_revision/plan.ja.md#再現手順)、[木を持つ状態の追加](bench_results/nonlinear_states/plan.ja.md#再現手順)、[配備後の状態追加](bench_results/state_birth/plan.ja.md#再現手順)、[配備後の専門家の追加と統合](bench_results/online_revision/plan.ja.md#再現)、[初代EMとの比較](docs/moe/native-challenge.ja.md#再現)、[状態別の自己回帰](docs/moe/regime-guard.ja.md#再現)、[専門家の分裂・統合](docs/moe/regime-growth.ja.md#再現)、[状態別回帰](docs/moe/regimes.ja.md#再現)、[分散の切り替え](docs/moe/switching-scale.ja.md#再現)、[学習後の発見](docs/moe/adaptive-stream.ja.md#再現)、[正解到着後の調整](docs/moe/monitor.ja.md#再現)、[非線形の補正](docs/moe/agreement.ja.md#再現)、[共有木からの探索](docs/moe/tree-first.ja.md#再現)、[弱い傾きの探索](docs/moe/sparse.ja.md#再現)、[反復学習](docs/moe/evolution.ja.md#再現)、[自動選択](docs/moe/automatic.ja.md#再現)、[測定誤差と境界の幅](docs/moe/boundary-noise.ja.md#比較条件と再現)、[混合後の選択](docs/moe/blend-selection.ja.md#比較条件と再現)、[経路を残す条件](docs/moe/continuation.ja.md#比較条件と再現)、[2段目までの先読み](docs/moe/lookahead.ja.md#再現)、[専門家の効果と発見順](docs/moe/expert-value.ja.md#再現)と[境界の再探索](docs/moe/joint-routing.ja.md#再現)の手順で再現できます。以下は従来の4方式比較です。

この版のリポジトリ直下で実行します。`--download` で公開データを取得し、後続のコマンドで `switching-output/` に CSV と3枚の図を生成します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package pandas numba matplotlib
python examples/benchmark_switching.py --download
python examples/benchmark_switching.py --jobs 4
python examples/plot_switching.py switching-output
```

合成実験だけなら、データ取得を省いて `python examples/benchmark_switching.py --tasks visible latent constant --jobs 3` で実行できます。

<details>
<summary>一般回帰6件の再現と旧版の評価</summary>

```bash
python -m pip install xlrd==2.0.2 openpyxl==3.1.5
python examples/benchmark.py --download
python examples/benchmark.py --jobs 4
```

[評価計画](docs/moe/benchmark-protocol.ja.md) · [集計CSV](bench_results/regression_v4/raw/summary.csv) · [v0.7](bench_results/v0_7_acceptance_FINAL.md) · [v0.8](bench_results/v0_8_acceptance_FINAL.md) · [500試行の探索](bench_results/v0_8_search_FINAL.md) · [分割の再構築](docs/v0.8/partition_regrow_design.md)

</details>

## ドキュメント

- **設定と移行**　[パラメータと予測API](docs/moe/parameters.md) · [Optuna](docs/moe/optuna-recipes.md) · [移行ガイド](docs/moe/migration.md)
- **仕組みと診断**　[アーキテクチャとEM](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md) · [量子化](docs/moe/int8-compat.md)
- **設計の検証**　[旧24設定の見直し](docs/moe/design-review.ja.md) · [葉数予算と時系列評価](docs/moe/release-review.ja.md)

## ライセンス

[MIT](LICENSE) · [Microsoft LightGBM](https://github.com/microsoft/LightGBM) をベースにしています。
