<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

[English](README.md) · **日本語**  |  [クイックスタート](#クイックスタート) · [最新の検証](docs/moe/boundary-noise.ja.md) · [回帰API](docs/moe/residual.md) · [従来の4方式比較](#4方式の比較)

**LightGBM-MoE は、入力によって予測の仕方が変わるデータのための回帰ライブラリです。** 数値の予測には `fit_experts` を使います。全体に共通する関係を学び、残差から局所的に傾きが変わる領域を探します。専門家を追加するたびに、それまでの専門家の係数もまとめて学び直します。

専門家は0人から開始し、最大4人。担当領域は重なってもよく、追加の効果が弱ければ全体の予測に戻せます。各行の予測は、共有部分と各専門家の補正の和です。

## クイックスタート

Python 3.10 以降、Linux（x86_64、aarch64）または macOS（Intel、Apple Silicon）向けです。ソースビルドには CMake 3.28 以降と C++17 対応コンパイラを使います。macOS では `brew install libomp` で OpenMP を用意してください。

この README を含む版のリポジトリ直下で実行します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

開発用にはリポジトリ直下で `python -m pip install -e ./python-package` を使えます。

入力の組み合わせで傾きが反転する例です。学習、専門家の追加判断、確認、最終テストの順にデータを分けます。追加判断と確認の両方でモデルの長さ、混合係数、専門家の適用量を決めるため、最後のテスト行は別に確保します。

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
print("RMSE", np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

`model.history` で採用と取り消し、`model.gate_weights(test)` で行ごとの担当の重みを確認できます。重みの合計が1になる制約はありません。`parts` の先頭列が共有部分で、続く列が各専門家の寄与です。`model.predict(test, calibrated=False)` で同じモデルの適用量を調整する前の予測と比較できます。

対象は有限な数値行列と重みなし単一出力の回帰です。[検証結果と制約](docs/moe/joint-routing.ja.md) · [初回ゲート固定との比較](docs/moe/rediscovery.ja.md) · [保存と移行](docs/moe/residual.md)

## 学習の途中で新しい領域を見つけられるか

既定では、初手の候補が二つあれば、それぞれの残差から二人目を探します。初手で優位だった経路が引き続き明確に勝てば一方に絞り、僅差や逆転なら最大4人まで両方を試します。共有の木との混合は選んだ経路で一度だけ行います。`lookahead="two_step"` なら2段目で経路を決め、`lookahead=False` なら一人ずつ選びます。比較結果は `model.history[0]["lookahead"]` に残ります。

`lookahead="blend"` で、共有の木と混ぜた後の最終予測から経路を選び直せます。[新しい558分割の検証](docs/moe/blend-selection.ja.md)では36条件中6条件でテストRMSEが1%超改善し、1%超悪化した条件はありませんでした。学習CPU時間は10.5%増加。実測で変更があったのは1分割だけで、切り替え境界にノイズがある合成では大きく悪化する例が再現したため、既定は維持しました。

[前回の761分割での比較](docs/moe/continuation.ja.md)では、2段目で決める方式に比べ、逆方向の補正が重なる合成データのテストRMSEが1.75%改善しました。実測5条件は変わらず、合計学習CPU時間は7.3%増えました。

前回の[2段目で経路を決める方式](docs/moe/lookahead.ja.md)は一人ずつ選ぶ方式に比べ、合成データで二つの効果が同じ強さならテストRMSEが22.4%、逆方向なら20.2%改善しました。切り替え変数に相関がある条件は1.17%悪化し、実測5条件はすべて±1%以内でした。563分割の学習CPU時間は合計26.1%増えました。

先読みを導入する前の[専門家の効果と発見順の調査](docs/moe/expert-value.ja.md)では、共有の木と全体回帰を残し、専門家の探索だけを止めた場合と比較しました。同じCPU時間の上限で50条件中28条件はテストRMSEが1%超改善し、19条件は±1%以内、3条件は1%超悪化しました。改善のうち16条件は合成です。新しい圧縮機の2条件では両方とも悪化しました。最初に選んだ専門家によっては、後から有用な組み合わせを見逃します。

強弱2つの効果が重なる新しい合成データ40系列で、初回の候補が見逃した弱い領域を、残差の再探索で40系列すべて拾えました。初回候補を固定して全係数を学び直す場合と比べ、テストRMSEは2.003から0.747に下がりました。

![初回候補の固定と再探索を同じ40系列で比較した結果](bench_results/refinement/gates.png)

[適用量の調整を導入する前の21条件](docs/moe/refinement.ja.md)では、前回版に比べてRMSEが1%超改善したのは12条件で、残り9条件は±1%以内でした。改善の多くは合成データで、追加した外部データと圧縮機の5条件では暖房負荷だけが1%超改善しました。従来MoEと調整済み単体LightGBMにはそれぞれ20勝1敗で、不動産価格で負けました。[比較表](bench_results/refinement/summary.csv) · [前回の検証](docs/moe/replacement.ja.md)

## 境界付近でどこまで補正を使うか

入力に測定誤差があるときは、`fit_experts(..., boundary_noise=True)` で担当を切り替える位置と幅を学習できます。[新しい16条件262分割の検証](docs/moe/boundary-noise.ja.md)では、既定の探索と組み合わせると、切り替え入力に標準偏差の2%の雑音を加えた合成50系列でテストRMSEが10.58%改善しました。実測の圧縮機では変化がなく、`lookahead="blend"` との併用で悪化が再現する別の合成例もあり、既定はオフです。

条件を追加すると、最初の境界を決めた行を別の条件だけで拾えることがあります。選んだ専門家の組み合わせを使って古い境界を見直し、変更のたびに係数を解き直します。適用量を決めるときも、別の専門家を止めるだけで同じ誤差を解消できる場合は、その補正を評価しません。

[前回版との追試](docs/moe/joint-routing.ja.md)では合成22条件と圧縮機2条件のうち6条件でRMSEが1%を超えて改善し、残り18条件は±1%以内でした。改善の大部分は境界の見直しによるものです。個別の系列では測定雑音を加えた場合に最大31.09%悪化しました。[条件別の結果](bench_results/joint_routing/summary.csv) · [前回の従来MoEとの比較](docs/moe/trust.ja.md)

## 状態確率が必要な場合

状態確率の推定や既存のモデルファイルには、引き続きC++の `boosting="mixture"` を使えます。以下の圧縮機の例と4方式の比較はこの従来方式の結果です。[既存MoEの初期化の検証](docs/moe/em-audit.ja.md)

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

数値回帰の比較は[測定誤差と境界の幅](docs/moe/boundary-noise.ja.md#比較条件と再現)、[混合後の選択](docs/moe/blend-selection.ja.md#比較条件と再現)、[経路を残す条件](docs/moe/continuation.ja.md#比較条件と再現)、[2段目までの先読み](docs/moe/lookahead.ja.md#再現)、[専門家の効果と発見順](docs/moe/expert-value.ja.md#再現)と[境界の再探索](docs/moe/joint-routing.ja.md#再現)の手順で再現できます。以下は従来の4方式比較です。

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
