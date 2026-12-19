<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

[English](README.md) · **日本語**  |  [4方式の比較](#4方式の比較) · [クイックスタート](#クイックスタート) · [評価の再現](#評価の再現) · [設定とAPI](docs/moe/parameters.md)

**LightGBM-MoE は、状態によって入力と出力の関係が変わる回帰問題のための [LightGBM](https://github.com/microsoft/LightGBM) 拡張です。** 複数の回帰モデル（専門家）を学習し、各モデルの予測を混ぜる比率を入力ごとに変える仕組みを Mixture of Experts（MoE）と呼びます。専門家も、比率を決めるゲートも、C++ で実装した勾配ブースティング木です。

試す目安は、**予測時の入力に、今の状態を見分ける手掛かりがあるかどうか**です。合成実験では、正解も切替時刻もそのままで手掛かりだけを隠すと、最も誤差が小さい方式が MoE からマルコフ切替回帰に変わりました。

手元のデータで専門家を2つ使う例です。`weights` の各行には、その予測で各専門家に与えた重みが入ります。[クイックスタート](#クイックスタート)にはインストール手順と合成データで動く例があります。

```python
import lightgbm_moe as lgb

params = {"boosting": "mixture", "objective": "regression", "mixture_num_experts": 2}
model = lgb.train(params, lgb.Dataset(X_train, label=y_train))
pred = model.predict(X_test)
weights = model.predict_regime_proba(X_test)  # (n_samples, 2)
```

**初期分割で見逃した領域を、学習途中で発見できるか。** 実験用の [`fit_adaptive`](docs/moe/rediscovery.ja.md) は通常木16本、専門家0人から始めます。更新ごとに残差を調べ、確認用データで効果が残れば専門家を採用します。[既存MoEの初期化の検証](docs/moe/em-audit.ja.md)と、初回のゲートを固定した対照との比較、実測での失敗例をまとめました。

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

### どんなときに試すか

- **入力から状態が分かる場合**　合成実験では説明変数の傾きが +3 と −3 の間で反転します。境界が入力から分かると、MoE は2本平均より RMSE が42.7%低くなりました。これは既定の初期化が探す構造に合う条件です。
- **状態が隠れて長く続く場合**　境界の手掛かりを独立な系列に差し替えると、過去の予測誤差から状態を更新するマルコフ切替回帰が最良でした。実質GNPでも同方式が最小ですが、評価は60四半期、切替は8回で差は不確かです。
- **状態そのものを知りたい場合**　オフィスのCO₂変化では MoE が最良でも、ゲートと在室記録の一致度はバランス精度で50.0%でした。専門家の番号は学習ごとに変わります。意味付けには独立した記録での検証が必要です。

**一般の回帰では単体から始めてください。** 別の[公開データ6件](docs/moe/benchmark-results.ja.md)では、単体比で ±1% 以内を同等とすると MoE は1勝・2同等・3敗で、RMSE の変化率の中央値は +1.35% でした。[6件の比較図](bench_results/regression_v4/comparison.svg)

<details>
<summary>4方式の学習条件と評価の詳細</summary>

- **マルコフ切替回帰**は2状態のガウス線形回帰です。遷移後の確率で予測し、実測値が得られてから状態確率を更新します。傾き・分散の共有と正則化を変えた8候補です。
- **LightGBM** はこのフォークの通常の GBDT です。**2本平均**は、異なるシードで毎回80%の行を抽出して学習した2モデルの予測を等しく混ぜます。
- **LightGBM-MoE** は専門家2つと入力依存のゲートを使います。木の3方式はそれぞれ8設定と6段階の葉数上限を比べました。予算はゲートを含む合計で最大4,096葉です。方式ごとに計算時間は異なります。

[事前の評価計画とデータ出典](docs/moe/switching-protocol.ja.md) · [切替直後の4方式比較と制約](docs/moe/switching-results.ja.md) · [集計CSV](bench_results/switching_v1/summary.csv) · [分割別CSV](bench_results/switching_v1/folds.csv)

</details>

## クイックスタート

Python 3.10 以降、Linux（x86_64、aarch64）または macOS（Intel、Apple Silicon）向けです。ソースビルドには CMake 3.28 以降と C++17 対応コンパイラを使います。macOS では `brew install libomp` で OpenMP を用意してください。

この README を含む版のリポジトリ直下で実行します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

開発用にはリポジトリ直下で `python -m pip install -e ./python-package` を使えます。MoE は単一出力の回帰に対応しています。分類とカスタム目的関数には未対応で、葉の定期的な再推定は実験機能です。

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

## 評価の再現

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
