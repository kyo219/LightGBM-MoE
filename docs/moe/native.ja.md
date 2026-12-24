# 従来のMoEを使う場合

平均の異なる専門家の状態確率の推定や既存のモデルファイルには、引き続きC++の `boosting="mixture"` を使えます。以下の圧縮機の例と4方式の比較はこの従来方式の結果です。[既存MoEの初期化の検証](em-audit.ja.md)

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

`model.predict_regime(test)` で最も重みの大きい専門家の番号を取得できます。担当件数を均等にする制約はありません。実データでは、同じ専門家を固定比率で混ぜた場合も [`diagnose_moe`](advanced-collapse.md) で比較できます。

### 自分のデータでの選び方

1. 時系列では最後の期間を評価用に確保します。それ以前の期間で [`select_num_experts`](migration.md#python) を使い、単体と専門家2〜4個を共通の葉数上限で比較します。予測期間に応じて `gap` を指定し、選ばれた `params` と `best_iteration` で再学習します。
2. まず `mixture_num_experts=2`、`mixture_init="auto"` で試します。検証結果を見てゲートの葉数と損失を調整します。[全12設定と既定値](parameters.md) · [初期化の検証](initialization.ja.md) · [ゲートの検証](predictive-routing.ja.md)
3. 状態が続くなら、過去の観測を特徴量に加えてみてください。`predict_markov` は `mixture_smoothing_lambda` を正にすると隣り合う2行のゲート重みを混ぜます。比較表のマルコフ切替回帰のような実測後の更新は行いません。

</details>

## 圧縮機の負荷が変わる瞬間

鉄道車両の空気圧縮機で、次の9〜10秒間の圧力変化を予測します。[MetroPT-3](switching-protocol.ja.md) の評価期間では、圧力は無負荷時に平均 **0.020 bar 低下**し、負荷時に平均 **0.115 bar 上昇**しました。負荷を記録した弁の信号は評価専用です。

![圧力と電流を入力した6月最初の負荷サイクル。上段は圧力変化の実測と予測、下段は負荷側の専門家の重み。](../../bench_results/switching_v1/routing.png)

図は6月の評価期間で最初に記録された負荷サイクルです。圧力履歴とモーター電流を入力に使いました。緑の帯が実際の負荷区間です。負荷側の専門家の重みは開始時の49%から次の観測で92%に上がり、負荷が切れた直後も73%残りました。[同じ区間で4方式の予測を見比べる](../../bench_results/switching_v1/cycle.png)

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

![MoEのRMSE変化率。圧力履歴では3方式すべてを下回り、合成データで状態の手掛かりを隠すとマルコフ切替回帰を55.51%上回る。](../../bench_results/switching_v1/comparison.png)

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

以前の[公開データ6件の比較](benchmark-results.ja.md)では、単体比で ±1% 以内を同等とすると従来の MoE は1勝・2同等・3敗で、RMSE の変化率の中央値は +1.35% でした。[6件の比較図](../../bench_results/regression_v4/comparison.svg)

<details>
<summary>4方式の学習条件と評価の詳細</summary>

- **マルコフ切替回帰**は2状態のガウス線形回帰です。遷移後の確率で予測し、実測値が得られてから状態確率を更新します。傾き・分散の共有と正則化を変えた8候補です。
- **LightGBM** はこのフォークの通常の GBDT です。**2本平均**は、異なるシードで毎回80%の行を抽出して学習した2モデルの予測を等しく混ぜます。
- **LightGBM-MoE** は専門家2つと入力依存のゲートを使います。木の3方式はそれぞれ8設定と6段階の葉数上限を比べました。予算はゲートを含む合計で最大4,096葉です。方式ごとに計算時間は異なります。

[事前の評価計画とデータ出典](switching-protocol.ja.md) · [切替直後の4方式比較と制約](switching-results.ja.md) · [集計CSV](../../bench_results/switching_v1/summary.csv) · [分割別CSV](../../bench_results/switching_v1/folds.csv)

</details>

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

[評価計画](benchmark-protocol.ja.md) · [集計CSV](../../bench_results/regression_v4/raw/summary.csv) · [v0.7](../../bench_results/v0_7_acceptance_FINAL.md) · [v0.8](../../bench_results/v0_8_acceptance_FINAL.md) · [500試行の探索](../../bench_results/v0_8_search_FINAL.md) · [分割の再構築](../v0.8/partition_regrow_design.md)

</details>
