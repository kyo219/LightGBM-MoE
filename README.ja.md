<img src="docs/logo.png" width=300 />

LightGBM-MoE
============

**LightGBM の Regime-Switching / Mixture-of-Experts 拡張。**

[English](README.md) | [日本語](README.ja.md)

---

## 概要

LightGBM-MoE は [Microsoft LightGBM](https://github.com/microsoft/LightGBM) に、複数の回帰モデルを入力ごとに重み付けする仕組みを C++ で追加したフォークです。例えば設備の運転条件が変わると、同じセンサー値の変化が出力に与える影響も変わる場合に使えます。

**まず単体の LightGBM で基準を作ってください。** [公開データ6件の比較](#評価と制約)で、MoE が単体の RMSE を1%超改善したのは翼型騒音の1件です。予測時に使える情報から関係の切り替わりが分かる場合に、次の候補として試してください。

```
ŷ(x) = Σₖ gₖ(x) · fₖ(x)
```

- `fₖ(x)`: Expert k の予測 (K 個の回帰 GBDT)
- `gₖ(x)`: Gate による expert k へのルーティング確率 (softmax)
- `K`: Expert 数 (ハイパーパラメータ)

## 動作環境

- **Python**: 3.10 以降
- **OS**: Linux (x86_64, aarch64), macOS (Intel, Apple Silicon)
- **ビルド**: ソースインストール時に CMake 3.16+ と C++ コンパイラ (GCC, Clang, Apple Clang)

## インストール

```bash
# GitHub から (ソースビルド)
pip install "git+https://github.com/kyo219/LightGBM-MoE.git#subdirectory=python-package"

# 開発用 (editable install)
git clone https://github.com/kyo219/LightGBM-MoE.git
cd LightGBM-MoE/python-package
pip install -e .
```

## クイックスタート

```python
# 学習・モデル選択・最終評価用のデータを先に分けます。
import lightgbm_moe as lgb

params = {
    'boosting': 'mixture',           # MoE モードを有効化
    'mixture_num_experts': 2,        # Expert 数
    'objective': 'regression',
    'metric': 'rmse',
    'verbose': -1,
}

train_data = lgb.Dataset(X_train, label=y_train)
valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)

model = lgb.train(
    params, train_data,
    num_boost_round=500,
    valid_sets=[valid_data],
    callbacks=[lgb.early_stopping(stopping_rounds=50)],
)

# 予測
y_pred = model.predict(X_test)                      # 重み付き混合
regime = model.predict_regime(X_test)               # Regime インデックス (argmax)
regime_proba = model.predict_regime_proba(X_test)   # Gate 確率 (N, K)
expert_preds = model.predict_expert_pred(X_test)    # 各 expert の予測 (N, K)
```

## 使い方の目安

MoE 固有の[12項目](docs/moe/design-review.ja.md)のうち、標準の探索対象は `mixture_num_experts`、`mixture_init`、`mixture_gate_num_leaves`、`mixture_gate_mse_weight` の4つです。初期値は順に 2、`auto`、4、0 です。ゲートは既定で全体の学習率を引き継ぎます。

`auto` は欠損用ビンのない数値特徴量が2列以上なら、回帰の傾きが変わる境界を探します。33列以上では傾きの候補を32列に絞り、境界の候補には全対象列を使います。2列未満では入力の近さで分けます。どの方式も専門家ごとの担当件数を固定しません。[希少な状態での比較](docs/moe/initialization.ja.md)を参照してください。

ゲートの確率は入力から推定した各専門家の重みです。学習時に正解ラベルを使って求める責務とは区別してください。レジーム番号の意味は学習ごとに変わります。

- 時系列は古い順に並べ、最後の期間は最終評価用に残します。`select_num_experts` は単体（K=1）とMoE（K=2〜4）をゲートも含む同じ葉数上限で比較します。`num_boost_round` は単体換算のラウンド数です。[再学習](docs/moe/migration.md#python)には選ばれた `params` を使います。`gap` は予測期間に応じて指定してください。
- 状態が持続する場合は、過去の特徴量を加えたモデルと、`mixture_smoothing_lambda` を正にして `predict_markov` で時系列順に予測するモデルを比較してください。
- ゲートが入力を使い分けているか、`predict_regime_proba` と各専門家の出力を検証データで確認してください。単体の LightGBM と複数シードの平均も同じデータで比較します。

ある特徴量の効き方が別の特徴量の値によって変わる場合は、`mixture_num_experts=2` と `mixture_init="interaction"` を試せます。訓練データで回帰の傾きが変わる境界を探します。探索コストは特徴量数の二乗に比例します。

複数の入力で切り替えが決まる場合は、まず `mixture_init="projected_interaction"` を試し、検証データで `mixture_gate_mse_weight` の 0 と 1 を比較します。1 は担当の学習に混合予測の二乗誤差を加えます。[境界とゲートを分けた比較](docs/moe/predictive-routing.ja.md)では、予測誤差を加えると改善する条件と悪化する条件の両方がありました。

## 状態が切り替わるデータでの比較

鉄道用圧縮機では、負荷がかかると圧力変化の平均が負から正に変わります。運転信号を入力から外し、現在までの観測から次の約10秒の圧力変化を予測しました。表は外側評価のRMSEです。小さいほど良く、単位は課題ごとに異なります。

| 課題 | マルコフ切替回帰 | LightGBM | LightGBM 2本平均 | LightGBM-MoE |
|---|---:|---:|---:|---:|
| 圧縮機・圧力履歴 | 0.03796 | 0.03435 | 0.03363 | **0.03275** |
| 同じ圧縮機・電流も使用 | 0.03608 | 0.03470 | 0.03314 | **0.03312** |
| オフィス・CO₂変化 | 40.36 | 40.88 | 39.65 | **36.58** |
| 実質GNP変化率 | **1.140** | 1.156 | 1.158 | 1.161 |
| 合成・切り替わりの手掛かりあり | 1.487 | 1.394 | 1.346 | **0.772** |
| 合成・同じ切り替わりで手掛かりを隠す | **1.486** | 2.251 | 2.296 | 2.311 |
| 合成・切り替わりなし | **0.496** | 0.522 | 0.520 | 0.527 |

合成データでは同じ状態列・同じ正解でも、切り替わりの手掛かりを隠すと首位が変わりました。圧縮機では電流を加えると切替直後146回の MoE の RMSE が29%低下しましたが、全行では2本平均とほぼ同じです。オフィスのゲートと在室記録の一致度は偶然水準でした。

[測定方法と切替直後の結果](docs/moe/switching-results.ja.md) ・ [圧縮機の予測図](bench_results/switching_v1/cycle.png) ・ [集計CSV](bench_results/switching_v1/summary.csv)

## 評価と制約

**単体比で1件改善、2件同等、3件悪化**でした。±1%を同等としています。翼型騒音の改善は2.48%ですが、再標本化した差の範囲はゼロを含みます。未知の配合のコンクリート強度では7.49%悪化しました。

| UCI データと評価対象 | 単体 | 2本平均 | MoE（K=2） | 単体比 |
|---|---:|---:|---:|---:|
| 自転車貸出数・24時間先 | 87.18 | 88.35 | 87.17 | −0.01% |
| 電力需要・1時間先 | 1,121.16 | 1,086.94 | 1,153.93 | +2.92% |
| ガスタービン・後年のNOx推定 | 9.991 | 9.964 | 9.972 | −0.19% |
| コンクリート強度・未知の配合 | 5.448 | 5.729 | 5.856 | +7.49% |
| 翼型騒音・未知の風洞条件 | 2.454 | 2.484 | **2.393** | −2.48% |
| 発電所・全負荷運転時の出力 | 3.180 | 3.300 | 3.267 | +2.72% |

数値は各課題の外側評価をまとめた RMSE で、低いほど良好です。負の単体比は改善を表します。時系列は過去で調整して後の期間で評価し、反復測定は同じ条件を同じ組にまとめました。各方式8設定、6段階の葉数上限で検証し、最大4,096葉にゲートも含めています。計算時間は異なります。

ゲートは6件すべてで、同じ専門家を学習時の平均比率で混ぜるより誤差を減らしました。単体比の中央値は **1.35%悪化** です。合成対照では、入力から傾きの反転が分かる課題で36.07%改善し、切り替わりが観測できない課題では0.71%悪化しました。合成結果は実測6件の集計から外しています。

![入力ごとに重みを変える効果と単体との差](bench_results/regression_v4/comparison.svg)

K=2 の二乗誤差回帰では、ゲートを初期担当に合わせる間だけ学習率を上げました。旧版に比べて6件中5件で改善しましたが、設計に使わなかった追加3件では旧版比の中央値は0.00%でした。[更新の検証](docs/moe/benchmark-results.ja.md) ・ [旧設定の再現](docs/moe/migration.md#gate-warmup)

[測定前に固定した計画](docs/moe/benchmark-protocol.ja.md) ・ [全結果と制約](docs/moe/benchmark-results.ja.md) ・ [集計CSV](bench_results/regression_v4/raw/summary.csv)

### 再現手順

このリビジョンのリポジトリ直下で実行します。公開データの取得時のみ通信します。

```bash
python -m pip install ./python-package xlrd==2.0.2 openpyxl==3.1.5
python examples/benchmark.py --download
python examples/benchmark.py --jobs 4
```

1件だけなら `--tasks turbine` を追加します。結果は `benchmark-output/raw/` に出力されます。[旧ベンチの実行方法](docs/moe/migration.md#python)も残しています。

### 対応範囲

単一出力の回帰専用です。カスタム目的関数と分類には対応していません。定期的な葉の再推定は実験機能です。旧設定、Auto-K、枝刈り API の変更は[移行ガイド](docs/moe/migration.md)にまとめています。

## ドキュメント

| トピック | ドキュメント |
|---|---|
| 主要パラメータ (MoE core, Gate, Smoothing, Prediction APIs) | [docs/moe/parameters.md](docs/moe/parameters.md) |
| Optuna 探索テンプレート | [docs/moe/optuna-recipes.md](docs/moe/optuna-recipes.md) |
| 葉数上限の影響、7つの設計判断、実データの時系列検証 | [docs/moe/release-review.ja.md](docs/moe/release-review.ja.md) |
| 24項目を目的から見直した結果 | [docs/moe/design-review.ja.md](docs/moe/design-review.ja.md) |
| 固定比率との比較と `diagnose_moe` | [docs/moe/advanced-collapse.md](docs/moe/advanced-collapse.md) |
| MoE コンポーネントの SHAP 分析 | [docs/moe/shap.md](docs/moe/shap.md) |
| `int8` と `use_quantized_grad` 互換性 (8 軸マトリクス) | [docs/moe/int8-compat.md](docs/moe/int8-compat.md) |
| アーキテクチャと EM ループ詳細 | [docs/moe/architecture.md](docs/moe/architecture.md) |

## ライセンス

MIT ライセンス。ベース: [Microsoft LightGBM](https://github.com/microsoft/LightGBM)。
