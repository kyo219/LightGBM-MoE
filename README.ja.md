<img src="docs/logo.png" width=300 />

LightGBM-MoE
============

**LightGBM の Regime-Switching / Mixture-of-Experts 拡張。**

[English](README.md) | [日本語](README.ja.md)

---

## 概要

LightGBM-MoE は [Microsoft LightGBM](https://github.com/microsoft/LightGBM) に、複数の回帰モデルを入力ごとに重み付けする仕組みを C++ で追加したフォークです。例えば設備の運転条件が変わると、同じセンサー値の変化が出力に与える影響も変わる場合に使えます。

**まず単体の LightGBM で基準を作ってください。** [公開データ6件の比較](#評価と制約)では、MoE が単体より良かったのは2件です。予測時に使える情報から関係の切り替わりが分かる場合に、次の候補として試してください。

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

## 評価と制約

**主評価では単体が4件、MoE が2件で低い RMSE を記録しました。** ガスタービンの NOx 推定と翼型騒音での改善はどちらも約1%で、再標本化した差の範囲はゼロを含みます。電力需要とコンクリート強度では単体が明確に優位でした。

| UCI データと評価対象 | 単体 | 2本平均 | MoE（K=2） | 単体比 |
|---|---:|---:|---:|---:|
| 自転車貸出数・24時間先 | 87.18 | 88.35 | 87.48 | +0.34% |
| 電力需要・1時間先 | 1,121.16 | 1,086.94 | 1,198.14 | +6.87% |
| ガスタービン・後年のNOx推定 | 9.991 | 9.964 | **9.884** | −1.06% |
| コンクリート強度・未知の配合 | 5.448 | 5.729 | 6.097 | +11.93% |
| 翼型騒音・未知の風洞条件 | 2.454 | 2.484 | **2.429** | −1.02% |
| 発電所・全負荷運転時の出力 | 3.180 | 3.300 | 3.320 | +4.41% |

数値は各課題の外側評価をまとめた RMSE で、低いほど良好です。負の単体比は改善を表します。時系列は過去で調整して後の期間で評価し、反復測定は同じ条件を同じ組にまとめました。各方式8設定、6段階の葉数上限で検証し、最大4,096葉にゲートも含めています。計算時間は異なります。

ゲートは6件すべてで、同じ専門家を学習時の平均比率で混ぜるより誤差を減らしました。単体比の中央値は **2.38%悪化** です。合成対照では、入力から傾きの反転が分かる課題で35.28%改善し、切り替わりが観測できない課題では0.50%悪化しました。合成結果は実測6件の集計から外しています。

![入力ごとに重みを変える効果と単体との差](bench_results/regression_v2/comparison.svg)

専門家は回帰の目的関数が決める初期値から学習を始めます。二乗誤差なら学習ラベルの重み付き平均です。発電所の512葉で MoE の RMSE は16.69から4.18に下がりました。単体は3.82です。以前のゼロ開始は `boost_from_average=False` で再現できます。[反復回数別の比較](docs/moe/benchmark-results.ja.md#反復回数と葉数を分けて比較する)も参照してください。

[測定前に固定した計画](docs/moe/benchmark-protocol.ja.md) ・ [全結果と制約](docs/moe/benchmark-results.ja.md) ・ [集計CSV](bench_results/regression_v2/raw/summary.csv)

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
