<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

[English](README.md) · **日本語**　[使い方](#クイックスタート) · [単体LightGBMとの比較](#単体lightgbmとの比較) · [回帰API](docs/moe/residual.md) · [移行](docs/moe/migration.md)

**LightGBM-MoE は、同じ入力でも状況によって答えが変わるデータのための回帰ライブラリです。** 例えば、圧縮機の運転状態によって圧力の変化を説明する式や、予測誤差の大きさが変わる場合に使えます。

**[このプロジェクトで実現したいこと](docs/moe/principles.ja.md)** は、一つのLightGBMから始め、学習中に異なる構造を発見し、それぞれに合う平均と分散を持つ専門家を育てることです。次の正解を見る前に担当を予測し、運用中も専門家を再利用・追加・交代できるようにします。

`fit_moe` は共有モデルから始め、別の回帰や分散を持つ専門家を増やすか、検証データで判断します。専門家の数や初期の割り当ては指定せずに使えます。単一の回帰が残ることもあります。

**どんなときに効いたか。** 公開データで、直前の正解を次の予測に使える4課題では、調整済みの単体LightGBMより3課題でRMSEが小さく、課題ごとのRMSE比の幾何平均は0.896倍でした。表形式15課題では1.002倍とほぼ互角でした。

## クイックスタート

Python 3.10 以降、Linux（x86_64、aarch64）または macOS（Intel、Apple Silicon）向けです。ソースビルドには CMake 3.28 以降と C++17 対応コンパイラを使います。macOS では `brew install libomp` で OpenMP を用意してください。

この README を含む版のリポジトリ直下で実行します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

入力は有限な数値の行列、目的変数は1次元です。訓練・検証・較正にはそれぞれ別の行を用意します。3つとも学習に使うので、評価用の行は別に取っておきます。

ここでは傾きの符号とノイズの大きさが途中で何度も変わるデータを作ります。モデルに状態 `state` は渡しません。

```python
import lightgbm_moe as lgb
import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(5000, 4))
state = np.cumsum(rng.random(len(X)) < 0.04) % 2
noise = rng.normal(size=len(X)) * np.where(state, 0.3, 1.1)
y = np.where(state, 3.0, -3.0) * X[:, 1] + X[:, 2] + noise

model = lgb.fit_moe(
    X[:3000], y[:3000],
    validation=(X[3000:3500], y[3000:3500]),
    calibration=(X[3500:4000], y[3500:4000]),
)
pred = model.predict(X[4000:])
print(np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

`predict` は各行を独立に予測します。区間も必要なら `model.predict_distribution(X)` で予測分布を取得できます。

## 正解が順に届く場合

同じ学習済みモデルから、系列ごとに `filter()` を作ります。`predict_then_observe` は各行を予測してから、その行の正解を次の予測に反映します。

```python
stream = model.filter()
dist = stream.predict_then_observe(X[4000:], y[4000:])
low, high = dist.interval(0.90)
print(np.sqrt(np.mean((dist.mean - y[4000:]) ** 2)))
```

この例でのRMSEは独立予測で約3.05、逐次予測で約1.54です。状態がしばらく続くため、直前までの正解が次の傾きを推定する手掛かりになります。正解が遅れて届く場合は `stream.predict_distribution(X)` で先に予測し、正解が揃った行から順に `stream.observe(X, y)` で更新します。

## 単体LightGBMとの比較

公式の `lightgbm==4.6.0` で、葉数など8構成と最大1,000本の木を試し、較正データで選んだ単体モデルを全学習行で再学習しました。両者のデータ分割は共通です。逐次予測ではLightGBMも過去の正解と直前の入力を使えるようにしました。

| 評価条件 | 分割数 | MoEの勝・敗（課題単位） | RMSE比 | MAE比 |
| --- | ---: | ---: | ---: | ---: |
| 公開データ・グループ分割 | 75 | 8・7 | 1.002 | 1.022 |
| 公開データ・時間順分割、モデル固定 | 11 | 1・2 | 1.007 | 1.006 |
| 公開データ・1ステップ予測 | 12 | 3・1 | **0.896** | **0.800** |
| 合成データ・独立予測 | 130 | 10・3 | 0.971 | 0.973 |
| 合成データ・1ステップ予測（上段の一部） | 40 | 4・0 | 0.666 | 0.597 |

比率は課題ごとに全テスト行から求めた誤差を「MoE ÷ 単体LightGBM」として、課題間で幾何平均した値です。1未満ならMoEの誤差が小さいことを示します。勝敗はRMSEで判定しました。合成の逐次予測40分割は独立予測と同じ行を使い、全体は228分割です。

- 1ステップ予測では圧縮機の圧力変化でRMSEが19.4%、室内CO₂の変化で16.6%下がりました。鉄鋼工場の電力使用量では0.05%上がりました。
- 表形式では船舶の推進系の劣化推定で63.8%下がった一方、ヨットの抵抗予測では4.39倍になりました。小規模データでは専門家の探索を省く場合があります。
- 計算時間は揃えていません。公開データの1ステップ予測12分割で、学習時間の中央値はMoEが10.1秒、調整を含む単体LightGBMが3.2秒でした。

<details>
<summary>公開データ22課題の全分割を見る（青緑はMoE、橙は単体LightGBMが優位）</summary>

![公開データ98分割のRMSE変化率。右端は課題ごとにテスト行をまとめた値](bench_results/single_lgbm/accuracy.png)

</details>

[標準設定・定期再学習との比較と限界](docs/moe/single-lightgbm.ja.md) · [分割別の結果](bench_results/single_lgbm/folds.csv) · [再現手順](examples/README.md)

## 1人の専門家から育てる実験版

[`lightgbm_moe.growing.fit`](docs/moe/growing.ja.md) は、単一のLightGBMから始め、各専門家に木を1本ずつ追加するたびに担当確率を更新します。専門家ごとに別の平均と入力依存の分散を学べます。運用中は既知の担当を再利用し、新しい規則が現れたら専門家を追加・交代できます。上の成績は既定の `fit_moe` のものです。成長型の結果は[担当の推移と比較実験](docs/moe/growing.ja.md#検証結果)にまとめました。

成長型v6では、直前の実測値を含む系列から、入力への反応が変わる状態や、同じ水準に留まった長さから次の切り替えを予測できる状態を探します。系列の予測には `model.filter().predict_then_observe(X, y)` を使います。

[実測10区間と合成70系列の比較](bench_results/predictive_em/README.ja.md)では、v5.1に対してモーター電流のRMSEが9.0%下がり、家庭電力は同点でした。継続時間を入力に加えた単一LightGBMには電流で負けました。合成データでは38勝32分。[初期担当を崩す実験](bench_results/predictive_em/em.ja.md)では最初の回帰での担当更新が特に効きました。

[以前の実測9課題と別期間の追試](bench_results/mean_specialization/README.ja.md)では、v5.1は追試4課題のRMSEで変化量を学習した単一LightGBMに3勝1敗でした。

## 詳しく知る

- [学習・保存・再開](docs/moe/residual.md) · [旧APIからの移行](docs/moe/migration.md) · [旧加法型・初代EMとの比較](docs/moe/regime-opening.ja.md)
- [C++版 `boosting="mixture"`](docs/moe/native.ja.md) · [パラメータ](docs/moe/parameters.md) · [EMの仕組み](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md)

## ライセンス

[MIT](LICENSE) · [Microsoft LightGBM](https://github.com/microsoft/LightGBM) をベースにしています。
