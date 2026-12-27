<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

[English](README.md) · **日本語**　[設計思想](docs/moe/principles.ja.md) · [クイックスタート](#クイックスタート) · [単体LightGBMとの比較](#単体lightgbmとの比較)

**一つのLightGBMから始めて、異なる回帰が必要な状態を見つけ、状態ごとの専門家を育てます。** たとえば圧縮機では、起動中と安定運転中で、圧力の変化に対する電流の反応も、予測誤差の大きさも変わります。運転状態のラベルがなくても、次の電流を観測する前に、どの専門家にどれだけ任せるかを予測します。

このREADMEでは開発中の成長型MoE **v6**（`lightgbm_moe.growing.fit`）を紹介します。既定の [`fit_moe`](docs/moe/residual.md) も引き続き使えます。

![左は学習した2人の回帰曲線。右はテスト先頭120行で、背景が真の状態、青緑の線が観測前に青緑の専門家へ割り当てた確率](docs/moe/growing-quickstart.png)

[下のサンプル](#クイックスタート)で学習した結果です。左の2人は同じ入力に対して逆向きに反応し、誤差の標準偏差も異なります。右の背景はモデルに教えていない真の状態です。40行目付近で状態が変わると、正解を観測した後に青緑の専門家の担当確率が下がります。[作図コード](examples/plot_growing_quickstart.py)

## どう学習するか

1. **一人で説明しきれない構造を探す。** 全体で学習したLightGBMの残差から、平均、入力に対する傾き、ばらつきの違いを探します。
2. **担当と予測を交互に学び直す。** 専門家に分かれて木を育てるときは、各人に最大1本ずつ追加するたびに、どの行を誰が担当するかを確率で推定し直します。次の木はその確率を重みとして学びます。このEMに似た反復で初期の割り当てを修正できます。
3. **必要な違いだけを残す。** 専門家はそれぞれ独自の平均と入力に応じた分散を持てます。分散だけが違えば平均を共有でき、一人のまま学習を終えることもあります。検証結果に応じて統合・削除も行います。
4. **正解を見る前に担当を予測する。** ゲートが入力と観測済みの履歴から担当確率を求め、各専門家の予測分布を混合します。直前の実測値を入力に含めると、同じ水準が続いた長さから次の切り替えを学べる場合もあります。

学習するのは一つの混合モデルです。専門家の数や初期担当を指定する必要はありません。逐次予測では以前の専門家を再利用し、64行観測するごとに新しい専門家の追加や交代を検討します。現在の上限は5人です。[学習規則と制約](docs/moe/growing.ja.md) · [v6の数式と採用条件](bench_results/predictive_em/method.ja.md)

## クイックスタート

Python 3.10以上、CMake 3.28以上、C++17対応コンパイラを使います。以下の例はPython 3.14で確認しました。macOSでは `brew install libomp` でOpenMPを用意してください。リポジトリのルートで実行します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

入力 `X` は有限な数値の行列、目的変数 `y` は1次元です。以下では傾きとノイズの大きさが途中で何度も変わる系列を作り、現在の信号と直前の実測値の2列を入力します。`state` はデータ生成にだけ使います。訓練・検証・確認の3区間はすべて学習に使うため、最後の1,200行をテスト用に残します。

```python
import numpy as np
from lightgbm_moe import growing

rng = np.random.default_rng(7)
signal = rng.normal(size=6001)
state = np.cumsum(rng.random(len(signal)) < 0.04) % 2
y = np.where(state, 2.5, -2.5) * signal + np.sin(3 * signal)
y += rng.normal(size=len(y)) * np.where(state, 0.4, 1.0)

X = np.column_stack([signal[1:], y[:-1]])
y = y[1:]
model = growing.fit(
    X[:3000],
    y[:3000],
    validation=(X[3000:3800], y[3000:3800]),
    calibration=(X[3800:4800], y[3800:4800]),
)

X_test, y_test = X[4800:], y[4800:]
independent = model.predict(X_test)
stream = model.filter()
forecast = stream.predict_then_observe(X_test, y_test)
print("Experts", model.n_experts)
print("Independent RMSE", np.sqrt(np.mean((independent - y_test) ** 2)))
print("One-step RMSE", np.sqrt(np.mean((forecast.mean - y_test) ** 2)))
```

この例では **専門家が2人** に分かれました。テストRMSEは各行を独立に予測すると **2.60**、1行ずつ予測して正解を受け取ると **1.26** でした。両方に直前値を渡しています。逐次予測では、それまでの担当や観測履歴も利用できます。

### 正解が順に届く場合

| やりたいこと | 呼び出し |
|---|---|
| 独立した行を予測する | `model.predict(X)` |
| 1行ずつ予測してからその行の正解を反映する | `stream.predict_then_observe(X, y)` |
| 先に予測し、正解が届いたら反映する | `stream.predict_distribution(X)` の後に `stream.observe(X, y)` |
| 90%予測区間を得る | `low, high = forecast.interval(0.90)` |

系列ごとに `model.filter()` を作り、同じ正解は一度だけ渡してください。入力に含める過去の値も予測時点で観測済みのものに限ります。`model.responsibilities(X, y)` は未来の正解も使う事後分析用です。[予測・保存・再開](docs/moe/growing.ja.md#予測と観測)

## 単体LightGBMとの比較

未使用の実測10区間で、次の1行を予測してから正解を渡しました。表は課題ごとの全テスト行をまとめたRMSEで、小さいほど良い値です。単体は公式LightGBM 4.6.0の8設定から検証で選んだモデルです。v5.1とv6は運用中の専門家の追加・交代を許しています。

| 課題 | 予測数 | 単体・水準 | 単体・変化量 | 成長型v5.1 | 成長型v6 |
|---|---:|---:|---:|---:|---:|
| 圧縮機のモーター電流 | 5,200 | 0.50713 | 0.48551 | 0.52693 | **0.47944** |
| 家庭電力 | 10,800 | 1.34686 | **1.33849** | 1.34281 | 1.34281 |

- **どこで効いたか。** 電流ではv5.1に対して4区間すべてで改善し、全体のRMSEが9.0%下がりました。家庭電力では6区間とも同点でした。
- **どこで負けたか。** 電流の継続時間などを特徴量に加えた単体は **0.41548** で、全4区間でv6を上回りました。v6の構造を固定した場合は **0.43759** で、運用中の追加・交代が2区間で精度を下げました。[調査中の課題 #66](https://github.com/kyo219/LightGBM-MoE/issues/66)

### 初期担当を直せたか

合成70系列ではv5.1に対して38勝32分でした。別の40系列で初期担当の25%を反転すると、担当固定のRMSEは0.72700、毎ラウンド更新は0.67036でした。最初の回帰で6回だけ更新した場合は0.66797で、この実験では木の追加ごとに更新する上積みを確認できませんでした。

### 順序のない表データ

担当を先に決めてから木を足す新しい学習規則を試しました。未使用の公開データ12課題で、予測分布の精度はv6に11勝1敗、平均の誤差は6勝6敗でした。均質な合成データで専門家を増やしすぎたため、v6の規則を維持しています。[実験の全結果](bench_results/path/README.ja.md)

[実測10区間・合成70系列の全結果](bench_results/predictive_em/README.ja.md) · [初期担当を崩した実験](bench_results/predictive_em/em.ja.md) · [再現手順](bench_results/predictive_em/reproduce.ja.md)

## 既定のAPIと関連資料

<details>
<summary>同じデータで既定の fit_moe を使う</summary>

上の例で作った `X`、`y`、`X_test` を使います。`fit_moe` は成長型とは学習方法が異なり、[単体LightGBMとの従来の比較](docs/moe/single-lightgbm.ja.md)も別の実験です。

```python
from lightgbm_moe import fit_moe

baseline = fit_moe(
    X[:3000],
    y[:3000],
    validation=(X[3000:3800], y[3000:3800]),
    calibration=(X[3800:4800], y[3800:4800]),
)
pred = baseline.predict(X_test)
```

</details>

- [既定の回帰API](docs/moe/residual.md) · [旧APIからの移行](docs/moe/migration.md) · [旧加法型・初代EMとの比較](docs/moe/regime-opening.ja.md)
- [C++版 `boosting="mixture"`](docs/moe/native.ja.md) · [パラメータ](docs/moe/parameters.md) · [EMの仕組み](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md)

## ライセンス

[MIT](LICENSE) · [Microsoft LightGBM](https://github.com/microsoft/LightGBM) をベースにしています。
