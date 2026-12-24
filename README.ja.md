<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

[English](README.md) · **日本語**  |  [クイックスタート](#クイックスタート) · [回帰API](docs/moe/residual.md) · [移行ガイド](docs/moe/migration.md)

**LightGBM-MoE は、データの中に異なる回帰関係があるかを調べ、必要に応じて専門家を増やします。** `fit_moe` は共有モデルから始め、状態ごとに平均やノイズの大きさを変えると未知の行を予測しやすくなるかを検証します。専門家の数や初期の割り当てを指定する必要はありません。

## クイックスタート

Python 3.10 以降、Linux（x86_64、aarch64）または macOS（Intel、Apple Silicon）向けです。ソースビルドには CMake 3.28 以降と C++17 対応コンパイラを使います。macOS では `brew install libomp` で OpenMP を用意してください。

この README を含む版のリポジトリ直下で実行します。

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

ここでは、傾きの符号とノイズの大きさが途中で何度も変わるデータを作ります。モデルには正解の状態 `state` を渡しません。検証用と較正用の行も学習に使うので、評価用の末尾1,000行は別に取っておきます。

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
print(pred[:3])
```

`model.predict` は各行を独立に予測します。予測分布は `model.predict_distribution(X)` で取得できます。

## 時系列で正解が順に届く場合

系列ごとに `model.filter()` を作ります。`predict_then_observe` は各行を予測してから、その行の正解を次の予測に反映します。

```python
stream = model.filter()
dist = stream.predict_then_observe(X[4000:], y[4000:])
low, high = dist.interval(0.90)
print(dist.mean[:3], low[:3], high[:3])
```

正解が遅れて届く場合は、`stream.predict_distribution(X)` で先に予測し、正解が揃った行から順に `stream.observe(X, y)` で更新します。[保存・再開と学習の仕組み](docs/moe/residual.md)も参照してください。

## 評価

[事前に評価方法を固定した比較](docs/moe/regime-opening.ja.md)では、旧加法型よりRMSEが小さかったのは合成データで96分割中91分割、実センサーで12期間中10期間でした。[再現手順](examples/README.md)で同じ分割を確認できます。

既存のC++モデルや `boosting="mixture"` の例は[ネイティブ版の使い方と比較](docs/moe/native.ja.md)にまとめています。

## ドキュメント

- **設定と移行**　[パラメータと予測API](docs/moe/parameters.md) · [Optuna](docs/moe/optuna-recipes.md) · [移行ガイド](docs/moe/migration.md)
- **仕組みと診断**　[アーキテクチャとEM](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md) · [量子化](docs/moe/int8-compat.md)
- **設計の検証**　[旧24設定の見直し](docs/moe/design-review.ja.md) · [葉数予算と時系列評価](docs/moe/release-review.ja.md)

## ライセンス

[MIT](LICENSE) · [Microsoft LightGBM](https://github.com/microsoft/LightGBM) をベースにしています。
