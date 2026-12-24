# オンラインで専門家を選び直す処理の再検証

[初回の評価](../../docs/moe/online-regimes.ja.md#初回の検証)で同じ乱数に集中した3敗を調べた。最初に2つの段差を採用しても、後で1本の傾きに統合できるようにした。初回の100分割を含む741分割はここからすべて開発用。初回結果は[そのまま保存](../online_regimes/)し、別の乱数で評価する。

## 評価前に決めた条件

- `replication` は未使用の乱数89100〜89109による合成200分割。[初回の20条件](../online_regimes/plan.ja.md)と同じ生成法で、既存の状態切り替え80分割、配備後の変化と対照90分割、隠れ状態と配備後の変化の組み合わせ30分割。新しいデータ源への汎化は測らない。乱数が同じ系列には共通の行がある。
- 注目するのは配備後の5条件50分割と200分割全体。全条件・全分割を残す。初回発見版 `05678d8b`、発見導入前 `2a572c2b`、旧オンライン加法型と比較する。負けと同点を別に数える。新しい200分割を採点した後の再調整は行わない。
- [初回の集計方法](../online_regimes/plan.ja.md#集計)に従う。同じデータ・モデルで各版の予測をやり直す。初回発見版の列は `first`、改訂版は `online`。各分割を入力・正解・行順・境界のハッシュ、行数、導入前と加法型のRMSEで照合する。専門家の統合は採用数を増やさない。

## 再現

Python 3.14にこの版のパッケージとpandasを入れ、[実測データ](../../docs/moe/native-challenge.ja.md#再現)を用意する。下記をリポジトリ直下で実行する。キャッシュは観測値を含み、pickle形式なので自分で作成したものだけを使う。追加200分割だけを測るには `--suite revision` をすべて `--suite replication` に置き換えると、実測データの準備も省略できる。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
for version in 2a572c2b 05678d8b; do
  git clone --local --no-hardlinks . "$out/src-$version"
  git -C "$out/src-$version" checkout --detach "$version"
  git -C "$out/src-$version" submodule update --init --recursive
  python -m pip install --no-deps --target "$out/$version" "$out/src-$version/python-package"
done
PYTHONPATH="$out/2a572c2b" python examples/benchmark_online_regimes.py "$out/cache" --prepare --suite revision
PYTHONPATH="$out/05678d8b" python examples/benchmark_online_regimes.py "$out/cache" --score "$out/first" --suite revision
python examples/benchmark_online_regimes.py "$out/cache" --score "$out/results" --first "$out/first" --suite revision
python examples/benchmark_online_regimes.py --report "$out/results" --suite revision
```

作図は `python examples/plot_online_revision.py "$out/results"` で行う。初回の図は `PYTHONPATH="$out/05678d8b" python examples/plot_online_regimes.py "$out/first"` の前に、`python examples/benchmark_online_regimes.py --report "$out/first" --suite all` で初回分の集計を作成する。どちらも初回の100分割を含む一式が必要。
