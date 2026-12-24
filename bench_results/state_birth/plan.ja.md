# 配備後に新しい平均・分散の状態を学ぶ試験

## 評価前に固定した比較

前版 `ed94ca42` の学習済みモデルを、同じ入力・同じ行順で前版と新版のフィルターに通す。前版も正解ごとに状態確率や方式の重みを更新し、局所的な平均補正を追加・統合できる。新版はその予測に加えて、独自の回帰式と標準偏差を持つ状態や、分散だけを切り替える状態を探索する。どちらも各行を予測した後で正解を受け取る。変化時点と正解の状態は与えない。調整用の公開引数は追加しない。

- 開発用に[前回までの941分割](../online_revision/)と、新しい合成10条件の乱数92100〜92107の80分割を使う。
- 学習器と[評価コード](../../examples/benchmark_state_birth.py)を固定してから乱数96100〜96119で合成200分割を採点する。これ以後は結果を見て学習器を調整しない。条件の生成法は開発用と同じ。乱数が共通の分割は入力や訓練データを共有する。
- 主要指標は変化開始行を含むそれ以降の負対数予測密度とRMSE。検出前の遅れも誤差に含める。変化前を含む全行でも集計する。90%等裾予測区間の被覆率と平均幅を併記する。旧941分割では変化時点を定義せず全テスト行で比較する。
- 各条件の全対象行をまとめて指標を求める。条件をまたぐRMSE変化率は比較先との比を条件間で等重みに平均する。勝敗は各分割で新版の値から前版の値を引き、絶対差1e−9以下を同点、小さい側を勝ちとする。採用数や発見時点は精度と分けて記録する。

## 合成条件

入力8列は独立な標準正規分布。訓練3,200行、検証1,000行、較正1,000行、テスト4,096行。初めは平均が `1.4 x₀ − 0.8 x₁`、標準偏差0.6。テストの変化開始行は0始まりで650〜899から等確率に選ぶ。以下の誤差は正規分布。

| 条件 | 変化開始後 |
|---|---|
| stable | 同じ過程を維持する |
| spikes | 各行で確率0.006で標準偏差12の外れ値を加える |
| wider / quieter | 標準偏差が1.7または0.21になる |
| temporary | 1,400行だけ標準偏差が1.7になる |
| local_noise | 入力5が0.3超の領域だけ標準偏差が1.7になる |
| replacement | 状態Aに移る |
| recurring / fast | 元の状態と状態Aが、毎行0.025または0.22の確率で切り替わる |
| two_new | 状態Aと状態Bが毎行0.025の確率で切り替わる |

状態Aは平均 `1.1 + 2.8 x₂ − 1.7 x₃`、標準偏差1.35。状態Bは平均 `−0.8 − 2.1 x₂ + 1.8 x₄`、標準偏差0.35。切り替えの系列はテスト先頭から生成し、変化開始行以降でだけ使う。

## 再現手順

Python 3.14でこの版、pandasを入れ、リポジトリ直下で実行する。キャッシュには観測値を含むpickleを保存するため、自分が作ったものだけを読み込む。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
git clone --local --no-hardlinks . "$out/old"
git -C "$out/old" checkout --detach ed94ca42
git -C "$out/old" submodule update --init --recursive
python -m pip install --no-deps --target "$out/before" "$out/old/python-package"
for suite in pilot test; do
  PYTHONPATH="$out/before" python examples/benchmark_state_birth.py "$out/cache" --prepare --suite "$suite"
  python examples/benchmark_state_birth.py "$out/cache" --score "$out/results" --suite "$suite"
  python examples/benchmark_state_birth.py --report "$out/results" --suite "$suite"
done
```

`--report` は指定した試験の集計で `comparisons.csv` を上書きする。既存941分割も含めるには[前回の手順](../online_revision/plan.ja.md#再現)で `2a572c2b` のキャッシュを同じ `$out/cache` に用意し、次を実行する。入力・正解・境界などのハッシュ、分割の大きさと前版のスコアも照合する。

```bash
PYTHONPATH="$out/before" python examples/benchmark_state_birth.py "$out/cache" --verify --suite old
python examples/benchmark_state_birth.py "$out/cache" --score "$out/results" --suite old
python examples/benchmark_state_birth.py --report "$out/results" --suite all
```

[図の再現](../../examples/plot_state_birth.py)には開発用の `pilot.csv` を含むディレクトリを指定して `python examples/plot_state_birth.py "$out/results"` を実行する。
