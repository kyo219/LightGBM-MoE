# 配備後の専門家追加を調べる評価計画

学習中から見えていた状態の切り替わりへの強さを保ちつつ、配備後に初めて現れる回帰関係を学べるかを調べる。主要指標は、同じモデルで配備後の専門家追加を有効にしたときの逐次予測のRMSE比。変化のない対照での悪化と、変化後に旧オンライン加法型に及ばない条件も報告する。

## 比較する方法

- `frozen` は追加機能導入前の `fit_adaptive_regimes` の逐次予測。既存の状態確率、自己回帰や方式間の重みの更新は続ける。配備後に専門家の構成は変えない。
- `online` は同じ学習済みモデルを新版で読み込み、配備後に専門家も探索する。条件別に設定は変えない。
- `fixed` と `adaptive_stream` は旧加法型の入力のみの予測と、専門家を追加・交代・削除する逐次予測。新しい合成試験では、旧加法型の学習と逐次補正の処理が `f41c93d7` と同じ、専門家追加導入前の状態切替版パッケージで計算する。

テストの連続区間ごとに新しいフィルターを用意する。逐次予測は各行の予測後、次の予測前に正解を渡す。変化の時点や真の状態は伝えない。複数条件で学習済みモデルを共有するときは入力とテスト前の応答の一致を確認し、テスト開始時に毎回フィルターを初期化する。

## 開発用の641分割

[前回の比較](../../docs/moe/without-em.ja.md)の3試験を別々に再評価し、それぞれ合成と実測を分けて集計する。以前の追加試験 `fresh` も今回は開発用に数える。

| 試験 | 分割 | 内容 |
|---|---:|---|
| `fresh` | 66 | 切り替えの合成40、北京と圧力の実測26 |
| `replay` | 359 | 過去の切り替えの合成と実測 |
| `drift` | 216 | 配備後の変化と対照の合成180、北京の実測36 |

各分割で訓練、検証、較正、テストの行数と、行番号・入力・応答・区間境界のSHA-256を[前回の記録](../without_em/)に照合する。導入前のRMSEを全件、負対数予測密度と90%区間の被覆率を保存値のある425分割で照合する。

## 実装を固定してから評価する合成100分割

[評価コード](../../examples/benchmark_online_regimes.py)と学習器を固定した後、乱数79000〜79004で各5分割を採点する。結果に応じた学習器の再調整はしない。以下の3群を別々にも集計する。既存の生成法を含み、同じ乱数でデータの一部を共有するため、100件は独立な標本ではない。

| 群 | 条件 | 訓練・検証・較正・テストの行数 |
|---|---|---|
| 切り替え40分割 | `visible`、`hidden`、`equal`、`hidden_slopes3`、`hidden_slopes4`、`visible_curves4`、`hidden_arx3`、`hidden_arx4` | 4,000・1,000・2,000・2,000 |
| 配備後の変化と対照45分割 | `slope`、`rare`、`steps`、`both`、`flip`、`pulse`、`stable`、`offset`、`noise` | 3,200・1,000・1,000・4,800 |
| 隠れ状態と配備後の変化を組み合わせた15分割 | `mixed_stable`、`mixed_slope`、`mixed_ramp` | 4,000・1,000・2,000・5,000 |

最後の3条件では7列の入力を独立な標準正規分布から生成する。初期状態は3状態から等確率で選び、その後は毎行0.033の確率で他の2状態の一方に等確率で遷移する。列とテスト行は0始まり。応答は状態ごとに異なる傾き（−2.5、0.5、2.5）を列1に掛け、列2と標準偏差0.55の正規雑音を加える。

- `mixed_stable` はそのまま継続する。
- `mixed_slope` はテスト行913から、列5が−0.45未満の領域だけ、列4の−3倍を応答に加える。
- `mixed_ramp` は同じ効果の倍率をテスト行913から1,913まで0から1に線形に増やし、その後1に保ち、行3,317から−1に反転する。

## 集計

特に[前回の比較](../../docs/moe/without-em.ja.md)で旧オンライン加法型に全敗した5条件 `slope`、`rare`、`steps`、`both`、`flip` は、開発100分割と実装固定後の25分割を `new_relations` としてそれぞれ集計する。切り替えの開発425分割では、[初代EMとその時差入力付きの記録](../native_challenge/original.csv)もデータの照合後に比較する。

条件内の全テスト行をまとめてRMSEを計算し、比較先に対する比を条件間で等重みで平均する。1未満なら改善。分割単位の勝敗はRMSEの絶対差が1e−9以下なら同点とし、比が最大の分割も示す。単位の違う条件をまとめた絶対RMSEは出さない。

確率予測では平均負対数予測密度と、左右に5%ずつ残した名目90%区間の被覆率を、条件内で行数により加重してから条件間で等重みで平均する。差は新版から導入前を引く。専門家を採用した回数は各区間終了時の `stream.discoveries` を合計し、1回以上採用した分割数も示す。採用回数と精度への寄与は別々に評価する。

## 再現手順

Python 3.14で新版とpandasをインストールし、[実測データの準備](../../docs/moe/native-challenge.ja.md#再現)を済ませる。リポジトリ直下で以下を実行する。作業用ディレクトリには学習済みモデルとテスト行を保存する。pickleを使うため、自分で作成した信頼できるキャッシュのみを読み込む。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
git clone --local --no-hardlinks . "$out/old"
git -C "$out/old" checkout --detach 2a572c2b
git -C "$out/old" submodule update --init --recursive
python -m pip install --no-deps --target "$out/before" "$out/old/python-package"
PYTHONPATH="$out/before" python examples/benchmark_online_regimes.py "$out/cache" --prepare --suite all
python examples/benchmark_online_regimes.py "$out/cache" --score "$out/results" --suite all
python examples/benchmark_online_regimes.py --report "$out/results" --suite all
```

`--suite` を省くと開発用の3試験だけを実行する。追加の合成試験のみを実行するときは `--suite holdout` を使う。
