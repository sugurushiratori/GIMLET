# Miyabi-G での本番検証

**手順どおりに進めるなら [RUNBOOK.md](RUNBOOK.md) を見てください。**
こちらは各ファイルの役割と設定の詳細をまとめたリファレンスです。

| ファイル | 役割 |
|---|---|
| `RUNBOOK.md` | 手順書（最初から最後まで） |
| `00_check.pbs` | 健全性チェックと速度測定（debug-mig, 30 分）。最初に流す |
| `91_mig.pbs` | 本番 1 ケース分。時間切れなら自分を投げ直す |
| `submit_mig.sh` | 9 ケースをまとめて投入 |
| `90_all_in_one.pbs` | フル GH200 が取れるとき用（4 ケース同居） |
| `common.sh` | 各ジョブが読む共通設定 |
| `setup_env.sh` | 足りないパッケージだけ自分の領域に足す |

論文の4ケース（Burgers / KS / NS キャビティ→円柱 / 非ニュートン）を、公開版のコードで
流し直して論文の図表と突き合わせるためのジョブ一式。

## 0. 先に直すところ

**どのディレクトリから `qsub` しても動く**（`v2/` でも `v2/miyabi/` でも可）。
`common.sh` が `GIMLET_common` を探して本体の場所を決める。

Python 環境は次の順で決まる。

1. すでに仮想環境が有効ならそれ
2. `VENV=<パス>` を指定すればそれ
3. どちらでもなければ研究室共有の **`/work/<group>/share/venv/torch211`**

さらに `/work/<group>/<user>/pylibs/gimlet` があれば `PYTHONPATH` に足す
（`setup_env.sh` が追加分を入れる場所。共有 venv は書き換えない）。

ジョブの冒頭で `numpy / scipy / omegaconf / torch / torch-ssbroyden` の有無を確認し、
足りなければ**その場で止まる**ので、環境の取り違えに気づける。

グループ名は各 `.pbs` の `#PBS -W group_list=gj48` を環境に合わせる。

## データの置き場所

論文のデータ（`code_data_orig_paper`）をこの構成で置く。

```
<data_root>/01_Burgers/Burgers_000.mat, Burgers_001.mat
<data_root>/02_KS/ks_chaotic.mat
<data_root>/03_NS/CFD_Re400.mat, Re20_cylinder.mat
<data_root>/04_nonNewton/NN_Re400c.mat, NN_Re100c.mat
```

`data_root` の既定は **v2 の親ディレクトリ**。別の場所に置いたときは `qsub` で渡す。

```sh
qsub -v DATA_ROOT=$WORK/data/code_data_orig_paper 00_check.pbs
sh submit_mig.sh regular-mig          # DATA_ROOT=... を環境変数で渡しても効く
```

`.mat` の中身は 4 ケースとも同じ規則に揃えてある。1 次元（Burgers / KS）が `x, t, u`、
2 次元（NS / 非ニュートン）が `x, y, u, v, p`（非ニュートンは `nu` も）で、すべて `(N, 1)` の列。
論文のデータは書き方が 3 通りに分かれているので、置いたあと 1 回

```sh
python3 tools/unify_data_mat.py <data_root>
```

を流して揃える（並べ替えとキー名の変更だけで、値は変わらない。元は `.mat.orig` に残る）。

ジョブは**最初にデータの有無と形式を確認し、足りなければ何が無いかを出して止まる**ので、
長いトレースバックを読まずに済む。

## 1. 足りないものがあれば足す

共有の `torch211` には `torch` と `torch-ssbroyden` が入っている。
v2 が追加で使うのは `omegaconf`（設定の読み込み）と、重み変換ツール用の `h5py` くらい。

**まず `00_check.pbs` を流せばよい。** 足りないものがあればジョブの冒頭で止まり、
入れるためのコマンドをそのまま表示する。表示に従って実行すれば済む。

まとめて確認・追加したいときは

```sh
sh miyabi/setup_env.sh
```

共有 venv は書き換えず、`/work/<group>/<user>/pylibs/gimlet` に `--target` で入れて
`PYTHONPATH` に足す（`common.sh` が自動で読む）。
共有 venv 自体に入れてよいなら `--target` を外して普通に `pip install` でも構わない。

JAX バックエンドを使うなら **Python 3.11 以上**が要る（研究室版 optimistix の要件）。

## 2. まず debug-mig で健全性チェック（30 分、必ず最初に）

```sh
qsub 00_check.pbs
```

見るもの:

1. 環境（版、GPU、float64、SS-Broyden の有無）
2. 4 ケース＋転送が短い反復で最後まで走るか
3. **本番サイズでの速度測定** — MIG スライスでの 1 反復あたりの秒数。これで walltime を見積もる
4. 3 バックエンドの損失・勾配の一致（**JAX の KS は未検証、TF は KS 未対応**）
5. 論文の重みの変換
6. 打ち切り・再開が効くか
7. 最後にもう一度データの確認（ジョブ中に置き場が消えていないか）

**ここが通ってから本番を投げる。**

## 3. 本番は MIG キューで

キューと上限:

| キュー | walltime | 打ち切り（自動） |
|---|---|---|
| `debug-mig` | 30 分 | 25 分 |
| `short-mig` | 8 時間 | 7.5 時間 |
| `regular-mig` | 48 時間 | 46 時間 |

```sh
sh submit_mig.sh regular-mig      # 全ケースを投入（既定も regular-mig）
sh submit_mig.sh short-mig        # 空いている短いキューで刻む
```

個別に投げるなら

```sh
qsub -q regular-mig -v CASE=ks 91_mig.pbs
```

`CASE`: `burgers` `ks` `ns` `nonnewton` `rotation`
`burgers_apply` `ks_apply` `ns_cylinder` `nonnewton_apply`

### 時間切れの扱い（重要）

walltime の手前で**自動的に保存して終了し、同じジョブを投げ直す**。

* `checkpoints/progress.json` に Adam と準ニュートンの済み反復数
* `checkpoints/qn_state.pt` に準ニュートンの状態（**逆ヘッセ行列**）。
  これを持ち越さないと再開のたびに単位行列からやり直しになり収束が落ちる
* 未完了なら `<output_dir>/INCOMPLETE`、完了なら `COMPLETE`

つまり **`short-mig` の 8 時間でも、投げ直しが繰り返されて最後まで進む**。
自動再投入を止めるには `-v NORESUBMIT=1`。

転送ジョブは学習の `COMPLETE` を自分で確認し、未完了なら 30 分後に投げ直す。
学習が再投入中でも先走らない（`-W depend=afterok` では最初のジョブの正常終了で
早すぎる発火が起きるため、この方式にしている）。

### フル GPU が取れるとき

```sh
qsub 90_all_in_one.pbs            # regular-g。GH200 1 枚で 4 ケース同時
```

## 4. 結果の見方

出力は各 `output_dir` の下。

| ファイル | 内容 |
|---|---|
| `loss_Adam.dat`, `loss_BFGS.dat` | 損失履歴（反復, 総損失, 各項） |
| `checkpoints/params.npz` | 学習したパラメータ（転送の入力になる） |
| `result_train.tsv` | 評価格子上の解 |
| `dissipation.tsv`, `G1.tsv` | 学習した散逸関数とその微分（burgers / ns2d） |
| `free0.tsv`, `free1.tsv` | 学習した自由エネルギーと微分、参照値つき（ks） |
| `flow_curve.tsv` | せん断速度 vs 応力 vs 粘度（ns2d） |

論文との突き合わせは

* Burgers: `dissipation.tsv` の `dPhi_dux` 対 `D u_x`（D = 0.01/π）
* KS: `free0.tsv` / `free1.tsv`。**ゲージ自由度がある**ので、G を λ 倍・移動度を 1/λ 倍しても
  方程式は不変。`Gave` 項が mean|μ|=1 で λ を決めるため、参照値との比が定数倍ずれる。
  比が u によらず一定かどうかを見ること
* NS: `flow_curve.tsv` の粘度が 1/Re に一致するか
* 非ニュートン: `flow_curve.tsv` が論文 Fig. 11 と合うか

## 5. 論文の学習済み重みを使う

論文（TensorFlow 実装）の `.weights.h5` は `params.npz` に変換できる。

```sh
python3 tools/convert_tf_weights.py --out paper.npz \
    --pinn <dir>/PINN.weights.h5 --diss <dir>/model_G.weights.h5           # burgers / ns2d
python3 tools/convert_tf_weights.py --out paper.npz \
    --pinn <dir>/PINN.weights.h5 \
    --free0 <dir>/model_G0.weights.h5 --free1 <dir>/model_G1.weights.h5    # ks
```

Burgers で検証済み（論文の `u_G_u.dat` と 6 桁一致）。
変換した重みを使うときは `model.pinn.activation: tanh`, `adaptive: false`（paper.yaml は設定済み）。
KS の移動度 `coeff` は TF 側が保存していないので変換できない。

## 6. 設定が論文とどう対応しているか

`configs/*/paper.yaml` は論文の実行（`code_data_orig_paper/`）に合わせてある。
`base.yaml` の方は JAX 版由来で値が違うので、再現には `paper.yaml` を使うこと。

論文 Table A.2 と実際の実行が食い違っている点が 2 つある。

1. Burgers の `N_f`, `N_d`, SSBroyden 反復数が Table A.2 では 5000 / 5000 / 10000 だが、
   実際のジョブは 10000 / 10000 / 100000。表の値は `run_train_G.py` の argparse の既定値と一致する
2. `beta_l2` は Table A.2 では全ケース 1e-11 だが、Burgers のコードは 1e-13 をハードコードしている

`paper.yaml` は**実際の実行の値**を採っている。
