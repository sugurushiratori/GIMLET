# Miyabi-G 実行手順

前提の場所（ご自身の環境に読み替えてください）

```
$WORK/GIMLET/
├── v2/                    ← GIMLET 本体（このリポジトリ）
│   ├── GIMLET_common/ GIMLET_torch/ GIMLET_jax/ GIMLET_tf/
│   ├── configs/
│   ├── tools/
│   └── miyabi/            ← ジョブ一式（この手順書の場所）
├── 01_Burgers/            ← ここから下がデータ（下の手順 2 で置く）
├── 02_KS/
├── 03_NS/
└── 04_nonNewton/
```

---

## 手順 1. ファイルを更新する

前回から `GIMLET_common/config.py`、`configs/`、`miyabi/` が変わっています。
`v2_release_ready.tar.gz` を展開して上書きするのが確実です。

```sh
cd $WORK/GIMLET
mv v2 v2.old                      # 念のため退避
tar xzf ~/v2_release_ready.tar.gz # v2/ ができる
ls v2/miyabi/                     # 00_check.pbs など 7 ファイル
```

一部だけ差し替えるなら `config_fix.tar.gz`（`GIMLET_common/config.py` と `configs/`）と
`miyabi_fixed.tar.gz`（`miyabi/`）を `v2/` の中で展開します。

---

## 手順 2. データを置く

論文のデータ `code_data_orig_paper` の中身を、次の 7 ファイルがこの構成で見えるように置きます。

```
<data_root>/01_Burgers/Burgers_000.mat      学習用 (dataset A)
<data_root>/01_Burgers/Burgers_001.mat      転送用 (dataset B)
<data_root>/02_KS/ks_chaotic.mat            KS（学習・転送とも同じファイル、時間帯で切る）
<data_root>/03_NS/CFD_Re400.mat             キャビティ Re=400
<data_root>/03_NS/Re20_cylinder.mat         円柱 Re=20
<data_root>/04_nonNewton/NN_Re400c.mat      非ニュートン Re=400
<data_root>/04_nonNewton/NN_Re100c.mat      非ニュートン Re=100
```

`data_root` の既定は **`v2` の親**、つまり `99_paper_run/` です。
`code_data_orig_paper` をそのまま置いて中を指す場合は、以降の `qsub` に
`-v DATA_ROOT=...` を付けます。

```sh
# 方法 A: 99_paper_run の直下に 01_Burgers ... 04_nonNewton を置く（DATA_ROOT 不要）
cd $WORK/GIMLET
cp -r /path/to/code_data_orig_paper/0*_* .

# 方法 B: どこか別の場所に置いて、毎回 DATA_ROOT で指す
export DATA_ROOT=$WORK/GIMLET/data
```

`.mat` 以外（元の `.py` やジョブスクリプト）は混ざっていても害はありません。

### 置いたら 1 回だけ：形式を揃える

論文のデータは 3 通りの書き方が混ざっています。Burgers が `xx, tt, uu`、
KS だけが格子形式の `x (1,512), t (1,251), usol (512,251)`、NS と非ニュートンが
`x, y, u, v, p (, nu)` です。公開版では **4 ケースとも同じ規則**に揃えてあります。

| | 中身（すべて `(N, 1)` の列） |
|---|---|
| 1 次元（Burgers / KS） | `x, t, u` |
| 2 次元（NS / 非ニュートン） | `x, y, u, v, p` （非ニュートンは `nu` も） |

置いたあとに 1 回流してください。

```sh
cd $WORK/GIMLET/v2
python3 tools/unify_data_mat.py "${DATA_ROOT:-..}"
```

やっているのは**並べ替えとキー名の変更だけ**で、数値は 1 ビットも変わりません
（スクリプトが変換のたびに元ファイルと全点を突き合わせて確かめます）。元のファイルは
`<名前>.mat.orig` に残ります。NS と非ニュートンはもともと統一形式なので触りません。
中身を見るだけなら `--check`、別の場所に書き出すなら `--out <dir>` を付けます。

統一前のファイルのままだと、節 0 のデータ確認で変換コマンドを表示して止まります。

---

## 手順 3. 環境を確かめる（必要なら足す）

共有の `$VENV` に torch と torch-ssbroyden、
さらに numpy / scipy / omegaconf / matplotlib が入っていることは確認済みです。
追加は不要のはずですが、念のため。

```sh
cd $WORK/GIMLET/v2
sh miyabi/setup_env.sh        # 何が入っていて何が足りないかを表示する
```

足りないものがあれば、共有環境を書き換えずに
`$WORK/pylibs/gimlet` に入れて `PYTHONPATH` に足します
（ジョブ側が自動で読みます）。

---

## 手順 4. 健全性チェック（debug-mig、30 分）

**本番の前に必ずこれを通します。**

```sh
cd $WORK/GIMLET/v2/miyabi
qsub 00_check.pbs
# データを別の場所に置いたなら
qsub -v DATA_ROOT=$WORK/GIMLET/data 00_check.pbs
```

数分で終わります。出力 `GM00chk.o<番号>` を頭から見ていきます。

| 節 | 見るところ | 期待 |
|---|---|---|
| 0. データの所在 | `データ = <パス> （7 ファイル確認）` | ここで止まるならデータの置き場所が違う |
| 1. 環境 | `結果: NG 0 件` | WARN は構いません |
| 2. 各ケース | 4 ケースとも `done:` で終わる | トレースバックが出たら止めて連絡を |
| 3. 転送 | `apply: 凍結 N 個のパラメータを…` と `trainable = … (frozen …)` | 凍結が効いている |
| 4. 速度測定 | 各ケースの `経過 ○○ 秒` | **手順 5 で使う。必ず控える** |
| 5. バックエンド一致 | torch / jax / tf の損失・勾配の差 | `torch211` には jax も tf も無いので `skipped` と出ます。別環境で検証済み（下記） |
| 6. 重みの変換 | パラメータ数と形が出る | 論文の TF 出力が無ければ飛ばされます |
| 7. 打ち切り・再開 | 1 回目 `時間切れ` → `INCOMPLETE`、2 回目 `再開: …` → `完了` → `COMPLETE` | 再開が効いている |
| 8. データの再確認 | `データ = <パス> （7 ファイル確認, 時刻）` | ここで落ちたらジョブ中にデータが消えています |

節 2 以降の各ケースの冒頭に、使った準ニュートンの実装が出ます。
**`quasi-Newton = ssbroyden (torch-ssbroyden, block=1)` になっていることを確認してください。**
`torch211` には torch-ssbroyden と scimba の両方が入っているので、既定（`impl: auto`）は
torch-ssbroyden を優先し、無いときだけ scimba に落ちるようにしてあります。
固定したいときは `train.quasi_newton.impl=torch_ssbroyden` / `=scimba` を渡します。

**チェックジョブは毎回 `chk/` と `bench/` を消してから始めます。**
前回の出力が残っていると再開の仕組みが働いて 0 反復で「完了」してしまい、
節 2〜4 が何も測らなくなるためです。本番の出力（`paper_*`）には触りません。

節 5 は `torch211` に jax も tensorflow も入っていないので `skipped` と出ます。
3 バックエンドの一致は別環境で確認済みで、**KS も含めて torch と jax が 1e-15 以下で一致**します
（`jax 3.246325286794780e+00` / `torch 3.246325286794780e+00`、勾配の相対差 5.6e-16）。
TF は KS 未対応で、起動時に `NotImplementedError` を出して飛ばされます。
Miyabi でも確かめたいなら、自分の `pylibs` に jax を入れてから流してください。

---

## 手順 5. walltime を見積もる

**すでに実測できているので、まずは下の表をそのまま使ってください。**
自分で測り直すときの手順はこの節の最後にあります。

### 2026-11-14 のチェックジョブ（3904517）で実測した値

MIG 2g.24gb（GH200 の 1/4、24 GB）、torch 2.11.0+cu130、torch-ssbroyden、本番と同じ点数。

| ケース | 準ニュートン 100 反復 | 1 反復 |
|---|---|---|
| Burgers | 5.62 秒 | 0.056 秒 |
| KS | 26.9 秒 | 0.269 秒 |
| NS キャビティ | 17.4 秒 | 0.174 秒 |
| 非ニュートン | 16.5 秒 | 0.165 秒 |

ここから 9 ジョブの見積もりと、入れるべきキューは次のとおりです。
100 反復しか回していないので CUDA の立ち上げ分が混じっており、実際はもう少し短くなります。

| CASE | 反復数 | 見積もり | キュー |
|---|---|---|---|
| `burgers` | 100,000 | 約 1.6 時間 | `short-mig` |
| `burgers_apply` | 100,000 | 約 1.6 時間 | `short-mig` |
| `ns_cylinder` | 100,000 | 約 2.5 時間（残差点が半分） | `short-mig` |
| `nonnewton` | 100,000 | 約 4.6 時間 | `short-mig` |
| `nonnewton_apply` | 100,000 | 約 4.6 時間 | `short-mig` |
| `ns` | 100,000 | 約 4.8 時間 | `short-mig` |
| `ks` | 200,000 | 約 15 時間 | `regular-mig` |
| `rotation` | 100,000 | 約 20〜24 時間（残差を 5 フレーム評価） | `regular-mig` |
| `ks_apply` | **500,000** | **約 70〜80 時間**（PINN が 5×40 で学習パラメータが 1.5 倍、逆ヘッセ行列は 2 倍） | `regular-mig` ＋ 自動再投入 1〜2 回 |

**9 本中 6 本が `short-mig` に 1 回で収まります。** 残り 3 本だけ `regular-mig` に入れてください。

`ks_apply` だけが突出して長く、48 時間に 1 回では収まりません。
**自動再投入が効いていること（節 7）の確認が特に大事です。** 丸 3 日かかる前提で見ておいてください。

### 自分で測り直すとき

節 4 の「経過 ○○ 秒」は **Adam 50 + 準ニュートン 100 反復**の時間です。
準ニュートンが支配的なので

```
1 反復あたりの秒数 ≒ （準ニュートンの秒数）/ 100
必要時間 ≒ 1 反復あたりの秒数 × 必要反復数
```

必要反復数（論文の実行に合わせた値）

| ケース | 学習 | 転送 |
|---|---|---|
| Burgers | 100,000 | 100,000 |
| KS | 200,000 | **500,000** |
| NS（キャビティ→円柱） | 100,000 | 100,000 |
| 非ニュートン | 100,000 | 100,000 |

---

## 手順 6. 本番を投げる

`regular-mig` が混んでいるときは、短いものを `short-mig` に逃がします。
ジョブは自分が入ったキューを覚えていて、再投入も同じキューに出すので、混ぜて構いません。

```sh
cd $WORK/GIMLET/v2/miyabi

sh submit_mig.sh                 # 短いものは short-mig、長いものは regular-mig
sh submit_mig.sh short-mig regular-mig   # キューを明示するとき
```

**転送は `-h` で保留のまま投入されます。** 対応する学習が `COMPLETE` を書いた時点で、
その学習ジョブが `qrls` で解放します。学習が時間切れで再投入されても解放は最後の 1 本が行うので
先走りません。学習が落ちた場合は保留のまま残るので、**古い重みで転送が走る事故が起きません**。

`qstat` にはケースごとの名前が出ます。

| CASE | ジョブ名 | CASE | ジョブ名 |
|---|---|---|---|
| `burgers` | `GMburg` | `burgers_apply` | `GMburgA` |
| `ks` | `GMks` | `ks_apply` | `GMksA` |
| `ns` | `GMns` | `ns_cylinder` | `GMcylA` |
| `nonnewton` | `GMnn` | `nonnewton_apply` | `GMnnA` |
| `rotation` | `GMrot` | | |

保留中の転送は `STATUS` が `H` で出ます。手で先に走らせたいときは `qrls <ジョブID>`。

1 本だけ投げるときは名前を自分で付けてください。

```sh
qsub -q short-mig -N GMburg -v CASE=burgers 91_mig.pbs
qsub -q short-mig -h -N GMburgA -v CASE=burgers_apply 91_mig.pbs   # 保留で投げる
```

**KS 転送 (`ks_apply`) は既定では投入しません**（8〜9 日かかるため）。

**回転 (`rotation`) について。** 論文の構成（PINN を 5 本つくり散逸関数だけを共有）に作り直してあり、
`configs/ns2d/rotation.yaml` の `model.pinn.per_frame: true` で有効になります。
学習パラメータが 15,826 個（通常の NS の 4.4 倍）になるため、
**密な逆ヘッセ行列が 1.87 GB** になります。MIG スライスの 24 GB には収まりますが、
`checkpoints/qn_state.pt` も 1.9 GB になります（保存は最大 30 分おき）。
所要時間は約 24 時間の見込みで、regular-mig 1 本に収まります。
投入するなら `WITH_ROTATION=1 sh submit_mig.sh`、KS 転送を外すなら `NO_KS_APPLY=1`。

**`debug-mig`（30 分）で 1 回で終わるものはありません。** 一番短い Burgers でも 5 本に分かれます。
再開は効くので「`debug-mig` だけ空いている」ときの逃げ場にはなりますが、
刻むほど投入待ちが挟まるので、まず `short-mig` を使ってください。

全部を 1 つのキューに入れるなら、今までどおり次でも構いません。

```sh
sh submit_mig.sh regular-mig      # または short-mig
```

これで 9 ジョブが入ります。

| 投入されるもの | CASE | 出力先 |
|---|---|---|
| Burgers 学習 | `burgers` | `paper_burgers/` |
| KS 学習 | `ks` | `paper_ks/` |
| NS キャビティ学習 | `ns` | `paper_ns/` |
| 非ニュートン学習 | `nonnewton` | `paper_nonnewton/` |
| 回転座標系 (Fig. 9) | `rotation` | `paper_ns_rotation/` |
| Burgers 転送 | `burgers_apply` | `paper_burgers_apply/` |
| KS 転送 | `ks_apply` | `paper_ks_apply/` |
| 円柱への転送 | `ns_cylinder` | `paper_ns_apply_cylinder/` |
| 非ニュートン転送 | `nonnewton_apply` | `paper_nonnewton_apply/` |

出力は `v2/` の下にできます。

1 本だけ投げたいとき、あるいは短いキューで刻みたいとき。

```sh
qsub -q regular-mig -v CASE=ks        91_mig.pbs
qsub -q short-mig   -v CASE=burgers   91_mig.pbs
qsub -q regular-mig -v DATA_ROOT=/path/to/data,CASE=ns 91_mig.pbs
```

### 転送ジョブの振る舞い

転送は対応する学習の完了（`paper_*/COMPLETE`）を自分で確認します。
まだなら **30 分後に自分を投げ直して終了**します。学習が何回も再投入されている間、
転送ジョブは 30 分おきに様子を見に来るだけなので、放っておいて構いません。

`-W depend=afterok` を使っていないのは、時間切れで再投入された学習ジョブも
「正常終了」扱いになり、転送が早すぎるタイミングで走ってしまうためです。

### 時間切れの振る舞い

walltime の手前（`regular-mig` なら 46 時間、`short-mig` なら 7.5 時間）で
自動的に保存して終了し、**同じジョブを投げ直します**。

* `checkpoints/progress.json` … Adam と準ニュートンの済み反復数
* `checkpoints/qn_state.pt` … 準ニュートンの逆ヘッセ行列
* `INCOMPLETE` / `COMPLETE` … 状態を示すファイル

自動再投入を止めたいときは `-v NORESUBMIT=1`。

---

## 手順 7. 進み具合を見る

```sh
qstat -u $(whoami)                                   # ジョブの状況（名前でケースが分かる）
cd $WORK/GIMLET/v2
ls paper_*/COMPLETE paper_*/INCOMPLETE 2>/dev/null   # どこまで進んだか
cat paper_ks/checkpoints/progress.json               # 反復数
tail -5 miyabi/GMmig.o*                              # ログの末尾
```

損失の下がり方は、区切りごとに標準出力へ出ます。

```sh
grep '^### chunk' miyabi/GM*.o* | tail -5
```

```
### chunk 21000  10:30:27  この区間  7544.0 秒  累計  2.11 時間  損失 3.372841e-07
```

**同じ損失が並んだら行探索が止まっています。**その場合 `逆ヘッセ行列を単位行列に戻しました`
が出ていれば復帰を試みています。何区間も続くなら連絡してください。

`loss_BFGS.dat` は 30 分おきに上書きされるので、実行中でも読めます。

```sh
tail -3 paper_burgers/loss_BFGS.dat
```

列は `反復, 総損失, GE, OBS, Test, L2, Re`（KS は `GE, OBS, Gave, Test, L2, M`）です。

### 損失が時々跳ねるのは正常です

10,000 反復ごと（`chunk` ごと）に RAD で残差点を選び直します。RAD は**残差の大きいところに
点を集める**ので、選び直した直後は損失が 2〜5 桁跳ねます。その chunk の中で戻ります。

```
iter:  290000   total: 1.2e-08     ← 選び直す直前
iter:  300000   total: 4.7e-03     ← 選び直した直後。跳ねる
iter:  310000   total: 3.1e-09     ← 戻って、さらに下がる
```

心配なのは**跳ねたまま chunk の終わりまで戻らない**ときです。その場合は連絡してください。
最後の chunk のあとは選び直さないので、保存される重みは収束後のものになります。

---

## 手順 8. 結果を論文と突き合わせる

各 `output_dir` の下にできるもの。

| ファイル | 内容 |
|---|---|
| `loss_Adam.dat` `loss_BFGS.dat` | 損失履歴 |
| `checkpoints/params.npz` | 学習したパラメータ |
| `result_train.tsv` | 評価格子上の解 |
| `dissipation.tsv` `G1.tsv` | 学習した散逸関数とその微分（Burgers / NS） |
| `free0.tsv` `free1.tsv` | 学習した自由エネルギーと微分、**参照値つき**（KS） |
| `flow_curve.tsv` | せん断速度・応力・粘度（NS） |

見るところ

* **Burgers**: `dissipation.tsv` の `dPhi_dux` が `D·u_x`（D = 0.01/π = 3.1831e-3）に乗るか。
  論文 Fig. 3 に相当。最終損失は 2.70e-11 程度まで落ちるはず
* **KS**: `free0.tsv` `free1.tsv`。5 列目まで参照値が入っています。
  **ゲージ自由度があるので倍率は一致しません。** G を λ 倍して移動度を 1/λ 倍しても
  方程式は変わらず、μ に定数を足しても μ_xx は不変です。
  学習した微分と参照値の**比が u（u_x）によらず一定か**を見てください。
  論文の重みを変換して評価したときは比が 120〜130 でした
* **NS**: `flow_curve.tsv` の粘度が 1/Re = 1/400 に一致するか。論文 Fig. 8
* **円柱への転送**: `result_train.tsv` の流れ場。論文 Fig. 6 に相当。
  散逸関数はキャビティで学習したものが凍結されたまま使われています
* **非ニュートン**: `flow_curve.tsv` が論文 Fig. 11 と合うか

### 論文の学習済み重みと直接比べる

```sh
cd $WORK/GIMLET/v2
P=/path/to/code_data_orig_paper
python3 tools/convert_tf_weights.py --out paper_tf.npz \
    --pinn $P/01_Burgers/03_train/output/PINN.weights.h5 \
    --diss $P/01_Burgers/03_train/output/model_G.weights.h5
```

`params.npz` と同じ形式なので、`apply.weights` に渡したり、自前の評価スクリプトで
読んだりできます。Burgers では論文の出力と 6 桁一致することを確認済みです。

---

## うまくいかないとき

| 症状 | 原因と対処 |
|---|---|
| `common.sh が見つかりません` | 古い版です。`miyabi/` を更新してください（今の版はどこから `qsub` しても動きます） |
| `データが見つかりません` | 手順 2。`-v DATA_ROOT=...` で置き場所を指定 |
| `データが統一前の形式です` | 手順 2 の最後。`python3 tools/unify_data_mat.py <data_root>` を 1 回流す |
| 途中まで動いて、あるところから全部 `FileNotFoundError` | **ジョブ実行中にデータの置き場（やその親）を移動・改名・削除しています。** ジョブのカレントは inode で押さえられているので出力は書けますが、絶対パスでのデータ読み込みだけが落ちます。節 8 がこれを名指しします |
| `不足: omegaconf` などで止まる | 表示されたコマンドをそのまま実行 |
| ジョブが延々と再投入される | `qstat` で確認し、`qdel` して `-v NORESUBMIT=1` を付けて 1 回だけ流して様子を見る |
| 転送が 30 分おきに投げ直されたまま | 対応する学習がまだ終わっていません。`paper_*/COMPLETE` の有無を確認 |
| 損失が `nan` になる | 反復数を減らして `train.quasi_newton.method=bfgs` で比較してみてください。連絡を |
| KS が JAX で torch と合わない | JAX の KS 実装は未検証です。torch を使ってください |

### やり直したいとき

```sh
rm -rf paper_burgers              # 出力ごと消せば最初から
rm paper_burgers/checkpoints/progress.json   # 進捗だけ消すと Adam からやり直し
```
