# Oscar（Brown, Slurm）のフル GH200 で KS を回す

Miyabi の MIG 2g.24gb では KS が **0.754 秒/反復**（GH200 の 2/7 の SM しか使えていない）。
`ks` 単体で約 42 時間、`ks_apply`（50 万反復、PINN 5×40）は 8〜10 日の見込み。
フル GH200 ならここが 2〜3 倍速くなるはずなので、KS の 2 本だけ Oscar に移す。

残りの 7 本（Burgers / NS / 回転 / 非ニュートンと、その転送）は Miyabi のままでよい。
Burgers は再現済み、NS と非ニュートンは予定どおり進んでいる。

---

## 1. 先に Miyabi 側を止める

Oscar で KS を回すなら、**Miyabi の `ks` と `ks_apply` は消しておく。**
特に `ks_apply` は `paper_ks/COMPLETE` を 30 分おきに見に来るだけのジョブなので、
`ks` を消して `ks_apply` を残すと、永遠に投げ直され続ける。

```sh
qstat -u $(whoami)                       # JOB_ID を確認
# ks と ks_apply の JOB_ID を qdel する
qdel <ks の JOB_ID> <ks_apply の JOB_ID>
```

どのジョブがどのケースか分からなければ、ログの冒頭に出ている。

```sh
cd $WORK/GIMLET/v2/miyabi
grep -l 'CASE=ks' GMmig.o*       # ks と ks_apply の両方が引っかかる
head -3 GMmig.o<番号>
```

`paper_ks/` は途中まで（2 万反復）進んでいるが、Oscar では最初からやり直す。
残しておいても害はない。

## 2. Oscar に運ぶ

`GIMLET_v2_code_and_data.tar.gz`（9.4 MB、コード一式＋統一形式のデータ 7 本）を置いて展開する。
**Miyabi で走っているのと同じコードを使うこと。** 片方だけ新しくすると比較が揃わない。

```sh
# Oscar 側で
mkdir -p ~/GIMLET/99_paper_run && cd ~/GIMLET/99_paper_run
tar xzf /path/to/GIMLET_v2_code_and_data.tar.gz
ls          # v2/ 01_Burgers/ 02_KS/ 03_NS/ 04_nonNewton/ が並べば配置 OK
```

展開しただけで `data_root` の既定（`v2` の親）に合うので、`DATA_ROOT` の指定は要らない。

## 3. Python 環境を作る

Miyabi の `$VENV` と同じ中身にする。必要なのは次だけ。

| | Miyabi の版 | 備考 |
|---|---|---|
| Python | 3.12.13 | 3.10 以上なら可 |
| torch | 2.11.0+cu130 | **2.9 以上**。CUDA の版に合わせて選ぶ |
| torch-ssbroyden | 0.4.1 | 準ニュートン法の本体 |
| numpy | 2.4.4 | |
| scipy | 1.19.0.dev0 | **版は問わない**。下記参照 |
| omegaconf | 2.3.0 | |
| matplotlib | 3.10.9 | |
| h5py | 3.16.0 | 重み変換ツールのみ |

Miyabi の scipy は BFGS にオプションを足した git ビルド（`THIRD_PARTY.md` 参照）だが、
**これは真似しなくてよい**。
パッチが要るのは TensorFlow バックエンドだけで、torch 版は `loadmat` しか使っていない。
`scimba` も Miyabi には入っているが、既定を torch-ssbroyden にしたので不要。

### 3-1. GH200 ノードの上で作る（重要）

GH200 は **aarch64**。Oscar のログインノードが x86_64 なら、そこで `pip install` すると
x86 のホイールが入って GPU ノードで動かない。**必ず GH200 ノードを取ってから作る。**

```sh
uname -m                                   # ログインノードの arch
srun -p <パーティション> --gres=gpu:1 -t 01:00:00 --pty bash
uname -m                                   # ここが aarch64 であること
nvidia-smi                                 # 右上の CUDA Version: を見る
```

ログインノードも aarch64 なら、そこで作ってよい。

### 3-2. venv を作る

```sh
module avail                               # python / cuda のモジュールを確認
# 必要なら module load python/3.12 など

python3 -m venv ~/venv/gimlet
. ~/venv/gimlet/bin/activate
python3 -m pip install --upgrade pip
```

**以降 `pip` ではなく `python3 -m pip` を使う。** venv に `pip` コマンドが入っていないと、
`pip` だけシステム側の Python に落ちる（Miyabi の torch211 が実際そうなっている）。

### 3-3. torch を入れる

`nvidia-smi` の `CUDA Version:` で選ぶ。これはドライバが受け付ける上限。

```sh
# CUDA 13.0 以上なら Miyabi と同じ
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu130

# 12.x なら
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

入ったら必ず確認する。

```sh
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python3 -c "import torch; print(torch.cuda.get_device_name(0))"
```

`torch.cuda.is_available()` が False なら、CUDA の版か arch を間違えている。
`python3 -c "import platform; print(platform.machine())"` が `aarch64` かも見ること。

### 3-4. 残りを入れる

```sh
cd ~/GIMLET/99_paper_run/v2
python3 -m pip install -r oscar/requirements_gimlet.txt
python3 -m pip install "torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git"
```

GitHub に届かない環境なら、Miyabi から持ってくる（純 Python のパッケージなので素直にコピーできる）。

```sh
# Miyabi 側
. $VENV/bin/activate
P=$(python3 -c "import torch_ssbroyden,os;print(os.path.dirname(os.path.dirname(torch_ssbroyden.__file__)))")
ls "$P" | grep -i ssbroyden          # torch_ssbroyden と *.dist-info があるはず
tar czf ~/torch_ssbroyden-0.4.1.tar.gz -C "$P" torch_ssbroyden torch_ssbroyden-0.4.1.dist-info

# Oscar 側（venv を有効にしてから）
S=$(python3 -c "import site;print(site.getsitepackages()[0])")
tar xzf /path/to/torch_ssbroyden-0.4.1.tar.gz -C "$S"
python3 -c "import torch_ssbroyden; print('OK')"
```

### 3-5. 確認

```sh
cd ~/GIMLET/99_paper_run/v2
python3 tools/check_env.py --backend torch
```

出てほしいもの。

```
  [OK  ] torch        2.11.0+cu130
  [OK  ] CUDA         13.0: NVIDIA GH200 ...
  [OK  ] float64      torch.float64
  [OK  ] smoke test   学習スクリプトが 2+2 反復動いた
```

`SS-Broyden` の行が `Scimba が使えない` と出るのは問題ない（scimba を入れていないため）。
使われるのは torch-ssbroyden で、学習の冒頭に

```
quasi-Newton = ssbroyden (torch-ssbroyden, block=1)
```

と表示される。`smoke test` まで通れば準備完了。

## 4. スクリプトの 3 行を直す

`oscar/91_gh200.sh` の頭にある 3 行を Oscar の設定に合わせる。

```
#SBATCH --partition=CHANGE_ME_PARTITION
#SBATCH --account=CHANGE_ME_ACCOUNT
#SBATCH --time=24:00:00
```

調べ方。

```sh
sinfo -o '%20P %10l %10D %N'      # パーティション名と時間上限
sacctmgr show assoc user=$USER format=account,partition,qos   # 使える account
```

GH200 の取り方が `--gres=gpu:1` でない場合（`--gpus=1` や型名指定など）は、
スクリプト中の `#SBATCH --gres=gpu:1` もあわせて直す。
`--account` が不要な環境ならその行ごと消してよい。

**`--time` は実際の上限いっぱいに取る。** 打ち切りはその 30 分手前に自動で入り、
保存して抜けてから自分を投げ直す。手で決めたいときは `MAXSEC=<秒>` を渡す。

## 5. 投入

```sh
cd ~/GIMLET/99_paper_run/v2/oscar
sbatch --export=ALL,CASE=ks       91_gh200.sh
sbatch --export=ALL,CASE=ks_apply 91_gh200.sh
```

`ks_apply` は `paper_ks/COMPLETE` を自分で確認し、まだなら 30 分後に投げ直して終了する。
学習と同時に投げてよい。自動再投入を止めるなら `NORESUBMIT=1` を足す。

## 6. 速度を確かめる

最初の区切り（10,000 反復）が終わったら、Miyabi と比べる。

```sh
cd ~/GIMLET/99_paper_run/v2
ls -l --time-style='+%m/%d %H:%M:%S' paper_ks/GE_points_0*.dat
```

隣どうしの時刻の差が 10,000 反復ぶん。

| | 10,000 反復あたり | 秒/反復 | `ks` 全体 | `ks_apply` 全体 |
|---|---|---|---|---|
| Miyabi MIG 2g.24gb（実測） | 7,544 秒 | 0.754 | 42 時間 | 8〜10 日 |
| Oscar フル GH200（期待） | 2,500〜3,800 秒 | 0.25〜0.38 | 14〜21 時間 | 3〜4 日 |

期待どおりにならない場合は連絡を。`ks_apply` の 50 万反復をそのまま回すかどうか、
考え直す余地がある。

## 7. 終わったら

```sh
cd ~/GIMLET/99_paper_run/v2
cat paper_ks/checkpoints/progress.json
tail -1 paper_ks/loss_BFGS.dat          # 列: iter total GE OBS Gave Test L2 M
head -5 paper_ks/free0.tsv              # 列: q phi dphi_dq phi_true dphi_dq_true
head -5 paper_ks/free1.tsv
```

KS には**ゲージ自由度**がある。G を λ 倍して移動度 M を 1/λ 倍しても方程式は変わらないので、
`dphi_dq` は `dphi_dq_true` と定数倍ずれる（論文の学習済み重みでは 120〜130 倍）。
**比が q によらず一定かどうか**を見ること。一定なら正解。

`paper_ks/` と `paper_ks_apply/` を Miyabi に戻せば、全 9 ケースの結果が 1 か所に揃う。

---

## 注意

* **浮動小数点は機械ごとに完全一致しない。** 同じ seed でも、GPU のアーキテクチャが違えば
  総和の順序が変わるので下位桁はずれる。再現の判定は桁と傾向で見る（Burgers は論文 2.698e-11 に対し
  公開版 1.497e-11 で「同じ桁」と判定した）。
* `loss_BFGS.dat` は学習が終わったとき（と時間切れのとき）にしか書かれない。
  途中経過は標準出力 `GM-*.out` の `iter:` 行（500 反復ごと）で見る。
* 再開は `checkpoints/progress.json` と `checkpoints/qn_state.pt`（逆ヘッセ行列）で効く。
  `paper_ks*/` を消さない限り、何回投げ直しても続きから進む。
