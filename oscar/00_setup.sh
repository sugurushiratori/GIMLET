#!/bin/bash
#---- Oscar の GH200 ノード上で Python 環境を作り、動作確認と速度測定まで行う ----#
#
#   sbatch 00_setup.sh
#   sbatch --export=ALL,VENV=/oscar/scratch/$USER/venv/gimlet 00_setup.sh
#
#   対話ジョブが取れなくてもこれだけで環境が整う。出力は GM-setup-<jobid>.out。
#   やること:
#     1. ノードの素性を表示（arch, GPU, CUDA, module）
#     2. venv を作って torch を入れる（CUDA の版は nvidia-smi から判定）
#     3. 残りのパッケージと torch-ssbroyden
#     4. tools/check_env.py
#     5. データがあれば KS の速度測定（Miyabi と比べるため）
#
#SBATCH --partition=gracehopper
#SBATCH --account=gk-gh200-gcondo
#SBATCH --qos=gk-gh200-gcondo
#SBATCH --time=01:30:00
#SBATCH --job-name=GMsetup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=GM-setup-%j.out

set -u
SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$SUBMIT_DIR"

# ---- Lmod の初期化（バッチの非ログインシェルでは module が未定義なことがある）----
if ! command -v module >/dev/null 2>&1; then
    for _f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh \
              /usr/share/lmod/lmod/init/bash /opt/apps/lmod/lmod/init/bash; do
        [ -f "$_f" ] && . "$_f" && break
    done
fi
command -v module >/dev/null 2>&1 || module() { :; }   # 無ければ何もしない関数にする

echo "=========== 1. ノードの素性 ==========="
echo "host      = $(hostname)"
echo "arch      = $(uname -m)"
nvidia-smi | head -12
echo
echo "-- python / cuda / container のモジュール --"
module -t avail 2>&1 | grep -iE 'cuda|python|pytorch|conda|apptainer|singularity' | sort -u
echo "-- apptainer --"
command -v apptainer singularity || echo "  なし"
echo "-- 容量 --"
df -h "$HOME" | tail -1

if [ "$(uname -m)" != "aarch64" ]; then
    echo "!! このノードは aarch64 ではありません。GH200 ノードで流してください。" >&2
    exit 1
fi

echo
echo "=========== 2. Python と venv ==========="
# 3.11 以上の python モジュールを探して読む。無ければ既定の python3 を使う。
PY_MOD=${PY_MOD:-}
if [ -z "$PY_MOD" ]; then
    PY_MOD=$(module -t avail 2>&1 | grep -E '^python/3\.(1[1-9]|[2-9][0-9])' | sort -V | tail -1)
fi
if [ -n "$PY_MOD" ]; then
    echo "module load $PY_MOD"
    module load "$PY_MOD" || echo "警告: $PY_MOD を読めませんでした"
fi
echo "python3 = $(command -v python3)  $(python3 --version 2>&1)"
python3 - <<'PY' || { echo "!! Python 3.10 以上が要ります。PY_MOD=<モジュール名> で指定してください。" >&2; exit 1; }
import sys
sys.exit(0 if sys.version_info >= (3, 10) else 1)
PY

VENV=${VENV:-$HOME/venv/gimlet}
if [ ! -f "$VENV/bin/activate" ]; then
    echo "venv を作ります: $VENV"
    python3 -m venv "$VENV" || exit 1
fi
. "$VENV/bin/activate"
python3 -m pip install --upgrade pip -q || exit 1
echo "venv    = $VENV"
echo "python3 = $(command -v python3)  $(python3 --version 2>&1)"
# 本番ジョブが同じ module を読めるように記録しておく
printf 'PY_MOD=%s\n' "${PY_MOD:-}" > "$VENV/gimlet_env.sh"
echo "記録     = $VENV/gimlet_env.sh (PY_MOD=${PY_MOD:-なし})"

echo
echo "=========== 3. torch ==========="
CU=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -1)
case "${CU%%.*}" in
    13) TAG=cu130 ;;
    12) TAG=cu128 ;;
    *)  echo "!! CUDA の版を読めません ($CU)" >&2; exit 1 ;;
esac
echo "ドライバの CUDA = $CU  ->  $TAG のホイールを使う"
if python3 -c "import torch" 2>/dev/null; then
    echo "torch はすでに入っています: $(python3 -c 'import torch;print(torch.__version__)')"
else
    python3 -m pip install torch --index-url "https://download.pytorch.org/whl/$TAG" || exit 1
fi
python3 - <<'PY' || exit 1
import platform, sys, torch
ok = torch.cuda.is_available()
print("arch    =", platform.machine())
print("torch   =", torch.__version__, "| CUDA:", torch.version.cuda)
print("GPU     =", torch.cuda.get_device_name(0) if ok else "見えていません")
print("float64 =", torch.ones(3, dtype=torch.float64).dtype)
sys.exit(0 if ok else 1)
PY

echo
echo "=========== 4. 残りのパッケージ ==========="
python3 -m pip install -q numpy==2.4.4 scipy omegaconf==2.3.0 matplotlib==3.10.9 h5py==3.16.0 || exit 1
if python3 -c "import torch_ssbroyden" 2>/dev/null; then
    echo "torch-ssbroyden はすでに入っています"
else
    python3 -m pip install -q \
        "torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git" \
      || { echo "!! torch-ssbroyden を入れられませんでした。"
           echo "   GitHub に届かない環境なら、Miyabi の site-packages からコピーしてください"
           echo "   （README_oscar.md の 3-4 を参照）。" ; exit 1; }
fi
python3 -c "import torch_ssbroyden; print('torch_ssbroyden = OK')"

# ---- GIMLET 本体を探す ----
GIMLET=${GIMLET:-}
if [ -z "$GIMLET" ]; then
    for d in "$SUBMIT_DIR" "$SUBMIT_DIR/.." "$PWD" "$PWD/.."; do
        if [ -d "$d/GIMLET_common" ]; then GIMLET=$(cd "$d" && pwd); break; fi
    done
fi
if [ -z "$GIMLET" ]; then
    echo
    echo "GIMLET_common が見つからないので、ここまでで終わります。"
    echo "コードを置いたあと、もう一度流せば確認と速度測定まで進みます。"
    echo
    echo "環境はできています。ジョブ投入時に VENV=$VENV を渡してください。"
    exit 0
fi
cd "$GIMLET"
export PYTHONUNBUFFERED=1

echo
echo "=========== 5. 動作確認 ==========="
python3 tools/check_env.py --backend torch || true
echo "  ※ SS-Broyden の行が「Scimba が使えない」と出るのは想定どおり。"
echo "    実際に使われるのは torch-ssbroyden（学習の冒頭に表示される）。"

echo
echo "=========== 6. KS の速度測定（Miyabi との比較）==========="
DATA_ROOT=${DATA_ROOT:-}
_droot_arg=""
[ -n "$DATA_ROOT" ] && _droot_arg="data_root=$DATA_ROOT"
_root=${DATA_ROOT:-$(cd "$GIMLET/.." && pwd)}
if [ ! -f "$_root/02_KS/ks_chaotic.mat" ]; then
    echo "  データが無いので飛ばします（探した場所: $_root）"
else
    for c in configs/ks/paper.yaml configs/ks/apply.yaml; do
        n=$(echo "$c" | sed 's|configs/||; s|/|_|g; s|.yaml||')
        echo "--- $n ---"
        /usr/bin/time -f "  経過 %e 秒" \
          python3 GIMLET_torch/train.py --config "$c" $_droot_arg \
            output_dir=benchG/$n apply.enabled=false \
            train.adam.epochs=50 train.quasi_newton.epochs=100 \
            train.quasi_newton.chunk=100 train.log_every=100 2>&1 | tail -3
    done
    echo
    echo "  Miyabi の MIG 2g.24gb では ks が 0.754 秒/反復（本番の実測）。"
    echo "  ここで「準ニュートン」の秒数 / 100 がフル GH200 での 1 反復。"
    echo "  ks_apply 側は apply.enabled=false なので 1 割ほど重く出る（安全側）。"
fi

echo
echo "=========== できました ==========="
echo "ジョブ投入時に VENV=$VENV を渡してください:"
echo "  sbatch --export=ALL,VENV=$VENV,CASE=ks 91_gh200.sh"
