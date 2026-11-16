#!/bin/bash
#---- Oscar (Brown, Slurm) のフル GH200 で 1 ケースを回す。時間切れなら自分を投げ直す ----#
#
#   sbatch --export=ALL,CASE=ks       91_gh200.sh
#   sbatch --export=ALL,CASE=ks_apply 91_gh200.sh
#
#   CASE: burgers | ks | ns | nonnewton | rotation
#         burgers_apply | ks_apply | ns_cylinder | nonnewton_apply
#   任意: VENV=<パス>       Python 環境（既定 $HOME/venv/gimlet）
#         DATA_ROOT=<パス>  データ置き場（既定は v2 の親）
#         MAXSEC=<秒>       打ち切り時間（既定は --time の 30 分手前）
#         NORESUBMIT=1      自動再投入を止める
#
#SBATCH --partition=gracehopper
#SBATCH --account=gk-gh200-gcondo
#SBATCH --time=2-00:00:00
#   gracehopper は walltime 上限なし（MaxTime=UNLIMITED, QOS の maxwall も空）。
#   ただし DefaultTime=00:05:00 なので --time を書かないと 5 分で殺される。
#   2 日で区切って自動再投入に任せる。1 本で流しきりたいなら --time=7-00:00:00 など。
#SBATCH --job-name=GMgh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=GM-%x-%j.out

set -u
SCRIPT=${SCRIPT:-91_gh200.sh}
: "${CASE:?CASE を指定してください（例 sbatch --export=ALL,CASE=ks 91_gh200.sh）}"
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

# ---- GIMLET 本体（GIMLET_common があるディレクトリ）を探す ----
GIMLET=${GIMLET:-}
if [ -z "$GIMLET" ]; then
    for d in "$SUBMIT_DIR" "$SUBMIT_DIR/.." "$PWD" "$PWD/.."; do
        if [ -d "$d/GIMLET_common" ]; then GIMLET=$(cd "$d" && pwd); break; fi
    done
fi
if [ -z "$GIMLET" ]; then
    echo "エラー: GIMLET_common が見つかりません。GIMLET=<v2 のパス> を指定してください。" >&2
    exit 1
fi

# ---- Python 環境 ----
VENV=${VENV:-${VIRTUAL_ENV:-$HOME/venv/gimlet}}
# 00_setup.sh が使った python モジュールを読み直す（venv の python がそれに依存するため）
if [ -f "$VENV/gimlet_env.sh" ]; then
    . "$VENV/gimlet_env.sh"
    [ -n "${PY_MOD:-}" ] && { echo "module load $PY_MOD"; module load "$PY_MOD" || true; }
fi
if [ -f "$VENV/bin/activate" ]; then
    . "$VENV/bin/activate"
else
    echo "警告: $VENV が無いので現在の python3 をそのまま使います" >&2
fi
cd "$GIMLET"
export PYTHONUNBUFFERED=1

echo "GIMLET  = $GIMLET"
echo "VENV    = $VENV"
echo "python  = $(command -v python3)"
python3 - <<'PY' || exit 1
import sys
print("version =", sys.version.split()[0])
miss = []
for m in ("numpy", "scipy", "omegaconf", "torch"):
    try: __import__(m)
    except ImportError: miss.append(m)
try:
    import torch_ssbroyden; print("torch_ssbroyden = OK")
except ImportError:
    miss.append('"torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git"')
if not miss:
    import torch
    print("torch =", torch.__version__, "| CUDA:",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "見えていません")
else:
    print("不足:", " ".join(miss))
    print("  python3 -m pip install " + " ".join(miss))
    sys.exit(1)
PY

# ---- データ ----
DATA_ROOT=${DATA_ROOT:-}
_droot_arg=""
[ -n "$DATA_ROOT" ] && _droot_arg="data_root=$DATA_ROOT"
_root=${DATA_ROOT:-$(cd "$GIMLET/.." && pwd)}
_miss=""
for f in 01_Burgers/Burgers_000.mat 01_Burgers/Burgers_001.mat 02_KS/ks_chaotic.mat \
         03_NS/CFD_Re400.mat 03_NS/Re20_cylinder.mat \
         04_nonNewton/NN_Re400c.mat 04_nonNewton/NN_Re100c.mat; do
    [ -f "$_root/$f" ] || _miss="$_miss $f"
done
if [ -n "$_miss" ]; then
    echo "データが見つかりません。探した場所: $_root" >&2
    for f in $_miss; do echo "  なし: $f" >&2; done
    exit 1
fi
echo "データ   = $_root （7 ファイル確認）"

# ---- 打ち切り時間: --time の 30 分手前 ----
_tosec() {
    echo "$1" | awk -F'[-:]' '{
        if (NF==4) print ($1*86400)+($2*3600)+($3*60)+$4;
        else if (NF==3) print ($1*3600)+($2*60)+$3;
        else if (NF==2) print ($1*60)+$2;
        else print 0 }'
}
if [ -z "${MAXSEC:-}" ]; then
    _tl=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null | tr -d ' ')
    case "$_tl" in
        ""|UNLIMITED|INVALID) MAXSEC=0 ;;
        *) MAXSEC=$(( $(_tosec "$_tl") - 1800 )) ;;
    esac
    [ "$MAXSEC" -lt 600 ] && MAXSEC=0
fi
echo "CASE=$CASE  max_seconds=$MAXSEC"

# ---- 転送は対応する学習の完了を待つ ----
case "$CASE" in
  burgers_apply)   SRC=paper_burgers ;;
  ks_apply)        SRC=paper_ks ;;
  ns_cylinder)     SRC=paper_ns ;;
  nonnewton_apply) SRC=paper_nonnewton ;;
  *)               SRC= ;;
esac
if [ -n "$SRC" ] && [ ! -f "$GIMLET/$SRC/COMPLETE" ]; then
    echo "=== $SRC がまだ完了していません。30 分後に再試行します ==="
    ( cd "$SUBMIT_DIR" && sbatch --begin=now+30minutes --export=ALL,CASE="$CASE" "$SCRIPT" )
    exit 0
fi

case "$CASE" in
  burgers)          CFG=configs/burgers1d/paper.yaml;      OUT=paper_burgers ;;
  ks)               CFG=configs/ks/paper.yaml;             OUT=paper_ks ;;
  ns)               CFG=configs/ns2d/paper.yaml;           OUT=paper_ns ;;
  nonnewton)        CFG=configs/nonnewton/paper.yaml;      OUT=paper_nonnewton ;;
  rotation)         CFG=configs/ns2d/rotation.yaml;        OUT=paper_ns_rotation ;;
  burgers_apply)    CFG=configs/burgers1d/apply.yaml;      OUT=paper_burgers_apply ;;
  ks_apply)         CFG=configs/ks/apply.yaml;             OUT=paper_ks_apply ;;
  ns_cylinder)      CFG=configs/ns2d/apply_cylinder.yaml;  OUT=paper_ns_apply_cylinder ;;
  nonnewton_apply)  CFG=configs/nonnewton/apply.yaml;      OUT=paper_nonnewton_apply ;;
  *) echo "不明な CASE: $CASE" >&2; exit 1 ;;
esac

echo "### $(date +%F\ %H:%M:%S)  $CFG  -> $OUT"
python3 GIMLET_torch/train.py --config "$CFG" $_droot_arg train.max_seconds="$MAXSEC"
echo "### $(date +%F\ %H:%M:%S)  end"

# ---- 未完了なら投げ直す ----
if [ -f "$GIMLET/$OUT/INCOMPLETE" ] && [ -z "${NORESUBMIT:-}" ]; then
    echo "=== $OUT は未完了。$SCRIPT を再投入します ==="
    ( cd "$SUBMIT_DIR" && sbatch --export=ALL,CASE="$CASE" "$SCRIPT" )
else
    echo "=== $OUT は完了しました ==="
fi
