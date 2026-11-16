# 各ジョブから読み込む共通設定。
#   . ./common.sh         (miyabi/ から投げた場合)
#   . ./miyabi/common.sh  (v2/ から投げた場合)
# どちらでも動くよう、GIMLET 本体は GIMLET_common の有無で探す。

GROUP=${GROUP:-gj48}
BACKEND=${BACKEND:-torch}          # torch | jax | tf

# ---- GIMLET 本体（GIMLET_common があるディレクトリ）を探す ----
_find_gimlet() {
    for d in "$PBS_O_WORKDIR" "$PBS_O_WORKDIR/.." "$PWD" "$PWD/.."; do
        if [ -d "$d/GIMLET_common" ]; then (cd "$d" && pwd); return 0; fi
    done
    return 1
}
GIMLET=${GIMLET:-$(_find_gimlet)}
if [ -z "$GIMLET" ]; then
    echo "エラー: GIMLET_common が見つかりません。GIMLET=<v2 のパス> を指定してください。" >&2
    exit 1
fi

# ---- Python 環境 ----
# 既定は研究室共有の PyTorch 環境。VENV で上書きできる。
# すでに仮想環境が有効ならそれを優先する（手元で試したものをそのまま使えるように）。
VENV=${VENV:-${VIRTUAL_ENV:-/work/${GROUP}/share/venv/torch211}}
if [ -f "$VENV/bin/activate" ]; then
    . "$VENV/bin/activate"
else
    echo "警告: $VENV が無いので現在の python3 をそのまま使います" >&2
fi

# setup_env.sh で追加した分（torch-ssbroyden など）を足す。共有 venv は書き換えていない。
LIBS=${LIBS:-/work/${GROUP}/$(id -un)/pylibs/gimlet}
if [ -d "$LIBS" ]; then export PYTHONPATH="$LIBS:$PYTHONPATH"; fi

cd "$GIMLET"
export PYTHONUNBUFFERED=1

echo "GIMLET  = $GIMLET"
echo "BACKEND = $BACKEND"
echo "VENV    = $VENV"
echo "python  = $(command -v python3)"
if [ -d "$LIBS" ]; then echo "LIBS    = $LIBS"; fi
LIBS="$LIBS" BACKEND="$BACKEND" python3 - <<'PY' || exit 1
import sys
print("version =", sys.version.split()[0])
miss = []
for m in ("numpy", "scipy", "omegaconf"):
    try: __import__(m)
    except ImportError: miss.append(m)
import importlib
be = __import__("os").environ.get("BACKEND", "torch")
need = {"torch": "torch", "jax": "jax", "tf": "tensorflow"}[be]
try:
    mod = importlib.import_module(need)
    print(f"{need} =", getattr(mod, "__version__", "?"))
except ImportError:
    miss.append(need)
if be == "torch":
    try:
        import torch_ssbroyden; print("torch_ssbroyden = OK")
    except ImportError:
        try:
            import scimba_torch; print("scimba_torch = OK")
        except ImportError:
            miss.append("torch-ssbroyden (または scimba_torch)")
if miss:
    print("不足:", ", ".join(miss))
    libs = __import__("os").environ.get("LIBS", "")
    pip = {"torch-ssbroyden (または scimba_torch)":
           '"torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git"'}
    names = " ".join(pip.get(m, m) for m in miss)
    print()
    print("  共有環境を汚さずに入れるなら:")
    print(f"    python3 -m pip install --target={libs or '<LIBS>'} {names}")
    print("  共有環境に入れてよいなら:")
    print(f"    python3 -m pip install {names}")
    sys.exit(1)
PY

# ---- データ置き場 ----
# DATA_ROOT を指定すると全ジョブの data_root を上書きする。
# 既定は v2 の親。code_data_orig_paper をそのまま置いてもよいし、その中を指してもよい。
DATA_ROOT=${DATA_ROOT:-}
_droot_arg=""
if [ -n "$DATA_ROOT" ]; then _droot_arg="data_root=$DATA_ROOT"; fi

# データが揃っているか確かめる。無ければ何が足りないかを出して止める。
check_data() {
    root=${DATA_ROOT:-$(cd "$GIMLET/.." && pwd)}
    DATA_DIR=$root
    miss=""
    for f in 01_Burgers/Burgers_000.mat 01_Burgers/Burgers_001.mat \
             02_KS/ks_chaotic.mat \
             03_NS/CFD_Re400.mat 03_NS/Re20_cylinder.mat \
             04_nonNewton/NN_Re400c.mat 04_nonNewton/NN_Re100c.mat; do
        [ -f "$root/$f" ] || miss="$miss $f"
    done
    if [ -n "$miss" ]; then
        echo "=============================================================" >&2
        echo "データが見つかりません。探した場所: $root" >&2
        for f in $miss; do echo "  なし: $f" >&2; done
        echo "" >&2
        echo "  論文のデータ (code_data_orig_paper) をこの構成で置いてください:" >&2
        echo "    <data_root>/01_Burgers/Burgers_000.mat, Burgers_001.mat" >&2
        echo "    <data_root>/02_KS/ks_chaotic.mat" >&2
        echo "    <data_root>/03_NS/CFD_Re400.mat, Re20_cylinder.mat" >&2
        echo "    <data_root>/04_nonNewton/NN_Re400c.mat, NN_Re100c.mat" >&2
        echo "" >&2
        echo "  別の場所にあるなら qsub 時に指定します:" >&2
        echo "    qsub -v DATA_ROOT=/work/gj48/\$(id -un)/.../code_data_orig_paper ..." >&2
        echo "=============================================================" >&2
        return 1
    fi
    # 中身が統一形式（x, t, u / x, y, u, v, p）かどうかも見る。
    # 統一前のファイルだと学習の開始直後に落ちるので、ここで止めた方が早い。
    DATA_ROOT_CHECK=$root python3 - <<'PY' || return 1
import os, sys
from scipy.io import whosmat
root = os.environ["DATA_ROOT_CHECK"]
want = {"01_Burgers/Burgers_000.mat": {"x", "t", "u"},
        "01_Burgers/Burgers_001.mat": {"x", "t", "u"},
        "02_KS/ks_chaotic.mat":       {"x", "t", "u"},
        "03_NS/CFD_Re400.mat":        {"x", "y", "u", "v"},
        "03_NS/Re20_cylinder.mat":    {"x", "y", "u", "v"},
        "04_nonNewton/NN_Re400c.mat": {"x", "y", "u", "v"},
        "04_nonNewton/NN_Re100c.mat": {"x", "y", "u", "v"}}
bad = []
for rel, keys in want.items():
    have = {n for n, _, _ in whosmat(os.path.join(root, rel))}
    if not keys <= have:
        bad.append((rel, sorted(have)))
if bad:
    print("=============================================================", file=sys.stderr)
    print("データが統一前の形式です。次を 1 回流してください（値は変わりません）:", file=sys.stderr)
    print(f"  python3 tools/unify_data_mat.py {root}", file=sys.stderr)
    for rel, have in bad:
        print(f"  {rel}: {have}", file=sys.stderr)
    print("=============================================================", file=sys.stderr)
    sys.exit(1)
PY
    echo "データ   = $root （7 ファイル確認, 形式 OK, $(date +%H:%M:%S)）"
    return 0
}

# ケース名から qstat に出すジョブ名を作る（PBS の -N は 15 文字まで）
job_name() {
    case "$1" in
      burgers)          echo GMburg  ;;
      ks)               echo GMks    ;;
      ns)               echo GMns    ;;
      nonnewton)        echo GMnn    ;;
      rotation)         echo GMrot   ;;
      burgers_apply)    echo GMburgA ;;
      ks_apply)         echo GMksA   ;;
      ns_cylinder)      echo GMcylA  ;;
      nonnewton_apply)  echo GMnnA   ;;
      *)                echo GMmig   ;;
    esac
}

# データ 7 ファイルの一覧（大きさと更新時刻）。
list_data() {
    root=${DATA_DIR:-${DATA_ROOT:-$(cd "$GIMLET/.." && pwd)}}
    for f in 01_Burgers/Burgers_000.mat 01_Burgers/Burgers_001.mat \
             02_KS/ks_chaotic.mat \
             03_NS/CFD_Re400.mat 03_NS/Re20_cylinder.mat \
             04_nonNewton/NN_Re400c.mat 04_nonNewton/NN_Re100c.mat; do
        ls -lL --time-style=+%F\ %T "$root/$f" 2>&1 | sed 's|^|  |'
    done
}

# 学習 1 本を走らせる。run <config> [上書き ...]
run() {
    cfg=$1; shift
    echo "### $(date +%H:%M:%S)  $cfg  $*"
    python3 "GIMLET_${BACKEND}/train.py" --config "$cfg" $_droot_arg "$@"
    echo "### $(date +%H:%M:%S)  end $cfg"
}

# 時間切れで中断していたら同じジョブを投げ直す。resubmit <output_dir> <スクリプト> [qsub の引数 ...]
resubmit() {
    out=$1; script=$2; shift 2
    if [ -f "$GIMLET/$out/INCOMPLETE" ]; then
        echo "=== $out は未完了。$script を再投入します ==="
        ( cd "$PBS_O_WORKDIR" && qsub "$@" "$script" )
    else
        echo "=== $out は完了しました ==="
    fi
}

# 先行ジョブ（学習）の完了を待つ。完了していなければ自分を後ろの時刻に投げ直して抜ける。
#   require_complete <先行の output_dir> <このスクリプト> [qsub の引数 ...]
require_complete() {
    src=$1; script=$2; shift 2
    if [ ! -f "$GIMLET/$src/COMPLETE" ]; then
        when=$(date -d "+30 minutes" +%Y%m%d%H%M.%S 2>/dev/null)
        echo "=== $src がまだ完了していません。30 分後に再試行します ==="
        if [ -n "$when" ]; then
            ( cd "$PBS_O_WORKDIR" && qsub -a "$when" "$@" "$script" )
        else
            ( cd "$PBS_O_WORKDIR" && qsub "$@" "$script" )
        fi
        exit 0
    fi
}
