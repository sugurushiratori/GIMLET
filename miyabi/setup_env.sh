#!/bin/sh
# 共有の PyTorch 環境 ($VENV) はそのまま使い、
# 足りないものだけ自分の領域に重ねて入れる。共有 venv は書き換えない。
#
#   sh miyabi/setup_env.sh
#
# 環境変数で変えられる:
#   BASE_VENV  共有の venv            (既定 /work/<group>/share/venv/torch211)
#   LIBS       追加分の入れ先         (既定 /work/<group>/<user>/pylibs/gimlet)
set -e

GROUP=${GROUP:-gj48}
BASE_VENV=${BASE_VENV:-/work/${GROUP}/share/venv/torch211}
LIBS=${LIBS:-/work/${GROUP}/$(id -un)/pylibs/gimlet}

[ -f "$BASE_VENV/bin/activate" ] || { echo "エラー: $BASE_VENV がありません" >&2; exit 1; }
. "$BASE_VENV/bin/activate"
echo "ベース環境: $BASE_VENV"
python3 -c "import sys; print('python', sys.version.split()[0])"

echo
echo "--- 既にあるもの ---"
MISSING=""
for m in torch numpy scipy omegaconf h5py matplotlib; do
    if python3 -c "import $m" 2>/dev/null; then
        v=$(python3 -c "import $m,sys; print(getattr($m,'__version__','?'))" 2>/dev/null)
        printf "  %-12s %s\n" "$m" "$v"
    else
        printf "  %-12s なし\n" "$m"
        MISSING="$MISSING $m"
    fi
done
if python3 -c "import torch_ssbroyden" 2>/dev/null; then
    echo "  torch_ssbroyden  あり"
    SSB=""
else
    echo "  torch_ssbroyden  なし"
    SSB="yes"
fi

if [ -z "$MISSING" ] && [ -z "$SSB" ]; then
    echo
    echo "追加は不要です。common.sh の VENV をこのままにしてください。"
    exit 0
fi

echo
echo "--- $LIBS に追加で入れる ---"
mkdir -p "$LIBS"
# torch は共有環境のものを使うので --no-deps（--target だと torch まで落としてしまう）
[ -n "$SSB" ] && python3 -m pip install --no-deps --target="$LIBS" --upgrade \
    "torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git"
# 純 Python の小さいものだけ依存ごと入れる
for m in $MISSING; do
    case "$m" in
        torch) echo "  torch が無い環境です。BASE_VENV を見直してください" >&2; exit 1 ;;
        *)     python3 -m pip install --target="$LIBS" --upgrade "$m" ;;
    esac
done

echo
echo "完了。ジョブからは common.sh が自動で PYTHONPATH に足します。"
echo "手元で試すときは:"
echo "  . $BASE_VENV/bin/activate"
echo "  export PYTHONPATH=$LIBS:\$PYTHONPATH"
echo
echo "（共有 venv 自体に入れてよいなら、--target を使わず"
echo "   pip install \"torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git\""
echo "  でも構いません。その場合 LIBS は不要です。）"
