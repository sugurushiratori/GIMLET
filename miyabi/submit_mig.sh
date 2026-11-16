#!/bin/sh
# 学習と転送をまとめて投入する。
#
#   sh submit_mig.sh                      短いものは short-mig、長いものは regular-mig
#   sh submit_mig.sh short-mig            短い方のキューを変える
#   sh submit_mig.sh short-mig regular-mig
#
#   転送（*_apply, ns_cylinder）は **-W depend=afterok** で学習にぶら下げる。
#   Miyabi の qsub は -h（保留）を受け付けないため。
#   さらに保険として、転送ジョブ自身も起動時に COMPLETE を確認し、
#   無ければ 30 分後に投げ直す（require_complete）。学習が時間切れで再投入されると
#   afterok が早く発火しうるが、この二段構えで先走らない。
#
#   環境変数:
#     DATA_ROOT=<パス>   データ置き場
#     WITH_ROTATION=1    回転座標系も投入する（既定では投入しない。24 時間かかるため）
#     NO_KS_APPLY=1      KS 転送を投入しない（50 万反復で 8〜9 日かかるため）
set -e
Q=${1:-short-mig}        # 短いケース
QL=${2:-regular-mig}     # 長いケース（ks, rotation, ks_apply）

echo "短いキュー: $Q"
echo "長いキュー: $QL"
if [ -n "$DATA_ROOT" ]; then V="DATA_ROOT=$DATA_ROOT,"; echo "DATA_ROOT: $DATA_ROOT"; else V=""; fi

# 古い出力が残っていると、学習ジョブが「もう終わっている」と判断して即座に終了し、
# 古い重みのまま転送が解放されてしまう。止める。
_left=""
for d in ../paper_burgers ../paper_burgers_apply ../paper_ks ../paper_ks_apply \
         ../paper_ns ../paper_ns_apply_cylinder ../paper_ns_rotation \
         ../paper_nonnewton ../paper_nonnewton_apply; do
    [ -e "$d" ] && _left="$_left $(basename $d)"
done
if [ -n "$_left" ] && [ -z "$FORCE" ]; then
    echo "=============================================================" >&2
    echo "前回の出力が残っています:$_left" >&2
    echo "" >&2
    echo "  そのまま投げると、学習ジョブは checkpoints を読んで「完了済み」と判断し、" >&2
    echo "  数秒で終了して古い重みのまま転送を解放します。" >&2
    echo "" >&2
    echo "  流し直すなら先に消してください:" >&2
    echo "    cd .. && tar czf paper_results_backup.tar.gz paper_* && rm -rf paper_*" >&2
    echo "" >&2
    echo "  続きから再開したい場合だけ FORCE=1 sh submit_mig.sh" >&2
    echo "=============================================================" >&2
    exit 1
fi

sub() {   # sub <queue> <name> <vars>           -> ジョブ ID
    qsub -q "$1" -N "$2" -v "$3" 91_mig.pbs
}
subdep() { # subdep <queue> <name> <vars> <待つジョブID>  -> ジョブ ID
    qsub -q "$1" -N "$2" -v "$3" -W "depend=afterok:$4" 91_mig.pbs
}

# ---- 学習を投げ、その ID に転送をぶら下げる ----
j_bg=$(sub "$Q" GMburg "${V}CASE=burgers")
j_ns=$(sub "$Q" GMns   "${V}CASE=ns")
j_nn=$(sub "$Q" GMnn   "${V}CASE=nonnewton")
echo "学習（短い）: burgers=$j_bg  ns=$j_ns  nonnewton=$j_nn"

j_ba=$(subdep "$Q" GMburgA "${V}CASE=burgers_apply"   "$j_bg")
j_cy=$(subdep "$Q" GMcylA  "${V}CASE=ns_cylinder"     "$j_ns")
j_na=$(subdep "$Q" GMnnA   "${V}CASE=nonnewton_apply" "$j_nn")
echo "転送（待機）: burgers_apply=$j_ba  ns_cylinder=$j_cy  nonnewton_apply=$j_na"

j_ks=$(sub "$QL" GMks "${V}CASE=ks")
echo "学習（長い）: ks=$j_ks"
if [ -z "$NO_KS_APPLY" ]; then
    j_ka=$(subdep "$QL" GMksA "${V}CASE=ks_apply" "$j_ks")
    echo "転送（待機）: ks_apply=$j_ka"
else
    echo "KS 転送は投入しません（NO_KS_APPLY）。ks の完了後に判断してください。"
fi

if [ -n "$WITH_ROTATION" ]; then
    j_rt=$(sub "$QL" GMrot "${V}CASE=rotation")
    echo "回転: $j_rt"
else
    echo "回転は投入しません（24 時間かかるため。WITH_ROTATION=1 で投入）。"
fi

echo
echo "qstat -u \$(whoami) で確認してください。"
echo "転送は学習の正常終了を待ちます（qstat では依存待ちとして出ます）。"
echo "学習が時間切れで再投入された場合も、転送側が COMPLETE を確認して 30 分後に出直します。"
