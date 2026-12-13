#!/bin/bash
# Rebuild the WindowServer shader corpus from this Mac's own files (offline, read-only):
#   system .metallib (SkyLight = WindowServer, CoreDisplay, QuartzCore = CoreAnimation)
#   -> AIR per function (tools/metallib.py) -> Apple's Intel compiler for Ice Lake
#   (build/airc/airc; function-constant shaders twice: all constants 0 and all 1)
#   -> Gen11 kernels re/kernels/ws/*.krn (tools/igcreply.py).
# Usage: tools/airc/build_ws_corpus.sh            (then tools/xlat/run_corpus.sh translates/validates)
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
PY=python3
AIRC=build/airc/airc
[ -x "$AIRC" ] || clang++ -std=c++17 -O1 -g -arch x86_64 tools/airc/airc.cpp -o "$AIRC" || exit 1

LIBS=(
  "skylight:/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/Resources/SkyLightShaders.air64.metallib"
  "coredisplay:/System/Library/Frameworks/CoreDisplay.framework/Versions/A/Resources/default.metallib"
  "quartzcore:/System/Library/Frameworks/QuartzCore.framework/Versions/A/Resources/default.metallib"
)
mkdir -p re/air/out
rm -f re/air/out/*.reply
rm -rf re/kernels/ws
ok=0; fail=0
for e in "${LIBS[@]}"; do
  tag=${e%%:*}; lib=${e#*:}
  $PY tools/metallib.py extract "$lib" "re/air/$tag" > /dev/null || exit 1
  while IFS=$'\t' read -r file type; do
    case $type in vertex) st=--vertex;; fragment) st=--fragment;; kernel) st=--compute;; *) continue;; esac
    stem=${tag}_${file%.bc}
    # shaders with function constants: compile both extreme variants, plus the unspecialized
    # module when Apple's compiler accepts it (only some vertex shaders; kept because it contains
    # code the specialized variants don't, e.g. a dead stub after the EOT)
    if grep -q -a MTL_FC_INIT "re/air/$tag/$file"; then variants="all0 all1 nofc"; else variants="-"; fi
    for v in $variants; do
      out=re/air/out/$stem.reply; args=()
      case $v in
        all0|all1) out=re/air/out/${stem}_$v.reply; args=(--fc "$v");;
        nofc) out=re/air/out/${stem}_nofc.reply;;
      esac
      # 60 s watchdog: a bad input can make libigc spin forever
      if perl -e 'alarm 60; exec @ARGV' "$AIRC" ${args[@]+"${args[@]}"} $st "re/air/$tag/$file" "$out" > /dev/null 2>&1; then ok=$((ok+1))
      elif [ "$v" != nofc ]; then fail=$((fail+1)); echo "compile FAIL: $tag $file $v"; fi
    done
  done < <($PY -c "import json,sys; [print(f['file']+'\t'+f['type']) for f in json.load(open(sys.argv[1]))['functions']]" "re/air/$tag/index.json")
done
for r in re/air/out/*.reply; do $PY tools/igcreply.py "$r" re/kernels/ws > /dev/null || echo "extract FAIL: $r"; done
echo "compiled $ok (failed $fail) -> $(ls re/kernels/ws | wc -l | tr -d ' ') kernels in re/kernels/ws"
