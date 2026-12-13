#!/usr/bin/env bash
# 시나리오를 seed 구간(chunk)씩 이어서 계속 실행한다 (내부적으로 `python -m kcity_intersection.main batch` 반복).
#
#   ./run_scenarios.sh                              # 전체 유형, seed 0부터 10개씩 끝없이 (Ctrl+C 로 중단)
#   ./run_scenarios.sh -s pedestrian_waiting,compound -f 100 -n 20 -c 5     # seed 100~199 만 (20개 x 5 chunk)
#   ./run_scenarios.sh -D                           # 실행하지 않고 어떤 명령이 나가는지만 출력
#   ./run_scenarios.sh -20                          # 무작위 (유형, seed) 20 에피소드를 한 번 실행 (월드는 한 번만 시작)
#   ./run_scenarios.sh -20 -s compound,pedestrian_waiting   # 그 유형들 중에서만 무작위로 20개
#
# 옵션
#   -s 유형[,유형...]   시나리오 유형 (기본 all). 가능: normal signal_violation speeding pedestrian_yield_violation
#                       jaywalking right_turn_violation illegal_parking pedestrian_waiting compound
#   -f 시작 seed        (기본 0)
#   -n chunk 당 seed 수 (기본 10).  chunk 하나 = batch 한 번 = 월드 시작 한 번(카메라를 다시 달아야 할 수 있음)이므로
#                       크게 잡을수록 월드 재시작이 적다.
#   -c chunk 개수       (기본 0 = 끝없이)
#   -d 에피소드 시간(초) (기본: 설정 live.duration_s)
#   -r N                batch 안에서 N 에피소드마다 월드 재시작 (기본 0 = 재시작 안 함)
#   -t 재시도 횟수      에피소드 실패 시 (기본 1)
#   -p 이름 접두어      출력 폴더 outputs/batch_<접두어>_s<시작>-<끝> (기본 run)
#   -N (숫자 그대로)    예: -20 = 무작위 N 에피소드를 한 번 실행하고 끝낸다. 유형은 -s 범위에서 균등, seed 는 0~99999 무작위.
#                       이 모드에서는 -f -n -c 는 무시한다. 결과는 outputs/batch_<접두어>_random_<시각>/ (출력에 뽑힌 목록이 나온다)
#   -S 정수             무작위 추첨 시드 (같은 -N 목록을 다시 뽑고 싶을 때)
#   -D                  dry-run
#
# 이어하기: chunk 마다 폴더 이름이 seed 구간으로 정해지고 --resume 이 항상 켜져 있어서, 같은 명령을 다시 실행하면
#          이미 오류 없이 끝난 에피소드는 건너뛰고 이어서 실행한다 (계획 생성 코드/설정이 바뀌어 plan 해시가 달라졌으면 다시 실행).
# 중단:   Ctrl+C. 에피소드마다 결과가 바로 기록되므로 중간에 멈춰도 안전하다.
# 종료 코드: 0 = 정상 종료, 1 = chunk 가 연속 3번 실패 (서버/연결 문제로 보고 중단), 130 = Ctrl+C.
set -u
cd "$(dirname "$0")"

# `-20` 처럼 숫자만 붙은 옵션은 getopts 가 못 받으므로 먼저 골라낸다.
RAND=0; ARGS=()
for a in "$@"; do
  if [[ "$a" =~ ^-[0-9]+$ ]]; then RAND=${a#-}; else ARGS+=("$a"); fi
done
set -- "${ARGS[@]+"${ARGS[@]}"}"
PICK=""

SCEN=all; FROM=0; N=10; CHUNKS=0; DUR=""; RESTART=0; RETRIES=1; PREFIX=run; DRY=0
while getopts "s:f:n:c:d:r:t:p:S:Dh" o; do
  case "$o" in
    s) SCEN=$OPTARG ;; f) FROM=$OPTARG ;; n) N=$OPTARG ;; c) CHUNKS=$OPTARG ;; d) DUR=$OPTARG ;;
    r) RESTART=$OPTARG ;; t) RETRIES=$OPTARG ;; p) PREFIX=$OPTARG ;; S) PICK=$OPTARG ;; D) DRY=1 ;;
    h|*) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
  esac
done
for v in FROM N CHUNKS RESTART RETRIES; do
  [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "-$v 값은 0 이상의 정수여야 합니다: ${!v}" >&2; exit 2; }
done
[ "$N" -ge 1 ] || { echo "-n 은 1 이상" >&2; exit 2; }

# 이 PC 의 python 은 WindowsApps 별칭이라 동작하지 않을 수 있다 → 실제로 실행되는 인터프리터를 찾는다.
# 단순히 '실행되는' 것이 아니라 이 프로젝트를 import 할 수 있는(numpy 등 설치된) 것만 고른다.
# 예) PowerShell 의 `bash` 는 WSL 이라 리눅스 python3(패키지 없음)이 잡힌다 → 건너뛰고 Windows 의 py.exe/python.exe 를 쓴다.
PY=""; tried=""
for c in py py.exe python3 python python.exe; do
  command -v "$c" >/dev/null 2>&1 || continue
  if "$c" -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >/dev/null 2>&1 \
     && "$c" -c "import kcity_intersection.main" >/dev/null 2>&1; then
    PY=$c; break
  fi
  tried="$tried $c"
done
if [ -z "$PY" ]; then
  echo "이 프로젝트를 실행할 수 있는 python 을 찾지 못했습니다 (시도:${tried:- 없음})." >&2
  echo "  - 패키지 설치:  py -m pip install -r requirements.txt   (WSL 이면 WSL 안에서 pip install -r requirements.txt)" >&2
  echo "  - PowerShell 의 'bash' 는 WSL 입니다. Windows python 을 쓰려면 Git Bash 로 실행하세요:" >&2
  echo "      & \"C:\\Program Files\\Git\\bin\\bash.exe\" ./run_scenarios.sh" >&2
  exit 2
fi
export PYTHONIOENCODING=utf-8

interrupted() { echo; echo "[run_scenarios] 중단됨 — 같은 명령을 다시 실행하면 이어서 진행합니다."; exit 130; }
trap interrupted INT TERM

if [ "$RAND" -gt 0 ]; then
  name="${PREFIX}_random_$(date +%Y%m%d_%H%M%S)"
  cmd=("$PY" -m kcity_intersection.main batch --scenarios "$SCEN" --random "$RAND" --name "$name" --retries "$RETRIES")
  [ -n "$PICK" ] && cmd+=(--pick-seed "$PICK")
  [ -n "$DUR" ] && cmd+=(--duration "$DUR")
  [ "$RESTART" -gt 0 ] && cmd+=(--restart-every "$RESTART")
  echo "[run_scenarios] python=$PY 무작위 ${RAND} 에피소드 (유형=$SCEN)  ->  outputs/batch_${name}"
  if [ "$DRY" -eq 1 ]; then echo "  ${cmd[*]}"; exit 0; fi
  "${cmd[@]}"; rc=$?
  echo "[run_scenarios] 끝 (종료 코드 $rc)"
  exit "$rc"
fi

fail_streak=0; i=0
echo "[run_scenarios] python=$PY 유형=$SCEN seed ${FROM}부터 ${N}개씩 $([ "$CHUNKS" -eq 0 ] && echo '끝없이' || echo "${CHUNKS} chunk")"
while [ "$CHUNKS" -eq 0 ] || [ "$i" -lt "$CHUNKS" ]; do
  a=$((FROM + i * N)); b=$((a + N - 1))
  name="${PREFIX}_s${a}-${b}"
  cmd=("$PY" -m kcity_intersection.main batch --scenarios "$SCEN" --seeds "${a}-${b}" --name "$name"
       --resume --retries "$RETRIES")
  [ -n "$DUR" ] && cmd+=(--duration "$DUR")
  [ "$RESTART" -gt 0 ] && cmd+=(--restart-every "$RESTART")
  echo "[run_scenarios] chunk $((i + 1)): seeds ${a}-${b}  ->  outputs/batch_${name}"
  if [ "$DRY" -eq 1 ]; then
    echo "  ${cmd[*]}"
  else
    "${cmd[@]}"; rc=$?
    if [ "$rc" -eq 0 ]; then
      fail_streak=0
    else
      fail_streak=$((fail_streak + 1))
      echo "[run_scenarios] chunk 종료 코드 $rc (연속 실패 ${fail_streak}/3) — 일부 에피소드 실패는 summary.json 확인" >&2
      [ "$fail_streak" -ge 3 ] && { echo "[run_scenarios] 연속 3 chunk 실패 → 서버/연결 문제로 보고 중단합니다." >&2; exit 1; }
    fi
  fi
  i=$((i + 1))
  [ "$DRY" -eq 1 ] && [ "$CHUNKS" -eq 0 ] && [ "$i" -ge 3 ] && { echo "  ... (dry-run 은 3 chunk 까지만 출력)"; break; }
done
echo "[run_scenarios] 끝: ${i} chunk"
