#!/usr/bin/env bash
# Prepare Python only. Dataset and upstream source downloads are separate.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash setup.sh [--no-data | --data-dir DIR] [--cpu | --cuda]

  --no-data       Create .venv-no-data without looking for datasets (default).
  --data-dir DIR  Create .venv and link local OGBench archives into it.
  --cpu           Install the CPU requirements (default).
  --cuda          Install CUDA 12 dependencies for training on Linux.

Both environments use the OGBench code bundled in HRP. Set PYTHON to
choose a Python 3.12 executable. Run from the repository root.
EOF
}

fail() { echo "$*" >&2; exit 2; }
root=$(cd "$(dirname "$0")" && pwd -P)
python=${PYTHON:-python3.12}
mode=
backend=
data=
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --no-data|--data-dir)
            [[ -z "$mode" ]] || fail "Choose one data mode."
            mode=$1
            if [[ "$mode" == --data-dir ]]; then
                [[ $# -ge 2 && -d "$2" ]] || fail "Pass an existing directory after --data-dir."
                data=$(cd "$2" && pwd -P)
                archives=("$data"/*-v0.npz)
                [[ -f "${archives[0]}" ]] || fail "No OGBench training archives (*-v0.npz) in $data"
                shift
            fi ;;
        --cpu|--cuda)
            [[ -z "$backend" ]] || fail "Choose one backend."
            backend=$1 ;;
        *) usage >&2; fail "Unknown argument: $1" ;;
    esac
    shift
done

name=.venv-no-data
[[ -z "$data" ]] || name=.venv
env_dir="$root/$name"
req=(-r "$root/retrieval_study/cuda_5090/requirements-cpu.txt")
if [[ "$backend" == --cuda ]]; then
    [[ $(uname -s) == Linux ]] || fail "CUDA training requires Linux. Use --cpu here."
    req+=(-r "$root/retrieval_study/hiql_1m/requirements.txt")
fi

unset PYTHONHOME PYTHONPATH
if [[ ! -e "$env_dir" ]]; then
    "$python" -I -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Use Python 3.12")'
    "$python" -I -m venv "$env_dir"
fi
py="$env_dir/bin/python"
[[ ! -L "$env_dir" && -f "$env_dir/pyvenv.cfg" && -x "$py" ]] || fail "Invalid venv at $env_dir"
"$py" -I -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 12) else "Expected an isolated Python 3.12 environment")'
"$py" -I -m pip install --disable-pip-version-check "${req[@]}"
"$py" -I -m pip check
"$py" -I - "$root" "$data" <<'PY'
import sys
import sysconfig
from pathlib import Path

hrp = Path(sys.argv[1]) / "HRP"
pth = Path(sysconfig.get_path("purelib")) / "hrmrl.pth"
pth.write_text(f"{hrp}\n{hrp / 'impls'}\n")
if sys.argv[2]:
    # CoGHP writes its inventory beside the archives. Keep it out of the source folder.
    target = Path(sys.prefix) / "ogbench-data"
    if target.is_symlink():
        raise SystemExit(f"Expected a local directory at {target}")
    target.mkdir(exist_ok=True)
    files = sorted(p for p in Path(sys.argv[2]).glob("*.npz")
                   if p.is_file() and p.name.endswith(("-v0.npz", "-v0-val.npz")))
    for src in files:
        link = target / src.name
        if link.is_symlink() or link.exists():
            if link.resolve() != src.resolve():
                raise SystemExit(f"Refusing to replace an existing dataset at {link}")
        else:
            link.symlink_to(src)
    print(f"Linked {len(files)} local archives. Pass $VIRTUAL_ENV/ogbench-data to the runner.")
PY
JAX_PLATFORMS=cpu MUJOCO_GL=disable "$py" -I - "$root" <<'PY'
from pathlib import Path
import sys
import ogbench
from agents.coghp import CoGHPAgent
from agents.navigation import NavigationAgent
if Path(ogbench.__file__).resolve() != Path(sys.argv[1]) / "HRP/ogbench/__init__.py":
    raise SystemExit("A different OGBench installation is shadowing the bundled copy.")
print("Bundled OGBench, CoGHP and HRM imports passed.")
PY
echo "Activate from the repository root with source $name/bin/activate"
