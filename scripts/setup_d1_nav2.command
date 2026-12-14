#!/usr/bin/env bash
# Run on the Mac. Defaults to noninteractive authentication and sudo.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:---install}
case "$mode" in --check|--install|--authorize) ;; *) echo 'Usage: setup_d1_nav2.command [--check|--install|--authorize]' >&2; exit 2;; esac
vm=${D1_VM:-francis@192.168.64.18}
scratch=$(mktemp -d)
trap 'rm -f "$scratch/ssh.log" "$scratch/master"; rmdir "$scratch" 2>/dev/null || true' EXIT
opts=(-o StrictHostKeyChecking=yes -o ConnectTimeout=6 -o ControlPath="$scratch/master")
key="$HOME/.ssh/d1_nav2"
identity=(-o BatchMode=yes)
if [[ -f "$key" ]]; then identity=(-o BatchMode=yes -i "$key" -o IdentitiesOnly=yes); fi
connect() {
    # A new private socket on each run makes this a real authentication check.
    ssh -v -E "$scratch/ssh.log" "${opts[@]}" "${identity[@]}" \
        -o ControlMaster=yes -o ControlPersist=120 -n "$vm" hostname
}
if ! connect; then
    tail -n 2 "$scratch/ssh.log" >&2
    if ! grep -q 'Permission denied (' "$scratch/ssh.log"; then exit 1; fi
    if [[ "$mode" != --authorize ]]; then
        echo "To enroll a D1 key and continue setup, run this script with --authorize in Mac Terminal." >&2
        exit 1
    fi
    if [[ ! -e "$key" && ! -e "$key.pub" ]]; then
        mkdir -p "$HOME/.ssh"
        ssh-keygen -q -t ed25519 -N '' -C d1-nav2 -f "$key"
    fi
    if [[ ! -f "$key" || ! -f "$key.pub" ]]; then
        echo "Incomplete D1 key pair at $key. Existing files were preserved." >&2
        exit 1
    fi
    echo "Enrolling $key.pub on $vm. Enter the Ubuntu login password in Terminal if requested."
    ssh-copy-id -i "$key.pub" -o StrictHostKeyChecking=yes -o ConnectTimeout=6 \
        -o ControlPath=none "$vm"
    identity=(-o BatchMode=yes -i "$key" -o IdentitiesOnly=yes)
    : > "$scratch/ssh.log"
    if ! connect; then
        tail -n 3 "$scratch/ssh.log" >&2
        echo "The fresh unattended SSH verification failed." >&2
        exit 1
    fi
fi
awk '/Server accepts key:|Authenticated to /{print}' "$scratch/ssh.log"
trap 'ssh "${opts[@]}" -O exit "$vm" >/dev/null 2>&1 || true; rm -f "$scratch/ssh.log" "$scratch/master"; rmdir "$scratch" 2>/dev/null || true' EXIT
if [[ "$mode" == --check ]]; then
    ssh "${opts[@]}" -o BatchMode=yes "$vm" 'if sudo -n true 2>/dev/null; then echo "Unattended sudo check passed."; else echo "Unattended sudo for true is unavailable; package installation may require authorization."; fi'
    exit
fi
stage=$(ssh "${opts[@]}" -o BatchMode=yes "$vm" 'mktemp -d /tmp/d1-nav2.XXXXXXXX')
[[ "$stage" =~ ^/tmp/d1-nav2\.[a-zA-Z0-9]+$ ]]
scp -q "${opts[@]}" -o BatchMode=yes setup_d1_nav2_vm.sh d1_nav2.py "$vm:$stage/"
tty=(-T)
if [[ "$mode" == --authorize ]]; then tty=(-t); fi
logfile=$(mktemp "${PWD%/*}/d1-nav2-install.XXXXXXXX")
echo "Setup log: $logfile"
ssh "${opts[@]}" -o BatchMode=yes "${tty[@]}" "$vm" "bash '$stage/setup_d1_nav2_vm.sh' '$mode'; result=\$?; rm -f '$stage/setup_d1_nav2_vm.sh' '$stage/d1_nav2.py'; rmdir '$stage'; exit \$result" | tee "$logfile"
