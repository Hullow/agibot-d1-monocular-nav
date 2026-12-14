#!/usr/bin/env bash
# Guest-side installer for the existing D1 Ubuntu VM. No SDK or motion commands.
set -eo pipefail
cd -- "$(dirname -- "$0")"
. /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 22.04 ]]; then
    echo "Expected Ubuntu 22.04 for ROS Humble; found $PRETTY_NAME." >&2
    exit 1
fi
packages=(ros-humble-ros-base ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-nav2-simple-commander ros-humble-slam-toolbox)
if [[ ${1:-} == --install-packages ]]; then
    [[ $EUID == 0 ]] || exit 1
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    if ! apt-cache show ros-humble-ros-base >/dev/null 2>&1; then
        apt-get install -y --no-remove curl ca-certificates software-properties-common
        add-apt-repository -y universe
        latest=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/ros-infrastructure/ros-apt-source/releases/latest)
        version=${latest##*/}
        [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
        temp=$(mktemp -d)
        trap 'rm -f "$temp/source.deb"; rmdir "$temp"' EXIT
        curl -fLsS "https://github.com/ros-infrastructure/ros-apt-source/releases/download/$version/ros2-apt-source_${version}.jammy_all.deb" -o "$temp/source.deb"
        dpkg -i "$temp/source.deb"
        apt-get update
    fi
    apt-get install -y --no-remove "${packages[@]}"
    exit
fi
printf 'VM %s, %s, %s\n' "$(hostname)" "$PRETTY_NAME" "$(dpkg --print-architecture)"
missing=()
for package in "${packages[@]}"; do
    if [[ $(dpkg-query -W -f='${Status}' "$package" 2>/dev/null) != 'install ok installed' ]]; then
        missing+=("$package")
    fi
done
if (( ${#missing[@]} )); then
    printf 'Packages needed: %s\n' "${missing[*]}"
    if [[ ${1:-} == --authorize ]]; then
        sudo -- bash "$PWD/setup_d1_nav2_vm.sh" --install-packages
    else
        sudo -n -- bash "$PWD/setup_d1_nav2_vm.sh" --install-packages || {
            echo 'Package installation did not complete. If sudo reported that a password is required, rerun with --authorize for one private sudo prompt.' >&2
            exit 1
        }
    fi
fi
source /opt/ros/humble/setup.bash
/usr/bin/python3 -c 'import rclpy, tf2_ros; from nav2_simple_commander.robot_navigator import BasicNavigator'
ros2 pkg prefix nav2_planner
ros2 pkg prefix slam_toolbox
install -d "$HOME/.local/share/d1-nav2"
install -m 755 d1_nav2.py "$HOME/.local/share/d1-nav2/d1_nav2.py"
"$HOME/.local/share/d1-nav2/d1_nav2.py" --help
ip -br -4 addr
ip route get 192.168.234.1 || true
echo 'USB devices:'
if command -v lsusb >/dev/null; then lsusb; fi
echo 'ROS topics and actions in the current domain:'
timeout 12 ros2 topic list -t || true
timeout 12 ros2 action list -t || true
echo 'D1 ROS software installation verified.'
