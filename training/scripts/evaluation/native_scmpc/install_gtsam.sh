#!/usr/bin/env bash
# 只安装到训练目录，避免改变系统或 NavRL 里其他项目的库。
set -euo pipefail
training="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
prefix="$training/logs/gtsam403"
if [[ -e "$prefix/lib/libgtsam.so.4.0.3" && -e "$prefix/lib/libmetis-gtsam.so" ]]; then
    echo "已找到 $prefix"
    exit 0
fi
work="$(mktemp -d)"
git clone --depth 1 --branch 4.0.3 https://github.com/borglab/gtsam.git "$work/gtsam"
test "$(git -C "$work/gtsam" rev-parse HEAD)" = "6425000775da29c93719f37dce3f2de38a0064ec"
# 兼容 Ubuntu 22.04 的 Boost 1.74 和新版 TBB。
/usr/bin/cmake -S "$work/gtsam" -B "$work/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_UNSTABLE=OFF \
    -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_WITH_TBB=OFF -DCMAKE_DISABLE_FIND_PACKAGE_TBB=ON \
    -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_PYTHON=OFF -DGTSAM_BUILD_WRAP=OFF \
    -DGTSAM_BUILD_TYPE_POSTFIXES=OFF -DGTSAM_WITH_EIGEN_MKL=OFF \
    -DCMAKE_CXX_FLAGS="-include limits -include cstdint -include boost/serialization/version.hpp -include boost/serialization/library_version_type.hpp"
/usr/bin/cmake --build "$work/build" -j "${JOBS:-4}" --target install
