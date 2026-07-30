# Third Party Patches

本目录保存本人对第三方依赖的少量适配改动，避免将完整 `third_party/` 目录上传到仓库。

当前补丁：

- `third_party_uav_overrides.patch`

用途：

- 适配 OmniDrones / Isaac 环境中的无人机参数、资源路径和并行仿真兼容逻辑。
- 保留和气动干扰稳定性控制相关的最小 third-party 改动。

使用方式：

```bash
cd /path/to/original/NavRL
git apply /path/to/uav-aero-stability-control/patches/third_party_uav_overrides.patch
```
