# 登录自启动（Windows 任务计划程序）

让后端在**用户登录后自动监听 `http://127.0.0.1:8000`**，不需要保持一个终端窗口。

不用会话内的后台 job：那种进程会随会话/终端关闭被回收，服务就跟着 down。任务计划程序
托管的进程属于系统，关掉终端也照跑。

## 快速开始

```powershell
# 1) 先确认虚拟环境和密钥就位
.\.venv\Scripts\python.exe -m pytest -q
#    密钥放 backend\.env（从 .env.example 复制），不要写进任何脚本

# 2) 注册任务并立即启动、等待 /health 就绪
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -StartNow

# 3) 看状态（任务 / 端口 / health / 日志，一屏看完）
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1
```

参数全部可选：

| 参数 | 默认 | 说明 |
|---|---|---|
| `-Port` | `8000` | 监听端口。改了要同步改插件 endpoint（`dslg-plugin/cordis.patch.yml`）。 |
| `-TaskName` | `LangGraphCollabBackend` | 计划任务名。同名任务会被覆盖。 |
| `-DelaySeconds` | `30` | 登录后延迟多少秒启动，避开登录瞬间的磁盘/杀软争抢。 |
| `-StartNow` | 关 | 注册完立刻启动，并轮询 `/health` 最多 60 秒。 |
| `-Force` | 关 | 静默覆盖已存在的同名任务。 |

也可以直接用 `.cmd` 包装（双击也行，内部会带 `-ExecutionPolicy Bypass`）：

```powershell
service\setup-autostart.cmd -StartNow
service\remove-autostart.cmd -StopProcess
```

## 目录里有什么

| 文件 | 作用 |
|---|---|
| `setup-autostart.ps1` | **入口**：注册（或覆盖）登录自启动任务。 |
| `remove-autostart.ps1` | **入口**：删除任务；加 `-StopProcess` 顺带停掉监听进程。 |
| `status-backend.ps1` | 只读诊断：任务状态、端口监听、`/health`、日志尾部。 |
| `run-backend.cmd` | 任务实际执行的东西：切目录、单实例守卫、日志重定向与滚动、启动 uvicorn。 |
| `setup-autostart.cmd` / `remove-autostart.cmd` | `.ps1` 的 ASCII 包装，绕开执行策略限制。 |

所有路径都由脚本自身位置推导（`$PSScriptRoot` / `%~dp0`）：仓库克隆到任何盘符、任何
目录名都能用，**没有写死的盘符或用户名**。

## 常用命令

把 `<CHECKOUT>` 换成你自己的仓库根目录。

```powershell
# 注册 / 重注册（幂等）
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1

# 换端口 + 换任务名，用来在不碰生产的端口上试验
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -Port 8099 -TaskName MyBackendProbe -StartNow

# 手动启动 / 停止（不卸载任务）
Start-ScheduledTask -TaskName LangGraphCollabBackend
Stop-ScheduledTask  -TaskName LangGraphCollabBackend

# 只删任务，服务继续跑
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1

# 删任务并停掉服务
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

`Stop-ScheduledTask` 只会结束任务实例；如果后端是**手工**起的、不属于这个任务，
要停得用 `-StopProcess`（它按端口找进程）。

## 任务实际配置

| 项 | 值 |
|---|---|
| 任务名 | `LangGraphCollabBackend`（`-TaskName` 可改） |
| 触发 | 用户登录时，延迟 `-DelaySeconds`（默认 30 秒） |
| 动作 | `%SystemRoot%\System32\cmd.exe /c "<repo>\backend\service\run-backend.cmd" <port>` |
| 起始于 | `<repo>\backend` |
| 运行身份 | 当前用户，`RunLevel=Limited` |
| 多实例策略 | `IgnoreNew` |
| 失败重启 | 3 次，间隔 1 分钟 |
| 执行时限 | `PT0S`（不限时） |
| 电池 | 允许在电池上启动、转电池不停 |
| 空闲 | `StopOnIdleEnd=false` |

`RunLevel=Limited` 是为了让**非管理员账号也能注册**——`Highest` 需要在注册时提权。
这个服务只需要绑定 `127.0.0.1` 的高位端口，不需要管理员权限。

`ExecutionTimeLimit=PT0S` 很关键：任务计划程序默认 3 天执行时限，到点直接把长期运行
的服务杀掉。同理 `StopOnIdleEnd=false` 覆盖默认的 `true`（机器空闲时可能被停）。

## 日志

| 路径 | 内容 |
|---|---|
| `logs\backend.out.log` | uvicorn 访问日志 + `start.py` 启动横幅 |
| `logs\backend.err.log` | uvicorn 错误流 |
| `logs\launcher.log` | 启动器自己的判断（跳过 / 启动 / 退出码） |

计划任务下**没有控制台**，启动器直接 `echo` 会丢，所以一律追加到文件。单文件超 10MB
自动滚成 `*.log.1`（保留一份）。

读日志必须带 `-Encoding UTF8`，否则 PowerShell 5.1 按 ANSI 解码，中文变乱码：

```powershell
Get-Content logs\launcher.log   -Encoding UTF8 -Tail 20
Get-Content logs\backend.err.log -Encoding UTF8 -Tail 40
```

## 单实例守卫

`run-backend.cmd` 启动前先探测端口：

- 已有监听 → 记 `port <n> already listening, skip launch` 到 `launcher.log`，`exit 0`（**不算失败**）。
- 端口空闲 → 正常拉起。

为什么两层都要：任务的 `MultipleInstances=IgnoreNew` 只覆盖「任务实例还在 Running 时被重复触发」。
如果服务是手工起的、或上次留下孤儿进程，任务照样会再拉一个，第二个进程在 `bind` 时失败，
日志里多一段看不懂的报错。守卫把这些都挡在前面。

## `.env` 是怎么加载的

密钥只存在于 `backend\.env`（已 gitignore，`.env.example` 入库作模板），所有脚本都不含密钥。

`start.py` 第一件事就是 `env_file.load_env_file()`，用 `Path(__file__).parent / ".env"`
定位（**与工作目录无关**），注入进程环境后打印 `已从 .env 载入 N 个变量：<键名>` ——
只打印键名，不打印值。

- 进程环境里已有的变量优先于文件（`override=False`），外部 `set` 的键不会被覆盖。
- `.env` 缺失不阻止启动：`/health` 返回 `models_ready=false` 并列出 `models_unavailable`。

任务把「起始于」设成 `backend` 目录，主要是为了日志的相对路径和 `start.py` 的相对调用，
`.env` 本身的定位并不依赖它。

## 为什么要这些编码约束

两个在 Windows 上真实踩过的坑，已由 `test_service_scripts.py` 固化成测试：

1. **`.cmd` 必须纯 ASCII。** cmd.exe 按 OEM 代码页解析 `.cmd`，UTF-8 中文会变乱码，
   甚至把命令行拆断（实测报 `'xx' is not recognized`）。中文只放 `.ps1` 和 Markdown。
2. **`.ps1` 必须带 UTF-8 BOM。** Windows PowerShell 5.1 把无 BOM 文件当 ANSI 读，
   中文注释会导致解析失败，报 `表达式或语句中包含意外的标记"}"`。

检查 BOM：

```powershell
$p = 'service\setup-autostart.ps1'
[IO.File]::ReadAllBytes($p)[0..2] -join ','   # 必须是 239,187,191
```

某些编辑器保存会丢 BOM，丢了按上面文件里的方式补回：

```powershell
$enc = New-Object System.Text.UTF8Encoding($true)
[IO.File]::WriteAllText($p, [IO.File]::ReadAllText($p, [Text.UTF8Encoding]::new($false)), $enc)
```

另外本机 `Get-ExecutionPolicy -List` 可能五个 Scope 全是 `Undefined`（等价 Restricted），
所以计划任务的动作必须是 `.cmd`（不受该策略约束），文档里调 `.ps1` 一律显式加
`-ExecutionPolicy Bypass -File`，不去改机器全局策略（那需要管理员）。

## 排查

```powershell
# 任务上次结果
Get-ScheduledTaskInfo -TaskName LangGraphCollabBackend | Select LastRunTime, LastTaskResult

# 任务完整 XML（确认工作目录、触发、设置）
Export-ScheduledTask -TaskName LangGraphCollabBackend

# 谁在占端口
Get-NetTCPConnection -LocalPort 8000 -State Listen |
    ForEach-Object { Get-Process -Id $_.OwningProcess }

# 启动器为什么没起 / 服务起不来的真实报错
Get-Content logs\launcher.log     -Encoding UTF8 -Tail 20
Get-Content logs\backend.err.log -Encoding UTF8 -Tail 40
```

`LastTaskResult` 常见值：

| 值 | 含义 |
|---|---|
| `0` | 成功（启动器正常退出；通常意味着守卫跳过了启动） |
| `267009` / `0x41301` | 任务实例正在运行 |
| `267011` | 注册后还没运行过 |
| `3221225786` / `0xC000013A` | 进程被 Ctrl-C 或控制台关闭终止 |
| `267014` | 被用户终止 |
| `2147942402` / `0x80070002` | 找不到文件（启动器路径被移动，重跑 setup） |
| `2147943712` | 执行时间超限 |

常见故障：

| 现象 | 原因 | 处置 |
|---|---|---|
| `/health` 连不上、任务 Ready | 触发未满足（未登录/延迟未到），或被守卫跳过 | 看 `launcher.log`；`Start-ScheduledTask` 手动触发 |
| `models_ready=false` | `.env` 缺失或键为空 | 从 `.env.example` 复制填键，再 Stop/Start 任务 |
| `backend.err.log` 出现 `error while attempting to bind` | 端口被别的进程抢着占了（守卫只防"已监听"，不防抢跑） | `Get-NetTCPConnection` 找到并处理，或换 `-Port` |
| 任务 `LastTaskResult=0x2` | 找不到启动器（目录被移动） | 重跑 `setup-autostart.ps1` 用新路径重写 |
| 脚本报 `意外的标记"}"` | `.ps1` 丢了 UTF-8 BOM | 按上文检查并补 BOM |
