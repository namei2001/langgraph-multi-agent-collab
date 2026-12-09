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
| `status-backend.ps1` | 只读诊断：任务状态、看门狗状态、端口监听、`/health`、日志尾部。 |
| `run-backend.cmd` | 任务实际执行的东西：切目录、单实例守卫、日志重定向与滚动、启动 uvicorn。 |
| `run-hidden.vbs` | **无窗口宿主**：两个任务和看门狗都经它启动，消除黑框并透传退出码。 |
| `setup-autostart.cmd` / `remove-autostart.cmd` | `.ps1` 的 ASCII 包装，绕开执行策略限制。 |
| `watchdog-backend.ps1` | **自愈**：每 5 分钟探测一次端口与 `/health`，确认挂了才拉起。 |
| `setup-watchdog.ps1` / `remove-watchdog.ps1` | 注册 / 卸载看门狗任务（与服务任务互不影响）。 |
| `setup-watchdog.cmd` / `remove-watchdog.cmd` | 上两者的 ASCII 包装。 |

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
| 触发 | 用户登录后 `-DelaySeconds`（默认 30 秒）+ 系统唤醒时（电源事件订阅）+ 工作站解锁时；可选 `-IncludeBootTrigger` 追加"系统启动后"（需管理员注册） |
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

### 为什么唤醒用「事件订阅」而不是 `-AtStartup`

本机实测：`New-ScheduledTaskTrigger -AtStartup` 在 `RunLevel=Limited` 的非管理员账户下
注册会失败，报 `Access is denied`（`HRESULT 0x80070005`）。同一账户下 `-AtLogOn`、
`MSFT_TaskSessionStateChangeTrigger`（解锁）和 `MSFT_TaskEventTrigger` 都能正常注册。
逐个触发器单独试过，只有 boot 触发器失败，所以这不是"账号没权限改任务"，而是
**boot 触发器本身需要提权**。

因此默认的唤醒兜底改成订阅电源事件：`System` 日志里
`Microsoft-Windows-Power-Troubleshooter` 的 `EventID=1`——Windows 报告"已从低功耗
状态恢复"时写的那条。任务计划程序 schema 里没有专门的"唤醒后"触发器，这是最接近的
诚实信号，也正是本机 2026-12-04 09:01:58 那次事件的来源。

真要冷启动也覆盖，用管理员 PowerShell 注册一次：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -IncludeBootTrigger
```

## 黑框：为什么任务动作要经 `run-hidden.vbs`

即使后端已经是 `pythonw.exe`，**任务动作本身**仍然会闪一个黑框。原因是 Windows 给
CUI 进程的规则：任务计划程序启动动作时没有控制台，于是系统为新出现的 CUI 子进程
**新分配**一个可见控制台窗口，标题就是那个 exe 的全路径。

实测（2026-12-04，同一 payload `run-backend.cmd 8000`，真实注册任务 + `EnumWindows` 差分）：

| 任务动作 | 新增可见窗口 | `LastTaskResult` |
|---|---|---|
| `cmd.exe /c "run-backend.cmd" 8000` | **3**（`Terminal`、`cmd.exe`、`PseudoConsoleWindow`） | 正常 |
| `powershell.exe -WindowStyle Hidden -Command ...` | **3**（标题是 `powershell.exe`） | 正常 |
| `conhost.exe --headless cmd.exe /c ...` | 0 | **恒为 0，退出码丢失** |
| `wscript.exe //B //nologo run-hidden.vbs "run-backend.cmd" 8000` | **0** | **正确透传** |

所以这里有一个反直觉的结论：**`-WindowStyle Hidden` 并不能消除黑框**。它隐藏的是
powershell 自己的宿主窗口，而新控制台是系统为 CUI 子进程分配的，和 `-WindowStyle`
无关。`powershell.exe`、`cmd.exe`、`python.exe` 都是 CUI 映像，谁当动作宿主谁弹窗。

`wscript.exe` 是 **WINDOWS_GUI** 映像，从它启动的子进程不继承任何控制台，所以什么都
不会画出来。`run-hidden.vbs` 用 `WScript.Shell.Run(command, 0, True)` 启动目标
（`0` = 隐藏窗口，`True` = 同步等待），再把子进程退出码原样 `WScript.Quit` 出去——
这一点很关键：早期 `run-backend.cmd` 曾经因为 `set "CODE=%ERRORLEVEL%"` 被并进重定向
目标，导致 `launcher.log` 里 `code` 永远是空，失败被吞掉了。宿主不能再重复那次错误。

三个入口共用同一份宿主：

* 主任务动作 → `wscript //B //nologo run-hidden.vbs "run-backend.cmd" <port>`
* 看门狗任务动作 → `wscript //B //nologo run-hidden.vbs "powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "watchdog-backend.ps1" ...`
* 看门狗自己拉起后端 → `Start-Process wscript.exe //B //nologo run-hidden.vbs "run-backend.cmd" <port>`

**`//B` 不是可选项**。不带它时，脚本里任何运行时错误（最常见的是目标文件被改名或删除）
都会让 Windows Script Host 弹出一个 `#32770 Windows Script Host` **模态框**并等待点击，
于是进程永不退出、任务状态永远停在 `Running`，而 `IgnoreNew` 会让后续每一次唤醒/解锁
触发都被静默丢弃。实测：缺目标 + `//nologo` → 进程存活且有模态框；同命令加 `//B` →
立即退出（缺目标时 `exit 2`）；正常路径的退出码仍然原样透传（`exit /b 7` → 7）。
`run-hidden.vbs` 内部再用 `On Error Resume Next` 兜一层，保证"启动失败"始终表现为一个
退出码而不是一个对话框。

**参数引号**：宿主给**每一个**参数单独加一对引号（`Chr(34)`），所以路径里有空格也不会
断开。用 `Chr(34)` 而不是把 `"` 直接写进 VBS 字符串，是因为 VBS 里连续引号的转义极易
写错，而写错的表现是参数被合并、任务静默跑错命令。

**验证方法**（改完动作后至少跑一次）：

```powershell
# 触发任务，同时用 EnumWindows 数可见控制台窗口；期望「新增 0」
Start-ScheduledTask -TaskName LangGraphCollabBackend
# 然后
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1
```

## 进程宿主：pythonw.exe 与「脱离交互式控制台」

启动器用 `.venv\Scripts\pythonw.exe` 起后端，而不是 `python.exe`。

**为什么**：`python.exe` 是 WINDOWS_CUI 映像，会附着到 `run-backend.cmd` 的控制台。
控制台被回收时（注销、切换会话、远程会话断开、控制台宿主结束），Windows 给整个控制台
进程列表发 `CTRL_CLOSE_EVENT`，后端随之以 `0xC000013A`（`STATUS_CONTROL_C_EXIT`）退出。
本机 2026-12-04 09:02:29 那次任务就是死在这个码上：`backend.err.log` 里只有完整的
uvicorn 启动序列、没有任何 `Shutting down`，`launcher.log` 里连 `backend exited, code=`
都没写出来——进程是被连带杀掉的，不是自己退出的。

`pythonw.exe` 是 WINDOWS_GUI 映像，**不加入**父进程的控制台进程列表，因此收不到
`CTRL_CLOSE_EVENT`，控制台回收不会再波及它。

**代价（必须知道）**：没有控制台就没有 Ctrl+C，也就没有优雅关闭路径。停止只能硬停：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

**行为变化（实测）**：改成 pythonw 宿主后，`Stop-ScheduledTask` 只结束任务的
`cmd.exe` 实例，**不再**连带结束后端 —— 本机实测 `Stop-ScheduledTask` 之后
`PID` 不变、`/health` 仍返回 `healthy`。这是脱离控制台的直接结果（后端不在那张
控制台进程表里），不是 bug；要停服务必须用 `-StopProcess`，或直接
`Stop-Process -Id <pid 文件里的 PID>`。

硬停不会损坏状态：账本按行追加并 flush，SQLite 走 WAL（`checkpoints.db` 实测
`PRAGMA integrity_check` 返回 `ok`）。

**日志**：重定向由 cmd 做，`1>>`/`2>>` 对 GUI 子系统子进程同样生效，路径和格式都没变；
只是必须带 `PYTHONUNBUFFERED=1`，否则输出会卡在块缓冲里直到进程退出。

**回退**：`.venv\Scripts\pythonw.exe` 不存在时，启动器自动退回 `python.exe` 并在
`launcher.log` 记一条 WARN。那种情况下后端会重新变成「console-bound」，控制台回收
照样能杀它——这是有意的降级，不静默。

**pid 文件**：启动器会把 `BACKEND_PID_FILE=<backend>\logs\backend.pid` 传给 `start.py`，
由后端自己把 PID 写进去（退出时只在内容仍是自己 PID 时删除）。`status-backend.ps1`
会同时显示「监听 PID」和「pid 文件 PID」，不一致时给黄色提示——这样能分辨「文件是上次
硬停的残留」和「端口被别的进程占了」。

## 日志

| 路径 | 内容 |
|---|---|
| `logs\backend.out.log` | uvicorn 访问日志 + `start.py` 启动横幅 |
| `logs\backend.err.log` | uvicorn 错误流 |
| `logs\launcher.log` | 启动器自己的判断（跳过 / 启动 / 退出码） |
| `logs\lifecycle.jsonl` | **机器可读的生死簿**：谁在什么时候拉起 / 退出 / 崩溃 / 被自愈救活 |
| `logs\watchdog.log` | 看门狗每轮探测做了什么、为什么没拉起 |
| `logs\watchdog-state.json` | 看门狗的持久状态（连续失败数、退避、是否熔断） |

计划任务下**没有控制台**，启动器直接 `echo` 会丢，所以一律追加到文件。单文件超 10MB
自动滚成 `*.log.1`（保留一份）。

读日志必须带 `-Encoding UTF8`，否则 PowerShell 5.1 按 ANSI 解码，中文变乱码：

```powershell
Get-Content logs\launcher.log   -Encoding UTF8 -Tail 20
Get-Content logs\backend.err.log -Encoding UTF8 -Tail 40
```

### 生命周期日志 `lifecycle.jsonl`

三份文本日志各自的代码页和格式都不同（cmd 是 OEM、uvicorn 是 UTF-8、时间戳没有时区），
跨文件对齐时间既费劲又不可靠。`lifecycle.jsonl` 是**纯 ASCII 单行 JSON**，一行一个事件：

```json
{"ts":"2026-12-04T10:45:12+08:00","source":"launcher","event":"launch","pid":null,"port":8000,"code":null,"detail":"exe=.venv\\Scripts\\pythonw.exe"}
{"ts":"2026-12-04T10:45:19+08:00","source":"start","event":"boot","pid":7084,"port":8000,"code":null,"detail":"python=3.13.14"}
{"ts":"2026-12-04T11:05:00+08:00","source":"watchdog","event":"restart_succeeded","pid":9120,"port":8000,"code":null,"detail":"health recovered after 41s"}
```

- `source`：`launcher`（`run-backend.cmd`）/ `start`（`start.py`）/ `watchdog`。
- `event`：`launch` `exit` `skip` `boot` `crash` `shutdown` `recovered` `health_unreachable`
  `restart_launching` `restart_succeeded` `restart_failed` `launch_failed` `suspended`
  `restart_suppressed_backoff` `restart_suppressed_suspended` `restart_skipped_port_taken`。
- `crash` 用 `except BaseException` 记录，所以 `SystemExit` / `KeyboardInterrupt` 也留痕；
  正常退出是 `shutdown`。**只看到 `boot` 而既无 `shutdown` 也无 `crash`，就是被硬杀的。**

```powershell
# 今天谁拉起 / 干掉了后端
Get-Content logs\lifecycle.jsonl | Select-String '"event":"(launch|exit|crash|restart_succeeded)"'
```

## 自愈：看门狗与三重防重入

`\LangGraphCollabWatchdog` 每 5 分钟跑一轮 `watchdog-backend.ps1`。它只做一件事：
**确认后端真的挂了，再拉起；挂不到就不动。**

每轮流程：

1. 拿 `logs\watchdog.lock` 的**独占锁**（`FileShare::None`）。拿不到说明上一轮还没结束 → `exit 2`。
2. 探测：`TcpClient` 连 `127.0.0.1:<port>`（1 秒）+ `GET /health`（3 秒）。
3. 三个分支：
   - **健康** → 清零 `consecutiveFailures`、解除熔断，必要时记 `recovered`。
   - **端口在听但 `/health` 不通** → 只记 `health_unreachable` 并告警，**绝不杀进程**。
     进程可能正在长任务或 GC 里，杀掉是运维判断，脚本不该替人做。
   - **端口空闲** → 走下面的三重闸。
4. 三重闸（缺一个就会变成重启风暴）：
   - **冷却**：距上次拉起至少 `-CooldownMinutes`（默认 3 分钟）。
   - **退避**：连续失败按 `2 → 5 → 10 → 20 → 30` 分钟阶梯拉长间隔。
   - **熔断**：连续 `-FailureThreshold`（默认 5）次拉起后仍不健康 → `suspended`，
     之后只探测不拉起，直到某次探测到健康才自动复位。
5. 二次确认端口仍空闲（防探测后到拉起之间的竞态），再 `Start-Process cmd.exe /c run-backend.cmd <port>`，
   然后轮询 `/health` 最多 `-StartWaitSeconds`（默认 60 秒）判定这次拉起成不成功。

看门狗**不会**杀进程、不会改代码、不会碰 `lg-accept-*` 线程数据，也无法绕过启动器的单实例守卫：
它拉起的仍然是 `run-backend.cmd`，端口被占时那条路径会记 `skip` 并 `exit 0`。

```powershell
# 注册 / 卸载看门狗（与主任务互不影响：撤掉安全网不会把服务切了）
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-watchdog.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-watchdog.ps1

# 手动跑一轮（看它现在怎么想）
powershell -NoProfile -ExecutionPolicy Bypass -File service\watchdog-backend.ps1 -IgnoreCooldown
Get-Content logs\watchdog-state.json -Encoding UTF8
```

## 可观测性：任务计划程序自己的日志

`Microsoft-Windows-TaskScheduler/Operational` 通道**默认是关闭的**（本机实测
`IsEnabled=False`、`RecordCount` 为空、`.evtx` 文件从未创建）。关闭时任务「几点触发、
为什么没跑、退出码多少」只能靠 `launcher.log` 猜。

启用需要**管理员**权限（当前账户对通道只有读/写事件权、没有改配置权）：

```powershell
# 在管理员 PowerShell 里执行
wevtutil sl "Microsoft-Windows-TaskScheduler/Operational" /e:true
```

- **日志量**：Circular 模式、默认上限 10 MB。任务触发器是「登录 + 启动 + 解锁」，
  加上看门狗每天 288 轮，保守估计 **0.4–0.9 MB/天**，10 MB 约能存 1–3 周历史，
  超出后按环形覆盖，不会无限增长。要留更久可先 `wevtutil sl ... /ms:33554432`（32 MB）。
- **启用后怎么核查**：

```powershell
wevtutil gl "Microsoft-Windows-TaskScheduler/Operational"   # enabled: true
Get-WinEvent -LogName "Microsoft-Windows-TaskScheduler/Operational" -MaxEvents 20 |
  Where-Object { $_.Message -like '*LangGraphCollab*' } |
  Select-Object TimeCreated, Id, LevelDisplayName, Message
```

  关心的 Event ID：`100` 任务已启动、`102` 已完成、`103` 请求被忽略（`IgnoreNew` 生效）、
  `111` 任务终止、`201` 动作完成、`202` 动作失败、`203` 动作失败并重启。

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
2. **`.cmd` 必须 CRLF 换行。** 这条不是风格偏好，是 bug 修复：2026-12-04 报出的
   `The system cannot find the batch label specified - rotate` 就是 LF-only 导致的。
   cmd.exe 按字节偏移找 `:label`，裸 LF 会让偏移错位（实测：同一份文件 LF 必失败、
   转 CRLF 立刻正常；再叠加较长命令行或较大文件体积时必现）。裸 LF 是必要前提，
   最小短行样例反而复现不了，所以"LF 有时没事"不是可以退回 LF 的理由。
   `test_service_scripts.py::test_cmd_scripts_use_crlf` 会钉死这一条。
3. **`.ps1` 必须带 UTF-8 BOM。** Windows PowerShell 5.1 把无 BOM 文件当 ANSI 读，
   中文注释会导致解析失败，报 `表达式或语句中包含意外的标记"}"`。
4. **`.vbs` 必须纯 ASCII、无 BOM、CRLF。** wscript 同样按 ANSI 读，而且这份宿主里
   没有任何中文的必要。

检查换行符（裸 LF 计数必须是 0）：

```powershell
foreach ($f in Get-ChildItem service\*.cmd) {
    $b = [IO.File]::ReadAllBytes($f)
    $lf = ($b | Where-Object { $_ -eq 10 }).Count
    $crlf = 0; for ($i = 1; $i -lt $b.Length; $i++) { if ($b[$i] -eq 10 -and $b[$i-1] -eq 13) { $crlf++ } }
    "{0}: CRLF={1} bareLF={2}" -f $f.Name, $crlf, ($lf - $crlf)
}
```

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
| `87` | `run-hidden.vbs` 被调用时没给任何参数（动作定义被改坏了） |
| `267009` / `0x41301` | 任务实例正在运行 |
| `267011` | 注册后还没运行过 |
| `3221225786` / `0xC000013A` | 进程被 Ctrl-C 或控制台关闭终止 |
| `267014` | 被用户终止 |
| `2147942402` / `0x80070002` | 找不到文件（启动器路径被移动，重跑 setup） |
| `2147943712` | 执行时间超限 |

常见故障：

| 现象 | 原因 | 处置 |
|---|---|---|
| 每次启动都闪一个黑框 | 任务动作直连了 `cmd.exe` 或 `powershell.exe`（都是 CUI） | 重跑 `setup-autostart.ps1` / `setup-watchdog.ps1`，动作必须经 `run-hidden.vbs` |
| 任务永远停在 `Running`、桌面上有个 `Windows Script Host` 报错框 | 宿主调用缺 `//B`，WSH 弹模态框并挂住 | 三处调用点都加 `//B`；`run-hidden.vbs` 内部已有 `On Error Resume Next` 兜底 |
| `The system cannot find the batch label specified - rotate` | `.cmd` 被存成了 LF-only | 转 CRLF（见「为什么要这些编码约束」） |
| `/health` 连不上、任务 Ready | 触发未满足（未登录/延迟未到），或被守卫跳过 | 看 `launcher.log`；`Start-ScheduledTask` 手动触发 |
| `models_ready=false` | `.env` 缺失或键为空 | 从 `.env.example` 复制填键，再 Stop/Start 任务 |
| `backend.err.log` 出现 `error while attempting to bind` | 端口被别的进程抢着占了（守卫只防"已监听"，不防抢跑） | `Get-NetTCPConnection` 找到并处理，或换 `-Port` |
| 任务 `LastTaskResult=0x2` | 找不到启动器（目录被移动） | 重跑 `setup-autostart.ps1` 用新路径重写 |
| 脚本报 `意外的标记"}"` | `.ps1` 丢了 UTF-8 BOM | 按上文检查并补 BOM |
