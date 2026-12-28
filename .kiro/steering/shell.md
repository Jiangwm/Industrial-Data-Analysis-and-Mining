# 命令行环境

本机命令一律在 PowerShell 7（`pwsh`，7.7.1，`C:\Program Files\PowerShell\7\pwsh.exe`）中执行，不要用 Windows PowerShell 5.1。派生子代理时，把这条要求写进子代理的提示词。

Kiro 的命令工具会自动选用这份 zip 安装的 PowerShell 7。商店版和 winget 装的 MSIX 版只有应用执行别名，Kiro 识别不了；所以不要删掉 `C:\Program Files\PowerShell\7\`，否则会退回 5.1。

- 先确认版本：`$PSVersionTable.PSVersion.Major` 应为 7。如果命令工具仍在 5.1 中运行，用 `pwsh -NoProfile -Command '<命令>'` 或 `pwsh -NoProfile -File <脚本>.ps1` 转到 7 执行。
- 中文输出：运行 Python 前设 `$env:PYTHONUTF8 = "1"`，否则 Python 按 GBK 输出，中文会乱码。如果输出仍乱码，再设 `[Console]::OutputEncoding = [Text.Encoding]::UTF8`。
- 在 PowerShell 7 下 `conda run -n agents ...` 可以正常使用，`&&`、`||` 可用，`python -c "..."` 与 `gh ... -q '<jq>'` 的引号也能正确传递。
- 不要用 `Set-Content -Encoding UTF8` 写文件（5.1 会加 BOM）；用编辑工具，或 `[IO.File]::WriteAllText($path, $text, [Text.UTF8Encoding]::new($false))`。
- 5.1 下的已知问题（不要依赖）：`conda run` 崩溃、外部命令参数里的引号丢失、中文输出乱码、不支持 `&&`。
