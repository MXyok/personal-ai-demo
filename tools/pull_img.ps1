<#
.SYNOPSIS
    Pull every screenshot from a HarmonyOS phone, in parallel.

.DESCRIPTION
    Copies all images from /data/local/tmp/scd/shots into data\raw_img.

    Every image is first received as "<name>.part", its length is compared
    with the length reported by the phone, and only then is it moved into
    place and deleted from the phone.  An interrupted run can simply be
    started again: finished files are skipped and deleted, partial files
    are downloaded again.

.PARAMETER Hdc
    hdc executable.  Defaults to HDC_EXE, then hdc / hdc_std on PATH,
    then the usual DevEco Studio / OpenHarmony SDK folders.

.PARAMETER Target
    Device id, passed to hdc as "-t <id>".  Needed when more than one
    phone is connected (or use HDC_TARGET).

.PARAMETER Workers
    Number of parallel transfers, 1..32.  Default 4 (or PULL_WORKERS).

.PARAMETER LocalDir
    Destination directory.  Default <repo>\data\raw_img (or PULL_LOCAL_DIR).

.EXAMPLE
    .\pull_img.ps1

.EXAMPLE
    .\pull_img.ps1 -Hdc "C:\SDK\toolchains\hdc.exe" -Workers 8
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)][string]$Hdc,
    [Parameter(Position = 1)][string]$Target,
    [Parameter()][int]$Workers = 0,
    [Parameter()][string]$LocalDir
)

trap {
    Write-Output ("[ERROR] " + $_.Exception.Message)
    exit 1
}

# hdc writes failures to stderr; keep native stderr non-terminating so it can
# be inspected (some tools report "stat: not found" on stdout/stderr with 0).
$ErrorActionPreference = 'Continue'
$RemoteDir = '/data/local/tmp/scd/shots'
$ImageExtensions = @('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.heic', '.gif', '.jfif')

function Resolve-Hdc {
    param([string]$Candidate)

    if ($Candidate) {
        if (Test-Path -LiteralPath $Candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $Candidate).ProviderPath
        }
        $command = Get-Command $Candidate -ErrorAction SilentlyContinue
        if ($command) { return $command.Source }
        return $null
    }

    foreach ($name in @('hdc', 'hdc_std')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command) { return $command.Source }
    }

    $roots = New-Object System.Collections.ArrayList
    if ($env:LOCALAPPDATA) {
        [void]$roots.Add((Join-Path $env:LOCALAPPDATA 'Huawei'))
        [void]$roots.Add((Join-Path $env:LOCALAPPDATA 'Programs\Huawei'))
        [void]$roots.Add((Join-Path $env:LOCALAPPDATA 'OpenHarmony'))
    }
    if ($env:ProgramFiles) { [void]$roots.Add((Join-Path $env:ProgramFiles 'Huawei')) }
    if (${env:ProgramFiles(x86)}) { [void]$roots.Add((Join-Path ${env:ProgramFiles(x86)} 'Huawei')) }
    if ($env:USERPROFILE) { [void]$roots.Add((Join-Path $env:USERPROFILE 'OpenHarmony')) }
    foreach ($fixedRoot in @('C:\Huawei', 'D:\Huawei', 'C:\DevEco Studio', 'D:\DevEco Studio')) {
        [void]$roots.Add($fixedRoot)
    }

    foreach ($root in $roots) {
        if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
        foreach ($exeName in @('hdc.exe', 'hdc_std.exe')) {
            $file = Get-ChildItem -LiteralPath $root -Filter $exeName -Recurse -File -ErrorAction SilentlyContinue |
                Select-Object -First 1
            if ($file) { return $file.FullName }
        }
    }
    return $null
}

function Invoke-Hdc {
    param([string]$Exe, [string[]]$HdcArgs)

    $lines = New-Object System.Collections.ArrayList
    $output = & $Exe @HdcArgs 2>&1
    $code = $LASTEXITCODE
    foreach ($item in $output) { [void]$lines.Add("$item") }
    return [pscustomobject]@{
        Code  = $code
        Lines = $lines.ToArray()
    }
}

# ---------------------------------------------------------------- settings

if ($Workers -le 0) {
    $Workers = 4
    if ($env:PULL_WORKERS) {
        $fromEnv = 0
        if ([int]::TryParse($env:PULL_WORKERS, [ref]$fromEnv) -and $fromEnv -gt 0) {
            $Workers = $fromEnv
        }
    }
}
$Workers = [Math]::Min([Math]::Max($Workers, 1), 32)

if (-not $LocalDir) { $LocalDir = $env:PULL_LOCAL_DIR }
if (-not $LocalDir) {
    $LocalDir = Join-Path (Split-Path -Parent $PSScriptRoot) 'data\raw_img'
}
$LocalDir = [System.IO.Path]::GetFullPath($LocalDir)
if (-not (Test-Path -LiteralPath $LocalDir -PathType Container)) {
    New-Item -ItemType Directory -Force -Path $LocalDir | Out-Null
}
if (-not (Test-Path -LiteralPath $LocalDir -PathType Container)) {
    Write-Output ("[ERROR] cannot create local directory: " + $LocalDir)
    exit 1
}

if (-not $Target) { $Target = $env:HDC_TARGET }

$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

# ---------------------------------------------------------------- hdc

if (-not $Hdc) { $Hdc = $env:HDC_EXE }
$hdcPath = Resolve-Hdc -Candidate $Hdc
if (-not $hdcPath) {
    if ($Hdc) {
        Write-Output ("[ERROR] hdc was not found: " + $Hdc)
    } else {
        Write-Output '[ERROR] hdc was not found.'
        Write-Output '        Put hdc.exe on PATH, install the HarmonyOS SDK, or pass it:'
        Write-Output '            tools\pull_img.bat "C:\path\to\hdc.exe"'
    }
    exit 1
}

$prefix = @()
$listTargets = Invoke-Hdc -Exe $hdcPath -HdcArgs @('list', 'targets')
$devices = @($listTargets.Lines | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -ne '[Empty]' -and $_ -ne 'Empty' })
if ($devices.Count -eq 0) {
    Write-Output '[ERROR] no phone connected. "hdc list targets" said:'
    foreach ($line in $listTargets.Lines) { Write-Output ('        ' + $line) }
    Write-Output '        Check the USB cable and the USB debugging switch.'
    exit 1
}
if ($Target) {
    $prefix = @('-t', $Target)
} elseif ($devices.Count -gt 1) {
    Write-Output ("[ERROR] {0} phones are connected, choose one:" -f $devices.Count)
    foreach ($device in $devices) { Write-Output ('        ' + $device) }
    Write-Output '        tools\pull_img.bat -Target <device-id>'
    exit 1
}

# ---------------------------------------------------------------- listing

$listResult = Invoke-Hdc -Exe $hdcPath -HdcArgs (@($prefix) + @('shell', "ls -1 $RemoteDir"))
$listText = ($listResult.Lines -join "`n")
if ($listResult.Code -ne 0 -or $listText -match 'No such file|Permission denied|\[Fail\]') {
    Write-Output ("[ERROR] cannot read {0} on the phone:" -f $RemoteDir)
    foreach ($line in $listResult.Lines) { Write-Output ('        ' + $line) }
    exit 1
}

$names = @($listResult.Lines | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$images = @($names | Where-Object {
    $extension = [System.IO.Path]::GetExtension($_)
    $extension -and ($ImageExtensions -contains $extension.ToLowerInvariant())
} | Sort-Object)

if ($images.Count -eq 0) {
    Write-Output ("[INFO] no pictures in " + $RemoteDir)
    exit 0
}

$total = $images.Count
if ($Workers -gt $total) { $Workers = $total }

Write-Output ("[INFO] remote : " + $RemoteDir)
Write-Output ("[INFO] local  : " + $LocalDir)
Write-Output ("[INFO] images : {0}   workers: {1}" -f $total, $Workers)
if ($Target) { Write-Output ("[INFO] target : " + $Target) }
Write-Output ''

# One shell call gives the size of every file on the phone.  When it is not
# available the transfer is verified by hdc's exit code and file length only.
$sizeMap = @{}
$statResult = Invoke-Hdc -Exe $hdcPath -HdcArgs (@($prefix) + @('shell', "stat -c '%s %n' $RemoteDir/*"))
foreach ($line in $statResult.Lines) {
    $trimmed = $line.Trim()
    if ($trimmed -match '^(\d+)\s+(.+)$') {
        $size = [long]$Matches[1]
        $path = $Matches[2].Trim()
        $leaf = [System.IO.Path]::GetFileName($path)
        if ($leaf) { $sizeMap[$leaf] = $size }
    }
}
$sizesKnown = @($images | Where-Object { $sizeMap.ContainsKey($_) }).Count -gt 0
if (-not $sizesKnown) {
    Write-Output '[WARN] the phone shell cannot report file sizes; falling back to hdc exit codes.'
}

# ---------------------------------------------------------------- work list

$queue = New-Object System.Collections.Queue
foreach ($name in $images) {
    $localPath = Join-Path $LocalDir $name
    $expected = -1
    if ($sizeMap.ContainsKey($name)) { $expected = [long]$sizeMap[$name] }

    $mode = 'pull'
    if (Test-Path -LiteralPath $localPath -PathType Leaf) {
        $localSize = (Get-Item -LiteralPath $localPath).Length
        if ($localSize -gt 0 -and ($expected -lt 0 -or $localSize -eq $expected)) {
            $mode = 'skip'
        }
    }

    $queue.Enqueue([pscustomobject]@{
        Name     = $name
        Remote   = "$RemoteDir/$name"
        Local    = $localPath
        Expected = $expected
        Mode     = $mode
    })
}

# ---------------------------------------------------------------- workers

$workerCode = @'
param($Hdc, $Prefix, $Name, $RemotePath, $LocalPath, $ExpectedSize, $Mode)

$ErrorActionPreference = 'Continue'

$result = [pscustomobject]@{
    Name    = $Name
    Status  = 'FAIL'
    Bytes   = 0
    Removed = $false
    Detail  = ''
}

function Remove-RemoteFile {
    param([string]$Path)

    $arguments = @($Prefix) + @('shell', "rm -f '$Path' && echo __pull_img_removed__")
    $output = & $Hdc @arguments 2>&1
    foreach ($line in $output) {
        if ("$line" -match '__pull_img_removed__') { return $true }
    }
    return $false
}

if ($Mode -eq 'skip') {
    $result.Status = 'SKIP'
    $result.Removed = Remove-RemoteFile -Path $RemotePath
    return $result
}

$partPath = "$LocalPath.part"
try {
    Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue

    $recvOutput = @()
    $recvCode = 1
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        $arguments = @($Prefix) + @('file', 'recv', $RemotePath, $partPath)
        $recvOutput = & $Hdc @arguments 2>&1
        $recvCode = $LASTEXITCODE
        if ($recvCode -eq 0 -and (Test-Path -LiteralPath $partPath -PathType Leaf)) { break }
        if (Test-Path -LiteralPath $partPath -PathType Leaf) {
            Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Milliseconds 200
    }

    $recvText = (@($recvOutput | ForEach-Object { "$_" }) -join "`n")
    if ($recvCode -ne 0) {
        $result.Detail = "hdc file recv exited with $recvCode"
    } elseif (-not (Test-Path -LiteralPath $partPath -PathType Leaf)) {
        $result.Detail = 'nothing was received'
    } else {
        $length = (Get-Item -LiteralPath $partPath).Length
        if ($length -le 0) {
            $result.Detail = 'received an empty file'
        } elseif ($ExpectedSize -ge 0 -and $length -ne $ExpectedSize) {
            $result.Detail = "size mismatch (local $length, phone $ExpectedSize)"
        } else {
            Move-Item -LiteralPath $partPath -Destination $LocalPath -Force -ErrorAction Stop
            $result.Bytes = $length
            $result.Status = 'OK'
            $result.Removed = Remove-RemoteFile -Path $RemotePath
            return $result
        }
    }

    if ($recvText) {
        $firstLine = @($recvText -split "`n" | Where-Object { $_ -match '\[Fail\]|error|not found|denied' } | Select-Object -First 1)
        if ($firstLine.Count -gt 0) {
            $result.Detail = $result.Detail + ' - ' + $firstLine[0].Trim()
        }
    }
    return $result
}
catch {
    $result.Detail = $_.Exception.Message
    return $result
}
finally {
    if (Test-Path -LiteralPath $partPath -PathType Leaf) {
        Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue
    }
}
'@

$pool = [runspacefactory]::CreateRunspacePool(1, $Workers)
$pool.Open()

$running = New-Object System.Collections.ArrayList
$done = 0
$copied = 0
$skipped = 0
$failed = 0
$warnings = 0
$exitCode = 0

try {
    while ($queue.Count -gt 0 -or $running.Count -gt 0) {
        while ($running.Count -lt $Workers -and $queue.Count -gt 0) {
            $task = $queue.Dequeue()

            $powerShell = [powershell]::Create()
            $powerShell.RunspacePool = $pool
            [void]$powerShell.AddScript($workerCode)
            [void]$powerShell.AddArgument($hdcPath)
            [void]$powerShell.AddArgument([string[]]$prefix)
            [void]$powerShell.AddArgument($task.Name)
            [void]$powerShell.AddArgument($task.Remote)
            [void]$powerShell.AddArgument($task.Local)
            [void]$powerShell.AddArgument([long]$task.Expected)
            [void]$powerShell.AddArgument([string]$task.Mode)

            $handle = $powerShell.BeginInvoke()
            [void]$running.Add([pscustomobject]@{
                PowerShell = $powerShell
                Handle     = $handle
                Name       = $task.Name
            })
        }

        $finished = @($running | Where-Object { $_.Handle.IsCompleted })
        foreach ($job in $finished) {
            [void]$running.Remove($job)

            $result = $null
            try {
                $output = $job.PowerShell.EndInvoke($job.Handle)
                $result = @($output | Where-Object { $null -ne $_ }) | Select-Object -Last 1
                if (-not $result) {
                    $errors = @($job.PowerShell.Streams.Error)
                    if ($errors.Count -gt 0) { throw $errors[0].Exception.Message }
                    throw 'worker returned no result'
                }
            } catch {
                $result = [pscustomobject]@{
                    Name    = $job.Name
                    Status  = 'FAIL'
                    Bytes   = 0
                    Removed = $false
                    Detail  = $_.Exception.Message
                }
            } finally {
                $job.PowerShell.Dispose()
            }

            $done++
            $label = "[$done/$total]"
            switch ($result.Status) {
                'OK' {
                    $copied++
                    if ($result.Removed) {
                        Write-Output ("{0} OK    {1}  ({2:N0} bytes, removed from phone)" -f $label, $result.Name, $result.Bytes)
                    } else {
                        $warnings++
                        Write-Output ("{0} OK    {1}  ({2:N0} bytes, kept on phone: deletion failed)" -f $label, $result.Name, $result.Bytes)
                    }
                }
                'SKIP' {
                    $skipped++
                    if ($result.Removed) {
                        Write-Output ("{0} SKIP  {1}  (already local, removed from phone)" -f $label, $result.Name)
                    } else {
                        $warnings++
                        Write-Output ("{0} SKIP  {1}  (already local, but deletion failed)" -f $label, $result.Name)
                    }
                }
                default {
                    $failed++
                    $detail = [string]$result.Detail
                    if ($detail.Length -gt 200) { $detail = $detail.Substring(0, 200) + '...' }
                    Write-Output ("{0} FAIL  {1}  {2}" -f $label, $result.Name, $detail)
                }
            }
        }

        if ($running.Count -gt 0) { Start-Sleep -Milliseconds 100 }
    }

    if ($failed -gt 0) { $exitCode = 2 }
}
finally {
    foreach ($job in $running) {
        try { $job.PowerShell.Stop() } catch { }
        try { $job.PowerShell.Dispose() } catch { }
    }
    try { $pool.Close() } catch { }
    try { $pool.Dispose() } catch { }
}

Write-Output ''
Write-Output ("[DONE] total {0}, copied {1}, already local {2}, failed {3}, warnings {4}, {5:N1}s" -f `
    $total, $copied, $skipped, $failed, $warnings, $stopwatch.Elapsed.TotalSeconds)

exit $exitCode
