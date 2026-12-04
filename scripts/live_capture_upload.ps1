param(
  [string]$Hdc = '',
  [string]$Device = '',
  [string]$ApiBaseUrl = 'http://127.0.0.1:8768',
  [ValidateRange(1,86400)][int]$IntervalSeconds = 5,
  [ValidateRange(0,5256000)][int]$DurationMinutes = 0,
  [string]$DeviceId = '',
  [string]$DeviceStatePath = '',
  [switch]$FollowPhoneSession
)
$ErrorActionPreference = 'Stop'
if (-not $Hdc) {
  $defaultHdc = 'D:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
  $Hdc = if (Test-Path -LiteralPath $defaultHdc -PathType Leaf) { $defaultHdc } else { 'hdc' }
}
$Hdc = (Get-Command $Hdc -CommandType Application).Source
$base = $ApiBaseUrl.TrimEnd('/')
Invoke-RestMethod "$base/api/health" -TimeoutSec 5 | Out-Null
$live = Invoke-RestMethod "$base/api/live/state" -TimeoutSec 5
if (-not $live.live_ingest_enabled) { throw '服务器未开启实时摄取。' }
if ($FollowPhoneSession) {
  $session = Invoke-RestMethod "$base/api/live/phone/status" -TimeoutSec 5
  if (-not $session.connected -or $session.mode -ne 'bridge') { throw '请先在 Web 页面开启 HDC 桥接。' }
  $sessionStarted = $session.connected_at
  if (-not $DeviceId) { $DeviceId = $session.device_id }
}
$target = $Device
if (-not $target) {
  $targets = & $Hdc list targets
  if ($LASTEXITCODE -ne 0) { throw 'HDC 设备查询失败。' }
  $target = $targets | Where-Object { $_ -and $_ -notmatch '\[Empty\]' } | Select-Object -First 1
}
if (-not $target) { throw '没有检测到 HDC 设备。' }
$target = $target.Trim()
if (-not $DeviceId) { $DeviceId = $target }
$directory = Join-Path $env:TEMP 'personal-ai-live-capture'
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$end = if ($DurationMinutes) { [DateTimeOffset]::Now.AddMinutes($DurationMinutes) } else { [DateTimeOffset]::MaxValue }
while ([DateTimeOffset]::Now -lt $end) {
  if ($FollowPhoneSession) {
    try { $session = Invoke-RestMethod "$base/api/live/phone/status" -TimeoutSec 5 }
    catch { Write-Warning '暂时无法确认手机桥接状态，暂停采集。'; Start-Sleep -Seconds 2; continue }
    if (-not $session.connected -or $session.mode -ne 'bridge' -or $session.connected_at -ne $sessionStarted) { break }
    $IntervalSeconds = $session.interval_seconds
  }
  $captured = [DateTimeOffset]::Now
  $stamp = $captured.ToString('yyyyMMdd_HHmmss_fff') + '_' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
  $remote = "/data/local/tmp/pai_$stamp.jpeg"
  $filename = "$stamp.jpeg"
  $local = Join-Path $directory $filename
  try {
    try {
      $captureOutput = (& $Hdc -t $target shell snapshot_display -f $remote | Out-String).Trim()
      if ($LASTEXITCODE -ne 0 -or $captureOutput -match '(?im)^\s*(error:|\[Fail\])') { throw "HDC 截图失败：$captureOutput" }
      & $Hdc -t $target file recv $remote $local | Out-Null
      if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $local -PathType Leaf)) { throw 'HDC 下载失败。' }
    } finally {
      & $Hdc -t $target shell rm $remote | Out-Null
    }
    $headers = @{ 'X-Device-Id' = $DeviceId }
    if ($DeviceStatePath -and (Test-Path -LiteralPath $DeviceStatePath -PathType Leaf)) {
      $state = Get-Content -LiteralPath $DeviceStatePath -Raw -Encoding utf8 | ConvertFrom-Json
      $stateJson = $state | ConvertTo-Json -Compress
      $headers['X-Device-State'] = [regex]::Replace($stateJson, '[^\x00-\x7F]', {
        param($match) '\u{0:x4}' -f [int][char]$match.Value
      })
    }
    if ($FollowPhoneSession) {
      $session = Invoke-RestMethod "$base/api/live/phone/status" -TimeoutSec 5
      if (-not $session.connected -or $session.mode -ne 'bridge' -or $session.connected_at -ne $sessionStarted) { break }
    }
    $query = [uri]::EscapeDataString($captured.UtcDateTime.ToString('yyyy-MM-ddTHH:mm:ss.fffZ',[Globalization.CultureInfo]::InvariantCulture))
    $receipt = Invoke-RestMethod -Uri "$base/api/live/screenshots/$($filename)?captured_at=$query" -Method Post -InFile $local -ContentType 'image/jpeg' -Headers $headers -TimeoutSec 75
    Remove-Item -LiteralPath $local
    Write-Host "$filename $($receipt.stage)"
  } catch {
    if (Test-Path -LiteralPath $local -PathType Leaf) {
      Write-Warning "截图保留在 $local。$($_.Exception.Message)"
    } else {
      Write-Warning $_.Exception.Message
    }
  }
  $remaining = ($end - [DateTimeOffset]::Now).TotalSeconds
  if ($remaining -gt 0) { Start-Sleep -Milliseconds ([int](1000 * [Math]::Min([double]$IntervalSeconds, $remaining))) }
}
