<#
  Optimize-Win11-RAM.ps1
  Lowers idle RAM use on Windows 11 with a restore point, a backup and a full rollback.

  Run from an Administrator window:
    powershell -ExecutionPolicy Bypass -File .\Optimize-Win11-RAM.ps1               full run (asks before changing anything)
    powershell -ExecutionPolicy Bypass -File .\Optimize-Win11-RAM.ps1 -BackupOnly   restore point + backup, no changes
    powershell -ExecutionPolicy Bypass -File .\Optimize-Win11-RAM.ps1 -Measure      compare RAM now with the saved baseline

  -IncludeUpdaters also disables the Adobe/Chrome/Edge update tasks. It is off by default,
  because those tasks deliver security fixes and use almost no idle RAM.

  Never touched: pagefile, Defender, Windows Update, Store, Xbox/Gaming Services, .NET,
  Visual C++ runtimes, drivers, Windows Search, anti-cheat, and ASUS/NVIDIA/Intel/audio tools.
#>
[CmdletBinding()]
param([switch]$BackupOnly, [switch]$Measure, [switch]$IncludeUpdaters, [switch]$Yes)

$ErrorActionPreference = 'Stop'
$script:Report   = New-Object System.Collections.ArrayList
$script:Changes  = New-Object System.Collections.ArrayList
$script:Problems = New-Object System.Collections.ArrayList
$script:State    = New-Object System.Collections.ArrayList

$Desktop = [Environment]::GetFolderPath('Desktop')
$Backup  = Join-Path $Desktop 'RAM_Opt_Backup'
# Second copy that only an administrator can change or delete.
$Vault   = Join-Path $env:ProgramData 'RAM_Opt_Backup'

function Say($Text, $Color = 'Gray') { [void]$script:Report.Add([string]$Text); Write-Host $Text -ForegroundColor $Color }
function Head($Text)    { Say ''; Say "== $Text ==" 'Cyan' }
function Changed($Text) { [void]$script:Changes.Add($Text); Say "  changed: $Text" 'Green' }
function Problem($Text) { [void]$script:Problems.Add($Text); Say "  PROBLEM: $Text" 'Yellow' }
function Attempt($What, [scriptblock]$Do) { try { & $Do } catch { Problem "$What - $($_.Exception.Message)" } }

# ---------- saved state: the original value is recorded BEFORE each change, first run wins ----------
function Save-State {
    $json = [pscustomobject]@{ saved = (Get-Date).ToString('s'); entries = @($script:State.ToArray()) } | ConvertTo-Json -Depth 5
    foreach ($dir in @($Backup, $Vault)) { [IO.File]::WriteAllText((Join-Path $dir 'state.json'), $json) }
}
function Add-State($Entry) {
    foreach ($e in $script:State) { if ($e.key -eq $Entry.key) { return } }
    [void]$script:State.Add([pscustomobject]$Entry)
    Save-State
}
function Get-Reg($Path, $Name) {
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $k = Get-Item -LiteralPath $Path
    if ($k.GetValueNames() -notcontains $Name) { return $null }
    [pscustomobject]@{ Kind = [string]$k.GetValueKind($Name); Value = $k.GetValue($Name) }
}
function Set-Reg($Path, $Name, $Value, $Kind = 'DWord') {
    $old = Get-Reg $Path $Name
    if ($Kind -eq 'DWord' -and $old -and $old.Kind -eq 'DWord' -and $old.Value -eq $Value) { Say "  already set: $Name"; return }
    $saved = $null
    if ($old) { if ($old.Kind -eq 'Binary') { $saved = [Convert]::ToBase64String([byte[]]$old.Value) } else { $saved = $old.Value } }
    $oldKind = $null; if ($old) { $oldKind = $old.Kind }
    Add-State @{ key = "reg|$Path|$Name"; type = 'reg'; path = $Path; name = $Name; existed = [bool]$old; kind = $oldKind; value = $saved }
    # New-Item -Force would wipe an existing key, so only create it when missing.
    if (-not (Test-Path -LiteralPath $Path)) { New-Item -Path $Path -Force | Out-Null }
    New-ItemProperty -Path $Path -Name $Name -Value $Value -PropertyType $Kind -Force | Out-Null
    Changed "$Path\$Name = $(if ($Kind -eq 'Binary') { '(disabled at startup)' } else { $Value })"
}
function Disable-Task($Task) {
    if ([string]$Task.State -eq 'Disabled') { return }
    Add-State @{ key = "task|$($Task.TaskPath)$($Task.TaskName)"; type = 'task'; path = $Task.TaskPath; name = $Task.TaskName }
    Disable-ScheduledTask -TaskPath $Task.TaskPath -TaskName $Task.TaskName | Out-Null
    Changed "scheduled task disabled: $($Task.TaskPath)$($Task.TaskName)"
}

# ---------- measuring ----------
function Get-Ram {
    $os = Get-CimInstance Win32_OperatingSystem
    $cs = Get-CimInstance Win32_ComputerSystem
    $installed = (Get-CimInstance Win32_PhysicalMemory | Measure-Object Capacity -Sum).Sum
    $used = $os.TotalVisibleMemorySize - $os.FreePhysicalMemory
    [pscustomobject]@{
        When        = (Get-Date).ToString('s')
        InstalledGB = [math]::Round($installed / 1GB, 1)
        UsableGB    = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
        UsedGB      = [math]::Round($used / 1MB, 2)
        UsedPct     = [math]::Round(100 * $used / $os.TotalVisibleMemorySize, 1)
        CommittedGB = [math]::Round(($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / 1MB, 2)
        Processes   = @(Get-Process).Count
        AutoPagefile = [bool]$cs.AutomaticManagedPagefile
    }
}
function Show-Ram($R) {
    Say ("  Installed {0} GB, usable {1} GB" -f $R.InstalledGB, $R.UsableGB)
    Say ("  In use {0} GB ({1}%), committed {2} GB, {3} processes" -f $R.UsedGB, $R.UsedPct, $R.CommittedGB, $R.Processes)
}
function Show-Top {
    Say '  Top 10 programs by RAM:'
    Get-Process | Group-Object ProcessName | ForEach-Object {
        [pscustomobject]@{ Name = $_.Name; Count = $_.Count; MB = [math]::Round(($_.Group | Measure-Object WorkingSet64 -Sum).Sum / 1MB) }
    } | Sort-Object MB -Descending | Select-Object -First 10 | ForEach-Object { Say ("    {0,6} MB  {1} ({2})" -f $_.MB, $_.Name, $_.Count) }
}
function Compare-Ram($Before, $Now) {
    Say ("  Before: {0} GB ({1}%), {2} processes, committed {3} GB" -f $Before.UsedGB, $Before.UsedPct, $Before.Processes, $Before.CommittedGB)
    Say ("  Now:    {0} GB ({1}%), {2} processes, committed {3} GB" -f $Now.UsedGB, $Now.UsedPct, $Now.Processes, $Now.CommittedGB)
    Say ("  RAM in use changed by {0} GB" -f [math]::Round($Now.UsedGB - $Before.UsedGB, 2))
}

# ---------- checks ----------
$BaselineFile = Join-Path $Backup 'baseline.json'
if ($Measure) {
    Head 'RAM now'
    $now = Get-Ram; Show-Ram $now; Show-Top
    if (Test-Path -LiteralPath $BaselineFile) { Head 'Compared with the baseline'; Compare-Ram (Get-Content -LiteralPath $BaselineFile -Raw | ConvertFrom-Json) $now }
    return
}
if (-not (Get-Command Checkpoint-Computer -ErrorAction SilentlyContinue)) {
    Write-Host 'Please run this with "powershell", not "pwsh" (it needs Windows PowerShell 5.1).' -ForegroundColor Yellow; return
}
# S-1-16-12288 = the "High" integrity level, which means this window is elevated (works in every language).
if (-not ((whoami.exe /groups | Out-String) -match 'S-1-16-12288')) {
    Write-Host 'This needs Administrator rights. Nothing was changed.' -ForegroundColor Yellow
    Write-Host 'Right-click Start > Terminal (Admin), then run the same command again.'; return
}
$signedIn = (Get-CimInstance Win32_ComputerSystem).UserName
$me = (whoami.exe | Out-String).Trim()
if ($signedIn -and $signedIn -ne $me) {
    Write-Host "You are signed in as $signedIn but this window runs as $me, so per-user settings would go to the wrong account. Nothing was changed." -ForegroundColor Yellow; return
}

if (-not $Yes) {
    Write-Host ''
    if ($BackupOnly) { Write-Host 'This makes a restore point and a backup. It does not change your settings.' }
    else {
        Write-Host 'This makes a restore point and a backup, then:'
        Write-Host '  - sets a few telemetry/idle services to Manual and turns off telemetry tasks and Windows ads'
        Write-Host '  - removes Clipchamp, News, Weather, Solitaire, Tips and the Microsoft 365 hub app'
        Write-Host '    (Word and Excel stay. Clipchamp drafts and Solitaire progress kept on this PC are deleted.)'
        Write-Host '  - stops Steam, Epic, Discord and similar launchers from opening at sign-in'
        Write-Host '  - stops Store apps, Edge and Chrome from running in the background'
    }
    if ((Read-Host 'Type YES to continue') -ne 'YES') { Write-Host 'Stopped. Nothing was changed.'; return }
}

# ---------- rollback script, written next to the backup ----------
$RollbackText = @'
<#  Rollback.ps1 - undoes Optimize-Win11-RAM.ps1 using state.json in this same folder.
    Run as Administrator:  powershell -ExecutionPolicy Bypass -File .\Rollback.ps1   #>
param([switch]$Yes)
$ErrorActionPreference = 'Stop'
if (-not ((whoami.exe /groups | Out-String) -match 'S-1-16-12288')) { Write-Host 'Run this from Terminal (Admin). Nothing was changed.' -ForegroundColor Yellow; return }
$signedIn = (Get-CimInstance Win32_ComputerSystem).UserName; $me = (whoami.exe | Out-String).Trim()
if ($signedIn -and $signedIn -ne $me) { Write-Host "Run this as $signedIn, not $me. Nothing was changed." -ForegroundColor Yellow; return }
$file = Join-Path $PSScriptRoot 'state.json'
if (-not (Test-Path -LiteralPath $file)) { Write-Host 'state.json is missing here. Use the copy in C:\ProgramData\RAM_Opt_Backup, or the restore point.' -ForegroundColor Yellow; return }
$entries = @((Get-Content -LiteralPath $file -Raw | ConvertFrom-Json).entries)
if (-not $Yes -and (Read-Host "Put back $($entries.Count) saved settings? Type YES") -ne 'YES') { Write-Host 'Stopped. Nothing was changed.'; return }
$ok = 0; $bad = 0
foreach ($e in $entries) {
    try {
        switch ($e.type) {
            'reg' {
                if ($e.existed) {
                    $v = $e.value; if ($e.kind -eq 'Binary') { $v = [byte[]][Convert]::FromBase64String($e.value) }
                    if (-not (Test-Path -LiteralPath $e.path)) { New-Item -Path $e.path -Force | Out-Null }
                    New-ItemProperty -Path $e.path -Name $e.name -Value $v -PropertyType $e.kind -Force | Out-Null
                } elseif ((Test-Path -LiteralPath $e.path) -and ((Get-Item -LiteralPath $e.path).GetValueNames() -contains $e.name)) {
                    Remove-ItemProperty -LiteralPath $e.path -Name $e.name -Force
                }
            }
            'service' {
                $mode = 'demand'; if ($e.start -eq 2) { $mode = 'auto'; if ($e.delayed) { $mode = 'delayed-auto' } }
                sc.exe config $e.name start= $mode | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "sc.exe returned $LASTEXITCODE" }
                if ($e.running) { Start-Service -Name $e.name }
            }
            'task' { Enable-ScheduledTask -TaskPath $e.path -TaskName $e.name | Out-Null }
            'app' {
                if (-not (Get-AppxPackage -Name $e.name)) {
                    winget.exe install --id $e.storeId --source msstore --accept-source-agreements --accept-package-agreements | Out-Null
                    if (-not (Get-AppxPackage -Name $e.name)) { throw "reinstall it from the Microsoft Store: https://apps.microsoft.com/detail/$($e.storeId)" }
                }
            }
        }
        $ok++; Write-Host "  restored: $($e.key)" -ForegroundColor Green
    } catch { $bad++; Write-Host "  PROBLEM: $($e.key) - $($_.Exception.Message)" -ForegroundColor Yellow }
}
Write-Host "Done: $ok restored, $bad with problems. Restart your laptop now."
'@

# ---------- 1. backup ----------
Head 'Backup'
$dir1 = New-Item -ItemType Directory -Path $Backup -Force
if (-not (Test-Path -LiteralPath $Vault)) { New-Item -ItemType Directory -Path $Vault -Force | Out-Null }
# Administrators and SYSTEM: full control. Everyone else: read only.
icacls.exe $Vault /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-545:(OI)(CI)RX' | Out-Null
if ($LASTEXITCODE -ne 0) { Problem 'could not lock the second backup copy' }

$stateFile = Join-Path $Vault 'state.json'
$firstRun = -not (Test-Path -LiteralPath $stateFile)
if (-not $firstRun) {
    foreach ($e in @((Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json).entries)) { [void]$script:State.Add($e) }
    Say '  An earlier backup exists. Its original values are kept.'
}

Say '  Creating restore point "Pre-Claude-RAM-Opt" (can take a minute)...'
$srKey = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\SystemRestore'
$oldFreq = Get-Reg $srKey 'SystemRestorePointCreationFrequency'
$pointOk = $false
try {
    Enable-ComputerRestore -Drive 'C:\'
    New-ItemProperty -Path $srKey -Name SystemRestorePointCreationFrequency -Value 0 -PropertyType DWord -Force | Out-Null
    $before = @(Get-ComputerRestorePoint | ForEach-Object { $_.SequenceNumber })
    Checkpoint-Computer -Description 'Pre-Claude-RAM-Opt' -RestorePointType MODIFY_SETTINGS -WarningAction SilentlyContinue
    $pointOk = [bool](Get-ComputerRestorePoint | Where-Object { $_.Description -eq 'Pre-Claude-RAM-Opt' -and $before -notcontains $_.SequenceNumber })
} catch { Problem "restore point - $($_.Exception.Message)" }
finally {
    if ($oldFreq) { New-ItemProperty -Path $srKey -Name SystemRestorePointCreationFrequency -Value $oldFreq.Value -PropertyType DWord -Force | Out-Null }
    else { Remove-ItemProperty -LiteralPath $srKey -Name SystemRestorePointCreationFrequency -Force -ErrorAction SilentlyContinue }
}
if (-not $pointOk) { Say 'Windows did not create the restore point, so this script stopped before changing any settings.' 'Yellow'; return }
Say '  Restore point created and checked.' 'Green'

if ($firstRun) {
    # Human-readable copies of how things were.
    Get-Service -ErrorAction SilentlyContinue | Select-Object Name, DisplayName, StartType, Status | Export-Csv (Join-Path $Backup 'services.csv') -NoTypeInformation
    Get-ScheduledTask -ErrorAction SilentlyContinue | Select-Object TaskPath, TaskName, State | Export-Csv (Join-Path $Backup 'scheduled-tasks.csv') -NoTypeInformation
    Get-AppxPackage | Select-Object Name, Version, PackageFullName | Export-Csv (Join-Path $Backup 'store-apps.csv') -NoTypeInformation
    $exports = @{ 'run-user.reg' = 'HKCU\Software\Microsoft\Windows\CurrentVersion\Run'; 'run-machine.reg' = 'HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Run' }
    foreach ($f in $exports.Keys) {
        reg.exe export $exports[$f] (Join-Path $Backup $f) /y | Out-Null
        if ($LASTEXITCODE -ne 0) { Problem "could not export $($exports[$f])" }
    }
    Get-Ram | ConvertTo-Json | Set-Content -LiteralPath $BaselineFile
}
[IO.File]::WriteAllText((Join-Path $Backup 'Rollback.ps1'), $RollbackText)
Save-State
Copy-Item -Path (Join-Path $Backup '*') -Destination $Vault -Force
Say "  Backup:      $($dir1.FullName)"
Say "  Second copy: $Vault (only an administrator can delete it)"

Head 'RAM before'
$ramBefore = Get-Ram; Show-Ram $ramBefore; Show-Top
if (-not $ramBefore.AutoPagefile) { Problem 'the pagefile is not system managed. It was like this already and was left alone.' }

if (-not $BackupOnly) {
    # ---------- 2. telemetry, ads, services ----------
    Head 'Telemetry and suggestions'
    # On Home and Pro, Windows treats 0 as 1 (required data only).
    Attempt 'telemetry policy' { Set-Reg 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\DataCollection' 'AllowTelemetry' 0 }
    Attempt 'consumer features' { Set-Reg 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\CloudContent' 'DisableWindowsConsumerFeatures' 1 }
    $cdm = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\ContentDeliveryManager'
    Attempt 'suggestions' {
        $names = @('SilentInstalledAppsEnabled', 'SystemPaneSuggestionsEnabled', 'SoftLandingEnabled')
        if (Test-Path -LiteralPath $cdm) { $names += @((Get-Item -LiteralPath $cdm).GetValueNames() | Where-Object { $_ -like 'SubscribedContent-*Enabled' }) }
        foreach ($n in $names) { Set-Reg $cdm $n 0 }
    }

    Head 'Services'
    $services = @('DiagTrack', 'dmwappushservice', 'MapsBroker', 'RetailDemo')
    $isSsd = $false
    Attempt 'drive type' {
        $num = (Get-Partition -DriveLetter C).DiskNumber
        $disk = Get-PhysicalDisk | Where-Object { [string]$_.DeviceId -eq [string]$num }
        $script:ssd = [bool]($disk | Where-Object { [string]$_.MediaType -eq 'SSD' -or [string]$_.BusType -eq 'NVMe' })
    }
    $isSsd = [bool]$script:ssd
    if ($isSsd) { $services += 'SysMain' } else { Say '  SysMain left alone: C: was not confirmed as an SSD.' }
    foreach ($name in $services) {
        Attempt "service $name" {
            $svc = Get-Service -Name $name -ErrorAction SilentlyContinue
            if (-not $svc) { Say "  not installed: $name"; return }
            $key = "HKLM:\SYSTEM\CurrentControlSet\Services\$name"
            $start = (Get-Reg $key 'Start').Value
            if ($start -ne 2) { Say "  already Manual or Disabled: $name"; return }
            $delayed = Get-Reg $key 'DelayedAutostart'
            Add-State @{ key = "service|$name"; type = 'service'; name = $name; start = $start; delayed = [bool]($delayed -and $delayed.Value -eq 1); running = ([string]$svc.Status -eq 'Running') }
            Set-Service -Name $name -StartupType Manual
            Changed "service set to Manual: $name"
            if ([string]$svc.Status -eq 'Running') { Stop-Service -Name $name -Force -WarningAction SilentlyContinue }
        }
    }

    Head 'Telemetry tasks'
    # Only the data-collection tasks. The app-compatibility tasks in the same folder stay on.
    $telemetry = @('Microsoft Compatibility Appraiser*', 'ProgramDataUpdater', 'Consolidator', 'UsbCeip', 'KernelCeipTask')
    foreach ($tp in @('\Microsoft\Windows\Application Experience\', '\Microsoft\Windows\Customer Experience Improvement Program\')) {
        foreach ($t in @(Get-ScheduledTask -TaskPath $tp -ErrorAction SilentlyContinue)) {
            foreach ($pattern in $telemetry) { if ($t.TaskName -like $pattern) { Attempt "task $($t.TaskName)" { Disable-Task $t }; break } }
        }
    }

    # ---------- 3. preinstalled apps ----------
    Head 'Preinstalled apps'
    $apps = [ordered]@{
        'Clipchamp.Clipchamp' = '9P1J8S7CCWWT'; 'Microsoft.BingNews' = '9WZDNCRFHVFW'; 'Microsoft.BingWeather' = '9WZDNCRFJ3Q2'
        'Microsoft.MicrosoftSolitaireCollection' = '9WZDNCRFHWD2'; 'Microsoft.Getstarted' = '9WZDNCRDTBJJ'; 'Microsoft.MicrosoftOfficeHub' = '9WZDNCRD29V9'
    }
    $provisioned = @(); Attempt 'reading provisioned apps' { $script:prov = @(Get-AppxProvisionedPackage -Online) }; $provisioned = @($script:prov)
    foreach ($app in $apps.Keys) {
        Attempt "app $app" {
            $pkg = Get-AppxPackage -Name $app
            if ($pkg) {
                Add-State @{ key = "app|$app"; type = 'app'; name = $app; storeId = $apps[$app] }
                $pkg | Remove-AppxPackage
                Changed "app removed: $app"
            } else { Say "  not installed: $app" }
            foreach ($p in @($provisioned | Where-Object { $_.DisplayName -eq $app })) {
                Remove-AppxProvisionedPackage -Online -PackageName $p.PackageName | Out-Null
                Changed "app no longer preinstalled for new accounts: $app"
            }
        }
    }

    # ---------- 4. startup ----------
    Head 'Startup programs'
    # Vendor, security and anti-cheat entries are only listed, never changed.
    $protect = 'asus|armoury|lenovo|\bdell\b|\bhp\b|hewlett|intel|nvidia|\bamd\b|radeon|realtek|rtk|audio|dolby|\bdts\b|nahimic|sonic|razer|synaptics|vanguard|vgtray|faceit|easyanticheat|battleye|securityhealth|defender|malwarebytes'
    $launchers = '^(steam|epicgameslauncher|discord|ubisoft ?connect|uplay|riotclient|eadm|ea ?app|gog ?galaxy|bittorrent|utorrent)|adobe(aam|gcinvoker|updater)|adobe acrobat synchronizer|acrobat assistant|googlechromeautolaunch|microsoftedgeautolaunch'
    $cv = 'Software\Microsoft\Windows\CurrentVersion'
    $places = @(
        @{ Run = "HKCU:\$cv\Run"; Ok = "HKCU:\$cv\Explorer\StartupApproved\Run" }
        @{ Run = "HKLM:\$cv\Run"; Ok = "HKLM:\$cv\Explorer\StartupApproved\Run" }
        @{ Run = 'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Run'; Ok = "HKLM:\$cv\Explorer\StartupApproved\Run32" }
    )
    $items = @()
    foreach ($pl in $places) {
        if (-not (Test-Path -LiteralPath $pl.Run)) { continue }
        $k = Get-Item -LiteralPath $pl.Run
        foreach ($n in $k.GetValueNames()) { if ($n) { $items += [pscustomobject]@{ Name = $n; Command = [string]$k.GetValue($n); Ok = $pl.Ok } } }
    }
    foreach ($sf in @(@{ F = [Environment]::GetFolderPath('Startup'); H = 'HKCU:' }, @{ F = [Environment]::GetFolderPath('CommonStartup'); H = 'HKLM:' })) {
        if ($sf.F -and (Test-Path -LiteralPath $sf.F)) {
            foreach ($f in @(Get-ChildItem -LiteralPath $sf.F -File | Where-Object { $_.Name -ne 'desktop.ini' })) {
                $items += [pscustomobject]@{ Name = $f.Name; Command = $f.FullName; Ok = "$($sf.H)\$cv\Explorer\StartupApproved\StartupFolder" }
            }
        }
    }
    $left = @()
    foreach ($it in $items) {
        $approved = Get-Reg $it.Ok $it.Name
        if ($approved -and (([byte[]]$approved.Value)[0] % 2) -eq 1) { Say "  already off: $($it.Name)"; continue }
        if ("$($it.Name) $($it.Command)" -match $protect) { $left += "$($it.Name)  [vendor/security - ask first]" }
        elseif ($it.Name -match $launchers) {
            # Same switch that Task Manager > Startup apps uses, so it can be turned back on there too.
            Attempt "startup $($it.Name)" { Set-Reg $it.Ok $it.Name ([byte[]](3, 0, 0, 0) + [BitConverter]::GetBytes((Get-Date).ToFileTime())) 'Binary' }
        } else { $left += $it.Name }
    }
    $logon = @(Get-ScheduledTask | Where-Object { $_.TaskPath -notlike '\Microsoft\*' -and [string]$_.State -ne 'Disabled' -and @($_.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskLogonTrigger' }).Count })
    foreach ($t in $logon) { $left += "$($t.TaskName)  [sign-in task]" }
    if ($IncludeUpdaters) {
        foreach ($t in @(Get-ScheduledTask | Where-Object { $_.TaskName -match '^(Adobe Acrobat Update|AdobeGCInvoker|GoogleUpdate|GoogleUpdater|MicrosoftEdgeUpdate)' })) { Attempt "task $($t.TaskName)" { Disable-Task $t } }
    } else { Say '  Adobe/Chrome/Edge update tasks left on, because they deliver security fixes.' }
    Say '  Still on (your call):'
    foreach ($l in $left) { Say "    - $l" }

    Attempt 'background apps' { Set-Reg "HKCU:\$cv\BackgroundAccessApplications" 'GlobalUserDisabled' 1 }

    # ---------- 5. browsers ----------
    Head 'Browsers'
    function Test-App($Exe) { (Test-Path "HKLM:\$cv\App Paths\$Exe") -or (Test-Path "HKCU:\$cv\App Paths\$Exe") }
    if (Test-App 'msedge.exe') { Attempt 'Edge policies' {
        $p = 'HKLM:\SOFTWARE\Policies\Microsoft\Edge'
        Set-Reg $p 'SleepingTabsEnabled' 1; Set-Reg $p 'BackgroundModeEnabled' 0; Set-Reg $p 'StartupBoostEnabled' 0 } }
    if (Test-App 'chrome.exe') { Attempt 'Chrome policies' {
        $p = 'HKLM:\SOFTWARE\Policies\Google\Chrome'
        Set-Reg $p 'HighEfficiencyModeEnabled' 1; Set-Reg $p 'BackgroundModeEnabled' 0 } }
}

# ---------- 6. report ----------
Head 'Result'
$ramAfter = Get-Ram
if (-not $BackupOnly) { Compare-Ram $ramBefore $ramAfter; Say '  The real difference shows after a restart: run this script again with -Measure.' }
Say "  Pagefile system managed: $($ramAfter.AutoPagefile)"
Say "  Changes made: $($script:Changes.Count)   Problems: $($script:Problems.Count)"
foreach ($p in $script:Problems) { Say "    ! $p" 'Yellow' }
Say "  Undo script: $(Join-Path $Backup 'Rollback.ps1')"
if ($BackupOnly) { Say '  No settings were changed. No restart needed.' } else { Say '  Restart your laptop to finish.' 'Cyan' }
$reportName = 'report-{0}.txt' -f (Get-Date -Format 'yyyyMMdd-HHmmss')
$script:Report | Set-Content -LiteralPath (Join-Path $Backup $reportName)
Copy-Item -LiteralPath (Join-Path $Backup $reportName) -Destination $Vault -Force
