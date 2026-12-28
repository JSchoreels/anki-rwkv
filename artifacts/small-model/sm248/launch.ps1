param([string]$what)
$d = 'C:\Users\jonat\workspace\wt\sm234-read\artifacts\small-model\sm248'
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$c = "cmd.exe /c `"C:\Users\jonat\workspace\anki-rwkv\.venv\Scripts\python.exe -B -X utf8 $d\instant.py $what > $d\gpu\$what.out 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$c; CurrentDirectory=$d; ProcessStartupInformation=$si}
"$what pid $($r.ProcessId) rc $($r.ReturnValue)"
