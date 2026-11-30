# WL01 full run: 8 single-thread shards over work/eligible.txt, detached via hidden WMI processes.
# Resumable: finished users (work/full/user_*.json) are skipped. Logs: work/full_<i>.log, each ends with "SHARD DONE i/8".
$dir = 'C:\Users\jonat\workspace\wt\wl01\artifacts\workload\wl01'
$py = 'C:\Users\jonat\workspace\anki-rwkv\.venv\Scripts\python.exe'
$data = 'C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k'
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
foreach ($i in 0..7) {
    $cmd = "cmd.exe /c `"cd /d $dir && set OMP_NUM_THREADS=1&& set MKL_NUM_THREADS=1&& `"$py`" wl01.py --data $data --users work\eligible.txt --out work\full --shard $i --nshards 8 >> work\full_$i.log 2>&1`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; ProcessStartupInformation=$si}
    "shard $i pid $($r.ProcessId) rc $($r.ReturnValue)"
}
