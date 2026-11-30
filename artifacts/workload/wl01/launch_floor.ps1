# WL01 floor rerun: users whose equal-memorized (or equal-workload) match was clamped at DR 0.70, rerun with a grid down to 0.40.
# 6 single-thread shards over work/floor_users.txt -> work/floor/ ; logs work/floor_<i>.log end with "SHARD DONE i/6".
$dir = 'C:\Users\jonat\workspace\wt\wl01\artifacts\workload\wl01'
$py = 'C:\Users\jonat\workspace\anki-rwkv\.venv\Scripts\python.exe'
$data = 'C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k'
$grid = '0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.83,0.86,0.88,0.90,0.92,0.94,0.95,0.96,0.97,0.98,0.99'
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
foreach ($i in 0..5) {
    $cmd = "cmd.exe /c `"cd /d $dir && set OMP_NUM_THREADS=1&& set MKL_NUM_THREADS=1&& set WL01_DR_GRID=$grid&& `"$py`" wl01.py --data $data --users work\floor_users.txt --out work\floor --shard $i --nshards 6 >> work\floor_$i.log 2>&1`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; ProcessStartupInformation=$si}
    "shard $i pid $($r.ProcessId) rc $($r.ReturnValue)"
}
