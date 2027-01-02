# Which process holds the committed memory that belongs to no process?
#
# Windows charges a pagefile-backed shared-memory section to the commit total when it is created,
# and to no process's private bytes. A process that keeps creating such sections and never closes
# them shows up only as "Committed Bytes" growing (see commit_watch.ps1). This script counts, for
# every process it may open, the section handles that are backed by the pagefile and adds up their
# sizes. It reads handle tables and section sizes only, never memory contents, and changes nothing.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local/section_census.ps1
#   ... -MinMB 100          # list processes holding at least this much (default 50)
#
# A section shared by two processes is counted in both, so the column does not add up to the
# commit total; the largest holder is what matters.
param([int]$MinMB = 50)

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public class SectionRow {
    public int Pid; public int Sections; public int Unread; public long PagefileBytes; public long LargestBytes;
    public int Handles;
}

public static class SectionCensus {
    [DllImport("ntdll.dll")] static extern int NtQuerySystemInformation(int cls, IntPtr buf, int len, out int ret);
    [DllImport("ntdll.dll")] static extern int NtQueryObject(IntPtr h, int cls, IntPtr buf, int len, out int ret);
    [DllImport("ntdll.dll")] static extern int NtQuerySection(IntPtr h, int cls, IntPtr buf, IntPtr len, IntPtr ret);
    [DllImport("kernel32.dll")] static extern IntPtr OpenProcess(int access, bool inherit, int pid);
    [DllImport("kernel32.dll")] static extern bool DuplicateHandle(IntPtr sp, IntPtr sh, IntPtr dp, out IntPtr dh, int access, bool inherit, int options);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();

    // a reserved section (SEC_RESERVE) costs no commit until its pages are committed: left out
    const int SEC_IMAGE = 0x1000000, SEC_FILE = 0x800000, SEC_RESERVE = 0x4000000;

    static string TypeName(IntPtr h) {
        IntPtr buf = Marshal.AllocHGlobal(4096);
        try {
            int ret;
            if (NtQueryObject(h, 2, buf, 4096, out ret) != 0) return null;
            int len = Marshal.ReadInt16(buf, 0);
            IntPtr str = Marshal.ReadIntPtr(buf, 8);
            return Marshal.PtrToStringUni(str, len / 2);
        } finally { Marshal.FreeHGlobal(buf); }
    }

    public static List<SectionRow> Run() {
        int size = 1 << 24, ret;
        IntPtr buf = Marshal.AllocHGlobal(size);
        while (true) {
            int st = NtQuerySystemInformation(64, buf, size, out ret);
            if (st == 0) break;
            Marshal.FreeHGlobal(buf);
            if (st != unchecked((int)0xC0000004)) throw new Exception("NtQuerySystemInformation " + st.ToString("X"));
            size = ret + (1 << 20);
            buf = Marshal.AllocHGlobal(size);
        }
        long n = Marshal.ReadInt64(buf, 0);
        var byPid = new Dictionary<int, List<long[]>>();
        for (long i = 0; i < n; i++) {
            IntPtr e = new IntPtr(buf.ToInt64() + 16 + i * 40);
            int pid = (int)Marshal.ReadInt64(e, 8);
            long handle = Marshal.ReadInt64(e, 16);
            int type = (ushort)Marshal.ReadInt16(e, 30);
            List<long[]> l;
            if (!byPid.TryGetValue(pid, out l)) { l = new List<long[]>(); byPid[pid] = l; }
            l.Add(new long[] { handle, type });
        }
        Marshal.FreeHGlobal(buf);

        var typeNames = new Dictionary<int, string>();
        var rows = new List<SectionRow>();
        IntPtr me = GetCurrentProcess();
        IntPtr info = Marshal.AllocHGlobal(64);
        foreach (var kv in byPid) {
            IntPtr proc = OpenProcess(0x40, false, kv.Key);
            if (proc == IntPtr.Zero) continue;
            var row = new SectionRow { Pid = kv.Key, Handles = kv.Value.Count };
            foreach (var h in kv.Value) {
                int type = (int)h[1];
                string name;
                if (!typeNames.TryGetValue(type, out name)) {
                    IntPtr probe;
                    if (DuplicateHandle(proc, new IntPtr(h[0]), me, out probe, 0, false, 2)) {
                        name = TypeName(probe);
                        CloseHandle(probe);
                        if (name != null) typeNames[type] = name;
                    }
                }
                if (name != "Section") continue;
                row.Sections++;
                IntPtr dup;
                if (!DuplicateHandle(proc, new IntPtr(h[0]), me, out dup, 1, false, 0)) { row.Unread++; continue; }
                if (NtQuerySection(dup, 0, info, new IntPtr(24), IntPtr.Zero) == 0) {
                    int attrs = Marshal.ReadInt32(info, 8);
                    long max = Marshal.ReadInt64(info, 16);
                    if ((attrs & (SEC_IMAGE | SEC_FILE | SEC_RESERVE)) == 0) {
                        row.PagefileBytes += max;
                        if (max > row.LargestBytes) row.LargestBytes = max;
                    }
                } else row.Unread++;
                CloseHandle(dup);
            }
            CloseHandle(proc);
            rows.Add(row);
        }
        Marshal.FreeHGlobal(info);
        return rows;
    }
}
'@

$names = @{}
Get-Process | ForEach-Object { $names[$_.Id] = $_.ProcessName }
$rows = [SectionCensus]::Run()
$total = ($rows | Measure-Object PagefileBytes -Sum).Sum
"{0}  processes read: {1}  pagefile-backed sections in all of them: {2:N2} GB (shared ones counted once per holder)" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $rows.Count, ($total / 1GB)
$rows | Where-Object { $_.PagefileBytes -ge $MinMB * 1MB } | Sort-Object PagefileBytes -Descending |
    Select-Object Pid, @{n = 'Name'; e = { $names[$_.Pid] } }, Handles, Sections, Unread,
        @{n = 'PagefileMB'; e = { [math]::Round($_.PagefileBytes / 1MB) } },
        @{n = 'LargestMB'; e = { [math]::Round($_.LargestBytes / 1MB, 1) } } |
    Format-Table -AutoSize
