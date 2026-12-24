# How to put my laptop back to how it was on 24 December 2026

Windows 11, 8 GB RAM (7.7 GB usable). On this date about 7.2 GB was in use with nothing open.

## Do this first: save today's state

This guide only works if the backup exists. Make it **before** running the optimizer, Win11Debloat, or uninstalling anything.

1. Save `Optimize-Win11-RAM.ps1` (in this folder) to Downloads.
2. Right-click Start > **Terminal (Admin)**.
3. Paste this and type `YES` when asked:

```powershell
powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\Optimize-Win11-RAM.ps1" -BackupOnly
```

It creates:

| What | Where |
|---|---|
| Restore point `Pre-Claude-RAM-Opt` | Inside Windows |
| Backup folder with `Rollback.ps1` | `RAM_Opt_Backup` on the Desktop |
| Second copy, which only an administrator can delete | `C:\ProgramData\RAM_Opt_Backup` |

Also copy the Desktop folder to a USB drive or Google Drive, in case the disk fails. Don't upload it to this repo, because the repo is public.

## Going back

Try these in order. Stop when the laptop is right again.

### 1. Undo the optimizer
In **Terminal (Admin)**:

```powershell
powershell -ExecutionPolicy Bypass -File "C:\ProgramData\RAM_Opt_Backup\Rollback.ps1"
```

Restart. This puts back the services, scheduled tasks, startup programs, and Windows, Edge and Chrome settings the optimizer changed. It also reinstalls the apps it removed, which needs internet.

### 2. Use the restore point
Use this if something is still wrong, or if another tool such as Win11Debloat made the change.

1. Search Start for **Create a restore point** and open it.
2. **System Restore** > **Next** > pick `Pre-Claude-RAM-Opt` > **Finish**.

If Windows won't start: turn it off during startup three times, then choose **Troubleshoot > Advanced options > System Restore**.

Programs installed after the restore point are removed. Personal files are not touched.

### 3. Undo single things by hand

| To get back | Do this |
|---|---|
| A program that opened at sign-in | Task Manager > **Startup apps** > right-click > **Enable** |
| Clipchamp, News, Weather, Solitaire, Microsoft 365 | Install from the Microsoft Store |
| Desktop icons | Right-click desktop > **View** > **Show desktop icons** |
| Widgets or the search box | Right-click taskbar > **Taskbar settings** |
| LabVIEW / NI software | Reinstall from ni.com and sign in for the licence |
| Armoury Crate (if replaced by G-Helper) | Reinstall from the ASUS support page for the laptop model |

## What can't be brought back

- Data inside removed apps, such as Clipchamp drafts and Solitaire progress saved only on this laptop.
- "Preinstalled for new Windows accounts" status of removed apps. This account is not affected.
- Restore points don't last forever. Windows deletes old ones when it needs space.

For an exact copy of the whole laptop, make a full disk image to an external drive.

## Checking the result

After a restart, wait 5 minutes with nothing open, then run:

```powershell
powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\Optimize-Win11-RAM.ps1" -Measure
```
