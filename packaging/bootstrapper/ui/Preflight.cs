using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32;

namespace Nirmal.Bootstrapper.UI
{
    internal sealed class DriveNeed
    {
        internal string Root, Uses;
        internal long Needed, Free;
    }

    // A problem the person can fix on the options screen; the message is shown as is.
    internal sealed class PreflightException : Exception
    {
        public PreflightException(string message) : base(message) { }
    }

    // Folder and free-space rules, without any window code. Everything here may touch slow disks: call it off the UI thread.
    internal static class Preflight
    {
        public static InstallOptions Folders(string version, string appDir, string tempRoot, string modelsDir)
        {
            if (String.IsNullOrWhiteSpace(appDir) || String.IsNullOrWhiteSpace(tempRoot) || String.IsNullOrWhiteSpace(modelsDir))
                throw new PreflightException("Choose all three folders before installing.");
            return new InstallOptions {
                Version = version,
                AppDir = FullPath(appDir, "application"), TempRoot = FullPath(tempRoot, "temporary downloads"),
                ModelsDir = FullPath(modelsDir, "model")
            };
        }

        private static string FullPath(string value, string label)
        {
            try
            {
                return PathPolicy.Folder(value);
            }
            catch (Exception)
            {
                throw new PreflightException("The " + label + " folder needs a full path, such as D:\\Nirmal.");
            }
        }

        // The folder rule that can be told from the paths alone, so the options screen can show it while choosing. Null = fine.
        public static string Overlap(InstallOptions options)
        {
            string staging = Staging(options);
            if (options.AppDir.Length <= 3 || options.ModelsDir.Length <= 3 || options.ModelsDir.Contains(";"))
                return "Choose separate application and model subfolders, without semicolons.";
            if ((IsSameOrBelow(options.ModelsDir, options.AppDir) || IsSameOrBelow(options.AppDir, options.ModelsDir))
                && !PathPolicy.IsLegacyModels(options.AppDir, options.ModelsDir))
                return "Keep the model folder separate from the application folder so models stay in place during upgrades or removal.";
            if (IsSameOrBelow(staging, options.AppDir) || IsSameOrBelow(staging, options.ModelsDir)
                || IsSameOrBelow(options.AppDir, staging) || IsSameOrBelow(options.ModelsDir, staging))
                return "Choose a temporary downloads folder outside the application and model folders.";
            return null;
        }

        internal static string Staging(InstallOptions options)
        {
            string pack = String.Join("-", (options.ModelKeys ?? new string[0]).OrderBy(x => x));
            // Isolate each portable selection from partial transfers and previous bundles.
            string suffix = "";
            if (options.KeepCache)
            {
                using (var digest = System.Security.Cryptography.SHA256.Create())
                    suffix = "-offline-" + BitConverter.ToString(digest.ComputeHash(Encoding.UTF8.GetBytes(pack)), 0, 6).Replace("-", "");
            }
            return Path.Combine(options.TempRoot, "NirmalOnlineSetup-v" + options.Version + suffix);
        }

        public static void Check(InstallOptions options, Catalog catalog, System.Threading.CancellationToken token)
        {
            Catalog.RequireConsent(options, catalog.Select(options.ModelKeys));
            string overlap = Overlap(options);
            if (!options.Maintenance)
            {
                using (var payload = Program.Payload())
                    if (payload == null || payload.Length < 1024)
                        throw new PreflightException("This preview contains no Studio installer. Use --ui-demo or build with Inno Setup.");
            }
            var gpu = PreflightChecker.Detect(token);
            if (!gpu.Wddm) throw new PreflightException("CUDA installation requires an NVIDIA GPU with a working WDDM driver. " + gpu.Banner);
            if (!PreflightChecker.WebView2()) throw new PreflightException("Install Microsoft Edge WebView2 Evergreen before continuing.");
            if (options.Maintenance && !File.Exists(Path.Combine(options.AppDir, "nirmal-studio.exe")))
                throw new PreflightException("The Studio executable is missing. Run the full installer.");
            if (overlap != null) throw new PreflightException(overlap);
            foreach (DriveNeed drive in Drives(options, catalog))
            {
                if (drive.Free < 0)
                    throw new PreflightException("Could not read the free space on " + drive.Root + ". Check that the drive is connected.");
                if (drive.Free < drive.Needed)
                    throw new PreflightException(drive.Root + " needs about " + Units.Size(drive.Needed) + " free for " + drive.Uses
                        + "; it has " + Units.Size(drive.Free) + ". Choose another folder or free up space.");
            }
            try
            {
                foreach (string folder in new string[] { options.AppDir, options.TempRoot, options.ModelsDir })
                {
                    Files.CheckPath(folder);
                    Directory.CreateDirectory(folder);
                    ProbeWritable(folder);
                }
            }
            catch (Exception error)
            {
                throw new PreflightException("One of the chosen folders cannot be written to: " + Reason(error));
            }
            PrepareStaging(Staging(options));
        }

        private static void PrepareStaging(string directory)
        {
            try { Files.CheckPath(directory); Directory.CreateDirectory(directory); }
            catch (Exception error)
            {
                throw new PreflightException("Could not prepare the temporary downloads folder: " + Reason(error));
            }
        }

        private static void ProbeWritable(string directory)
        {
            string probe = Path.Combine(directory, ".nirmal-write-check-" + Guid.NewGuid().ToString("N"));
            using (FileStream output = new FileStream(probe, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                output.WriteByte(1);
            File.Delete(probe);
        }

        public static List<DriveNeed> Drives(InstallOptions options, Catalog catalog)
        {
            var selected = catalog.Select(options.ModelKeys);
            var drives = new Dictionary<string, DriveNeed>(StringComparer.OrdinalIgnoreCase);
            Action<string, long, string> add = (path, bytes, label) =>
            {
                string root = Path.GetPathRoot(path);
                DriveNeed drive;
                if (!drives.TryGetValue(root, out drive))
                {
                    drive = new DriveNeed { Root = root, Free = PreflightChecker.Free(root) };
                    drives.Add(root, drive);
                }
                drive.Needed += bytes;
                drive.Uses += (String.IsNullOrEmpty(drive.Uses) ? "" : ", ") + label;
            };
            add(options.AppDir, catalog.RuntimeMinimum, "Studio and engine");
            add(options.ModelsDir, Math.Max(catalog.ModelMinimum, selected.Where(a => a.Model != null &&
                !File.Exists(a.Destination(options))).Sum(a => a.Bytes)), "models");
            add(options.TempRoot, !options.KeepCache && BootstrapInstaller.Offline(options) ? 0 :
                selected.Where(a => !File.Exists(Path.Combine(Staging(options), "payloads", a.FileName))).Sum(a => a.Bytes), "downloads");
            return drives.Values.ToList();
        }

        public static string LocalData(params string[] parts)
        {
            return Path.Combine(new string[] { Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData) }.Concat(parts).ToArray());
        }

        public static string SavedModelPath()
        {
            return SavedModelPath(LocalData("Nirmal"), ExistingInstall() ?? LocalData("Programs", "Nirmal Studio"));
        }

        internal static string SavedModelPath(string dataDir, string appDir)
        {
            foreach (string folder in new[] { dataDir, appDir })
            {
                try
                {
                    string file = Path.Combine(folder, "models.path");
                    if (!File.Exists(file)) continue;
                    using (var reader = new StreamReader(file, Encoding.UTF8, true))
                    {
                        string saved;
                        while ((saved = reader.ReadLine()) != null)
                        {
                            if (!String.IsNullOrWhiteSpace(saved)) return PathPolicy.Folder(saved);
                        }
                    }
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
                catch (ArgumentException) { }
                catch (NotSupportedException) { }
            }
            string legacy = Path.Combine(appDir, "app", "models");
            if (ContainsModels(legacy)) return legacy;
            return Path.Combine(dataDir, "models");
        }

        private static bool ContainsModels(string folder)
        {
            try
            {
                if (!Directory.Exists(folder) || (File.GetAttributes(folder) & FileAttributes.ReparsePoint) != 0) return false;
                return Directory.EnumerateFiles(folder).Any() || Directory.EnumerateDirectories(folder).Any(ContainsModels);
            }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        // The folder of an installed Nirmal, or null.
        public static string ExistingInstall()
        {
            const string uninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\{D51D9F19-18B5-4D73-B9CA-5E3776728B40}_is1";
            foreach (RegistryKey root in new RegistryKey[] { Registry.CurrentUser, Registry.LocalMachine })
            {
                try
                {
                    using (RegistryKey key = root.OpenSubKey(uninstallKey, false))
                    {
                        string location = key == null ? null : key.GetValue("InstallLocation") as string;
                        if (String.IsNullOrWhiteSpace(location)) continue;
                        string folder = PathPolicy.Folder(location);
                        if (File.Exists(Path.Combine(folder, "nirmal-studio.exe"))) return folder;
                    }
                }
                catch { }
            }
            return null;
        }

        private static bool IsSameOrBelow(string candidate, string root)
        {
            char[] slashes = new char[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar };
            string fullCandidate = candidate.TrimEnd(slashes), fullRoot = root.TrimEnd(slashes);
            return String.Equals(fullCandidate, fullRoot, StringComparison.OrdinalIgnoreCase)
                || fullCandidate.StartsWith(fullRoot + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
        }

        public static string Reason(Exception error)
        {
            string message = error == null ? null : error.GetBaseException().Message;
            return String.IsNullOrWhiteSpace(message) ? "An unknown error occurred." : message;
        }
    }

    // The modern Windows folder dialog; .NET Framework only wraps the old tree one.
    internal static class FolderPicker
    {
        public static string Pick(IntPtr owner, string title, string start)
        {
            IFileOpenDialog dialog = (IFileOpenDialog)new FileOpenDialogClass();
            try
            {
                uint options;
                dialog.GetOptions(out options);
                dialog.SetOptions(options | 0x20 | 0x40 | 0x8); // pick folders, real file system only, keep the current directory
                dialog.SetTitle(title);
                IShellItem folder = Nearest(start);
                if (folder != null) dialog.SetFolder(folder);
                if (dialog.Show(owner) != 0) return null;
                IShellItem picked;
                dialog.GetResult(out picked);
                string path;
                picked.GetDisplayName(0x80058000, out path); // SIGDN_FILESYSPATH
                return path;
            }
            finally { Marshal.ReleaseComObject(dialog); }
        }

        private static IShellItem Nearest(string path)
        {
            try
            {
                while (!String.IsNullOrEmpty(path) && !Directory.Exists(path)) path = Path.GetDirectoryName(path);
                if (String.IsNullOrEmpty(path)) return null;
                Guid id = typeof(IShellItem).GUID;
                IShellItem item;
                return SHCreateItemFromParsingName(path, IntPtr.Zero, ref id, out item) == 0 ? item : null;
            }
            catch (ArgumentException) { return null; }
        }

        [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
        private static extern int SHCreateItemFromParsingName(string path, IntPtr context, ref Guid id, out IShellItem item);

        [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")]
        private class FileOpenDialogClass { }

        [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IShellItem
        {
            void BindToHandler(IntPtr context, ref Guid handler, ref Guid id, out IntPtr result);
            void GetParent(out IShellItem parent);
            void GetDisplayName(uint form, [MarshalAs(UnmanagedType.LPWStr)] out string name);
            void GetAttributes(uint prism, out uint attributes);
            void Compare(IShellItem other, uint hint, out int order);
        }

        // Only the methods used here have real signatures; the rest hold their place in the table.
        [ComImport, Guid("d57c7288-d4ad-4768-be02-9d969532d960"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IFileOpenDialog
        {
            [PreserveSig] int Show(IntPtr owner);
            void SetFileTypes();
            void SetFileTypeIndex();
            void GetFileTypeIndex();
            void Advise();
            void Unadvise();
            void SetOptions(uint options);
            void GetOptions(out uint options);
            void SetDefaultFolder(IShellItem folder);
            void SetFolder(IShellItem folder);
            void GetFolder(out IShellItem folder);
            void GetCurrentSelection(out IShellItem item);
            void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
            void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string name);
            void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
            void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
            void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
            void GetResult(out IShellItem item);
        }
    }
}
