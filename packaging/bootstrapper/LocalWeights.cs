using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;

namespace Nirmal.Bootstrapper
{
    internal static class Files
    {
        public static void CheckPath(string path)
        {
            for (string p = Path.GetFullPath(path); p != null; p = Path.GetDirectoryName(p))
                if ((File.Exists(p) || Directory.Exists(p)) && (File.GetAttributes(p) & FileAttributes.ReparsePoint) != 0)
                    throw new IOException("Choose a path without junctions or links: " + p);
        }

        public static string Digest(string file, CancellationToken token)
        {
            using (var stream = File.OpenRead(file))
            using (var sha = SHA256.Create())
            {
                byte[] buffer = new byte[1024 * 128];
                int count;
                while ((count = stream.Read(buffer, 0, buffer.Length)) > 0)
                {
                    token.ThrowIfCancellationRequested();
                    sha.TransformBlock(buffer, 0, count, null, 0);
                }
                sha.TransformFinalBlock(buffer, 0, 0);
                return BitConverter.ToString(sha.Hash).Replace("-", "").ToLowerInvariant();
            }
        }

        public static bool Pinned(string path, Asset asset, CancellationToken token)
        {
            return File.Exists(path) && new FileInfo(path).Length == asset.Bytes && Digest(path, token) == asset.Sha256;
        }

        public static void Promote(string temp, string dest)
        {
            CheckPath(dest);
            if (File.Exists(dest)) File.Replace(temp, dest, null);
            else File.Move(temp, dest);
        }

        public static void Atomic(string dest, Action<Stream> write, Asset pin, CancellationToken token)
        {
            CheckPath(dest);
            Directory.CreateDirectory(Path.GetDirectoryName(dest));
            string temp = dest + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                using (var output = new FileStream(temp, FileMode.CreateNew, FileAccess.Write)) write(output);
                token.ThrowIfCancellationRequested();
                if (pin != null && !Pinned(temp, pin, token)) throw new InvalidDataException("SHA-256 mismatch: " + pin.FileName);
                Promote(temp, dest);
            }
            finally { if (File.Exists(temp)) File.Delete(temp); }
        }

        public static void Text(string dest, string text)
        {
            Atomic(dest, output => {
                using (var writer = new StreamWriter(output, new System.Text.UTF8Encoding(false))) writer.Write(text);
            }, null, CancellationToken.None);
        }

        public static void Adopt(string source, string target, Asset asset, CancellationToken token)
        {
            if (Pinned(target, asset, token)) return;
            // Never overwrite a different checkpoint, even when it has a familiar name.
            if (File.Exists(target)) throw new IOException("A different file already exists. Choose another destination or move " + target);
            using (var input = File.OpenRead(source))
                Atomic(target, output => input.CopyToAsync(output, 131072, token).GetAwaiter().GetResult(), asset, token);
        }
    }

    internal sealed class LocalWeights
    {
        // GPEN is an optional local import only. Never substitute it for the face checkpoints.
        static readonly Asset[] Gpen = {
            GpenPin("256", 75792988, "bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25"),
            GpenPin("512", 284250449, "0960f836488735444d508b588e44fb5dfd19c68fde9163ad7878aa24d1d5115e"),
            GpenPin("1024", 285203703, "bcd31aa52110a2005efc96abbab4546d57e42482648f08715b552423d96b381b")
        };

        static Asset GpenPin(string size, long bytes, string hash)
        {
            string name = "GPEN-BFR-" + size + ".onnx";
            return new Asset { Id = "gpen-" + size, Model = "gpen-" + size, Kind = "model", FileName = name,
                Bytes = bytes, Sha256 = hash, Format = "file", Target = "models/restoration/specialists/" + name };
        }

        internal readonly Dictionary<string, string> ByHash = new Dictionary<string, string>();
        internal readonly List<string> Unverified = new List<string>();
        internal IEnumerable<Asset> Imports { get { return Gpen.Where(a => ByHash.ContainsKey(a.Sha256)); } }
        internal bool Found(Asset asset) { return ByHash.ContainsKey(asset.Sha256); }

        internal static LocalWeights Scan(string folder, IEnumerable<Asset> candidates, CancellationToken token)
        {
            var result = new LocalWeights();
            if (String.IsNullOrWhiteSpace(folder)) return result;
            if (!Directory.Exists(folder)) throw new DirectoryNotFoundException("Choose an existing weights folder.");
            Files.CheckPath(folder);
            var pins = candidates.Where(a => a.Model != null).Concat(Gpen).ToList();
            var names = new HashSet<string>(pins.SelectMany(a => new[] { a.FileName, Path.GetFileName(a.Target) }), StringComparer.OrdinalIgnoreCase);
            var bySize = pins.ToLookup(a => a.Bytes);
            var pending = new Stack<string>();
            pending.Push(folder);
            while (pending.Count != 0)
            {
                token.ThrowIfCancellationRequested();
                var dir = new DirectoryInfo(pending.Pop());
                foreach (var entry in dir.EnumerateFileSystemInfos())
                {
                    token.ThrowIfCancellationRequested();
                    if ((entry.Attributes & FileAttributes.ReparsePoint) != 0) continue;
                    var file = entry as FileInfo;
                    if (file == null) { pending.Push(entry.FullName); continue; }
                    if (bySize.Contains(file.Length))
                    {
                        var digest = Files.Digest(file.FullName, token);
                        if (bySize[file.Length].Any(a => a.Sha256 == digest))
                        {
                            result.ByHash[digest] = entry.FullName;
                            continue;
                        }
                    }
                    if (names.Contains(file.Name) || file.Name.StartsWith("GPEN-BFR-", StringComparison.OrdinalIgnoreCase))
                        result.Unverified.Add(file.Name);
                }
            }
            return result;
        }
    }
}
