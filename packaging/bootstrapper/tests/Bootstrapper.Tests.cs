using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Threading;
using System.Threading.Tasks;
using Nirmal.Bootstrapper;
using Nirmal.Bootstrapper.UI;

internal static partial class BootstrapperTests
{
    static int checks;
    static string root;
    static Catalog catalog;
    static readonly CancellationToken None = CancellationToken.None;

    [STAThread]
    static int Main(string[] args)
    {
        try
        {
            root = args[0];
            catalog = new Catalog();
            TestCatalog();
            TestHardware();
            TestLocal();
            TestTransfer();
            TestPatch();
            TestOfflineCache();
            TestWindow();
            Console.WriteLine("PASS: " + checks + " assertions");
            return 0;
        }
        catch (Exception e) { Console.Error.WriteLine(e); return 1; }
    }

    static void Check(bool condition, string message)
    {
        if (!condition) throw new Exception(message);
        checks++;
    }

    static void Reject<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { checks++; return; }
        throw new Exception("Expected " + typeof(T).Name);
    }

    static void TestCatalog()
    {
        Check(Catalog.Pack(0).Length == 3 && Catalog.Pack(1).Length == 6 && Catalog.Pack(2).Length == 10, "pack tiers");
        Check(Catalog.Pack(0).All(Catalog.Pack(1).Contains) && Catalog.Pack(1).All(Catalog.Pack(2).Contains), "packs cumulative");
        Check(catalog.Select(new[] { "kiyo-ltx-v1.2" }).Count(a => a.Model == "rfdetr-seg-medium") == 3, "detector dependency");
        Check(catalog.Select(Catalog.Pack(2)).Length == catalog.All.Length, "full manifest coverage");
        var options = new InstallOptions();
        Reject<PreflightException>(() => Catalog.RequireConsent(options, catalog.Select(Catalog.Pack(0))));
        options.Accepted = true;
        Catalog.RequireConsent(options, catalog.Select(Catalog.Pack(0)));
        Reject<PreflightException>(() => Catalog.RequireConsent(options, catalog.Select(Catalog.Pack(1))));
        Reject<PreflightException>(() => Catalog.RequireConsent(options, catalog.Select(new[] { "gfpgan-v1.4" })));
        options.RestrictedAccepted = true;
        Catalog.RequireConsent(options, catalog.All);
        string json = Program.ReadEmbeddedText("model-assets.json");
        Reject<InvalidDataException>(() => AssetManifest.Parse(json.Replace("https://", "http://"), "model"));
        Reject<InvalidDataException>(() => AssetManifest.Parse(json.Replace("models/restoration", "models/../bad"), "model"));
        Reject<InvalidDataException>(() => AssetManifest.Parse(json.Replace("\"version\":", "\"unexpected\": 1, \"version\":"), "model"));
        Reject<InvalidDataException>(() => AssetManifest.Parse(json.Replace("\"required\": true", "\"required\": \"true\""), "model"));
        Check(Program.Payload().Length < 1024, "test resource must be a stub");
        Console.WriteLine("PASS catalog, profiles, consent and path boundaries");
    }

    static void TestHardware()
    {
        var cpu = PreflightChecker.Parse("");
        var starter = PreflightChecker.Parse("NVIDIA GeForce RTX 3060, 6144, 621, WDDM");
        var pro = PreflightChecker.Parse("NVIDIA RTX 3060,6144,621,WDDM\nNVIDIA RTX 4070,12282,621,WDDM");
        Check(!cpu.Nvidia && cpu.Banner.Contains("CPU"), "CPU fallback");
        Check(!starter.Pro && starter.Banner.Contains("Starter Fast"), "6 GB");
        Check(pro.Pro && pro.Banner.Contains("Pro Studio"), "12 GB");
        Check(!PreflightChecker.Parse("NVIDIA GPU,12000,621,TCC").Wddm, "TCC");
        var actual = PreflightChecker.Detect(None);
        Console.WriteLine("Live probe: " + actual.Banner + " | " + actual.Driver + " | " + actual.Mode + " | WebView2 " + PreflightChecker.WebView2());
        Check(PreflightChecker.Free(Path.GetPathRoot(root)) > 0, "free space");
    }

    static Asset Fixture(string file)
    {
        return new Asset { Id = "test", Kind = "model", FileName = "restorer.safetensors", Model = "kiyo-v4",
            Url = "https://assets.example.invalid/file", Target = "models/v4/restorer.safetensors", Format = "file",
            Bytes = new FileInfo(file).Length, Sha256 = Files.Digest(file, None) };
    }

    static void TestLocal()
    {
        string folder = Path.Combine(root, "source");
        Directory.CreateDirectory(Path.Combine(folder, "nested"));
        string valid = Path.Combine(folder, "nested", "renamed.bin");
        File.WriteAllText(valid, "pinned content");
        var asset = Fixture(valid);
        File.WriteAllText(Path.Combine(folder, asset.FileName), "broken content");
        File.WriteAllText(Path.Combine(folder, "GPEN-BFR-512.onnx"), "damaged");
        var scan = LocalWeights.Scan(folder, new[] { asset }, None);
        Check(scan.Found(asset) && scan.ByHash[asset.Sha256] == valid, "renamed verified model");
        Check(scan.Unverified.Count == 2 && !scan.Imports.Any(), "filename does not bypass pin");
        string copy = Path.Combine(root, "models", asset.FileName);
        Files.Adopt(valid, copy, asset, None);
        Check(Files.Pinned(copy, asset, None) && Files.Pinned(valid, asset, None), "adoption preserves source");
        File.WriteAllText(copy, "user file");
        Reject<IOException>(() => Files.Adopt(valid, copy, asset, None));
        Check(File.ReadAllText(copy) == "user file", "source not overwritten");
        Reject<OperationCanceledException>(() => LocalWeights.Scan(folder, new[] { asset }, new CancellationToken(true)));
        string modelDir = Path.Combine(root, "模型");
        Files.Text(Path.Combine(root, "models.path"), modelDir + "\r\n");
        Check(Preflight.SavedModelPath(root, folder) == modelDir, "UTF-8 persistence");
        Console.WriteLine("PASS SHA-256 adoption, renamed weights, damaged files, cancellation, UTF-8");
    }

    sealed class RangeServer : HttpMessageHandler
    {
        internal byte[] Data;
        internal long Offset;
        internal Uri Address;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            Address = request.RequestUri;
            Offset = request.Headers.Range == null ? 0 : request.Headers.Range.Ranges.Single().From.Value;
            var content = new ByteArrayContent(Data, (int)Offset, Data.Length - (int)Offset);
            content.Headers.ContentRange = new ContentRangeHeaderValue(Offset, Data.Length - 1, Data.Length);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.PartialContent) { Content = content });
        }
    }

    static void TestTransfer()
    {
        var opt = new InstallOptions { Mirror = Transfer.Mirror("https://mirror.example.invalid/files") };
        Reject<InvalidDataException>(() => Transfer.Mirror("http://mirror.invalid"));
        Reject<InvalidDataException>(() => Transfer.Mirror("https://user:key@mirror.invalid"));
        Reject<InvalidDataException>(() => Transfer.Mirror("https://mirror.invalid/?password=x"));
        var server = new RangeServer { Data = new byte[2000000] };
        new Random(53).NextBytes(server.Data);
        string source = Path.Combine(root, "bytes"), target = Path.Combine(root, "received");
        File.WriteAllBytes(source, server.Data);
        File.WriteAllBytes(target + ".part", server.Data.Take(200000).ToArray());
        var asset = Fixture(source);
        opt.Control.SetLimit(5);
        var clock = Stopwatch.StartNew();
        using (var client = new HttpClient(server))
        using (var atPause = new ManualResetEventSlim())
        {
            Task transfer = Task.Run(() => Transfer.Fetch(client, asset, target, opt, (done, speed) => {
                if (!atPause.IsSet && done < asset.Bytes) { opt.Control.Pause(true); atPause.Set(); }
            }, None));
            Check(atPause.Wait(5000), "transfer did not pause");
            long paused = new FileInfo(target + ".part").Length;
            Thread.Sleep(170);
            Check(paused == new FileInfo(target + ".part").Length && !transfer.IsCompleted, "pause advanced");
            opt.Control.Pause(false);
            Check(transfer.Wait(10000), "resume timeout");
            Check(server.Offset == 200000 && server.Address.AbsoluteUri == "https://mirror.example.invalid/files/restorer.safetensors", "Range or mirror");
            Check(Files.Pinned(target, asset, None) && !File.Exists(target + ".part"), "resumed pin");
            Check(clock.ElapsedMilliseconds >= 460, "speed cap exceeded");
            Console.WriteLine("PASS resumed 1800000 bytes at 5 MB/s with 170 ms pause in " + clock.ElapsedMilliseconds + " ms");
        }
        opt.Control.Pause(true);
        using (var cancel = new CancellationTokenSource(50))
            Reject<OperationCanceledException>(() => opt.Control.Wait(1, cancel.Token));
        opt.Control.SetLimit(0);
        opt.Mode = InstallMode.Offline;
        Check(BootstrapInstaller.Offline(opt), "offline mode");
    }

    static void TestOfflineCache()
    {
        var options = new InstallOptions { TempRoot = root, Version = "test", KeepCache = true, ModelKeys = Catalog.Pack(0) };
        string folder = Preflight.Staging(options);
        string payloads = Path.Combine(folder, "payloads");
        Directory.CreateDirectory(payloads);
        string modelPath = Path.Combine(payloads, "restorer.safetensors");
        string runtimePath = Path.Combine(payloads, "runtime.zip");
        File.WriteAllText(modelPath, "pinned local model");
        File.WriteAllText(runtimePath, "pinned runtime");
        var model = Fixture(modelPath);
        model.Version = "1";
        var runtime = Fixture(runtimePath);
        runtime.Id = "runtime";
        runtime.Version = "1";
        runtime.Kind = "runtime";
        runtime.Model = null;
        runtime.Format = "zip";
        runtime.FileName = "runtime.zip";
        runtime.Target = "runtime/test";
        BootstrapInstaller.SaveBundle(folder, new[] { runtime, model }, None);
        options.BundleRoot = folder;
        Check(BootstrapInstaller.Offline(options), "retained cache was not detected");
        options.ModelKeys = Catalog.Pack(1);
        Check(Preflight.Staging(options) != folder, "different packs collide");
        Check(File.ReadAllLines(Path.Combine(folder, "SHA256SUMS")).Length == 4, "incomplete checksums");
        Check(AssetManifest.Parse(File.ReadAllText(Path.Combine(folder, "model-assets.json")), "model").Assets.Single().Sha256 == model.Sha256, "exported pin");
        Console.WriteLine("PASS portable cache and Auto offline selection");
    }

    static void TestPatch()
    {
        string zip = Path.Combine(root, "test.zip");
        using (var z = ZipFile.Open(zip, ZipArchiveMode.Create))
        using (var w = new StreamWriter(z.CreateEntry("bin/tool.dat").Open())) w.Write("ok");
        var asset = Fixture(zip);
        string output = Path.Combine(root, "runtime");
        var state = new BootstrapState();
        state.Assets[asset.Id] = BootstrapInstaller.Extract(asset, zip, output, None);
        var saved = Json.Read<BootstrapState>(Json.Write(state));
        Check(BootstrapInstaller.Reusable(asset, output, saved, None), "installed hashes");
        File.AppendAllText(Path.Combine(output, "bin", "tool.dat"), "bad");
        Check(!BootstrapInstaller.Reusable(asset, output, saved, None), "tampered patch reused");
        using (var z = ZipFile.Open(zip, ZipArchiveMode.Update)) z.CreateEntry("../escape.dat");
        Reject<InvalidDataException>(() => BootstrapInstaller.Extract(asset, zip, output, None));
        Check(!File.Exists(Path.Combine(root, "escape.dat")), "zip traversal");
        var report = new InstallReport { App = true, Models = true, Media = true, Python = true };
        Check(!report.Ready, "missing core import passed");
        report.Service = true;
        Check(report.Ready, "all checks required");
        Console.WriteLine("PASS archive extraction, patch state, traversal rejection and offline readiness");
    }
}
