using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace Nirmal.Bootstrapper.UI
{
    internal interface IInstallRunner
    {
        IList<ItemProgress> Plan(InstallOptions options);
        void Check(InstallOptions options, CancellationToken token);
        Task Run(InstallOptions options, IProgress<SetupStatus> progress, CancellationToken token);
    }

    // Takes status from any thread and keeps only what the next repaint needs, so the engine can never flood the window.
    internal sealed class StatusInbox : IProgress<SetupStatus>
    {
        internal sealed class Batch
        {
            public SetupStatus Latest;
            public List<ItemProgress> Items;
            public List<KeyValuePair<string, string>> Lines;   // stage id, text
        }

        private const int LinesPerRepaint = 250;
        private const int MaximumWaiting = 4000;
        private readonly object sync = new object();
        private readonly Dictionary<string, ItemProgress> items = new Dictionary<string, ItemProgress>(StringComparer.OrdinalIgnoreCase);
        private readonly List<string> order = new List<string>();
        private readonly Queue<KeyValuePair<string, string>> lines = new Queue<KeyValuePair<string, string>>();
        private SetupStatus latest;

        public void Report(SetupStatus status)
        {
            if (status == null) return;
            lock (sync)
            {
                latest = status;
                if (status.Item != null && status.Item.Id != null)
                {
                    if (!items.ContainsKey(status.Item.Id)) order.Add(status.Item.Id);
                    items[status.Item.Id] = status.Item;
                }
                if (status.LogLine == null) return;
                foreach (string line in status.LogLine.Split('\n'))
                    lines.Enqueue(new KeyValuePair<string, string>(status.StageId, line.TrimEnd('\r')));
                while (lines.Count > MaximumWaiting) lines.Dequeue();
            }
        }

        public Batch Take(bool everything)
        {
            lock (sync)
            {
                Batch batch = new Batch { Latest = latest, Items = order.Select(id => items[id]).ToList(), Lines = new List<KeyValuePair<string, string>>() };
                latest = null; items.Clear(); order.Clear();
                while (lines.Count > 0 && (everything || batch.Lines.Count < LinesPerRepaint)) batch.Lines.Add(lines.Dequeue());
                return batch;
            }
        }
    }

    internal sealed class InstallerRunner : IInstallRunner
    {
        readonly Catalog catalog;
        readonly bool demo;
        bool fail;
        internal InstallerRunner(Catalog catalog, bool demo, bool fail)
        {
            this.catalog = catalog; this.demo = demo; this.fail = fail;
        }

        public IList<ItemProgress> Plan(InstallOptions options)
        {
            return catalog.Select(options.ModelKeys).Select(a => a.Row()).ToList();
        }

        public void Check(InstallOptions options, CancellationToken token)
        {
            string overlap = Preflight.Overlap(options);
            if (overlap != null) throw new PreflightException(overlap);
            Catalog.RequireConsent(options, catalog.Select(options.ModelKeys));
            if (!demo) Preflight.Check(options, catalog, token);
        }

        public Task Run(InstallOptions options, IProgress<SetupStatus> progress, CancellationToken token)
        {
            return Task.Run(async delegate
            {
                if (demo) { await Demo(options, progress, token); return; }
                string file = Preflight.LocalData("Nirmal", "data", "logs", "setup.log");
                Files.CheckPath(file);
                Directory.CreateDirectory(Path.GetDirectoryName(file));
                using (var writer = new StreamWriter(file, true))
                {
                    writer.AutoFlush = true;
                    writer.WriteLine("Nirmal Studio Setup " + DateTime.Now);
                    var output = new LoggedProgress(writer, progress);
                    try { await new BootstrapInstaller(catalog, options, output, token).Run(); }
                    catch (Exception e) { writer.WriteLine("Setup failed. " + e.Message); throw; }
                }
            }, token);
        }

        sealed class LoggedProgress : IProgress<SetupStatus>
        {
            readonly StreamWriter writer;
            readonly IProgress<SetupStatus> target;
            internal LoggedProgress(StreamWriter log, IProgress<SetupStatus> progress) { writer = log; target = progress; }
            public void Report(SetupStatus status)
            {
                if (status.LogLine != null) writer.WriteLine(status.LogLine);
                target.Report(status);
            }
        }

        // Only --ui-demo and --ui-shots enter this path. No disk, network, probes or app launch.
        async Task Demo(InstallOptions options, IProgress<SetupStatus> output, CancellationToken token)
        {
            var items = Plan(options).OrderBy(i => i.Kind == "runtime" ? 0 : 1).ThenByDescending(i => i.TotalBytes).ToList();
            long total = items.GroupBy(i => i.Sha256 ?? i.Id, StringComparer.OrdinalIgnoreCase).Sum(g => g.First().TotalBytes);
            int cursor = 0;
            for (int percent = 0; percent <= 100; percent++)
            {
                options.Control.Wait(0, token);
                string stage = percent < 3 ? "shell" : percent < 20 ? "engine" : percent < 93 ? "models" : percent < 99 ? "verify" : "finish";
                double speed = (31 + 9 * Math.Sin(percent * 0.31) + 4 * Math.Cos(percent * 0.99)) * 1e6;
                if (options.Control.Limit > 0) speed = Math.Min(speed, options.Control.Limit * 1e6);
                int runtime = items.Count(i => i.Kind == "runtime");
                int end = percent < 20 ? runtime * percent / 20 : Math.Min(items.Count, runtime + (items.Count - runtime) * (percent - 20) / 73);
                while (cursor < end)
                {
                    var done = items[cursor++];
                    done.ReceivedBytes = done.TotalBytes;
                    done.State = cursor % 7 == 0 ? ItemState.Skipped : ItemState.Done;
                    output.Report(new SetupStatus { StageId = stage, Item = done.Snapshot(), LogLine =
                        (done.State == ItemState.Skipped ? "Local copy  " : "Verified  ") + done.DisplayName + "  ·  SHA-256" });
                }
                for (int i = cursor; i < Math.Min(cursor + 3, items.Count); i++)
                {
                    var current = items[i];
                    current.State = i == cursor + 2 ? ItemState.Verifying : ItemState.Downloading;
                    current.BytesPerSecond = speed * (i == cursor ? 0.62 : 0.38);
                    current.ReceivedBytes = current.TotalBytes * ((percent * 3 + 17 * i) % 93) / 100;
                    output.Report(new SetupStatus { StageId = stage, Item = current.Snapshot(), LogLine =
                        i == cursor && percent % 4 == 0 ? "Downloading " + current.DisplayName : null });
                }
                output.Report(new SetupStatus { Percent = percent, StageId = stage, StagePercent = percent,
                    DownloadTotalBytes = total, DownloadedBytes = total * percent / 100, BytesPerSecond = speed,
                    EtaSeconds = (long)((total - total * percent / 100) / speed),
                    Message = cursor == items.Count ? "Checking offline prerequisites" : "Downloading " + items[cursor].DisplayName });
                if (percent == 79 && fail)
                {
                    fail = false;
                    throw new IOException("The connection timed out while receiving model weights. Check your network or choose another HTTPS mirror.");
                }
                await Task.Delay(100, token);
            }
            options.Report = new InstallReport { App = true, Python = true, Models = true, Service = true, Media = true, Bytes = total, Adopted = 3 };
        }
    }
}
