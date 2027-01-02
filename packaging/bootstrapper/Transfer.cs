using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Threading;
using System.Threading.Tasks;

namespace Nirmal.Bootstrapper
{
    // One bucket for the whole queue, with at most one buffer of credit after a pause.
    internal sealed class TransferControl
    {
        internal static readonly int[] Limits = { 0, 50, 20, 5 };
        internal const int Chunk = 65536;
        readonly object sync = new object();
        readonly Stopwatch clock = Stopwatch.StartNew();
        double tokens, last;
        int limit;
        volatile bool paused;
        internal bool Paused { get { return paused; } }
        internal int Limit { get { lock (sync) return limit; } }

        internal void SetLimit(int megabytes)
        {
            if (Array.IndexOf(Limits, megabytes) < 0) throw new ArgumentOutOfRangeException("megabytes");
            lock (sync)
            {
                limit = megabytes;
                tokens = 0;
                last = clock.Elapsed.TotalSeconds;
            }
        }

        internal void Pause(bool value) { paused = value; }

        internal bool Wait(int bytes, CancellationToken token)
        {
            bool pausedWait = false;
            while (true)
            {
                token.ThrowIfCancellationRequested();
                int delay = 40;
                lock (sync)
                {
                    if (!paused)
                    {
                        if (limit == 0 || bytes == 0) return pausedWait;
                        double now = clock.Elapsed.TotalSeconds;
                        double rate = limit * 1e6;
                        tokens = Math.Min(Chunk * 2, tokens + (now - last) * rate);
                        last = now;
                        if (tokens >= bytes) { tokens -= bytes; return pausedWait; }
                        delay = (int)Math.Ceiling((bytes - tokens) * 1000 / rate);
                    }
                    else
                    {
                        pausedWait = true;
                    }
                }
                token.WaitHandle.WaitOne(delay);
            }
        }
    }

    internal static class Transfer
    {
        internal static double SmoothSpeed(double previous, double instant, double dtSeconds)
        {
            if (instant <= 0) return previous > 0 ? previous * Math.Exp(-Math.Max(0, dtSeconds) / 2.0) : 0;
            if (previous <= 0) return instant;
            double alpha = 1.0 - Math.Exp(-Math.Max(0.01, dtSeconds) / 2.0);
            return previous + alpha * (instant - previous);
        }

        internal static Uri Mirror(string text)
        {
            if (String.IsNullOrWhiteSpace(text)) return null;
            var uri = AssetManifest.Https(text.Trim());
            if (uri.Query.Length != 0) throw new InvalidDataException("Enter an HTTPS mirror base without a query.");
            return new Uri(uri.AbsoluteUri.TrimEnd('/') + "/");
        }

        internal static Uri Address(Asset asset, Uri mirror)
        {
            return mirror == null ? AssetManifest.Https(asset.Url) : new Uri(mirror, Uri.EscapeDataString(asset.FileName));
        }

        static async Task<HttpResponseMessage> Open(HttpClient client, Uri address, long offset, CancellationToken token)
        {
            for (int hop = 0; hop < 10; hop++)
            {
                using (var request = new HttpRequestMessage(HttpMethod.Get, address))
                {
                    if (offset != 0) request.Headers.Range = new RangeHeaderValue(offset, null);
                    var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, token).ConfigureAwait(false);
                    if ((int)response.StatusCode < 300 || (int)response.StatusCode >= 400) return response;
                    using (response)
                    {
                        if (response.Headers.Location == null) throw new IOException("Redirect has no location.");
                        address = AssetManifest.Https(new Uri(address, response.Headers.Location).AbsoluteUri);
                    }
                }
            }
            throw new IOException("Too many redirects.");
        }

        internal static async Task Fetch(HttpClient client, Asset asset, string target, InstallOptions options,
            Action<long, double> update, CancellationToken token)
        {
            string part = target + ".part";
            Files.CheckPath(part);
            for (int attempt = 0; attempt < 2; attempt++)
            {
                long offset = File.Exists(part) ? new FileInfo(part).Length : 0;
                if (offset >= asset.Bytes)
                {
                    if (Files.Pinned(part, asset, token)) { Files.Promote(part, target); return; }
                    File.Delete(part);
                    offset = 0;
                }
                options.Control.Wait(0, token);
                using (var response = await Open(client, Address(asset, options.Mirror), offset, token).ConfigureAwait(false))
                {
                    var range = response.Content.Headers.ContentRange;
                    if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable ||
                        (response.StatusCode == HttpStatusCode.PartialContent && (range == null ||
                        range.From != offset || range.Length != asset.Bytes || range.To != asset.Bytes - 1)))
                    {
                        if (offset == 0 || attempt != 0) throw new InvalidDataException("Invalid HTTP Range for " + asset.Id);
                        File.Delete(part);
                        continue;
                    }
                    response.EnsureSuccessStatusCode();
                    if (response.StatusCode != HttpStatusCode.PartialContent) offset = 0;
                    using (var input = await response.Content.ReadAsStreamAsync().ConfigureAwait(false))
                    using (var output = new FileStream(part, offset == 0 ? FileMode.Create : FileMode.Append, FileAccess.Write, FileShare.Read))
                    using (token.Register(input.Dispose))
                    {
                        byte[] buffer = new byte[TransferControl.Chunk];
                        long received = offset, sample = offset;
                        double ewmaSpeed = 0;
                        var clock = Stopwatch.StartNew();
                        while (received < asset.Bytes)
                        {
                            if (options.Control.Wait(0, token)) { sample = received; clock.Restart(); }
                            int count;
                            using (var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60)))
                            using (timeout.Token.Register(input.Dispose))
                            {
                                try
                                {
                                    count = await input.ReadAsync(buffer, 0, buffer.Length, token).ConfigureAwait(false);
                                }
                                catch (ObjectDisposedException)
                                {
                                    if (token.IsCancellationRequested) throw new OperationCanceledException(token);
                                    if (timeout.IsCancellationRequested) throw new TimeoutException("Timed out downloading " + asset.FileName);
                                    throw;
                                }
                                catch (IOException)
                                {
                                    if (token.IsCancellationRequested) throw new OperationCanceledException(token);
                                    if (timeout.IsCancellationRequested) throw new TimeoutException("Timed out downloading " + asset.FileName);
                                    throw;
                                }
                            }
                            if (count == 0) throw new EndOfStreamException("Interrupted download of " + asset.FileName);
                            if (received + count > asset.Bytes) throw new InvalidDataException("Oversized " + asset.FileName);
                            if (options.Control.Wait(count, token)) { sample = received; clock.Restart(); }
                            output.Write(buffer, 0, count);
                            received += count;
                            if (clock.ElapsedMilliseconds >= 100 || received == asset.Bytes)
                            {
                                double dt = Math.Max(0.05, clock.Elapsed.TotalSeconds);
                                double instant = (received - sample) / dt;
                                ewmaSpeed = SmoothSpeed(ewmaSpeed, instant, dt);
                                update(received, ewmaSpeed);
                                sample = received;
                                clock.Restart();
                            }
                        }
                    }
                }
                if (Files.Pinned(part, asset, token)) { Files.Promote(part, target); return; }
                File.Delete(part);
                if (offset == 0) break;
            }
            throw new InvalidDataException("SHA-256 mismatch for " + asset.FileName);
        }
    }
}
