using System.Text.Json;
using System.Text.RegularExpressions;

namespace Nirmal.Bootstrapper;

public sealed class OpticalPrismForm : Form
{
    private static readonly Color DefaultSurface = ColorTranslator.FromHtml("#090A0D");
    private static readonly Color DefaultCyan = ColorTranslator.FromHtml("#22D3EE");
    private readonly InstallMode _requestedMode;
    private readonly bool _autoStart;
    private readonly bool _silent;
    private readonly Label _status = new();
    private readonly Label _details = new();
    private readonly Label _eta = new();
    private readonly ProgressBar _progress = new();
    private readonly Button _online = new();
    private readonly Button _offline = new();
    private readonly Button _patch = new();
    private readonly Button _cancel = new();
    private readonly Color _surface;
    private readonly Color _accent;
    private CancellationTokenSource? _cancelSource;
    private bool _operationActive;
    private bool _closeRequested;

    public OpticalPrismForm(InstallMode requestedMode, bool autoStart, bool silent)
    {
        _requestedMode = requestedMode;
        _autoStart = autoStart;
        _silent = silent;
        (_surface, _accent) = ReadTheme();
        Text = "Nirmal Studio Setup";
        BackColor = _surface;
        ForeColor = Color.Gainsboro;
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        MinimumSize = new Size(760, 460);
        ClientSize = new Size(860, 540);
        DoubleBuffered = true;

        BuildSurface();
        FormClosing += (_, e) =>
        {
            if (!_operationActive)
                return;
            e.Cancel = true;
            _closeRequested = true;
            _cancelSource?.Cancel();
            _status.Text = "Stopping setup safely…";
        };
        Shown += async (_, _) =>
        {
            if (_autoStart)
                await RunModeAsync(_requestedMode);
            else
                _status.Text = "Choose an install mode to continue.";
        };
    }

    private void BuildSurface()
    {
        var header = new Panel { Dock = DockStyle.Top, Height = 68, BackColor = Color.FromArgb(15, 17, 22) };
        header.MouseDown += BeginWindowDrag;
        var emblem = new Label
        {
            Text = "N",
            Font = new Font("Segoe UI Symbol", 23, FontStyle.Bold),
            ForeColor = _accent,
            AutoSize = true,
            Location = new Point(24, 16)
        };
        var title = new Label
        {
            Text = "NIRMAL  /  OPTICAL PRISM SETUP",
            Font = new Font("Segoe UI", 11, FontStyle.Bold),
            ForeColor = Color.Gainsboro,
            AutoSize = true,
            Location = new Point(68, 24)
        };
        var close = CreateButton("×", 32, 32, false);
        close.Anchor = AnchorStyles.Top | AnchorStyles.Right;
        close.Location = new Point(ClientSize.Width - 48, 18);
        close.Click += (_, _) => Close();
        header.Controls.AddRange([emblem, title, close]);
        Controls.Add(header);

        var body = new Panel { Dock = DockStyle.Fill, Padding = new Padding(42, 30, 42, 26), BackColor = _surface };
        var hero = new Label
        {
            Text = "A clean local install.\nYour models stay under your control.",
            Font = new Font("Segoe UI", 22, FontStyle.Regular),
            ForeColor = Color.White,
            AutoSize = true,
            Location = new Point(42, 28)
        };
        var subtitle = new Label
        {
            Text = "Verify the NVIDIA display driver, check WebView2, then install only pinned Nirmal assets.",
            Font = new Font("Segoe UI", 10),
            ForeColor = Color.FromArgb(169, 178, 190),
            AutoSize = true,
            Location = new Point(44, 112)
        };
        _status.Font = new Font("Segoe UI", 11, FontStyle.Bold);
        _status.ForeColor = _accent;
        _status.AutoSize = true;
        _status.Location = new Point(44, 178);
        _details.Font = new Font("Segoe UI", 9);
        _details.ForeColor = Color.FromArgb(169, 178, 190);
        _details.AutoSize = true;
        _details.Location = new Point(44, 210);
        _progress.Minimum = 0;
        _progress.Maximum = 1000;
        _progress.Value = 0;
        _progress.Height = 12;
        _progress.Location = new Point(44, 250);
        _progress.Width = ClientSize.Width - 88;
        _progress.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top;
        _progress.Style = ProgressBarStyle.Continuous;
        _progress.ForeColor = _accent;
        _eta.Font = new Font("Segoe UI", 9);
        _eta.ForeColor = Color.FromArgb(139, 151, 166);
        _eta.AutoSize = true;
        _eta.Location = new Point(44, 272);

        var buttons = new FlowLayoutPanel
        {
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            AutoSize = true,
            Location = new Point(44, 326),
            BackColor = _surface
        };
        _online = CreateButton("Online setup", 176, 44, true);
        _offline = CreateButton("Offline bundle", 176, 44, false);
        _patch = CreateButton("Patch update", 176, 44, false);
        _cancel = CreateButton("Cancel", 100, 44, false);
        _online.Click += async (_, _) => await RunModeAsync(InstallMode.Online);
        _offline.Click += async (_, _) => await RunModeAsync(InstallMode.Offline);
        _patch.Click += async (_, _) => await RunModeAsync(InstallMode.Patch);
        _cancel.Click += (_, _) => _cancelSource?.Cancel();
        buttons.Controls.AddRange([_online, _offline, _patch, _cancel]);

        var footer = new Label
        {
            Text = "LOCAL FIRST   |   SHA-256 VERIFIED   |   NO MODEL UPLOADS",
            Font = new Font("Segoe UI", 8, FontStyle.Bold),
            ForeColor = Color.FromArgb(100, 112, 127),
            AutoSize = true,
            Location = new Point(44, 422)
        };
        body.Controls.AddRange([hero, subtitle, _status, _details, _progress, _eta, buttons, footer]);
        Controls.Add(body);
    }

    private async Task RunModeAsync(InstallMode mode)
    {
        _operationActive = true;
        _closeRequested = false;
        SetButtons(false);
        _cancel.Enabled = true;
        _progress.Value = 0;
        _cancelSource?.Dispose();
        _cancelSource = new CancellationTokenSource();
        var cancellationToken = _cancelSource.Token;
        var completed = false;
        try
        {
            var bundleRoot = AppContext.BaseDirectory;
            var catalog = AssetManifest.LoadCatalog(bundleRoot);
            var installRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Nirmal Studio");
            var requiredBytes = mode == InstallMode.Patch ? 1073741824L : catalog.MinimumFreeBytes;
            _status.Text = "Running system preflight…";
            var report = await new PreflightChecker().CheckAsync(installRoot, requiredBytes, cancellationToken);
            _details.Text = $"{report.GpuName}  /  driver {report.DriverVersion}  /  {report.DriverMode}  /  WebView2 {(report.WebView2Installed ? report.WebView2Version : "missing")}";
            if (!report.IsReady)
                throw new InvalidOperationException(report.Error ?? "System preflight did not pass.");

            var installer = new BootstrapInstaller(installRoot, bundleRoot, catalog);
            var reporter = new Progress<InstallProgress>(UpdateProgress);
            _status.Text = mode switch
            {
                InstallMode.Offline => "Installing the standalone offline bundle…",
                InstallMode.Patch => "Applying the lightweight update…",
                _ => "Preparing the online install…"
            };
            await installer.RunAsync(mode, reporter, AcceptLicenseAsync, cancellationToken);
            _status.Text = "Nirmal Studio is ready.";
            _eta.Text = "Verified files are ready for the app launcher.";
            completed = true;
            if (!_silent)
                MessageBox.Show(this, "Nirmal Studio setup completed successfully.", "Setup complete", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (OperationCanceledException)
        {
            _status.Text = "Setup paused. Verified partial downloads can resume next time.";
            _eta.Text = "No existing model or cache files were deleted.";
        }
        catch (Exception ex)
        {
            _status.Text = "Setup could not continue.";
            _details.Text = ex.Message;
            if (!_silent)
                MessageBox.Show(this, ex.Message, "Nirmal setup", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            _operationActive = false;
            SetButtons(true);
            _cancel.Enabled = false;
            if ((_autoStart && completed) || _closeRequested)
                Close();
        }
    }

    private Task<bool> AcceptLicenseAsync(AssetDefinition asset)
    {
        var message = $"Nirmal will install {asset.LicenseName} asset {asset.Id}.\n\nLicense: {asset.LicenseUrl}\n\nContinue only if you accept these terms.";
        var result = MessageBox.Show(this, message, "Third-party runtime license", MessageBoxButtons.YesNo, MessageBoxIcon.Information);
        return Task.FromResult(result == DialogResult.Yes);
    }

    private void UpdateProgress(InstallProgress progress)
    {
        _status.Text = progress.Stage;
        if (!string.IsNullOrWhiteSpace(progress.AssetId))
            _details.Text = progress.AssetId;
        _progress.Value = Math.Clamp((int)Math.Round(progress.Percent * 10), _progress.Minimum, _progress.Maximum);
        _eta.Text = progress.Eta is { } eta && eta > TimeSpan.Zero
            ? $"{progress.Percent:0.0}%   |   about {FormatEta(eta)} remaining"
            : $"{progress.Percent:0.0}%";
    }

    private static string FormatEta(TimeSpan eta) => eta.TotalHours >= 1 ? $"{(int)eta.TotalHours}h {eta.Minutes}m" : $"{Math.Max(1, eta.Minutes)}m";

    private Button CreateButton(string text, int width, int height, bool highlighted)
    {
        var button = new Button
        {
            Text = text,
            Width = width,
            Height = height,
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI", 9, FontStyle.Bold),
            BackColor = highlighted ? _accent : Color.FromArgb(23, 27, 34),
            ForeColor = highlighted ? Color.FromArgb(9, 10, 13) : Color.Gainsboro,
            Cursor = Cursors.Hand,
            Margin = new Padding(0, 0, 12, 0)
        };
        button.FlatAppearance.BorderColor = highlighted ? _accent : Color.FromArgb(50, 58, 70);
        button.FlatAppearance.BorderSize = 1;
        return button;
    }

    private void SetButtons(bool enabled)
    {
        _online.Enabled = enabled;
        _offline.Enabled = enabled;
        _patch.Enabled = enabled;
    }

    private static (Color Surface, Color Accent) ReadTheme()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "bootstrapper-theme.json");
        if (!File.Exists(path))
            return (DefaultSurface, DefaultCyan);
        try
        {
            using var json = JsonDocument.Parse(File.ReadAllText(path));
            var root = json.RootElement;
            var surface = ReadColor(root, "surface", DefaultSurface);
            var accent = ReadColor(root, "accent", DefaultCyan);
            return (surface, accent);
        }
        catch (JsonException)
        {
            return (DefaultSurface, DefaultCyan);
        }
    }

    private static Color ReadColor(JsonElement root, string property, Color fallback)
    {
        if (!root.TryGetProperty(property, out var value) || value.ValueKind != JsonValueKind.String)
            return fallback;
        var text = value.GetString();
        return text is not null && Regex.IsMatch(text, "^#[0-9a-fA-F]{6}$")
            ? ColorTranslator.FromHtml(text)
            : fallback;
    }

    private void BeginWindowDrag(object? sender, MouseEventArgs e)
    {
        if (e.Button != MouseButtons.Left)
            return;
        ReleaseCapture();
        SendMessage(Handle, 0xA1, new nint(2), nint.Zero);
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern bool ReleaseCapture();

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern nint SendMessage(nint handle, int message, nint wParam, nint lParam);
}
