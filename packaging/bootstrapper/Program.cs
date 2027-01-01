namespace Nirmal.Bootstrapper;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        var mode = InstallMode.Auto;
        var modeSpecified = false;
        var silent = false;
        foreach (var argument in args)
        {
            if (argument.Equals("--silent", StringComparison.OrdinalIgnoreCase))
                silent = true;
            if (!argument.StartsWith("--mode=", StringComparison.OrdinalIgnoreCase))
                continue;
            modeSpecified = true;
            mode = argument[7..].ToLowerInvariant() switch
            {
                "auto" => InstallMode.Auto,
                "online" => InstallMode.Online,
                "offline" => InstallMode.Offline,
                "patch" => InstallMode.Patch,
                _ => throw new ArgumentException("Supported modes are auto, online, offline, and patch.")
            };
        }

        Application.Run(new OpticalPrismForm(mode, modeSpecified || silent, silent));
    }
}
