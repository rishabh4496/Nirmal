using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.Versioning;
using System.Threading;
using System.Windows;
using Nirmal.Bootstrapper.UI;

#if !NET8_0_OR_GREATER
[assembly: TargetFramework(".NETFramework,Version=v4.8")]
[assembly: AssemblyTitle("Nirmal Studio Setup")]
#endif

namespace Nirmal.Bootstrapper
{
    internal static class Program
    {
        internal static Stream Payload() { return typeof(Program).Assembly.GetManifestResourceStream("app-setup.exe"); }
        internal static string ReadEmbeddedText(string name)
        {
            using (var stream = typeof(Program).Assembly.GetManifestResourceStream(name))
            {
                if (stream == null) throw new InvalidDataException("Missing setup resource " + name);
                using (var reader = new StreamReader(stream)) return reader.ReadToEnd();
            }
        }

        internal static string Arg(string[] args, string key)
        {
            string value = args.FirstOrDefault(a => a.StartsWith("--" + key + "=", StringComparison.OrdinalIgnoreCase));
            return value == null ? null : value.Substring(key.Length + 3);
        }

        [STAThread]
        static int Main(string[] args)
        {
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            string shots = Arg(args, "ui-shots");
            bool silent = args.Contains("--silent");
            try
            {
                AppDomain.CurrentDomain.AssemblyResolve += delegate(object sender, ResolveEventArgs e)
                {
                    var self = typeof(Program).Assembly;
                    return new AssemblyName(e.Name).Name == self.GetName().Name ? self : null;
                };
                bool demo = shots != null || args.Contains("--ui-demo") || Arg(args, "ui-demo") != null;
                var catalog = new Catalog();
                var runner = new InstallerRunner(catalog, demo, shots != null || Arg(args, "ui-demo") == "fail");
                var app = new Application();
                var setup = new SetupWindow(runner, catalog, args, demo);
                if (shots != null) UiDemo.Shoot(setup, shots);
                if (silent && !demo)
                {
                    setup.Window.ShowActivated = setup.Window.ShowInTaskbar = false;
                    setup.Window.Opacity = 0;
                    setup.Window.Loaded += async delegate
                    {
                        await setup.InstallAsync();
                        app.Shutdown(setup.Verified ? 0 : 1);
                    };
                }
                return app.Run(setup.Window);
            }
            catch (Exception error)
            {
                if (!String.IsNullOrWhiteSpace(shots))
                {
                    Directory.CreateDirectory(shots);
                    File.WriteAllText(Path.Combine(shots, "error.txt"), error.ToString());
                }
                else if (!silent) MessageBox.Show(error.Message, "Nirmal Studio Setup", MessageBoxButton.OK, MessageBoxImage.Error);
                return 1;
            }
        }
    }
}
