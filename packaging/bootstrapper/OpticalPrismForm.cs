using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace Nirmal.Bootstrapper.UI
{
    // The WPF theme is embedded. Read only the surface and accent from an optional local override.
    internal static class OpticalPrismForm
    {
        public sealed class Theme { public string surface { get; set; } public string accent { get; set; } public string backgroundVoid { get; set; } }

        internal static void Apply(ResourceDictionary resources)
        {
            string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "bootstrapper-theme.json");
            if (!File.Exists(path)) return;
            try
            {
                var theme = Json.Read<Theme>(File.ReadAllText(path));
                resources["Accent"] = Brush(theme.accent ?? "#22D3EE");
                resources["Panel"] = Brush(theme.surface ?? theme.backgroundVoid ?? "#090A0D");
            }
            catch (Exception) { /* Invalid local theme. Keep the embedded palette. */ }
        }

        static Brush Brush(string color) { return new SolidColorBrush((Color)ColorConverter.ConvertFromString(color)); }

        internal static void ShowTerms(Window owner, Asset[] plan)
        {
            string terms = Program.ReadEmbeddedText("license.txt");
            foreach (var item in plan)
                if (item.Restricted && !terms.Contains(item.Terms)) terms += "\r\n" + item.License + "\r\n" + item.Terms + "\r\n";
            var text = new TextBox { Text = terms, IsReadOnly = true, Background = Brushes.Transparent,
                Foreground = Row.Ink, TextWrapping = TextWrapping.Wrap, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Padding = new Thickness(20) };
            new Window { Title = "Nirmal Studio licenses", Owner = owner, Background = Palette.Brush(Palette.Void), Width = 690,
                Height = Math.Min(owner.ActualHeight, 620), WindowStartupLocation = WindowStartupLocation.CenterOwner, Content = text }.ShowDialog();
        }
    }
}
