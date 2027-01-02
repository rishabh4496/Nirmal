using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace Nirmal.Bootstrapper.UI
{
    // The WPF theme is embedded. Read nested accent/surface overrides from bootstrapper-theme.json
    // without letting backgroundVoid (#090A0D) overwrite the translucent dark-glass Panel brush.
    internal static class OpticalPrismForm
    {
        public sealed class ThemeAccents
        {
            public string demosaic { get; set; }
            public string deblur { get; set; }
            public string upscale { get; set; }
            public string convertSubtitles { get; set; }
        }

        public sealed class Theme
        {
            public string surface { get; set; }
            public string accent { get; set; }
            public string backgroundVoid { get; set; }
            public string glassSurface1 { get; set; }
            public ThemeAccents accents { get; set; }
        }

        internal static void Apply(ResourceDictionary resources)
        {
            string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "bootstrapper-theme.json");
            if (!File.Exists(path)) return;
            try
            {
                var theme = Json.Read<Theme>(File.ReadAllText(path));
                if (theme == null) return;
                string accentColor = !String.IsNullOrWhiteSpace(theme.accent)
                    ? theme.accent
                    : (theme.accents != null && !String.IsNullOrWhiteSpace(theme.accents.demosaic) ? theme.accents.demosaic : "#22D3EE");
                resources["Accent"] = Brush(accentColor);
                // Only override Panel when an explicit surface token is provided; keep Theme.xaml #C0111724 glass otherwise.
                if (!String.IsNullOrWhiteSpace(theme.surface))
                    resources["Panel"] = Brush(theme.surface);
            }
            catch (Exception) { /* Invalid local theme. Keep the embedded palette (#090A0D / #22D3EE). */ }
        }

        static Brush Brush(string color) { return new SolidColorBrush((Color)ColorConverter.ConvertFromString(color)); }

        internal static void ShowTerms(Window owner, Asset[] plan)
        {
            string terms = Program.ReadEmbeddedText("license.txt");
            foreach (var item in plan)
                if (item.Restricted && !terms.Contains(item.Terms)) terms += "\r\n" + item.License + "\r\n" + item.Terms + "\r\n";
            var text = new TextBox
            {
                Text = terms,
                IsReadOnly = true,
                Background = Brushes.Transparent,
                BorderThickness = new Thickness(0),
                Foreground = Row.Ink,
                FontFamily = new FontFamily("Segoe UI Variable Text, Segoe UI"),
                FontSize = 13,
                TextWrapping = TextWrapping.Wrap,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                Padding = new Thickness(24, 20, 24, 20)
            };
            var closeButton = new Button
            {
                Content = "Close",
                MinWidth = 96,
                MinHeight = 36,
                Padding = new Thickness(18, 0, 18, 0),
                HorizontalAlignment = HorizontalAlignment.Right,
                Margin = new Thickness(24, 10, 24, 16)
            };
            if (owner != null)
            {
                var quiet = owner.TryFindResource("Quiet") as Style;
                if (quiet != null) closeButton.Style = quiet;
            }
            var layout = new DockPanel { Background = Brush("#090A0D") };
            DockPanel.SetDock(closeButton, Dock.Bottom);
            layout.Children.Add(closeButton);
            layout.Children.Add(text);
            var dialog = new Window
            {
                Title = "Nirmal Studio licenses",
                Owner = owner,
                Background = Brush("#090A0D"),
                Foreground = Row.Ink,
                Width = 700,
                Height = owner != null && owner.ActualHeight > 200 ? Math.Min(owner.ActualHeight, 620) : 600,
                WindowStartupLocation = owner != null ? WindowStartupLocation.CenterOwner : WindowStartupLocation.CenterScreen,
                Content = layout
            };
            closeButton.Click += delegate { dialog.Close(); };
            dialog.PreviewKeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.Key == Key.Escape) { dialog.Close(); e.Handled = true; }
            };
            dialog.ShowDialog();
        }

        internal static void ShowError(Window owner, string heading, string message)
        {
            var title = new TextBlock
            {
                Text = heading,
                FontSize = 18,
                FontWeight = FontWeights.SemiBold,
                Foreground = Row.Ink,
                TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, 0, 0, 10)
            };
            var detail = new TextBox
            {
                Text = message ?? "An unknown error occurred.",
                IsReadOnly = true,
                TextWrapping = TextWrapping.Wrap,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                MaxHeight = 220,
                Background = Brush("#12151C"),
                BorderBrush = Brush("#2E91AACC"),
                BorderThickness = new Thickness(1),
                Foreground = Row.Ink,
                Padding = new Thickness(12, 10, 12, 10)
            };
            var ok = new Button
            {
                Content = "OK",
                MinWidth = 96,
                MinHeight = 34,
                HorizontalAlignment = HorizontalAlignment.Right,
                Margin = new Thickness(0, 16, 0, 0)
            };
            var body = new StackPanel { Margin = new Thickness(24, 20, 24, 18) };
            body.Children.Add(title);
            body.Children.Add(detail);
            body.Children.Add(ok);
            var dialog = new Window
            {
                Title = "Nirmal Studio Setup",
                Owner = owner != null && owner.IsLoaded ? owner : null,
                Background = Brush("#090A0D"),
                Foreground = Row.Ink,
                Width = 520,
                SizeToContent = SizeToContent.Height,
                ResizeMode = ResizeMode.NoResize,
                WindowStartupLocation = owner != null && owner.IsLoaded ? WindowStartupLocation.CenterOwner : WindowStartupLocation.CenterScreen,
                Content = body
            };
            ok.Click += delegate { dialog.Close(); };
            dialog.PreviewKeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.Key == Key.Escape || e.Key == Key.Enter) { dialog.Close(); e.Handled = true; }
            };
            dialog.ShowDialog();
        }
    }
}
