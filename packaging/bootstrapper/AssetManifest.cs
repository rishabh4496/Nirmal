using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;
using System.Text.RegularExpressions;
using System.Xml;

namespace Nirmal.Bootstrapper
{
    public enum InstallMode { Auto, Online, Offline, Patch }

    internal static class Json
    {
        static DataContractJsonSerializer Codec<T>()
        {
            return new DataContractJsonSerializer(typeof(T), new DataContractJsonSerializerSettings { UseSimpleDictionaryFormat = true });
        }

        public static T Read<T>(string text)
        {
            using (var input = new MemoryStream(Encoding.UTF8.GetBytes(text))) return (T)Codec<T>().ReadObject(input);
        }

        public static string Write<T>(T value)
        {
            using (var output = new MemoryStream())
            {
                Codec<T>().WriteObject(output, value);
                return Encoding.UTF8.GetString(output.ToArray());
            }
        }
    }

    [DataContract]
    public sealed class Asset
    {
        [DataMember(Name="id", IsRequired=true)] public string Id;
        [DataMember(Name="kind", IsRequired=true)] public string Kind;
        [DataMember(Name="version", IsRequired=true)] public string Version;
        [DataMember(Name="file_name", IsRequired=true)] public string FileName;
        [DataMember(Name="url", IsRequired=true)] public string Url;
        [DataMember(Name="sha256", IsRequired=true)] public string Sha256;
        [DataMember(Name="size_bytes", IsRequired=true)] public long Bytes;
        [DataMember(Name="target_path", IsRequired=true)] public string Target;
        [DataMember(Name="archive_format", IsRequired=true)] public string Format;
        [DataMember(Name="required", IsRequired=true)] public bool Required;
        [DataMember(Name="requires_acceptance", IsRequired=true)] public bool Restricted;
        [DataMember(Name="license_name", EmitDefaultValue=false)] public string License;
        [DataMember(Name="license_url", EmitDefaultValue=false)] public string Terms;
        [DataMember(Name="model_id", EmitDefaultValue=false)] public string Model;

        internal string Destination(InstallOptions options)
        {
            return Model == null ? PathPolicy.ResolveUnder(options.AppDir, Target)
                : PathPolicy.ResolveUnder(options.ModelsDir, Target.Substring("models/".Length));
        }

        public ItemProgress Row()
        {
            string display;
            if (Model == null)
            {
                display = Id.Replace("wheel-", "");
            }
            else
            {
                string file = Path.GetFileName(Target);
                string[] parts = Target.Replace('\\', '/').Split('/');
                string parent = parts.Length >= 2 ? parts[parts.Length - 2] : "";
                if (parts.Length >= 3 && !String.Equals(parent, "upscale", StringComparison.OrdinalIgnoreCase) &&
                    !String.Equals(parent, "specialists", StringComparison.OrdinalIgnoreCase))
                    display = Model + " \u00B7 " + file;
                else
                    display = file;
            }
            return new ItemProgress { Id = Id, Kind = Kind, TotalBytes = Bytes, Sha256 = Sha256, DisplayName = display };
        }
    }

    [DataContract]
    internal sealed class AssetManifest
    {
        [DataMember(Name="schema_version", IsRequired=true)] public int Schema { get; set; }
        [DataMember(Name="platform", IsRequired=true)] public string Platform { get; set; }
        [DataMember(Name="minimum_free_bytes", IsRequired=true)] public long Minimum { get; set; }
        [DataMember(Name="assets", IsRequired=true)] public Asset[] Assets;

        internal static Uri Https(string text)
        {
            Uri uri;
            if (!Uri.TryCreate(text, UriKind.Absolute, out uri) || uri.Scheme != "https" ||
                uri.UserInfo.Length != 0 || uri.Fragment.Length != 0 || uri.Host.Length == 0)
                throw new InvalidDataException("Use a credential-free HTTPS address.");
            return uri;
        }

        // DataContractJsonSerializer enforces required fields but normally ignores unknown ones.
        // Check names and primitive types against the same contract before deserializing.
        static Dictionary<string, string> Fields(Type type)
        {
            var fields = new Dictionary<string, string>();
            foreach (var member in type.GetMembers())
            {
                var attribute = Attribute.GetCustomAttribute(member, typeof(DataMemberAttribute)) as DataMemberAttribute;
                if (attribute == null) continue;
                Type value = member is System.Reflection.FieldInfo ? ((System.Reflection.FieldInfo)member).FieldType
                    : ((System.Reflection.PropertyInfo)member).PropertyType;
                fields.Add(attribute.Name, value == typeof(string) ? "string" : value.IsArray ? "array" :
                    value == typeof(bool) ? "boolean" : "number");
            }
            return fields;
        }

        static readonly Dictionary<string, string> HeaderFields = Fields(typeof(AssetManifest));
        static readonly Dictionary<string, string> AssetFields = Fields(typeof(Asset));

        internal static AssetManifest Parse(string json, string kind)
        {
            using (var reader = JsonReaderWriterFactory.CreateJsonReader(Encoding.UTF8.GetBytes(json), XmlDictionaryReaderQuotas.Max))
            {
                while (reader.Read())
                {
                    if (reader.NodeType != XmlNodeType.Element || reader.Depth == 0 || reader.Depth == 2) continue;
                    string expected;
                    if (!(reader.Depth == 1 ? HeaderFields : AssetFields).TryGetValue(reader.LocalName, out expected)
                        || expected != reader.GetAttribute("type"))
                        throw new InvalidDataException("Invalid catalog field " + reader.LocalName);
                }
            }
            var m = Json.Read<AssetManifest>(json);
            if (m == null || m.Schema != 1 || m.Platform != "windows-x64" || m.Minimum <= 0 || m.Assets == null || m.Assets.Length == 0)
                throw new InvalidDataException("Unsupported " + kind + " catalog.");
            var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (Asset a in m.Assets)
            {
                if (a == null || !ids.Add(a.Id)) throw new InvalidDataException("Missing or duplicate catalog entry.");
                if (String.IsNullOrWhiteSpace(a.Id) || a.Kind != kind || String.IsNullOrWhiteSpace(a.Version) ||
                    !Regex.IsMatch(a.Sha256, @"\A[a-f0-9]{64}\z") || a.Bytes <= 0 ||
                    !new[] { "file", "zip", "wheel" }.Contains(a.Format) ||
                    (kind == "model" ? String.IsNullOrWhiteSpace(a.Model) || !a.Target.StartsWith("models/") || a.Format != "file"
                                     : a.Model != null || !a.Target.StartsWith("runtime/")) ||
                    Path.GetFileName(a.FileName) != a.FileName)
                    throw new InvalidDataException("Invalid catalog entry " + a.Id);
                Https(a.Url);
                if (a.Restricted)
                {
                    Https(a.Terms);
                    if (String.IsNullOrWhiteSpace(a.License)) throw new InvalidDataException("Missing license " + a.Id);
                }
                PathPolicy.ResolveUnder(AppDomain.CurrentDomain.BaseDirectory, a.FileName);
                PathPolicy.ResolveUnder(AppDomain.CurrentDomain.BaseDirectory, a.Target);
            }
            return m;
        }
    }

    internal sealed class ModelTile
    {
        internal readonly string Key, Title, Role, Badge;
        internal readonly int Tier;
        internal ModelTile(string key, string title, string role, string badge, int tier)
        { Key = key; Title = title; Role = role; Badge = badge; Tier = tier; }
    }

    internal sealed class Catalog
    {
        public static readonly ModelTile[] Tiles = {
            new ModelTile("kiyo-v4", "Kiyo v4", "Restoration", "6 GB · GPL", 0),
            new ModelTile("rfdetr-seg-medium", "RF-DETR", "Detection", "6 GB · GPL", 0),
            new ModelTile("fast.span", "SPAN 4×", "Upscale", "6 GB · CC BY", 0),
            new ModelTile("kiyo-ltx-v1.2", "Kiyo LTX v1.2", "Restoration", "6 GB · §2.2", 1),
            new ModelTile("restormer-motion", "Restormer", "Deblur", "6 GB · MIT", 1),
            new ModelTile("fast.realplksr", "RealPLKSR", "Upscale", "6 GB · Apache", 1),
            new ModelTile("codeformer-face", "CodeFormer", "Face restore", "6 GB · Non-commercial", 2),
            new ModelTile("gfpgan-v1.4", "GFPGAN", "Face restore", "6 GB · Non-commercial", 2),
            new ModelTile("faster-whisper-small", "Faster-Whisper", "Subtitles (weights · runtime extra)", "CPU / 6 GB · MIT", 2),
            new ModelTile("fast.realesrgan-x4plus", "RealESRGAN x4plus", "Upscale", "6 GB · BSD", 2)
        };

        internal readonly Asset[] All;
        internal readonly long RuntimeMinimum, ModelMinimum;
        internal Catalog()
        {
            var runtime = AssetManifest.Parse(Program.ReadEmbeddedText("runtime-assets.json"), "runtime");
            var models = AssetManifest.Parse(Program.ReadEmbeddedText("model-assets.json"), "model");
            RuntimeMinimum = runtime.Minimum;
            ModelMinimum = models.Minimum;
            All = runtime.Assets.Concat(models.Assets).ToArray();
            if (All.Select(a => a.Id).Distinct(StringComparer.OrdinalIgnoreCase).Count() != All.Length ||
                All.Select(a => a.FileName).Distinct(StringComparer.OrdinalIgnoreCase).Count() != All.Length ||
                Tiles.Any(t => !All.Any(a => a.Model == t.Key))) throw new InvalidDataException("Inconsistent catalog.");
        }

        internal static string[] Pack(int tier) { return Tiles.Where(t => t.Tier <= tier).Select(t => t.Key).ToArray(); }

        internal Asset[] Select(string[] keys)
        {
            var selected = new HashSet<string>(keys);
            if (selected.Contains("kiyo-v4") || selected.Contains("kiyo-ltx-v1.2")) selected.Add("rfdetr-seg-medium");
            return All.Where(a => a.Required || selected.Contains(a.Model)).ToArray();
        }

        internal static void RequireConsent(InstallOptions options, IEnumerable<Asset> plan)
        {
            if (!options.Accepted || (!options.RestrictedAccepted && plan.Any(a => a.Model != null && a.Restricted)))
                throw new UI.PreflightException("Review and accept the selected licenses before installing.");
        }
    }
}
