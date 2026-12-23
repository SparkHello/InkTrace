# Construct the application's own Windows icon from the pen stroke in logo.svg.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$parts = @()
$sizes = @(16,24,32,48,64,128,256)
foreach ($s in $sizes) {
    $canvas = [Drawing.Bitmap]::new($s,$s)
    $g = [Drawing.Graphics]::FromImage($canvas)
    $g.SmoothingMode = [Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.ScaleTransform($s/80.0,$s/80.0)
    $bg = [Drawing.Drawing2D.GraphicsPath]::new()
    $bg.AddArc(0,0,38,38,180,90)
    $bg.AddArc(42,0,38,38,270,90)
    $bg.AddArc(42,42,38,38,0,90)
    $bg.AddArc(0,42,38,38,90,90)
    $bg.CloseFigure()
    $brush = [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#164e43'))
    $g.FillPath($brush,$bg)
    $stroke = [Drawing.Drawing2D.GraphicsPath]::new()
    $stroke.AddBezier(17,48,28,44,52,30,54,19)
    $stroke.AddBezier(54,19,55,13,44,17,38,28)
    $stroke.AddBezier(38,28,28,46,28,62,39,62)
    $stroke.AddBezier(39,62,45,62,48,54,53,43)
    $pen = [Drawing.Pen]::new([Drawing.ColorTranslator]::FromHtml('#fff7e6'),5.1)
    $pen.StartCap = [Drawing.Drawing2D.LineCap]::Round
    $pen.EndCap = [Drawing.Drawing2D.LineCap]::Round
    $g.DrawPath($pen,$stroke)
    $brush.Color = [Drawing.ColorTranslator]::FromHtml('#f7a557')
    $g.FillEllipse($brush,51,30,12,12)
    $ms = [System.IO.MemoryStream]::new()
    $canvas.Save($ms,[Drawing.Imaging.ImageFormat]::Png)
    $parts += ,($ms.ToArray())
    $ms.Dispose()
    $pen.Dispose()
    $stroke.Dispose()
    $bg.Dispose()
    $brush.Dispose()
    $g.Dispose()
    $canvas.Dispose()
}
$stream = [IO.FileStream]::new((Join-Path $PSScriptRoot 'icon.ico'),[IO.FileMode]::Create)
$out = [IO.BinaryWriter]::new($stream)
$out.Write([uint16]0)
$out.Write([uint16]1)
$out.Write([uint16]$parts.Length)
$offset = 6 + 16*$parts.Length
for ($i=0; $i -lt $parts.Length; $i++){
    $out.Write([byte]($sizes[$i]%256))
    $out.Write([byte]($sizes[$i]%256))
    $out.Write([uint16]0)
    $out.Write([uint16]1)
    $out.Write([uint16]32)
    $out.Write([uint32]$parts[$i].Length)
    $out.Write([uint32]$offset)
    $offset += $parts[$i].Length
}
foreach ($part in $parts) { $out.Write([byte[]]$part) }
$out.Dispose()
$stream.Dispose()
