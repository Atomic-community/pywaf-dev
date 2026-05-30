param(
    [switch]$Clean,
    [switch]$PruneBrokenTikzCache
)

$ErrorActionPreference = "Stop"
$docDir = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path -Parent
Set-Location $docDir

# Keep TeX font/cache writes inside the project (needed for externalized runs).
$texmfVar = Join-Path $docDir ".texmf-var"
if (-not (Test-Path $texmfVar)) {
    New-Item -ItemType Directory -Path $texmfVar | Out-Null
}
$env:TEXMFVAR = $texmfVar

# Optional: remove only obviously broken cached PDFs (tiny/truncated files).
if ($PruneBrokenTikzCache -and (Test-Path "cache\\tikz")) {
    Get-ChildItem "cache\\tikz" -Filter "*.pdf" -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -lt 4096 } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

# TikZ externalization cache: figures are rebuilt only when TikZ code changes.
latexmk -pdf -interaction=nonstopmode -halt-on-error `
    -pdflatex="pdflatex -shell-escape %O %S" pywaf_manual.tex
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($Clean) {
    latexmk -c pywaf_manual.tex
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    # Fallback cleanup for cases when latexmk reports "Cannot remove file".
    $artifacts = @(
        "pywaf_manual.aux",
        "pywaf_manual.fdb_latexmk",
        "pywaf_manual.fls",
        "pywaf_manual.log",
        "pywaf_manual.out",
        "pywaf_manual.toc",
        "missfont.log"
    )
    foreach ($file in $artifacts) {
        if (Test-Path $file) {
            try {
                Remove-Item -LiteralPath $file -Force -ErrorAction Stop
            } catch {
                # Some files may be non-deletable due to ACLs in this workspace.
                # Truncate them to keep the directory clean for subsequent builds.
                try {
                    Clear-Content -LiteralPath $file -ErrorAction Stop
                } catch {
                    # Ignore cleanup failures; build result is already produced.
                }
            }
        }
    }
}
