param([switch]$BuildFromSource, [string]$FFmpegArchive)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'This installer requires Windows x64 and 64-bit PowerShell.' }

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE." }
}

function Expand-VerifiedPackage {
    param([string]$Url, [string]$Sha256, [string]$Name)
    Write-Host "Downloading $Name"
    $archive = Join-Path $stage "$Name.zip"
    $curl = Join-Path $env:SystemRoot 'System32/curl.exe'
    if ($Name -eq 'ffmpeg' -and $FFmpegArchive) {
        Copy-Item -LiteralPath $FFmpegArchive -Destination $archive
    } elseif (Test-Path -LiteralPath $curl) {
        $curlOptions = @('--fail', '--location', '--silent', '--show-error', '--ssl-revoke-best-effort', '--connect-timeout', '15', '--max-time', '300')
        & $curl @curlOptions --output $archive $Url
        if ($Name -eq 'ffmpeg' -and ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $archive).Hash -ne $Sha256)) {
            & $curl @curlOptions --output $archive 'https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip'
        }
        if ($LASTEXITCODE -ne 0) {
            if (!(Test-Path -LiteralPath $basePython)) { throw "Could not download $Name from $Url." }
            Invoke-Checked $basePython @('-c', 'import sys, urllib.request; import socket; socket.setdefaulttimeout(30); urllib.request.urlretrieve(sys.argv[1], sys.argv[2])', $Url, $archive)
        }
    } else {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $archive
    }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $Sha256) {
        throw "SHA-256 verification failed for $Name."
    }
    $output = Join-Path $stage $Name
    Expand-Archive -LiteralPath $archive -DestinationPath $output
    return $output
}

$stage = Join-Path $PSScriptRoot ('.setup-' + [guid]::NewGuid().ToString('N'))
$managed = Join-Path $PSScriptRoot '.tools'
$venv = Join-Path $PSScriptRoot '.venv'
$bin = Join-Path $PSScriptRoot 'bin'
New-Item -ItemType Directory -Path $stage, $managed -Force | Out-Null
try {
    $pythonHome = Join-Path $managed 'python-3.14.7'
    $basePython = Join-Path $pythonHome 'python.exe'
    if (!(Test-Path -LiteralPath $pythonHome)) {
        $package = Expand-VerifiedPackage 'https://api.nuget.org/v3-flatcontainer/python/3.14.7/python.3.14.7.nupkg' '46a4da5529a92d18ff894911f6e6033a8253198d705b8161bf28c9123c87d46b' 'python'
        Move-Item -LiteralPath (Join-Path $package 'tools') -Destination $pythonHome
    }
    $nodeHome = Join-Path $managed 'node-v24.23.0-win-x64'
    $node = Join-Path $nodeHome 'node.exe'
    if (!(Test-Path -LiteralPath $nodeHome)) {
        $package = Expand-VerifiedPackage 'https://nodejs.org/dist/v24.23.0/node-v24.23.0-win-x64.zip' '7f8cb5585b380e593928948c25f94dedea987f5f5a8d51fbbf3b2a1511cc8772' 'node'
        Move-Item -LiteralPath (Join-Path $package 'node-v24.23.0-win-x64') -Destination $nodeHome
    }
    Invoke-Checked $node @('--version')

    if (!$BuildFromSource -and ($FFmpegArchive -or !(Test-Path -LiteralPath (Join-Path $bin 'ffmpeg.exe')) -or !(Test-Path -LiteralPath (Join-Path $bin 'ffprobe.exe')))) {
        $installed = Get-Command ffmpeg.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (!$FFmpegArchive -and $installed -and (Test-Path -LiteralPath (Join-Path (Split-Path $installed.Source) 'ffprobe.exe'))) {
            $mediaBin = Split-Path $installed.Source
            Write-Host "Using existing FFmpeg tools from $mediaBin"
        } else {
            $package = Expand-VerifiedPackage 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' 'b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd' 'ffmpeg'
            $mediaBin = Join-Path $package 'ffmpeg-9.1-essentials_build/bin'
        }
        foreach ($name in 'ffmpeg.exe', 'ffprobe.exe') {
            Invoke-Checked (Join-Path $mediaBin $name) @('-version')
        }
        foreach ($name in 'ffmpeg.exe', 'ffprobe.exe') {
            Copy-Item -LiteralPath (Join-Path $mediaBin $name) -Destination (Join-Path $bin $name) -Force
        }
    }
    if (!$BuildFromSource) {
        foreach ($name in 'ffmpeg.exe', 'ffprobe.exe') {
            Invoke-Checked (Join-Path $bin $name) @('-version')
        }
    }

    Invoke-Checked $basePython @('-m', 'venv', $venv)
    $python = Join-Path $venv 'Scripts/python.exe'
    Invoke-Checked $python @('-m', 'pip', 'install', '--only-binary=:all:', '-r', (Join-Path $PSScriptRoot 'requirements.txt'))
    Invoke-Checked $python @('-c', 'import cv2, numpy, onnxruntime, PIL, yaml, yt_dlp')
    [IO.File]::WriteAllText((Join-Path $venv 'node-path.txt'), $node)
    if ($BuildFromSource) {
        Write-Host 'Python and Node.js are ready. Run build-ffmpeg.sh in MSYS2 UCRT64 to build FFmpeg.'
    } else {
        Write-Host 'Installation complete. Add this folder in the DSH plugin manager.'
    }
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
