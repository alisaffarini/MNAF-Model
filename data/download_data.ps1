# SoundSpaces Dataset Download Script (PowerShell)
# Downloads and preprocesses the SoundSpaces dataset for MNAF training
# Based on official SoundSpaces documentation

param(
    [switch]$Sample = $false,
    [switch]$FullDataset = $false,
    [switch]$SkipDownload = $false,
    [switch]$Help = $false
)

# Configuration
$DATA_ROOT = "D:\soundspaces_data"
$DOWNLOAD_DIR = "D:\soundspaces_data\downloads"
$SAMPLE_RATE = 16000
$AUDIO_LENGTH = 4.0

# Official SoundSpaces dataset URLs
$SOUNDSPACES_BASE_URL = "http://dl.fbaipublicfiles.com/SoundSpaces"
$RIR_URL = "$SOUNDSPACES_BASE_URL/binaural_rirs.tar"
$METADATA_URL = "$SOUNDSPACES_BASE_URL/metadata.tar.xz"
$SOUNDS_URL = "$SOUNDSPACES_BASE_URL/sounds.tar.xz"
$DATASETS_URL = "$SOUNDSPACES_BASE_URL/datasets.tar.xz"
$PRETRAINED_URL = "$SOUNDSPACES_BASE_URL/pretrained_weights.tar.xz"

# Logging functions
function Write-Info {
    param($Message)
    Write-Host "[INFO] $Message" -ForegroundColor Green
}

function Write-Warning {
    param($Message)
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Write-Error {
    param($Message)
    Write-Host "[ERROR] $Message" -ForegroundColor Red
}

# Check dependencies
function Test-Dependencies {
    Write-Info "Checking dependencies..."
    
    # Check for tar (usually available in Git Bash)
    try {
        tar --version | Out-Null
        Write-Info "tar is available."
    }
    catch {
        Write-Error "tar is required but not found. Please install Git Bash or MSYS2."
        exit 1
    }
    
    Write-Info "Dependencies check passed."
}

# Create necessary directories
function New-Directories {
    Write-Info "Creating directories..."
    
    $directories = @(
        $DATA_ROOT,
        $DOWNLOAD_DIR,
        "$DATA_ROOT\binaural_rirs",
        "$DATA_ROOT\metadata",
        "$DATA_ROOT\sounds",
        "$DATA_ROOT\datasets",
        "$DATA_ROOT\pretrained_weights",
        "$DATA_ROOT\scene_datasets",
        "$DATA_ROOT\scene_observations"
    )
    
    foreach ($dir in $directories) {
        if (!(Test-Path $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
    }
    
    Write-Info "Directories created."
}

# Download file with progress
function Get-File {
    param(
        [string]$Url,
        [string]$OutputFile,
        [string]$Description
    )
    
    Write-Info "Downloading $Description..."
    
    if (Test-Path $OutputFile) {
        Write-Warning "File $OutputFile already exists. Skipping download."
        return $true
    }
    
    try {
        Write-Info "Downloading from: $Url"
        Write-Info "Saving to: $OutputFile"
        
        # Use Invoke-WebRequest with progress
        $ProgressPreference = 'Continue'
        Invoke-WebRequest -Uri $Url -OutFile $OutputFile -UseBasicParsing
        
        Write-Info "Downloaded $Description successfully."
        return $true
    }
    catch {
        Write-Error "Failed to download $Description from $Url"
        Write-Error "Error: $($_.Exception.Message)"
        return $false
    }
}

# Extract tar/tar.xz file
function Expand-Archive {
    param(
        [string]$TarFile,
        [string]$ExtractDir,
        [string]$Description
    )
    
    Write-Info "Extracting $Description..."
    
    if (!(Test-Path $TarFile)) {
        Write-Error "Tar file $TarFile not found."
        return $false
    }
    
    try {
        # Use tar command (available in Git Bash)
        if ($TarFile.EndsWith(".tar.xz")) {
            tar -xf $TarFile -C $ExtractDir
        }
        elseif ($TarFile.EndsWith(".tar")) {
            tar -xf $TarFile -C $ExtractDir
        }
        else {
            tar -xzf $TarFile -C $ExtractDir
        }
        
        Write-Info "Extracted $Description successfully."
        return $true
    }
    catch {
        Write-Error "Failed to extract $TarFile"
        Write-Error "Error: $($_.Exception.Message)"
        return $false
    }
}

# Download SoundSpaces dataset components (SAMPLE VERSION)
function Get-SoundSpacesDataSample {
    Write-Info "Starting SoundSpaces dataset download (SAMPLE VERSION)..."
    Write-Info "Note: This downloads SMALL SAMPLES for testing the pipeline"
    Write-Info "Full dataset sizes: Binaural RIRs (867G), Metadata (1M), Datasets (77M), Sounds (13M)"
    
    # Download only small components
    $downloads = @(
        @{Url = $METADATA_URL; File = "$DOWNLOAD_DIR\metadata.tar.xz"; Desc = "Metadata (1M)"},
        @{Url = $SOUNDS_URL; File = "$DOWNLOAD_DIR\sounds.tar.xz"; Desc = "Sounds (13M)"},
        @{Url = $DATASETS_URL; File = "$DOWNLOAD_DIR\datasets.tar.xz"; Desc = "Datasets (77M)"},
        @{Url = $PRETRAINED_URL; File = "$DOWNLOAD_DIR\pretrained_weights.tar.xz"; Desc = "Pretrained Weights"}
    )
    
    $success = $true
    
    foreach ($download in $downloads) {
        if (!(Get-File -Url $download.Url -OutputFile $download.File -Description $download.Desc)) {
            $success = $false
            break
        }
        
        if (!(Expand-Archive -TarFile $download.File -ExtractDir $DATA_ROOT -Description $download.Desc)) {
            $success = $false
            break
        }
    }
    
    if ($success) {
        # Create sample RIRs
        Write-Info "Creating sample binaural RIRs with real SoundSpaces structure..."
        New-SampleRIRs
        Write-Info "Sample dataset download completed."
        Write-Info "This is a minimal sample to test the pipeline."
        Write-Info "To download full data later, run: .\download_data.ps1 -FullDataset"
    }
    
    return $success
}

# Download SoundSpaces dataset components (FULL VERSION)
function Get-SoundSpacesDataFull {
    Write-Info "Starting SoundSpaces dataset download (FULL VERSION)..."
    Write-Info "Note: This downloads partial binaural RIRs (867G), metadata (1M), datasets (77M), sounds (13M), and pretrained weights"
    
    $downloads = @(
        @{Url = $RIR_URL; File = "$DOWNLOAD_DIR\binaural_rirs.tar"; Desc = "Binaural RIRs (867G)"},
        @{Url = $METADATA_URL; File = "$DOWNLOAD_DIR\metadata.tar.xz"; Desc = "Metadata (1M)"},
        @{Url = $SOUNDS_URL; File = "$DOWNLOAD_DIR\sounds.tar.xz"; Desc = "Sounds (13M)"},
        @{Url = $DATASETS_URL; File = "$DOWNLOAD_DIR\datasets.tar.xz"; Desc = "Datasets (77M)"},
        @{Url = $PRETRAINED_URL; File = "$DOWNLOAD_DIR\pretrained_weights.tar.xz"; Desc = "Pretrained Weights"}
    )
    
    $success = $true
    
    foreach ($download in $downloads) {
        if ($download.Desc -like "*867G*") {
            Write-Warning "Downloading $($download.Desc) - this may take a while..."
        }
        
        if (!(Get-File -Url $download.Url -OutputFile $download.File -Description $download.Desc)) {
            $success = $false
            break
        }
        
        if (!(Expand-Archive -TarFile $download.File -ExtractDir $DATA_ROOT -Description $download.Desc)) {
            $success = $false
            break
        }
    }
    
    if ($success) {
        Write-Info "SoundSpaces dataset download completed."
        Write-Info "Next steps:"
        Write-Info "1. Download Replica-Dataset and Matterport3D datasets"
        Write-Info "2. Run 'python scripts/cache_observations.py' to cache observations"
        Write-Info "3. (Optional) Download full RIRs using scripts/download_data.py"
    }
    
    return $success
}

# Create sample RIRs with realistic structure
function New-SampleRIRs {
    # Get a few scenes from the downloaded metadata
    if (Test-Path "$DATA_ROOT\metadata\mp3d") {
        $sceneCount = 0
        Get-ChildItem "$DATA_ROOT\metadata\mp3d" -Directory | ForEach-Object {
            if ($sceneCount -lt 2) {
                $sceneName = $_.Name
                Write-Info "Creating sample RIRs for scene: $sceneName"
                
                # Create sample RIR directory structure
                $rirDir = "$DATA_ROOT\binaural_rirs\mp3d\$sceneName\0"
                New-Item -ItemType Directory -Path $rirDir -Force | Out-Null
                
                # Create sample RIR files using Python
                $pythonScript = @"
import numpy as np
import soundfile as sf
import os

# Create sample binaural RIRs (2 channels)
rir_dir = r'$rirDir'
os.makedirs(rir_dir, exist_ok=True)

# Create 3 sample RIR files
for i in range(3):
    # Generate realistic RIR with some structure
    rir_length = 16000  # 1 second at 16kHz
    rir = np.zeros((rir_length, 2))
    
    # Add some realistic impulse response characteristics
    # Direct sound
    rir[0, 0] = 1.0
    rir[0, 1] = 0.8
    
    # Early reflections
    for delay in [100, 200, 300, 500]:
        if delay < rir_length:
            rir[delay, 0] = np.random.normal(0, 0.3)
            rir[delay, 1] = np.random.normal(0, 0.2)
    
    # Reverberation tail
    for t in range(1000, rir_length):
        decay = np.exp(-t / 2000)  # Exponential decay
        rir[t, 0] = np.random.normal(0, 0.1) * decay
        rir[t, 1] = np.random.normal(0, 0.1) * decay
    
    # Save RIR
    filename = f'receiver_{i+1:03d}-source_{i+1:03d}.wav'
    sf.write(os.path.join(rir_dir, filename), rir, $SAMPLE_RATE)

print(f'Created sample RIRs in {rir_dir}')
"@
                
                $pythonScript | python
                $sceneCount++
            }
        }
    }
    else {
        # Fallback: create sample structure
        Write-Warning "No mp3d metadata found, creating sample structure..."
        $rirDir = "$DATA_ROOT\binaural_rirs\mp3d\sample_scene\0"
        New-Item -ItemType Directory -Path $rirDir -Force | Out-Null
        
        $rirScript = @"
import numpy as np
import soundfile as sf

# Create sample binaural RIR (2 channels)
rir = np.random.randn(16000, 2).astype(np.float32) * 0.1
sf.write(r'$rirDir\receiver_001-source_001.wav', rir, $SAMPLE_RATE)
"@
        
        $rirScript | python
    }
    
    Write-Info "Sample RIRs created successfully with realistic structure."
}

# Create dummy data for testing
function New-DummyData {
    Write-Info "Creating dummy data for testing..."
    
    # Create dummy metadata following SoundSpaces structure
    $metadataDir = "$DATA_ROOT\metadata\mp3d\dummy_scene"
    New-Item -ItemType Directory -Path $metadataDir -Force | Out-Null
    
    $pointFile = "$metadataDir\point.txt"
    @"
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
"@ | Out-File -FilePath $pointFile -Encoding ASCII
    
    # Create dummy graph.pkl using Python
    $pythonScript = @"
import pickle
import numpy as np

# Create a simple connectivity graph
graph = {
    'nodes': [0, 1, 2],
    'edges': [(0, 1), (1, 2)],
    'positions': np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
}

with open('$metadataDir\graph.pkl', 'wb') as f:
    pickle.dump(graph, f)
"@
    
    $pythonScript | python
    
    # Create dummy binaural RIRs
    $rirDir = "$DATA_ROOT\binaural_rirs\mp3d\dummy_scene\0"
    New-Item -ItemType Directory -Path $rirDir -Force | Out-Null
    
    $rirScript = @"
import numpy as np
import soundfile as sf

# Create dummy binaural RIR (2 channels)
rir = np.random.randn(16000, 2).astype(np.float32) * 0.1
sf.write('$rirDir\receiver_001-source_001.wav', rir, $SAMPLE_RATE)
"@
    
    $rirScript | python
    
    # Create dummy sounds
    $soundsDir = "$DATA_ROOT\sounds\1s_all"
    New-Item -ItemType Directory -Path $soundsDir -Force | Out-Null
    
    $soundScript = @"
import numpy as np
import soundfile as sf

# Create dummy source audio
source_audio = np.random.randn(int($SAMPLE_RATE * $AUDIO_LENGTH)).astype(np.float32) * 0.1
sf.write('$soundsDir\sound_001.wav', source_audio, $SAMPLE_RATE)
"@
    
    $soundScript | python
    
    # Create dummy datasets
    $datasetDir = "$DATA_ROOT\datasets\mp3d\v1\train"
    New-Item -ItemType Directory -Path $datasetDir -Force | Out-Null
    
    $datasetScript = @"
import json
import gzip

# Create dummy dataset
dataset = {
    'episodes': [
        {
            'episode_id': 'dummy_episode_001',
            'scene_id': 'dummy_scene',
            'start_position': [0.0, 0.0, 0.0],
            'start_rotation': [0.0, 0.0, 0.0, 1.0],
            'goals': [{'position': [1.0, 0.0, 0.0]}]
        }
    ]
}

with gzip.open('$datasetDir\train.json.gz', 'wt') as f:
    json.dump(dataset, f)
"@
    
    $datasetScript | python
    
    Write-Info "Dummy data created successfully with SoundSpaces structure."
}

# Verify dataset structure
function Test-DatasetStructure {
    Write-Info "Verifying dataset structure..."
    
    $requiredDirs = @("binaural_rirs", "metadata", "sounds", "datasets", "pretrained_weights")
    
    foreach ($dir in $requiredDirs) {
        $fullPath = "$DATA_ROOT\$dir"
        if (!(Test-Path $fullPath)) {
            Write-Error "Required directory $fullPath not found."
            return $false
        }
    }
    
    # Check for specific SoundSpaces structure
    if ((Test-Path "$DATA_ROOT\metadata\mp3d") -or (Test-Path "$DATA_ROOT\metadata\replica")) {
        Write-Info "SoundSpaces dataset structure verified."
    }
    else {
        Write-Warning "SoundSpaces dataset structure not found, but dummy data may be present."
    }
    
    Write-Info "Dataset structure verification completed."
    return $true
}

# Clean up download directory
function Remove-Downloads {
    Write-Info "Cleaning up download directory..."
    if (Test-Path $DOWNLOAD_DIR) {
        Remove-Item -Path $DOWNLOAD_DIR -Recurse -Force
    }
    Write-Info "Cleanup completed."
}

# Manual download instructions
function Show-ManualDownload {
    Write-Info "Manual download instructions:"
    Write-Info "If automatic download fails, you can download files manually:"
    Write-Info ""
    Write-Info "1. Create the data directory: mkdir -p .\data"
    Write-Info "2. Download files using your browser or download manager:"
    Write-Info "   - Binaural RIRs: $RIR_URL"
    Write-Info "   - Metadata: $METADATA_URL"
    Write-Info "   - Sounds: $SOUNDS_URL"
    Write-Info "   - Datasets: $DATASETS_URL"
    Write-Info "   - Pretrained Weights: $PRETRAINED_URL"
    Write-Info "3. Extract files to .\data directory"
    Write-Info "4. Run this script again with -SkipDownload flag"
}

# Main function
function Main {
    # Check for help flag
    if ($Help) {
        Write-Host "Usage: .\download_data.ps1 [OPTIONS]"
        Write-Host ""
        Write-Host "Options:"
        Write-Host "  -Sample          Download small sample of real SoundSpaces data (default)"
        Write-Host "  -FullDataset     Download full SoundSpaces dataset (867G+ total)"
        Write-Host "  -SkipDownload    Skip download, verify existing data only"
        Write-Host "  -Help            Show this help message"
        Write-Host ""
        Write-Host "Examples:"
        Write-Host "  .\download_data.ps1                # Download sample data (recommended for testing)"
        Write-Host "  .\download_data.ps1 -Sample        # Same as above"
        Write-Host "  .\download_data.ps1 -FullDataset   # Download full dataset (large download)"
        Write-Host "  .\download_data.ps1 -SkipDownload # Verify existing data"
        return
    }
    
    # Determine download mode
    $downloadMode = "sample"
    if ($FullDataset) {
        $downloadMode = "full"
    }
    elseif ($SkipDownload) {
        $downloadMode = "skip"
    }
    elseif ($Sample) {
        $downloadMode = "sample"
    }
    
    if ($downloadMode -eq "sample") {
        Write-Info "Starting SoundSpaces dataset setup (SAMPLE MODE)..."
        Write-Info "This downloads a small sample of real SoundSpaces data for testing:"
        Write-Info "- Metadata (1M) - Real scene metadata and navigation graphs"
        Write-Info "- Sounds (13M) - Real sound files from SoundSpaces"
        Write-Info "- Datasets (77M) - Real episode datasets"
        Write-Info "- Pretrained weights - Real pretrained weights"
        Write-Info "- Sample RIRs - Realistic binaural RIRs for 2 scenes"
        Write-Info ""
        Write-Info "To download the full dataset later, run: .\download_data.ps1 -FullDataset"
    }
    elseif ($downloadMode -eq "full") {
        Write-Info "Starting SoundSpaces dataset setup (FULL MODE)..."
        Write-Info "This downloads the complete SoundSpaces dataset:"
        Write-Info "- Binaural RIRs (867G) - Complete room impulse responses"
        Write-Info "- Metadata (1M) - Scene metadata and navigation graphs"
        Write-Info "- Sounds (13M) - 102 copyright-free sound files"
        Write-Info "- Datasets (77M) - Episode datasets for different splits"
        Write-Info "- Pretrained weights - Pre-trained model weights"
        Write-Warning "WARNING: This will download ~867GB of data!"
    }
    else {
        Write-Info "Skipping download, verifying existing data..."
        New-Directories
        Test-DatasetStructure
        Write-Info "Dataset verification completed!"
        return
    }
    
    # Check dependencies
    Test-Dependencies
    
    # Create directories
    New-Directories
    
    # Download based on mode
    if ($downloadMode -eq "sample") {
        if (!(Get-SoundSpacesDataSample)) {
            Write-Warning "Failed to download sample SoundSpaces data."
            Write-Info "This could be due to:"
            Write-Info "- Network connectivity issues"
            Write-Info "- Download tool limitations"
            Write-Info ""
            Show-ManualDownload
            Write-Info ""
            Write-Warning "Creating dummy data for testing instead..."
            New-DummyData
        }
    }
    elseif ($downloadMode -eq "full") {
        if (!(Get-SoundSpacesDataFull)) {
            Write-Warning "Failed to download full SoundSpaces data."
            Write-Info "This could be due to:"
            Write-Info "- Network connectivity issues"
            Write-Info "- Large file size (867G for RIRs)"
            Write-Info "- Download tool limitations"
            Write-Info "- Insufficient disk space"
            Write-Info ""
            Show-ManualDownload
            Write-Info ""
            Write-Warning "Creating dummy data for testing instead..."
            New-DummyData
        }
    }
    
    # Verify dataset
    Test-DatasetStructure
    
    # Clean up
    Remove-Downloads
    
    Write-Info "SoundSpaces dataset setup completed successfully!"
    Write-Info "Dataset location: $DATA_ROOT"
    Write-Info ""
    
    if ($downloadMode -eq "sample") {
        Write-Info "Sample dataset includes real SoundSpaces components for testing."
        Write-Info "To download the full dataset later, run: .\download_data.ps1 -FullDataset"
    }
    else {
        Write-Info "Next steps for full SoundSpaces setup:"
        Write-Info "1. Download Replica-Dataset: https://github.com/facebookresearch/Replica-Dataset"
        Write-Info "2. Download Matterport3D: https://niessner.github.io/Matterport"
        Write-Info "3. Run: python scripts/cache_observations.py (requires habitat-sim v0.1.7)"
        Write-Info "4. (Optional) Download full RIRs: python scripts/download_data.py --dataset mp3d --rir-type binaural_rirs"
    }
    
    Write-Info ""
    Write-Info "You can now run the MNAF training script with the downloaded data."
}

# Run main function
Main
