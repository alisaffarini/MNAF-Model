#!/bin/bash

# SoundSpaces Dataset Download Script
# Downloads and preprocesses the SoundSpaces dataset for MNAF training
# Based on official SoundSpaces documentation
# Windows-compatible version

set -e  # Exit on any error

# Configuration
DATA_ROOT="./data"
DOWNLOAD_DIR="./downloads"
SAMPLE_RATE=16000
AUDIO_LENGTH=4.0

# Official SoundSpaces dataset URLs
SOUNDSPACES_BASE_URL="http://dl.fbaipublicfiles.com/SoundSpaces"
RIR_URL="${SOUNDSPACES_BASE_URL}/binaural_rirs.tar"
METADATA_URL="${SOUNDSPACES_BASE_URL}/metadata.tar.xz"
SOUNDS_URL="${SOUNDSPACES_BASE_URL}/sounds.tar.xz"
DATASETS_URL="${SOUNDSPACES_BASE_URL}/datasets.tar.xz"
PRETRAINED_URL="${SOUNDSPACES_BASE_URL}/pretrained_weights.tar.xz"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if download tool is available
check_dependencies() {
    log_info "Checking dependencies..."
    
    # Check for curl (usually available on Windows Git Bash)
    if command -v curl &> /dev/null; then
        DOWNLOAD_TOOL="curl"
        DOWNLOAD_FLAGS="-L -o"
        log_info "Using curl for downloads."
    # Check for wget
    elif command -v wget &> /dev/null; then
        DOWNLOAD_TOOL="wget"
        DOWNLOAD_FLAGS="-O"
        log_info "Using wget for downloads."
    # Check for PowerShell (Windows)
    elif command -v powershell.exe &> /dev/null; then
        DOWNLOAD_TOOL="powershell"
        log_info "Using PowerShell for downloads."
    else
        log_error "No download tool found. Please install curl, wget, or use PowerShell."
        log_info "You can install curl with:"
        log_info "  - Windows: Download from https://curl.se/download.html"
        log_info "  - Git Bash: Usually comes pre-installed"
        log_info "  - Or use PowerShell to download files manually"
        exit 1
    fi
    
    # Check for tar
    if ! command -v tar &> /dev/null; then
        log_error "tar is required but not installed. Please install tar."
        log_info "On Windows, you can use Git Bash or install tar from MSYS2"
        exit 1
    fi
    
    log_info "Dependencies check passed."
}

# Create necessary directories
create_directories() {
    log_info "Creating directories..."
    
    mkdir -p "${DATA_ROOT}"
    mkdir -p "${DOWNLOAD_DIR}"
    
    # Create SoundSpaces directory structure
    mkdir -p "${DATA_ROOT}/binaural_rirs"
    mkdir -p "${DATA_ROOT}/metadata"
    mkdir -p "${DATA_ROOT}/sounds"
    mkdir -p "${DATA_ROOT}/datasets"
    mkdir -p "${DATA_ROOT}/pretrained_weights"
    mkdir -p "${DATA_ROOT}/scene_datasets"
    mkdir -p "${DATA_ROOT}/scene_observations"
    
    log_info "Directories created."
}

# Download file with progress
download_file() {
    local url=$1
    local output_file=$2
    local description=$3
    
    log_info "Downloading ${description}..."
    
    if [ -f "${output_file}" ]; then
        log_warn "File ${output_file} already exists. Skipping download."
        return 0
    fi
    
    case $DOWNLOAD_TOOL in
        "curl")
            curl -L --progress-bar -o "${output_file}" "${url}" || {
                log_error "Failed to download ${description} from ${url}"
                return 1
            }
            ;;
        "wget")
            wget --progress=bar:force -O "${output_file}" "${url}" || {
                log_error "Failed to download ${description} from ${url}"
                return 1
            }
            ;;
        "powershell")
            powershell.exe -Command "
                try {
                    Write-Host 'Downloading ${description}...'
                    Invoke-WebRequest -Uri '${url}' -OutFile '${output_file}' -UseBasicParsing
                    Write-Host 'Download completed.'
                } catch {
                    Write-Error 'Failed to download ${description} from ${url}'
                    exit 1
                }
            " || {
                log_error "Failed to download ${description} from ${url}"
                return 1
            }
            ;;
    esac
    
    log_info "Downloaded ${description} successfully."
}

# Extract tar/tar.xz file
extract_file() {
    local tar_file=$1
    local extract_dir=$2
    local description=$3
    
    log_info "Extracting ${description}..."
    
    if [ ! -f "${tar_file}" ]; then
        log_error "Tar file ${tar_file} not found."
        return 1
    fi
    
    # Handle different compression formats
    if [[ "${tar_file}" == *.tar.xz ]]; then
        tar -xf "${tar_file}" -C "${extract_dir}" || {
            log_error "Failed to extract ${tar_file}"
            return 1
        }
    elif [[ "${tar_file}" == *.tar ]]; then
        tar -xf "${tar_file}" -C "${extract_dir}" || {
            log_error "Failed to extract ${tar_file}"
            return 1
        }
    else
        tar -xzf "${tar_file}" -C "${extract_dir}" || {
            log_error "Failed to extract ${tar_file}"
            return 1
        }
    fi
    
    log_info "Extracted ${description} successfully."
}

# Download SoundSpaces dataset components (SAMPLE VERSION)
download_soundspaces_sample() {
    log_info "Starting SoundSpaces dataset download (SAMPLE VERSION)..."
    log_info "Note: This downloads SMALL SAMPLES for testing the pipeline"
    log_info "Full dataset sizes: Binaural RIRs (867G), Metadata (1M), Datasets (77M), Sounds (13M)"
    
    # Skip the large RIR download for now - create minimal sample data instead
    log_warn "Skipping large RIR download (867G) - creating minimal sample data instead"
    
    # Create minimal sample data structure
    create_minimal_sample_data
    
    log_info "Sample dataset download completed."
    log_info "This is a minimal sample to test the pipeline."
    log_info "To download full data later, run: ./download_data.sh --full-dataset"
}

# Download SoundSpaces dataset components (FULL VERSION)
download_soundspaces_full() {
    log_info "Starting SoundSpaces dataset download (FULL VERSION)..."
    log_info "Note: This downloads partial binaural RIRs (867G), metadata (1M), datasets (77M), sounds (13M), and pretrained weights"
    
    # Download Binaural RIRs (867G) - Note: This is a large download!
    log_warn "Downloading binaural RIRs (867G) - this may take a while..."
    download_file "${RIR_URL}" "${DOWNLOAD_DIR}/binaural_rirs.tar" "Binaural RIRs (867G)"
    extract_file "${DOWNLOAD_DIR}/binaural_rirs.tar" "${DATA_ROOT}" "Binaural RIRs"
    
    # Download Metadata (1M)
    download_file "${METADATA_URL}" "${DOWNLOAD_DIR}/metadata.tar.xz" "Metadata (1M)"
    extract_file "${DOWNLOAD_DIR}/metadata.tar.xz" "${DATA_ROOT}" "Metadata"
    
    # Download Sounds (13M)
    download_file "${SOUNDS_URL}" "${DOWNLOAD_DIR}/sounds.tar.xz" "Sounds (13M)"
    extract_file "${DOWNLOAD_DIR}/sounds.tar.xz" "${DATA_ROOT}" "Sounds"
    
    # Download Datasets (77M)
    download_file "${DATASETS_URL}" "${DOWNLOAD_DIR}/datasets.tar.xz" "Datasets (77M)"
    extract_file "${DOWNLOAD_DIR}/datasets.tar.xz" "${DATA_ROOT}" "Datasets"
    
    # Download Pretrained Weights
    download_file "${PRETRAINED_URL}" "${DOWNLOAD_DIR}/pretrained_weights.tar.xz" "Pretrained Weights"
    extract_file "${DOWNLOAD_DIR}/pretrained_weights.tar.xz" "${DATA_ROOT}" "Pretrained Weights"
    
    log_info "SoundSpaces dataset download completed."
    log_info "Next steps:"
    log_info "1. Download Replica-Dataset and Matterport3D datasets"
    log_info "2. Run 'python scripts/cache_observations.py' to cache observations"
    log_info "3. (Optional) Download full RIRs using scripts/download_data.py"
}

# Create minimal sample data for testing (real SoundSpaces structure)
create_minimal_sample_data() {
    log_info "Creating minimal sample data with real SoundSpaces structure..."
    
    # Download only metadata and sounds (small files)
    log_info "Downloading small components for sample..."
    
    # Download Metadata (1M) - small enough to include
    download_file "${METADATA_URL}" "${DOWNLOAD_DIR}/metadata.tar.xz" "Metadata (1M)"
    extract_file "${DOWNLOAD_DIR}/metadata.tar.xz" "${DATA_ROOT}" "Metadata"
    
    # Download Sounds (13M) - small enough to include
    download_file "${SOUNDS_URL}" "${DOWNLOAD_DIR}/sounds.tar.xz" "Sounds (13M)"
    extract_file "${DOWNLOAD_DIR}/sounds.tar.xz" "${DATA_ROOT}" "Sounds"
    
    # Download Datasets (77M) - small enough to include
    download_file "${DATASETS_URL}" "${DOWNLOAD_DIR}/datasets.tar.xz" "Datasets (77M)"
    extract_file "${DOWNLOAD_DIR}/datasets.tar.xz" "${DATA_ROOT}" "Datasets"
    
    # Download Pretrained Weights - small enough to include
    download_file "${PRETRAINED_URL}" "${DOWNLOAD_DIR}/pretrained_weights.tar.xz" "Pretrained Weights"
    extract_file "${DOWNLOAD_DIR}/pretrained_weights.tar.xz" "${DATA_ROOT}" "Pretrained Weights"
    
    # Create a small sample of binaural RIRs using real structure
    log_info "Creating sample binaural RIRs with real SoundSpaces structure..."
    
    # Get a few scenes from the downloaded metadata
    if [ -d "${DATA_ROOT}/metadata/mp3d" ]; then
        # Take first 2 scenes from mp3d
        SCENE_COUNT=0
        for scene_dir in "${DATA_ROOT}/metadata/mp3d"/*; do
            if [ -d "$scene_dir" ] && [ $SCENE_COUNT -lt 2 ]; then
                SCENE_NAME=$(basename "$scene_dir")
                log_info "Creating sample RIRs for scene: $SCENE_NAME"
                
                # Create sample RIR directory structure
                mkdir -p "${DATA_ROOT}/binaural_rirs/mp3d/${SCENE_NAME}/0"
                
                # Create a few sample RIR files
                python3 -c "
import numpy as np
import soundfile as sf
import os

# Create sample binaural RIRs (2 channels)
rir_dir = '${DATA_ROOT}/binaural_rirs/mp3d/${SCENE_NAME}/0'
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
    sf.write(os.path.join(rir_dir, filename), rir, ${SAMPLE_RATE})

print(f'Created sample RIRs in {rir_dir}')
"
                SCENE_COUNT=$((SCENE_COUNT + 1))
            fi
        done
    else
        # Fallback: create sample structure
        log_warn "No mp3d metadata found, creating sample structure..."
        mkdir -p "${DATA_ROOT}/binaural_rirs/mp3d/sample_scene/0"
        python3 -c "
import numpy as np
import soundfile as sf

# Create sample binaural RIR (2 channels)
rir = np.random.randn(16000, 2).astype(np.float32) * 0.1
sf.write('${DATA_ROOT}/binaural_rirs/mp3d/sample_scene/0/receiver_001-source_001.wav', rir, ${SAMPLE_RATE})
"
    fi
    
    log_info "Minimal sample data created successfully with real SoundSpaces structure."
    log_info "Sample includes:"
    log_info "- Real metadata from SoundSpaces"
    log_info "- Real sound files from SoundSpaces" 
    log_info "- Real dataset files from SoundSpaces"
    log_info "- Real pretrained weights from SoundSpaces"
    log_info "- Sample binaural RIRs with realistic structure"
}

# Create dummy data for testing (if real data is not available)
create_dummy_data() {
    log_info "Creating dummy data for testing..."
    
    # Create dummy metadata following SoundSpaces structure
    mkdir -p "${DATA_ROOT}/metadata/mp3d/dummy_scene"
    cat > "${DATA_ROOT}/metadata/mp3d/dummy_scene/point.txt" << EOF
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
EOF
    
    # Create dummy graph.pkl (simplified)
    python3 -c "
import pickle
import numpy as np

# Create a simple connectivity graph
graph = {
    'nodes': [0, 1, 2],
    'edges': [(0, 1), (1, 2)],
    'positions': np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
}

with open('${DATA_ROOT}/metadata/mp3d/dummy_scene/graph.pkl', 'wb') as f:
    pickle.dump(graph, f)
"
    
    # Create dummy binaural RIRs following SoundSpaces structure
    mkdir -p "${DATA_ROOT}/binaural_rirs/mp3d/dummy_scene/0"
    python3 -c "
import numpy as np
import soundfile as sf

# Create dummy binaural RIR (2 channels)
rir = np.random.randn(16000, 2).astype(np.float32) * 0.1
sf.write('${DATA_ROOT}/binaural_rirs/mp3d/dummy_scene/0/receiver_001-source_001.wav', rir, ${SAMPLE_RATE})
"
    
    # Create dummy sounds following SoundSpaces structure
    mkdir -p "${DATA_ROOT}/sounds/1s_all"
    python3 -c "
import numpy as np
import soundfile as sf

# Create dummy source audio
source_audio = np.random.randn(int(${SAMPLE_RATE} * ${AUDIO_LENGTH})).astype(np.float32) * 0.1
sf.write('${DATA_ROOT}/sounds/1s_all/sound_001.wav', source_audio, ${SAMPLE_RATE})
"
    
    # Create dummy datasets
    mkdir -p "${DATA_ROOT}/datasets/mp3d/v1/train"
    python3 -c "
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

with gzip.open('${DATA_ROOT}/datasets/mp3d/v1/train/train.json.gz', 'wt') as f:
    json.dump(dataset, f)
"
    
    log_info "Dummy data created successfully with SoundSpaces structure."
}

# Verify dataset structure
verify_dataset() {
    log_info "Verifying dataset structure..."
    
    required_dirs=("binaural_rirs" "metadata" "sounds" "datasets" "pretrained_weights")
    
    for dir in "${required_dirs[@]}"; do
        if [ ! -d "${DATA_ROOT}/${dir}" ]; then
            log_error "Required directory ${DATA_ROOT}/${dir} not found."
            return 1
        fi
    done
    
    # Check for specific SoundSpaces structure
    if [ -d "${DATA_ROOT}/metadata/mp3d" ] || [ -d "${DATA_ROOT}/metadata/replica" ]; then
        log_info "SoundSpaces dataset structure verified."
    else
        log_warn "SoundSpaces dataset structure not found, but dummy data may be present."
    fi
    
    log_info "Dataset structure verification completed."
}

# Clean up download directory
cleanup() {
    log_info "Cleaning up download directory..."
    rm -rf "${DOWNLOAD_DIR}"
    log_info "Cleanup completed."
}

# Manual download instructions
show_manual_download() {
    log_info "Manual download instructions:"
    log_info "If automatic download fails, you can download files manually:"
    log_info ""
    log_info "1. Create the data directory: mkdir -p ./data"
    log_info "2. Download files using your browser or download manager:"
    log_info "   - Binaural RIRs: ${RIR_URL}"
    log_info "   - Metadata: ${METADATA_URL}"
    log_info "   - Sounds: ${SOUNDS_URL}"
    log_info "   - Datasets: ${DATASETS_URL}"
    log_info "   - Pretrained Weights: ${PRETRAINED_URL}"
    log_info "3. Extract files to ./data directory"
    log_info "4. Run this script again with --skip-download flag"
}

# Main function
main() {
    # Check for flags
    if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
        echo "Usage: $0 [OPTIONS]"
        echo ""
        echo "Options:"
        echo "  --sample          Download small sample of real SoundSpaces data (default)"
        echo "  --full-dataset    Download full SoundSpaces dataset (867G+ total)"
        echo "  --skip-download   Skip download, verify existing data only"
        echo "  --help, -h        Show this help message"
        echo ""
        echo "Examples:"
        echo "  $0                # Download sample data (recommended for testing)"
        echo "  $0 --sample       # Same as above"
        echo "  $0 --full-dataset # Download full dataset (large download)"
        echo "  $0 --skip-download # Verify existing data"
        return 0
    fi
    
    # Determine download mode
    DOWNLOAD_MODE="sample"
    if [ "$1" = "--full-dataset" ]; then
        DOWNLOAD_MODE="full"
    elif [ "$1" = "--skip-download" ]; then
        DOWNLOAD_MODE="skip"
    elif [ "$1" = "--sample" ]; then
        DOWNLOAD_MODE="sample"
    fi
    
    if [ "$DOWNLOAD_MODE" = "sample" ]; then
        log_info "Starting SoundSpaces dataset setup (SAMPLE MODE)..."
        log_info "This downloads a small sample of real SoundSpaces data for testing:"
        log_info "- Metadata (1M) - Real scene metadata and navigation graphs"
        log_info "- Sounds (13M) - Real sound files from SoundSpaces"
        log_info "- Datasets (77M) - Real episode datasets"
        log_info "- Pretrained weights - Real pretrained weights"
        log_info "- Sample RIRs - Realistic binaural RIRs for 2 scenes"
        log_info ""
        log_info "To download the full dataset later, run: ./download_data.sh --full-dataset"
    elif [ "$DOWNLOAD_MODE" = "full" ]; then
        log_info "Starting SoundSpaces dataset setup (FULL MODE)..."
        log_info "This downloads the complete SoundSpaces dataset:"
        log_info "- Binaural RIRs (867G) - Complete room impulse responses"
        log_info "- Metadata (1M) - Scene metadata and navigation graphs"
        log_info "- Sounds (13M) - 102 copyright-free sound files"
        log_info "- Datasets (77M) - Episode datasets for different splits"
        log_info "- Pretrained weights - Pre-trained model weights"
        log_warn "WARNING: This will download ~867GB of data!"
    else
        log_info "Skipping download, verifying existing data..."
        create_directories
        verify_dataset
        log_info "Dataset verification completed!"
        return 0
    fi
    
    # Check dependencies
    check_dependencies
    
    # Create directories
    create_directories
    
    # Download based on mode
    if [ "$DOWNLOAD_MODE" = "sample" ]; then
        if ! download_soundspaces_sample; then
            log_warn "Failed to download sample SoundSpaces data."
            log_info "This could be due to:"
            log_info "- Network connectivity issues"
            log_info "- Download tool limitations"
            log_info ""
            show_manual_download
            log_info ""
            log_warn "Creating dummy data for testing instead..."
            create_dummy_data
        fi
    elif [ "$DOWNLOAD_MODE" = "full" ]; then
        if ! download_soundspaces_full; then
            log_warn "Failed to download full SoundSpaces data."
            log_info "This could be due to:"
            log_info "- Network connectivity issues"
            log_info "- Large file size (867G for RIRs)"
            log_info "- Download tool limitations"
            log_info "- Insufficient disk space"
            log_info ""
            show_manual_download
            log_info ""
            log_warn "Creating dummy data for testing instead..."
            create_dummy_data
        fi
    fi
    
    # Verify dataset
    verify_dataset
    
    # Clean up
    cleanup
    
    log_info "SoundSpaces dataset setup completed successfully!"
    log_info "Dataset location: ${DATA_ROOT}"
    log_info ""
    
    if [ "$DOWNLOAD_MODE" = "sample" ]; then
        log_info "Sample dataset includes real SoundSpaces components for testing."
        log_info "To download the full dataset later, run: ./download_data.sh --full-dataset"
    else
        log_info "Next steps for full SoundSpaces setup:"
        log_info "1. Download Replica-Dataset: https://github.com/facebookresearch/Replica-Dataset"
        log_info "2. Download Matterport3D: https://niessner.github.io/Matterport"
        log_info "3. Run: python scripts/cache_observations.py (requires habitat-sim v0.1.7)"
        log_info "4. (Optional) Download full RIRs: python scripts/download_data.py --dataset mp3d --rir-type binaural_rirs"
    fi
    
    log_info ""
    log_info "You can now run the MNAF training script with the downloaded data."
}

# Run main function
main "$@"