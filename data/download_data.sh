#!/bin/bash

# SoundSpaces Dataset Download Script
# Downloads and preprocesses the SoundSpaces dataset for MNAF training

set -e  # Exit on any error

# Configuration
DATA_ROOT="./data/soundspaces"
DOWNLOAD_DIR="./downloads"
SAMPLE_RATE=16000
AUDIO_LENGTH=4.0

# SoundSpaces dataset URLs (these are example URLs - replace with actual ones)
SOUNDSPACES_BASE_URL="https://dl.fbaipublicfiles.com/soundspaces"
RIR_URL="${SOUNDSPACES_BASE_URL}/binaural_rirs.tar.gz"
IMAGES_URL="${SOUNDSPACES_BASE_URL}/images.tar.gz"
SOUNDS_URL="${SOUNDSPACES_BASE_URL}/sounds.tar.gz"
METADATA_URL="${SOUNDSPACES_BASE_URL}/metadata.tar.gz"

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

# Check if wget is available
check_dependencies() {
    log_info "Checking dependencies..."
    
    if ! command -v wget &> /dev/null; then
        log_error "wget is required but not installed. Please install wget."
        exit 1
    fi
    
    if ! command -v tar &> /dev/null; then
        log_error "tar is required but not installed. Please install tar."
        exit 1
    fi
    
    log_info "Dependencies check passed."
}

# Create necessary directories
create_directories() {
    log_info "Creating directories..."
    
    mkdir -p "${DATA_ROOT}"
    mkdir -p "${DOWNLOAD_DIR}"
    mkdir -p "${DATA_ROOT}/binaural_rirs"
    mkdir -p "${DATA_ROOT}/images"
    mkdir -p "${DATA_ROOT}/sounds"
    mkdir -p "${DATA_ROOT}/metadata"
    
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
    
    wget --progress=bar:force -O "${output_file}" "${url}" || {
        log_error "Failed to download ${description} from ${url}"
        return 1
    }
    
    log_info "Downloaded ${description} successfully."
}

# Extract tar.gz file
extract_file() {
    local tar_file=$1
    local extract_dir=$2
    local description=$3
    
    log_info "Extracting ${description}..."
    
    if [ ! -f "${tar_file}" ]; then
        log_error "Tar file ${tar_file} not found."
        return 1
    fi
    
    tar -xzf "${tar_file}" -C "${extract_dir}" || {
        log_error "Failed to extract ${tar_file}"
        return 1
    }
    
    log_info "Extracted ${description} successfully."
}

# Download SoundSpaces dataset components
download_soundspaces() {
    log_info "Starting SoundSpaces dataset download..."
    
    # Download RIRs
    download_file "${RIR_URL}" "${DOWNLOAD_DIR}/binaural_rirs.tar.gz" "Binaural RIRs"
    extract_file "${DOWNLOAD_DIR}/binaural_rirs.tar.gz" "${DATA_ROOT}" "Binaural RIRs"
    
    # Download Images
    download_file "${IMAGES_URL}" "${DOWNLOAD_DIR}/images.tar.gz" "RGB Images"
    extract_file "${DOWNLOAD_DIR}/images.tar.gz" "${DATA_ROOT}" "RGB Images"
    
    # Download Sounds
    download_file "${SOUNDS_URL}" "${DOWNLOAD_DIR}/sounds.tar.gz" "Source Sounds"
    extract_file "${DOWNLOAD_DIR}/sounds.tar.gz" "${DATA_ROOT}" "Source Sounds"
    
    # Download Metadata
    download_file "${METADATA_URL}" "${DOWNLOAD_DIR}/metadata.tar.gz" "Scene Metadata"
    extract_file "${DOWNLOAD_DIR}/metadata.tar.gz" "${DATA_ROOT}" "Scene Metadata"
    
    log_info "SoundSpaces dataset download completed."
}

# Create dummy data for testing (if real data is not available)
create_dummy_data() {
    log_info "Creating dummy data for testing..."
    
    # Create dummy metadata
    cat > "${DATA_ROOT}/metadata/dummy_scene.json" << EOF
{
    "scene_name": "dummy_scene",
    "receivers": [
        {
            "id": "receiver_001",
            "pose": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}
            }
        }
    ],
    "sources": [
        {
            "id": "source_001",
            "pose": {
                "position": {"x": 1.0, "y": 0.0, "z": 0.0}
            }
        }
    ]
}
EOF
    
    # Create dummy directories
    mkdir -p "${DATA_ROOT}/binaural_rirs/dummy_scene"
    mkdir -p "${DATA_ROOT}/images/dummy_scene"
    mkdir -p "${DATA_ROOT}/sounds"
    
    # Create dummy audio files (silence)
    python3 -c "
import numpy as np
import soundfile as sf
import cv2

# Create dummy RIR
rir = np.random.randn(16000).astype(np.float32) * 0.1
sf.write('${DATA_ROOT}/binaural_rirs/dummy_scene/receiver_001_source_001.wav', rir, ${SAMPLE_RATE})

# Create dummy source audio
source_audio = np.random.randn(int(${SAMPLE_RATE} * ${AUDIO_LENGTH})).astype(np.float32) * 0.1
sf.write('${DATA_ROOT}/sounds/source_001.wav', source_audio, ${SAMPLE_RATE})

# Create dummy image
image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
cv2.imwrite('${DATA_ROOT}/images/dummy_scene/receiver_001.png', image)
"
    
    log_info "Dummy data created successfully."
}

# Verify dataset structure
verify_dataset() {
    log_info "Verifying dataset structure..."
    
    required_dirs=("binaural_rirs" "images" "sounds" "metadata")
    
    for dir in "${required_dirs[@]}"; do
        if [ ! -d "${DATA_ROOT}/${dir}" ]; then
            log_error "Required directory ${DATA_ROOT}/${dir} not found."
            return 1
        fi
    done
    
    log_info "Dataset structure verification passed."
}

# Clean up download directory
cleanup() {
    log_info "Cleaning up download directory..."
    rm -rf "${DOWNLOAD_DIR}"
    log_info "Cleanup completed."
}

# Main function
main() {
    log_info "Starting SoundSpaces dataset setup..."
    
    # Check dependencies
    check_dependencies
    
    # Create directories
    create_directories
    
    # Try to download real data, fallback to dummy data
    if ! download_soundspaces; then
        log_warn "Failed to download real SoundSpaces data. Creating dummy data for testing."
        create_dummy_data
    fi
    
    # Verify dataset
    verify_dataset
    
    # Clean up
    cleanup
    
    log_info "SoundSpaces dataset setup completed successfully!"
    log_info "Dataset location: ${DATA_ROOT}"
    log_info "You can now run the MNAF training script."
}

# Run main function
main "$@"
