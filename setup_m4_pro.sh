#!/usr/bin/env bash
# Professional YouTube Video Studio Setup
# Optimized for Apple M4 Pro with 48GB RAM

set -euo pipefail

echo "🎬 Professional YouTube Video Studio Setup"
echo "Optimizing for Apple M4 Pro (48GB RAM)"
echo "========================================="

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Check for Homebrew
if ! command -v brew >/dev/null 2>&1; then
    echo "${YELLOW}Homebrew not found. Installing...${NC}"
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# Install system dependencies
echo -e "\n${CYAN}[1/6] Installing system dependencies...${NC}"
brew install ffmpeg imagemagick git python@3.11

# Verify installations
echo -e "${GREEN}✓ System dependencies installed${NC}"
ffmpeg -version | head -n 1
python3 --version

# Create virtual environment
echo -e "\n${CYAN}[2/6] Creating Python virtual environment...${NC}"
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip
echo -e "\n${CYAN}[3/6] Upgrading pip and installing build tools...${NC}"
pip install --upgrade pip wheel setuptools

# Install Python dependencies optimized for M4 Pro
echo -e "\n${CYAN}[4/6] Installing Python packages (optimized for M4 Pro)...${NC}"
echo "This may take 10-15 minutes for ML libraries..."

# Install PyTorch with MPS support
pip install torch torchvision torchaudio

# Install ML/AI packages
pip install transformers diffusers accelerate safetensors peft huggingface-hub

# Install media processing
pip install pillow opencv-python moviepy imageio[ffmpeg] pydub soundfile

# Install TTS (optional but recommended)
pip install TTS

# Install utilities
pip install pyyaml typer[all] rich numpy

echo -e "${GREEN}✓ Python packages installed${NC}"

# Configure Accelerate for M4 Pro
echo -e "\n${CYAN}[5/6] Configuring Accelerate for Apple Silicon...${NC}"
mkdir -p ~/.cache/huggingface/accelerate
cat > ~/.cache/huggingface/accelerate/default_config.yaml << EOF
compute_environment: LOCAL_MACHINE
distributed_type: 'NO'
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: fp16
num_machines: 1
num_processes: 1
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF

echo -e "${GREEN}✓ Accelerate configured for MPS${NC}"

# Set environment variables for optimal M4 Pro performance
echo -e "\n${CYAN}[6/6] Setting environment variables...${NC}"
cat >> .venv/bin/activate << 'EOF'

# M4 Pro Optimization Settings
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export OMP_NUM_THREADS=12  # M4 Pro has 10 performance cores
export MKL_NUM_THREADS=12
export TOKENIZERS_PARALLELISM=false

# Memory optimization
export MALLOC_MMAP_THRESHOLD_=131072
export MALLOC_TRIM_THRESHOLD_=524288

# Diffusers optimizations
export DIFFUSERS_CACHE=$HOME/.cache/huggingface/diffusers
export HF_HOME=$HOME/.cache/huggingface

echo "🚀 M4 Pro optimizations loaded"
EOF

# Create directory structure
echo -e "\n${CYAN}Creating project directories...${NC}"
mkdir -p data/hariram data/son models/lora runs configs

# Create a test config
echo -e "\n${CYAN}Creating test configuration...${NC}"
cat > configs/quick_test.yaml << 'EOF'
# Quick test config - 1 minute video to verify setup
prompt: "A father and son exploring a dinosaur island, cinematic adventure"
minutes: 1
workdir: runs/test_setup
method: kenburns  # Fast for testing
width: 1280
height: 720
fps: 24
steps: 25  # Lower for faster testing
guidance: 7.0
music: ""
lora: ""
lora_triggers: ""
master_4k: false
seed: 42
EOF

echo -e "${GREEN}✓ Test configuration created${NC}"

# Display next steps
echo -e "\n${GREEN}=========================================${NC}"
echo -e "${GREEN}✓ Setup Complete!${NC}"
echo -e "${GREEN}=========================================${NC}"

echo -e "\n${CYAN}📝 Next Steps:${NC}"
echo ""
echo "1. Activate the environment:"
echo "   ${YELLOW}source .venv/bin/activate${NC}"
echo ""
echo "2. Test the installation (creates a 1-minute test video):"
echo "   ${YELLOW}python -m studio.cli --config configs/quick_test.yaml${NC}"
echo ""
echo "3. Train LoRAs for your faces (optional but recommended):"
echo "   • Place 15-40 photos in data/hariram/ and data/son/"
echo "   • Run: ${YELLOW}python -m studio.train_lora --config configs/lora_train.yaml${NC}"
echo ""
echo "4. Generate professional video:"
echo "   ${YELLOW}python -m studio.cli --config configs/professional_quality.yaml${NC}"
echo ""

echo -e "${CYAN}💡 Pro Tips for M4 Pro (48GB RAM):${NC}"
echo "• Use WANAI 2.2 motion for best quality (method: wanai)"
echo "• 1920x1080 resolution recommended for Full HD"
echo "• Steps: 40-50 for professional quality"
echo "• Enable 4K only for final exports (master_4k: true)"
echo "• Expected render time: 4-6 hours for 20-minute video"
echo ""

echo -e "${CYAN}📚 Documentation:${NC}"
echo "• README.md - Full documentation"
echo "• configs/ - Example configurations"
echo "• studio/ - Source code"
echo ""

echo "Happy creating! 🎬"
