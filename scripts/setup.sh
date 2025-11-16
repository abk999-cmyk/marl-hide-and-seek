#!/bin/bash
# Setup script for Hide and Seek RL Environment

set -e

echo "================================"
echo "Hide and Seek RL Environment"
echo "Setup Script"
echo "================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Get project root
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo ""
echo -e "${GREEN}Project root: $PROJECT_ROOT${NC}"

# Check Python version
echo ""
echo "Checking Python version..."
if command -v python3.11 &> /dev/null; then
    PYTHON_CMD=python3.11
    echo -e "${GREEN}Found Python 3.11${NC}"
elif command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | grep -oE '[0-9]+\.[0-9]+')
    if [[ $(echo "$PYTHON_VERSION >= 3.11" | bc) -eq 1 ]]; then
        PYTHON_CMD=python3
        echo -e "${GREEN}Found Python $PYTHON_VERSION${NC}"
    else
        echo -e "${RED}Error: Python 3.11+ required, found $PYTHON_VERSION${NC}"
        exit 1
    fi
else
    echo -e "${RED}Error: Python 3.11+ not found${NC}"
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d ".venv311" ]; then
    echo -e "${YELLOW}Virtual environment already exists${NC}"
else
    $PYTHON_CMD -m venv .venv311
    echo -e "${GREEN}Virtual environment created${NC}"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source .venv311/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Install package in development mode
echo ""
echo "Installing package in development mode..."
pip install -e .

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p logs/tensorboard
mkdir -p logs/training
mkdir -p logs/trajectories
mkdir -p models/checkpoints
mkdir -p models/best
mkdir -p docs

echo -e "${GREEN}Directories created${NC}"

# Check Webots installation
echo ""
echo "Checking Webots installation..."
if [ -d "/Applications/Webots.app" ]; then
    echo -e "${GREEN}Webots found at /Applications/Webots.app${NC}"
else
    echo -e "${YELLOW}Warning: Webots not found at /Applications/Webots.app${NC}"
    echo "Please install Webots R2025a from https://cyberbotics.com/"
fi

# Verify installation
echo ""
echo "Verifying installation..."
python -c "import gymnasium; import torch; import stable_baselines3; print('Core packages OK')" && \
echo -e "${GREEN}Installation verified successfully!${NC}" || \
echo -e "${RED}Installation verification failed${NC}"

echo ""
echo "================================"
echo -e "${GREEN}Setup complete!${NC}"
echo "================================"
echo ""
echo "To activate the environment in the future:"
echo "  source .venv311/bin/activate"
echo ""
echo "To start training:"
echo "  ./scripts/train.sh"
echo ""

