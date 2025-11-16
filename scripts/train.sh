#!/bin/bash

# Training script for Hide and Seek RL
# Activates venv and runs training with proper configuration

set -e  # Exit on error

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

echo "============================================"
echo "Hide and Seek RL - Training"
echo "============================================"
echo "Project root: $PROJECT_ROOT"
echo ""

# Navigate to project root
cd "$PROJECT_ROOT"

# Activate virtual environment
VENV_PATH="$PROJECT_ROOT/.venv311"
if [ -d "$VENV_PATH" ]; then
    echo "Activating virtual environment: $VENV_PATH"
    source "$VENV_PATH/bin/activate"
else
    echo "ERROR: Virtual environment not found at $VENV_PATH"
    echo "Please run setup.sh first"
    exit 1
fi

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "ERROR: Python not found in virtual environment"
    exit 1
fi

echo "Python version: $(python --version)"
echo ""

# Parse command line arguments
CONFIG_PATH="config/training.yaml"
ENV_CONFIG_PATH="config/environment.yaml"
RUN_NAME=""
RESUME=""
DEVICE="auto"
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        --env-config)
            ENV_CONFIG_PATH="$2"
            shift 2
            ;;
        --run-name)
            RUN_NAME="$2"
            shift 2
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --config PATH          Path to training config (default: config/training.yaml)"
            echo "  --env-config PATH      Path to environment config (default: config/environment.yaml)"
            echo "  --run-name NAME        Name for this training run"
            echo "  --resume PATH          Path to checkpoint to resume from"
            echo "  --device DEVICE        Device to use: auto|cpu|cuda|mps (default: auto)"
            echo "  --help                 Show this help message"
            echo ""
            exit 0
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Build training command
CMD="python -m src.training.trainer"
CMD="$CMD --config $CONFIG_PATH"
CMD="$CMD --env-config $ENV_CONFIG_PATH"
CMD="$CMD --device $DEVICE"

if [ -n "$RUN_NAME" ]; then
    CMD="$CMD --run-name $RUN_NAME"
fi

if [ -n "$RESUME" ]; then
    CMD="$CMD --resume $RESUME"
fi

if [ -n "$EXTRA_ARGS" ]; then
    CMD="$CMD $EXTRA_ARGS"
fi

echo "Training configuration:"
echo "  Config: $CONFIG_PATH"
echo "  Env config: $ENV_CONFIG_PATH"
echo "  Device: $DEVICE"
if [ -n "$RUN_NAME" ]; then
    echo "  Run name: $RUN_NAME"
fi
if [ -n "$RESUME" ]; then
    echo "  Resume from: $RESUME"
fi
echo ""

echo "Starting training..."
echo "Command: $CMD"
echo ""

# Run training
eval $CMD

echo ""
echo "Training completed!"
echo "============================================"

