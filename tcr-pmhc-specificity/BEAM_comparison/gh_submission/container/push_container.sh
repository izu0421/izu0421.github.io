#!/usr/bin/env bash
# Push cell2specificity_structure.sif to GitHub Container Registry
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF_FILE="${SCRIPT_DIR}/cell2specificity_structure.sif"
REGISTRY="oras://ghcr.io/izu0421/c2s_structure:latest"

echo "================================================"
echo "Push Singularity Container to GitHub CR"
echo "================================================"
echo ""
echo "Container:  $SIF_FILE"
echo "Registry:   $REGISTRY"
echo ""

# Check if container exists
if [ ! -f "$SIF_FILE" ]; then
    echo "❌ ERROR: Container not found: $SIF_FILE"
    exit 1
fi

echo "Container size: $(du -h "$SIF_FILE" | cut -f1)"
echo ""

# Check if already logged in
if ! apptainer registry list 2>/dev/null | grep -q "ghcr.io"; then
    echo "⚠️  Not logged in to GitHub Container Registry"
    echo ""
    echo "To authenticate, you need a GitHub Personal Access Token with 'write:packages' scope:"
    echo "  1. Go to: https://github.com/settings/tokens/new"
    echo "  2. Name: 'Singularity Container Push'"
    echo "  3. Select scopes: ✓ write:packages, ✓ read:packages"
    echo "  4. Generate token and copy it"
    echo ""
    echo "Then run:"
    echo "  export GITHUB_TOKEN=<your-token>"
    echo "  apptainer registry login --username izu0421 oras://ghcr.io"
    echo ""
    read -p "Press Enter when ready to login, or Ctrl+C to exit..."
    
    # Login
    if [ -z "${GITHUB_TOKEN:-}" ]; then
        echo ""
        echo "Logging in to ghcr.io..."
        apptainer registry login --username izu0421 oras://ghcr.io
    else
        echo ""
        echo "Logging in with GITHUB_TOKEN..."
        echo "$GITHUB_TOKEN" | apptainer registry login --username izu0421 --password-stdin oras://ghcr.io
    fi
else
    echo "✅ Already logged in to ghcr.io"
fi

echo ""
echo "Pushing container (this may take several minutes for 14GB)..."
echo ""

# Push the container
apptainer --debug push "$SIF_FILE" "$REGISTRY"

if [ $? -eq 0 ]; then
    echo ""
    echo "================================================"
    echo "✅ Successfully pushed container!"
    echo "================================================"
    echo ""
    echo "Your container is now available at:"
    echo "  $REGISTRY"
    echo ""
    echo "To pull it elsewhere:"
    echo "  apptainer pull oras://ghcr.io/izu0421/c2s_structure:latest"
    echo ""
    echo "To make it public:"
    echo "  1. Go to: https://github.com/users/izu0421/packages/container/c2s_structure/settings"
    echo "  2. Scroll to 'Danger Zone'"
    echo "  3. Click 'Change visibility' → 'Public'"
else
    echo ""
    echo "❌ Push failed. Check the error messages above."
    exit 1
fi
