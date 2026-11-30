#!/bin/sh
set -eu

REPO="skundu42/rinfer"
VERSION="${RINFER_VERSION:-latest}"
VARIANT="${RINFER_VARIANT:-auto}"
INSTALL_DIR="${RINFER_INSTALL_DIR:-}"

say() {
    printf '%s\n' "$*" >&2
}

err() {
    say "error: $*"
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        err "required command '$1' not found"
    fi
}

fetch() {
    url="$1"
    dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$url" -o "$dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$dest" "$url"
    else
        err "either curl or wget is required"
    fi
}

fetch_stdout() {
    url="$1"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$url"
    else
        err "either curl or wget is required"
    fi
}

sha256_verify() {
    file="$1"
    expected="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    else
        say "warning: sha256sum/shasum not found, skipping checksum verification"
        return 0
    fi
    if [ "$actual" != "$expected" ]; then
        err "checksum mismatch for $file (expected $expected, got $actual)"
    fi
}

detect_cuda() {
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        return 0
    fi
    if [ -e /dev/nvidia0 ]; then
        return 0
    fi
    if ldconfig -p 2>/dev/null | grep -q "libcuda.so.1"; then
        return 0
    fi
    return 1
}

need_cmd tar
need_cmd awk
need_cmd grep
need_cmd sed

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
    Darwin)
        case "$ARCH" in
            arm64|aarch64)
                TARGET="aarch64-apple-darwin"
                ;;
            *)
                err "unsupported macOS architecture: $ARCH (Apple Silicon arm64 is required)"
                ;;
        esac
        ;;
    Linux)
        case "$ARCH" in
            x86_64|amd64)
                if [ "$VARIANT" = "auto" ]; then
                    if detect_cuda; then
                        VARIANT="cuda"
                    else
                        VARIANT="cpu"
                    fi
                fi
                case "$VARIANT" in
                    cuda|cpu)
                        TARGET="x86_64-unknown-linux-gnu-$VARIANT"
                        ;;
                    *)
                        err "invalid RINFER_VARIANT='$VARIANT' (expected auto, cuda, or cpu)"
                        ;;
                esac
                ;;
            *)
                err "unsupported Linux architecture: $ARCH (x86_64 is supported via prebuilt releases)"
                ;;
        esac
        ;;
    *)
        err "unsupported OS: $OS (supported: Darwin arm64, Linux x86_64)"
        ;;
esac

if [ "$VERSION" = "latest" ]; then
    say "Resolving latest release tag from github.com/$REPO..."
    API_JSON="$(fetch_stdout "https://api.github.com/repos/$REPO/releases/latest")"
    VERSION="$(printf '%s\n' "$API_JSON" | grep '"tag_name":' | head -n 1 | sed -E 's/.*"([^"]+)".*/\1/')"
    if [ -z "$VERSION" ]; then
        err "could not determine latest release tag from GitHub"
    fi
fi

ARCHIVE="rinfer-${VERSION}-${TARGET}.tar.gz"
BASE_URL="https://github.com/$REPO/releases/download/$VERSION"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

say "Downloading $ARCHIVE..."
fetch "$BASE_URL/$ARCHIVE" "$TMP_DIR/$ARCHIVE"

if fetch "$BASE_URL/checksums.txt" "$TMP_DIR/checksums.txt" 2>/dev/null; then
    EXPECTED_SHA="$(grep " $ARCHIVE\$" "$TMP_DIR/checksums.txt" | awk '{print $1}' | head -n 1 || true)"
    if [ -n "$EXPECTED_SHA" ]; then
        sha256_verify "$TMP_DIR/$ARCHIVE" "$EXPECTED_SHA"
        say "Verified SHA-256 checksum."
    fi
fi

tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TMP_DIR"

BIN_PATH=""
if [ -f "$TMP_DIR/rinfer" ]; then
    BIN_PATH="$TMP_DIR/rinfer"
else
    BIN_PATH="$(find "$TMP_DIR" -maxdepth 2 -type f -name rinfer | head -n 1 || true)"
fi
if [ -z "$BIN_PATH" ]; then
    err "rinfer binary not found inside $ARCHIVE"
fi

if [ -z "$INSTALL_DIR" ]; then
    if [ -w /usr/local/bin ] || [ "$(id -u)" -eq 0 ]; then
        INSTALL_DIR="/usr/local/bin"
    else
        INSTALL_DIR="$HOME/.local/bin"
    fi
fi

mkdir -p "$INSTALL_DIR"
install -m 0755 "$BIN_PATH" "$INSTALL_DIR/rinfer"

say "Installed rinfer ($VERSION, $TARGET) to $INSTALL_DIR/rinfer"
"$INSTALL_DIR/rinfer" --version >&2 || true

case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        say ""
        say "Add $INSTALL_DIR to your PATH:"
        say "  export PATH=\"$INSTALL_DIR:\$PATH\""
        ;;
esac
