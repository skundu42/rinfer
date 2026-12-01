class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.5.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.5.0/rinfer-v0.5.0-aarch64-apple-darwin.tar.gz"
      sha256 "1c4f0b6ab86a6ab935ea14a53815036c417893b71e4ef5f95f9cdb0990825885"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.5.0/rinfer-v0.5.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "26f6254eacd7b4fad7a3931b80bf8b108cd530466b47e350b6563db9fd0188da"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
