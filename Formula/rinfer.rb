class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.6.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.6.0/rinfer-v0.6.0-aarch64-apple-darwin.tar.gz"
      sha256 "ff86bbe7cf4e8949b578ff21a8514ec98032d309da5cae2e513e874d4f878463"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.6.0/rinfer-v0.6.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "b9108bb09b7c40c807a132ba415cc86b0eb10578ae4c527ea3e6f69203b29a01"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
