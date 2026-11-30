class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.4.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.4.0/rinfer-v0.4.0-aarch64-apple-darwin.tar.gz"
      sha256 "b59f6ee05fdd114e5ac685b3cd3abe58bc785608c6c454fdebe1b8dd6347f818"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.4.0/rinfer-v0.4.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "90347631529e12ac49800bb5424a94da6b3742dc428537048e5283b915596c99"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
